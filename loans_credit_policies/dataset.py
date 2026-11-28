"""Stage 2 (Bloco 1 & 2): Official Kaggle Ingestion, SHA-256 Lineage & Out-of-Core Split-First."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import kagglehub

from loans_credit_policies.config import ProjectConfig, load_project_config
from loans_credit_policies.framing import (
    BANNED_BAD_CONTROLS_AND_COLLIDERS,
    LEGACY_BENCHMARK_ONLY_COLS,
    PII_AND_NON_PREDICTIVE_DROPS,
)

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Streaming SHA-256 computation (< 4 MB RAM footprint)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_kaggle_sources(cfg: ProjectConfig | None = None) -> dict[str, Path]:
    """Downloads official primary datasets from Kaggle via kagglehub."""
    cfg = cfg or load_project_config()
    logger.info(
        "Downloading primary funded dataset from Kaggle: %s", cfg.kaggle.funded_dataset_slug
    )
    funded_dir_or_file = Path(kagglehub.dataset_download(cfg.kaggle.funded_dataset_slug))
    if funded_dir_or_file.is_file():
        funded_path = funded_dir_or_file
    else:
        candidates = list(funded_dir_or_file.rglob(f"*{cfg.kaggle.funded_raw_filename}*"))
        if not candidates:
            candidates = [p for p in funded_dir_or_file.rglob("*") if p.is_file()]
        funded_path = sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]

    logger.info(
        "Downloading rejected applications dataset from Kaggle: %s (%s)",
        cfg.kaggle.rejected_dataset_slug,
        cfg.kaggle.rejected_raw_filename,
    )
    try:
        rejected_file = Path(
            kagglehub.dataset_download(
                cfg.kaggle.rejected_dataset_slug,
                path=cfg.kaggle.rejected_raw_filename,
            )
        )
    except Exception:
        rejected_dir = Path(kagglehub.dataset_download(cfg.kaggle.rejected_dataset_slug))
        rej_cands = list(rejected_dir.rglob("*rejected*"))
        rejected_file = sorted(rej_cands, key=lambda p: p.stat().st_size, reverse=True)[0]

    return {"funded_raw": funded_path, "rejected_raw": rejected_file}


def _detect_csv_compression(file_path: Path) -> str:
    with file_path.open("rb") as fh:
        magic = fh.read(2)
    return "gzip" if magic == b"\x1f\x8b" else "none"


def materialize_deterministic_splits(
    cfg: ProjectConfig | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Executes Stage 2 Bloco 1 & 2 out-of-core via DuckDB (< 3 GB RAM) into CCDS data/interim & data/external."""
    cfg = cfg or load_project_config()
    manifest_out = cfg.manifests_dir / "stage2_ingestion_and_splits.json"
    if (
        manifest_out.exists()
        and not force_rebuild
        and (cfg.sealed_test_dir / "test_oot.parquet").exists()
        and (cfg.splits_dir / "train_core.parquet").exists()
        and (cfg.external_dir / "reject_inference_train_sample.parquet").exists()
    ):
        with manifest_out.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    cfg.sealed_test_dir.mkdir(parents=True, exist_ok=True)
    cfg.external_dir.mkdir(parents=True, exist_ok=True)
    cfg.manifests_dir.mkdir(parents=True, exist_ok=True)

    sources = download_kaggle_sources(cfg)
    funded_path = sources["funded_raw"]
    rejected_path = sources["rejected_raw"]

    funded_sha256 = compute_file_sha256(funded_path)
    rejected_sha256 = compute_file_sha256(rejected_path)
    funded_comp = _detect_csv_compression(funded_path)
    rejected_comp = _detect_csv_compression(rejected_path)

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit = '3GB';")
    con.execute("SET threads = 4;")
    con.execute("SET preserve_insertion_order = false;")

    raw_cols_df = con.execute(f"""
        DESCRIBE SELECT * FROM read_csv(
            '{funded_path.as_posix()}',
            compression='{funded_comp}',
            all_varchar=true,
            header=true,
            ignore_errors=true,
            sample_size=1000
        )
        """).fetchdf()
    all_raw_cols: list[str] = raw_cols_df["column_name"].tolist()

    excluded_from_x = (
        set(BANNED_BAD_CONTROLS_AND_COLLIDERS)
        | set(PII_AND_NON_PREDICTIVE_DROPS)
        | set(LEGACY_BENCHMARK_ONLY_COLS)
        | {"id", "issue_d"}
    )
    origination_candidates = [c for c in all_raw_cols if c not in excluded_from_x]

    categorical_origination = {
        "emp_length",
        "home_ownership",
        "verification_status",
        "purpose",
        "addr_state",
        "initial_list_status",
        "application_type",
        "verification_status_joint",
        "emp_title",
        "title",
        "zip_code",
        "earliest_cr_line",
        "sec_app_earliest_cr_line",
    }
    cat_cols_present = [c for c in origination_candidates if c in categorical_origination]
    num_cols_present = [c for c in origination_candidates if c not in categorical_origination]

    select_exprs: list[str] = [
        "TRY_CAST(id AS BIGINT) AS id",
        "TRY_STRPTIME(TRIM(issue_d), '%b-%Y')::DATE AS issue_d",
        "NULLIF(TRIM(loan_status), '') AS loan_status",
        """CASE
            WHEN TRIM(loan_status) = 'Fully Paid' THEN 0
            WHEN TRIM(loan_status) = 'Charged Off' THEN 1
            ELSE NULL
        END::TINYINT AS "default" """,
        "TRY_CAST(REPLACE(TRIM(term), ' months', '') AS SMALLINT) AS term",
        "(TRY_CAST(REPLACE(TRIM(int_rate), '%', '') AS FLOAT) / 100.0)::FLOAT AS int_rate",
        "(TRY_CAST(REPLACE(TRIM(revol_util), '%', '') AS FLOAT) / 100.0)::FLOAT AS revol_util",
        "NULLIF(TRIM(grade), '') AS meta_legacy_grade",
        "NULLIF(TRIM(sub_grade), '') AS meta_legacy_sub_grade",
        "COALESCE(TRY_CAST(total_pymnt AS DOUBLE), 0.0) AS acc_total_pymnt",
        "COALESCE(TRY_CAST(recoveries AS DOUBLE), 0.0) AS acc_recoveries",
        "COALESCE(TRY_CAST(collection_recovery_fee AS DOUBLE), 0.0) AS acc_collection_recovery_fee",
        "NULLIF(TRIM(debt_settlement_flag), '') AS acc_debt_settlement_flag",
        "NULLIF(TRIM(hardship_flag), '') AS acc_hardship_flag",
        "TRY_CAST(last_fico_range_low AS FLOAT) AS banned_probe_last_fico_low",
    ]

    already_handled = {"term", "int_rate", "revol_util"}
    for col in num_cols_present:
        if col in already_handled:
            continue
        select_exprs.append(f'TRY_CAST(NULLIF(TRIM("{col}"), \'\') AS FLOAT) AS "{col}"')

    for col in cat_cols_present:
        if col == "zip_code":
            select_exprs.append('SUBSTR(NULLIF(TRIM("zip_code"), \'\'), 1, 3) AS "zip_3"')
        else:
            select_exprs.append(f'NULLIF(TRIM("{col}"), \'\') AS "{col}"')

    final_cat_cols = ["zip_3" if c == "zip_code" else c for c in cat_cols_present]
    final_num_cols = ["term", "int_rate", "revol_util"] + [
        c for c in num_cols_present if c not in already_handled
    ]
    feature_and_pass_cols = (
        ["id", "issue_d", "loan_status", "default", "meta_legacy_grade", "meta_legacy_sub_grade"]
        + final_num_cols
        + final_cat_cols
    )
    vault_cols = [
        "id",
        "issue_d",
        "loan_status",
        "default",
        "loan_amnt",
        "term",
        "int_rate",
        "installment",
        "annual_inc",
        "meta_legacy_grade",
        "meta_legacy_sub_grade",
        "acc_total_pymnt",
        "acc_recoveries",
        "acc_collection_recovery_fee",
        "acc_debt_settlement_flag",
        "acc_hardship_flag",
        "banned_probe_last_fico_low",
    ]

    staged_parquet = cfg.splits_dir / "_staged_dedup_all.parquet"
    select_sql = ",\n            ".join(select_exprs)
    con.execute(f"""
        COPY (
            WITH parsed AS (
                SELECT
                    {select_sql}
                FROM read_csv(
                    '{funded_path.as_posix()}',
                    compression='{funded_comp}',
                    all_varchar=true,
                    header=true,
                    ignore_errors=true
                )
            ),
            valid_pk AS (
                SELECT *
                FROM parsed
                WHERE id IS NOT NULL AND issue_d IS NOT NULL AND loan_amnt > 0
            ),
            deduped AS (
                SELECT *
                FROM valid_pk
                QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY issue_d ASC) = 1
            )
            SELECT * FROM deduped
        ) TO '{staged_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

    total_dedup_rows = int(
        con.execute(f"SELECT COUNT(*) FROM '{staged_parquet.as_posix()}'").fetchone()[0]  # type: ignore[index]
    )

    w = cfg.windowing
    split_specs = {
        "train": (w.train_start, w.train_end, True, cfg.splits_dir / "train.parquet"),
        "val": (w.val_start, w.val_end, True, cfg.splits_dir / "val.parquet"),
        "cal": (w.cal_start, w.cal_end, True, cfg.splits_dir / "cal.parquet"),
        "test_oot": (
            w.test_oot_start,
            w.test_oot_end,
            True,
            cfg.sealed_test_dir / "test_oot.parquet",
        ),
        "monitoring_2018": (
            w.prod_monitoring_windows["cohort_2018"][0],
            w.prod_monitoring_windows["cohort_2018"][1],
            False,
            cfg.splits_dir / "monitoring_2018.parquet",
        ),
        "monitoring_2019": (
            w.prod_monitoring_windows["cohort_2019"][0],
            w.prod_monitoring_windows["cohort_2019"][1],
            False,
            cfg.splits_dir / "monitoring_2019.parquet",
        ),
        "monitoring_2020_covid": (
            w.prod_monitoring_windows["cohort_2020_covid"][0],
            w.prod_monitoring_windows["cohort_2020_covid"][1],
            False,
            cfg.splits_dir / "monitoring_2020_covid.parquet",
        ),
    }

    feat_cols_sql = ", ".join(f'"{c}"' for c in feature_and_pass_cols)
    vault_cols_sql = ", ".join(f'"{c}"' for c in vault_cols)

    split_stats: dict[str, Any] = {}
    for split_name, (dt_start, dt_end, resolved_only, out_file) in split_specs.items():
        where_res = 'AND "default" IS NOT NULL' if resolved_only else ""
        con.execute(f"""
            COPY (
                SELECT {feat_cols_sql}
                FROM '{staged_parquet.as_posix()}'
                WHERE issue_d BETWEEN DATE '{dt_start}' AND DATE '{dt_end}'
                {where_res}
                ORDER BY issue_d ASC, id ASC
            ) TO '{out_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)
        vault_out = (
            cfg.sealed_test_dir / f"{split_name}_vault.parquet"
            if split_name == "test_oot"
            else cfg.splits_dir / f"{split_name}_vault.parquet"
        )
        con.execute(f"""
            COPY (
                SELECT {vault_cols_sql}
                FROM '{staged_parquet.as_posix()}'
                WHERE issue_d BETWEEN DATE '{dt_start}' AND DATE '{dt_end}'
                {where_res}
                ORDER BY issue_d ASC, id ASC
            ) TO '{vault_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)

        row_summary = con.execute(f"""
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN "default" IS NOT NULL THEN 1 ELSE 0 END) AS n_resolved,
                AVG(CAST("default" AS DOUBLE)) AS default_rate,
                MIN(issue_d)::VARCHAR AS min_date,
                MAX(issue_d)::VARCHAR AS max_date
            FROM '{out_file.as_posix()}'
            """).fetchone()
        assert row_summary is not None
        split_stats[split_name] = {
            "path": str(out_file.relative_to(cfg.repo_root)),
            "vault_path": str(vault_out.relative_to(cfg.repo_root)),
            "sha256": compute_file_sha256(out_file),
            "n_rows": int(row_summary[0]),
            "n_resolved": int(row_summary[1] or 0),
            "default_rate": round(float(row_summary[2] or 0.0), 5),
            "min_issue_d": str(row_summary[3]),
            "max_issue_d": str(row_summary[4]),
        }

    train_dev_out = cfg.splits_dir / "train_dev_modern.parquet"
    train_core_out = cfg.splits_dir / "train_core.parquet"
    con.execute(f"""
        COPY (
            SELECT *
            FROM '{(cfg.splits_dir / "train.parquet").as_posix()}'
            WHERE issue_d >= DATE '{w.modern_schema_start}'
              AND ABS(MOD(HASH(CAST(id AS VARCHAR)), 100)) < 5
        ) TO '{train_dev_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
    con.execute(f"""
        COPY (
            SELECT *
            FROM '{(cfg.splits_dir / "train.parquet").as_posix()}'
            WHERE NOT (
                issue_d >= DATE '{w.modern_schema_start}'
                AND ABS(MOD(HASH(CAST(id AS VARCHAR)), 100)) < 5
            )
        ) TO '{train_core_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
    n_train_dev = int(con.execute(f"SELECT COUNT(*) FROM '{train_dev_out.as_posix()}'").fetchone()[0])  # type: ignore[index]
    n_train_core = int(con.execute(f"SELECT COUNT(*) FROM '{train_core_out.as_posix()}'").fetchone()[0])  # type: ignore[index]
    split_stats["train_dev_modern"] = {
        "path": str(train_dev_out.relative_to(cfg.repo_root)),
        "sha256": compute_file_sha256(train_dev_out),
        "n_rows": n_train_dev,
    }
    split_stats["train_core"] = {
        "path": str(train_core_out.relative_to(cfg.repo_root)),
        "sha256": compute_file_sha256(train_core_out),
        "n_rows": n_train_core,
    }

    overlap_cnt = int(con.execute(f"""
            WITH all_ids AS (
                SELECT id, 'train_core' AS sp FROM '{train_core_out.as_posix()}'
                UNION ALL SELECT id, 'train_dev' FROM '{train_dev_out.as_posix()}'
                UNION ALL SELECT id, 'val' FROM '{(cfg.splits_dir / "val.parquet").as_posix()}'
                UNION ALL SELECT id, 'cal' FROM '{(cfg.splits_dir / "cal.parquet").as_posix()}'
                UNION ALL SELECT id, 'test_oot' FROM '{(cfg.sealed_test_dir / "test_oot.parquet").as_posix()}'
            )
            SELECT COUNT(*) - COUNT(DISTINCT id) FROM all_ids
            """).fetchone()[0])  # type: ignore[index]
    assert overlap_cnt == 0, f"CRITICAL LEAKAGE: {overlap_cnt} overlapping IDs across splits!"

    staged_parquet.unlink(missing_ok=True)

    reject_sample_out = cfg.external_dir / "reject_inference_train_sample.parquet"
    con.execute(f"""
        COPY (
            WITH rej_raw AS (
                SELECT
                    TRY_CAST("Amount Requested" AS FLOAT) AS loan_amnt,
                    TRY_CAST("Application Date" AS DATE) AS app_date,
                    TRY_CAST("Risk_Score" AS FLOAT) AS risk_score,
                    TRY_CAST(REPLACE(TRIM("Debt-To-Income Ratio"), '%', '') AS FLOAT) AS dti,
                    NULLIF(TRIM("State"), '') AS addr_state,
                    NULLIF(TRIM("Employment Length"), '') AS emp_length,
                    0::TINYINT AS accepted
                FROM read_csv(
                    '{rejected_path.as_posix()}',
                    compression='{rejected_comp}',
                    all_varchar=true,
                    header=true,
                    ignore_errors=true
                )
                WHERE TRY_CAST("Application Date" AS DATE) BETWEEN DATE '{w.train_start}' AND DATE '{w.train_end}'
                  AND TRY_CAST("Amount Requested" AS FLOAT) > 0
                  AND ABS(MOD(HASH("Amount Requested" || COALESCE("Application Date", '') || COALESCE("Zip Code", '')), 20)) = 0
                LIMIT 250000
            ),
            acc_raw AS (
                SELECT
                    loan_amnt::FLOAT AS loan_amnt,
                    issue_d AS app_date,
                    ((fico_range_low + fico_range_high) / 2.0)::FLOAT AS risk_score,
                    dti::FLOAT AS dti,
                    addr_state,
                    emp_length,
                    1::TINYINT AS accepted
                FROM '{train_core_out.as_posix()}'
                WHERE ABS(MOD(HASH(CAST(id AS VARCHAR)), 100)) < 45
                LIMIT 250000
            )
            SELECT * FROM rej_raw
            UNION ALL
            SELECT * FROM acc_raw
        ) TO '{reject_sample_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
    rej_stats = con.execute(f"""
        SELECT
            accepted,
            COUNT(*) AS n,
            AVG(loan_amnt) AS mean_loan_amnt,
            MEDIAN(risk_score) AS median_score,
            MEDIAN(dti) AS median_dti
        FROM '{reject_sample_out.as_posix()}'
        GROUP BY accepted
        ORDER BY accepted
        """).fetchdf()
    con.close()

    manifest = {
        "stage": "Stage 2 - Kaggle Ingestion & Split-First Isolation",
        "upstream_provenance": {
            "funded_kaggle_slug": cfg.kaggle.funded_dataset_slug,
            "funded_local_cache_path": str(funded_path),
            "funded_sha256": funded_sha256,
            "funded_compression_detected": funded_comp,
            "rejected_kaggle_slug": cfg.kaggle.rejected_dataset_slug,
            "rejected_local_cache_path": str(rejected_path),
            "rejected_sha256": rejected_sha256,
            "total_deduplicated_funded_contracts": total_dedup_rows,
            "zero_id_overlap_verified": True,
        },
        "feature_inventory": {
            "numeric_candidates": final_num_cols,
            "categorical_candidates": final_cat_cols,
            "total_origination_candidates": len(final_num_cols) + len(final_cat_cols),
        },
        "splits": split_stats,
        "reject_inference_summary": rej_stats.to_dict(orient="records"),
    }

    with manifest_out.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return manifest
