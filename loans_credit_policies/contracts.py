"""Stage 2 (Bloco 3.1): Declarative Pandera Schema Contracts (Train vs. Serving) & Golden Dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from loans_credit_policies.framing import (
    BANNED_BAD_CONTROLS_AND_COLLIDERS,
    LEGACY_BENCHMARK_ONLY_COLS,
    PII_AND_NON_PREDICTIVE_DROPS,
)

HIDDEN_NUMERIC_SENTINELS: tuple[float, ...] = (-999.0, -99.9, 9999.0, 99999.0)


def build_train_schema() -> pa.DataFrameSchema:
    """Declarative Pandera contract for D_train / D_val / D_cal / D_test_oot."""
    return pa.DataFrameSchema(
        columns={
            "id": pa.Column(int, nullable=False, unique=True, coerce=True),
            "default": pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True),
            "loan_amnt": pa.Column(
                float,
                [pa.Check.ge(500.0), pa.Check.le(50_000.0)],
                nullable=False,
                coerce=True,
            ),
            "term": pa.Column(int, pa.Check.isin([36, 60]), nullable=False, coerce=True),
            "int_rate": pa.Column(
                float,
                [pa.Check.gt(0.01), pa.Check.le(0.40)],
                nullable=False,
                coerce=True,
            ),
            "installment": pa.Column(
                float,
                [pa.Check.gt(1.0), pa.Check.le(3_000.0)],
                nullable=False,
                coerce=True,
            ),
            "fico_range_low": pa.Column(
                float,
                [pa.Check.ge(300.0), pa.Check.le(850.0)],
                nullable=False,
                coerce=True,
            ),
            "fico_range_high": pa.Column(
                float,
                [pa.Check.ge(300.0), pa.Check.le(855.0)],
                nullable=False,
                coerce=True,
            ),
        },
        checks=[
            pa.Check(
                lambda df: df["fico_range_high"] >= df["fico_range_low"],
                error="Inter-column invariant violated: fico_range_high < fico_range_low",
            ),
            pa.Check(
                lambda df: set(df.columns).isdisjoint(
                    set(BANNED_BAD_CONTROLS_AND_COLLIDERS) - {"loan_status"}
                ),
                error="Causal DAG breach: Post-origination collider or bad control found in dataset!",
            ),
        ],
        strict=False,
        coerce=False,
    )


def build_serving_schema() -> pa.DataFrameSchema:
    """Declarative Pandera contract for online/batch inference (Keyed Predictions, zero target Y)."""
    return pa.DataFrameSchema(
        columns={
            "request_id": pa.Column(str, nullable=False, coerce=True),
            "loan_amnt": pa.Column(
                float,
                [pa.Check.ge(500.0), pa.Check.le(50_000.0)],
                nullable=False,
                coerce=True,
            ),
            "term": pa.Column(int, pa.Check.isin([36, 60]), nullable=False, coerce=True),
            "int_rate": pa.Column(
                float,
                [pa.Check.gt(0.01), pa.Check.le(0.40)],
                nullable=False,
                coerce=True,
            ),
            "installment": pa.Column(
                float,
                [pa.Check.gt(1.0), pa.Check.le(3_000.0)],
                nullable=False,
                coerce=True,
            ),
            "fico_range_low": pa.Column(
                float,
                [pa.Check.ge(300.0), pa.Check.le(850.0)],
                nullable=False,
                coerce=True,
            ),
            "fico_range_high": pa.Column(
                float,
                [pa.Check.ge(300.0), pa.Check.le(855.0)],
                nullable=False,
                coerce=True,
            ),
        },
        checks=[
            pa.Check(
                lambda df: "default" not in df.columns and "loan_status" not in df.columns,
                error="Target column leaked into Serving Schema!",
            ),
            pa.Check(
                lambda df: set(df.columns).isdisjoint(
                    set(BANNED_BAD_CONTROLS_AND_COLLIDERS)
                    | set(PII_AND_NON_PREDICTIVE_DROPS)
                    | set(LEGACY_BENCHMARK_ONLY_COLS)
                ),
                error="Banned collider, PII, or legacy grade found in Serving payload!",
            ),
            pa.Check(
                lambda df: df["fico_range_high"] >= df["fico_range_low"],
                error="Inter-column invariant violated: fico_range_high < fico_range_low",
            ),
        ],
        strict=False,
        coerce=False,
    )


def validate_train_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return build_train_schema().validate(df, lazy=True)


def validate_serving_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return build_serving_schema().validate(df, lazy=True)


def extract_golden_dataset(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    out_path: Path,
    seed: int = 42,
    n_records: int = 64,
) -> pd.DataFrame:
    """Extracts a deterministic Golden Dataset from D_train covering 36m/60m, missingness & edge cases."""
    rng = np.random.RandomState(seed)
    modern = train_df[pd.to_datetime(train_df["issue_d"]) >= "2013-01-01"].copy()
    if len(modern) < n_records:
        modern = train_df.copy()

    strata = modern["term"].astype(str) + "_" + modern["default"].astype(str)
    sampled_parts: list[pd.DataFrame] = []
    per_stratum = max(4, n_records // max(strata.nunique(), 1))
    for _, grp in modern.groupby(strata, observed=True):
        k = min(len(grp), per_stratum)
        idx = rng.choice(len(grp), size=k, replace=False)
        sampled_parts.append(grp.iloc[idx])

    golden = pd.concat(sampled_parts, axis=0).head(n_records).copy()
    golden_serving = golden[feature_cols].copy()
    golden_serving.insert(
        0, "request_id", [f"req_golden_{int(i)}" for i in golden["id"].to_numpy()]
    )
    if "issue_d" in train_df.columns and "issue_d" not in golden_serving.columns:
        golden_serving["issue_d"] = golden["issue_d"].astype(str).to_numpy()

    validate_serving_dataframe(golden_serving)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    golden_serving.to_parquet(out_path, index=False)
    return golden_serving
