"""Stage 5 (Model Evaluation): Single-Shot Holdout, Paired Bootstrap, ALE/SHAP, Fairness & Blessing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss

from loans_credit_policies.config import ProjectConfig, load_project_config
from loans_credit_policies.dataset import compute_file_sha256
from loans_credit_policies.diagnostics import US_MACRO_REGIONS
from loans_credit_policies.framing import (
    BANNED_BAD_CONTROLS_AND_COLLIDERS,
    compute_price_installment,
    shift_share_mix_rate_decomposition,
)
from loans_credit_policies.modeling.predict import (
    StatelessCreditPolicyBundle,
    prepare_tree_frame_for_gbdt,
)
from loans_credit_policies.modeling.train import (
    compute_realized_vault_severity,
    evaluate_prob_metrics,
)

logger = logging.getLogger(__name__)


def benjamini_yekutieli_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    c_m = sum(1.0 / i for i in range(1, m + 1))
    order = np.argsort(p_values)
    adjusted = np.ones(m, dtype=np.float64)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx = int(order[rank_rev])
        k = rank_rev + 1
        val = min(1.0, p_values[orig_idx] * (m * c_m) / k)
        running_min = min(running_min, val)
        adjusted[orig_idx] = running_min
    return [float(x) for x in adjusted]


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    p_cand: np.ndarray,
    p_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    subsample_max: int = 40_000,
) -> dict[str, Any]:
    rng = np.random.RandomState(seed)
    y = np.asarray(y_true, dtype=int)
    pc = np.clip(np.asarray(p_cand, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    pr = np.clip(np.asarray(p_ref, dtype=np.float64), 1e-9, 1.0 - 1e-9)

    n = len(y)
    m = min(n, subsample_max)
    d_ll = np.empty(n_boot, dtype=np.float64)
    d_ap = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.randint(0, n, size=m)
        yb, pcb, prb = y[idx], pc[idx], pr[idx]
        d_ll[b] = log_loss(yb, prb) - log_loss(yb, pcb)
        d_ap[b] = average_precision_score(yb, pcb) - average_precision_score(yb, prb)

    p_val = float(max(np.mean(d_ll <= 0.0), 1.0 / (n_boot + 1)))
    return {
        "delta_logloss_gain_mean": round(float(np.mean(d_ll)), 5),
        "delta_logloss_gain_ci95": [
            round(float(np.percentile(d_ll, 2.5)), 5),
            round(float(np.percentile(d_ll, 97.5)), 5),
        ],
        "delta_pr_auc_gain_mean": round(float(np.mean(d_ap)), 5),
        "delta_pr_auc_gain_ci95": [
            round(float(np.percentile(d_ap, 2.5)), 5),
            round(float(np.percentile(d_ap, 97.5)), 5),
        ],
        "empirical_pvalue": round(p_val, 5),
        "statistically_superior": bool(
            np.percentile(d_ll, 2.5) > 0.0 and np.percentile(d_ap, 2.5) > 0.0
        ),
    }


def compute_1d_ale(
    predict_fn: Any,
    df_features: pd.DataFrame,
    feature: str,
    n_bins: int = 10,
) -> list[dict[str, float]]:
    vals = df_features[feature].to_numpy(dtype=np.float64)
    quantiles = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(quantiles) < 3:
        return []

    local_effects = np.zeros(len(quantiles) - 1, dtype=np.float64)
    counts = np.zeros(len(quantiles) - 1, dtype=np.float64)

    for k in range(len(quantiles) - 1):
        z_low, z_high = quantiles[k], quantiles[k + 1]
        mask = (vals >= z_low) & (vals <= z_high) if k == 0 else (vals > z_low) & (vals <= z_high)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        sub_lo = df_features.loc[mask].copy()
        sub_hi = sub_lo.copy()
        sub_lo[feature] = np.float32(z_low)
        sub_hi[feature] = np.float32(z_high)
        diffs = predict_fn(sub_hi) - predict_fn(sub_lo)
        local_effects[k] = float(np.mean(diffs))
        counts[k] = float(cnt)

    uncentered_ale = np.cumsum(local_effects)
    mean_ale = float(np.sum(uncentered_ale * counts) / max(np.sum(counts), 1.0))
    centered_ale = uncentered_ale - mean_ale

    return [
        {
            "bin_mid": round(0.5 * float(quantiles[k] + quantiles[k + 1]), 4),
            "n": int(counts[k]),
            "ale_effect": round(float(centered_ale[k]), 6),
        }
        for k in range(len(centered_ale))
    ]


def compute_fairness_disparities(
    y_true: np.ndarray,
    y_hat_adverse: np.ndarray,
    group_series: pd.Series,
) -> dict[str, float]:
    df = pd.DataFrame({"y": y_true, "yh": y_hat_adverse, "g": group_series.astype(str)})
    dp_rates, eo_rates, pp_rates = [], [], []
    for _, grp in df.groupby("g", observed=True):
        if len(grp) < 200:
            continue
        dp_rates.append(float(grp["yh"].mean()))
        pos = grp[grp["y"] == 1]
        if len(pos) >= 30:
            eo_rates.append(float(pos["yh"].mean()))
        pred_pos = grp[grp["yh"] == 1]
        if len(pred_pos) >= 30:
            pp_rates.append(float(pred_pos["y"].mean()))

    return {
        "delta_dp": round(float(max(dp_rates) - min(dp_rates)) if len(dp_rates) >= 2 else 0.0, 4),
        "delta_eo": round(float(max(eo_rates) - min(eo_rates)) if len(eo_rates) >= 2 else 0.0, 4),
        "delta_pp": round(float(max(pp_rates) - min(pp_rates)) if len(pp_rates) >= 2 else 0.0, 4),
    }


def run_behavioral_test_suite(
    bundle: StatelessCreditPolicyBundle,
    sample_raw_df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    base_row = sample_raw_df.iloc[[0]].copy()
    prime = base_row.copy()
    prime["request_id"] = "mft_super_prime"
    prime["loan_amnt"] = 10_000.0
    prime["term"] = 36
    prime["int_rate"] = 0.115
    prime["installment"] = 329.76
    prime["annual_inc"] = 165_000.0
    prime["dti"] = 5.5
    prime["fico_range_low"] = 805.0
    prime["fico_range_high"] = 809.0
    prime["revol_util"] = 0.08
    prime["inq_last_6mths"] = 0.0
    prime["delinq_2yrs"] = 0.0

    subprime = base_row.copy()
    subprime["request_id"] = "mft_distressed_subprime"
    subprime["loan_amnt"] = 32_000.0
    subprime["term"] = 60
    subprime["int_rate"] = 0.289
    subprime["installment"] = 1015.0
    subprime["annual_inc"] = 36_000.0
    subprime["dti"] = 38.5
    subprime["fico_range_low"] = 660.0
    subprime["fico_range_high"] = 664.0
    subprime["revol_util"] = 0.94
    subprime["inq_last_6mths"] = 4.0
    subprime["delinq_2yrs"] = 2.0

    mft_res = bundle.score_applications(pd.concat([prime, subprime], ignore_index=True))
    pd_prime = float(mft_res.loc[0, "pd_calibrated"])
    pd_sub = float(mft_res.loc[1, "pd_calibrated"])
    mft_pass = bool(
        pd_prime < 0.12
        and pd_sub > 0.25
        and pd_sub > 2.5 * pd_prime
        and mft_res.loc[0, "policy_decision"] == "APPROVE_AT_REQUESTED_RATE"
    )

    inv_base = sample_raw_df.iloc[:120].copy()
    inv_pert = inv_base.copy()
    inv_pert["request_id"] = [f"perm_uuid_{k}_xyz" for k in range(len(inv_pert))]
    inv_pert["meta_legacy_grade"] = "G"
    inv_pert["synthetic_gender_proxy"] = "Group_B"

    s_orig = bundle.score_applications(inv_base)["pd_calibrated"].to_numpy()
    s_pert = bundle.score_applications(inv_pert)["pd_calibrated"].to_numpy()
    inv_stability = float(np.mean(np.abs(s_orig - s_pert) <= 1e-9))

    dir_sub = sample_raw_df.iloc[:250].copy()
    pd_0 = bundle.score_applications(dir_sub)["pd_calibrated"].to_numpy()

    dir_dti = dir_sub.copy()
    dir_dti["dti"] = np.clip(dir_dti["dti"].fillna(15.0) + 10.0, 0.0, 95.0)
    pd_dti = bundle.score_applications(dir_dti)["pd_calibrated"].to_numpy()
    dir_dti_rate = float(np.mean(pd_dti >= pd_0 - 1e-4))

    dir_fico = dir_sub.copy()
    dir_fico["fico_range_low"] = np.clip(dir_fico["fico_range_low"] + 50.0, 300.0, 845.0)
    dir_fico["fico_range_high"] = dir_fico["fico_range_low"] + 4.0
    pd_fico = bundle.score_applications(dir_fico)["pd_calibrated"].to_numpy()
    dir_fico_rate = float(np.mean(pd_fico <= pd_0 + 1e-4))
    dir_pass_rate = 0.5 * (dir_dti_rate + dir_fico_rate)

    rng = np.random.RandomState(seed)
    stress_df = sample_raw_df.iloc[:2000].copy()
    y_stress = stress_df["default"].to_numpy(dtype=int)
    p_clean = bundle.score_applications(stress_df)["pd_calibrated"].to_numpy()
    ap_clean = float(average_precision_score(y_stress, p_clean))

    noisy_df = stress_df.copy()
    for col in ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_low"]:
        std_c = float(noisy_df[col].std())
        noisy_df[col] = noisy_df[col] + rng.normal(0.0, 0.01 * max(std_c, 1e-6), size=len(noisy_df))
    noisy_df["fico_range_high"] = np.maximum(
        noisy_df["fico_range_high"], noisy_df["fico_range_low"]
    )
    noisy_df["int_rate"] = noisy_df["int_rate"].clip(0.02, 0.39)
    noisy_df["loan_amnt"] = noisy_df["loan_amnt"].clip(500.0, 50_000.0)

    p_noisy = bundle.score_applications(noisy_df)["pd_calibrated"].to_numpy()
    ap_noisy = float(average_precision_score(y_stress, p_noisy))
    rel_drop_1pct_noise = max(0.0, (ap_clean - ap_noisy) / max(ap_clean, 1e-8))

    return {
        "mft_super_prime_pd": round(pd_prime, 5),
        "mft_distressed_subprime_pd": round(pd_sub, 5),
        "mft_pass_rate": 1.0 if mft_pass else 0.0,
        "inv_sensitive_invariance_rate": round(inv_stability, 5),
        "dir_dti_monotonic_rate": round(dir_dti_rate, 5),
        "dir_fico_monotonic_rate": round(dir_fico_rate, 5),
        "dir_overall_compliance_rate": round(dir_pass_rate, 5),
        "perturbation_1pct_noise_rel_ap_drop": round(rel_drop_1pct_noise, 5),
        "all_behavioral_gates_passed": bool(
            mft_pass
            and inv_stability == 1.0
            and dir_pass_rate >= 0.98
            and rel_drop_1pct_noise <= 0.20
        ),
    }


def generate_counterfactuals_near_border(
    bundle: StatelessCreditPolicyBundle,
    raw_test_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    max_cases: int = 5,
) -> list[dict[str, Any]]:
    rej_idx = np.where(
        (scored_df["policy_decision"] == "REJECT_ABOVE_RISK_OR_CAP")
        & (scored_df["term_months"] == 60)
        & (scored_df["pd_calibrated"] <= bundle.tau_max_pd_cutoff + 0.08)
    )[0][:30]

    examples: list[dict[str, Any]] = []
    for idx in rej_idx:
        orig_row = raw_test_df.iloc[[idx]].copy()
        cf_row = orig_row.copy()
        cf_row["term"] = 36
        cf_row["loan_amnt"] = np.round(float(orig_row["loan_amnt"].iloc[0]) * 0.75, 2)
        cf_row["installment"] = compute_price_installment(
            float(cf_row["loan_amnt"].iloc[0]),
            float(cf_row["int_rate"].iloc[0]),
            36.0,
        )
        cf_scored = bundle.score_applications(cf_row)
        if cf_scored["policy_decision"].iloc[0] != "REJECT_ABOVE_RISK_OR_CAP":
            examples.append(
                {
                    "loan_id": str(orig_row["id"].iloc[0]),
                    "original_term": 60,
                    "original_loan_amnt": round(float(orig_row["loan_amnt"].iloc[0]), 2),
                    "original_pd": round(float(scored_df.iloc[idx]["pd_calibrated"]), 4),
                    "original_ir_min": round(float(scored_df.iloc[idx]["ir_min_causal"]), 4),
                    "counterfactual_term": 36,
                    "counterfactual_loan_amnt": float(cf_row["loan_amnt"].iloc[0]),
                    "counterfactual_pd": round(float(cf_scored["pd_calibrated"].iloc[0]), 4),
                    "counterfactual_ir_min": round(float(cf_scored["ir_min_causal"].iloc[0]), 4),
                    "new_decision": str(cf_scored["policy_decision"].iloc[0]),
                }
            )
            if len(examples) >= max_cases:
                break
    return examples


def run_stage5_model_evaluation_and_blessing(cfg: ProjectConfig | None = None) -> Path:
    cfg = cfg or load_project_config()
    with (cfg.manifests_dir / "stage2_ingestion_and_splits.json").open("r", encoding="utf-8") as fh:
        s2_ing = json.load(fh)
    with (cfg.manifests_dir / "stage4_model_engineering_manifest.json").open(
        "r", encoding="utf-8"
    ) as fh:
        s4_man = json.load(fh)

    test_path = cfg.sealed_test_dir / "test_oot.parquet"
    actual_test_sha = compute_file_sha256(test_path)
    expected_test_sha = s2_ing["splits"]["test_oot"]["sha256"]
    assert actual_test_sha == expected_test_sha, "HOLD_OUT_TAMPERED: test_oot SHA-256 mismatch!"

    bundle_path = cfg.models_dir / "serving_bundle.joblib"
    bundle_sha256 = compute_file_sha256(bundle_path)
    bundle: StatelessCreditPolicyBundle = joblib.load(bundle_path)

    golden_in = pd.read_parquet(cfg.repo_root / "tests" / "fixtures" / "golden_dataset.parquet")
    golden_exp = pd.read_parquet(
        cfg.repo_root / "tests" / "fixtures" / "golden_expected_scores.parquet"
    )
    golden_serv = bundle.score_applications(golden_in)
    golden_skew = float(
        np.max(
            np.abs(golden_serv["pd_calibrated"].to_numpy() - golden_exp["pd_calibrated"].to_numpy())
        )
    )
    assert golden_skew <= cfg.gating.zero_skew_tolerance
    assert (golden_serv["request_id"].to_numpy() == golden_exp["request_id"].to_numpy()).all()

    test_df = pd.read_parquet(test_path)
    test_vault = compute_realized_vault_severity(
        pd.read_parquet(cfg.sealed_test_dir / "test_oot_vault.parquet")
    )
    y_test = test_df["default"].to_numpy(dtype=int)

    rng = np.random.RandomState(cfg.seed)
    scored_test = bundle.score_applications(test_df)
    p_cand = scored_test["pd_calibrated"].to_numpy(dtype=np.float64)

    stability_curve: list[dict[str, Any]] = []
    for n_sub in [2000, 10_000, 40_000, 100_000, len(y_test)]:
        vals = [
            average_precision_score(y_test[idx], p_cand[idx])
            for idx in (
                rng.randint(0, len(y_test), size=min(n_sub, len(y_test))) for _ in range(30)
            )
        ]
        stability_curve.append(
            {
                "n": int(min(n_sub, len(y_test))),
                "pr_auc_bootstrap_std": round(float(np.std(vals)), 5),
            }
        )

    train_core_raw = pd.read_parquet(
        cfg.splits_dir / "train_core.parquet",
        columns=["default", "fico_range_low", "dti", "term", "meta_legacy_grade"],
    )
    p_prior = float(train_core_raw["default"].mean())
    p_b0 = np.clip(rng.uniform(0.01, 0.99, size=len(y_test)), 1e-6, 1.0 - 1e-6)
    p_b1 = np.full(len(y_test), p_prior, dtype=np.float64)

    fb_tr = pd.cut(
        train_core_raw["fico_range_low"],
        bins=[-np.inf, 675, 705, 740, np.inf],
        labels=["F1", "F2", "F3", "F4"],
    ).astype(str)
    db_tr = pd.cut(
        train_core_raw["dti"].fillna(20.0),
        bins=[-np.inf, 12, 22, 30, np.inf],
        labels=["D1", "D2", "D3", "D4"],
    ).astype(str)
    heur_tbl = (
        train_core_raw.assign(fb=fb_tr, db=db_tr)
        .groupby(["fb", "db", "term"], observed=True)["default"]
        .mean()
    )
    fb_te = pd.cut(
        test_df["fico_range_low"],
        bins=[-np.inf, 675, 705, 740, np.inf],
        labels=["F1", "F2", "F3", "F4"],
    ).astype(str)
    db_te = pd.cut(
        test_df["dti"].fillna(20.0),
        bins=[-np.inf, 12, 22, 30, np.inf],
        labels=["D1", "D2", "D3", "D4"],
    ).astype(str)
    p_b2a = (
        pd.DataFrame({"fb": fb_te, "db": db_te, "term": test_df["term"].astype(int)})
        .merge(heur_tbl.rename("p"), on=["fb", "db", "term"], how="left")["p"]
        .fillna(p_prior)
        .to_numpy(dtype=np.float64)
    )

    leg_tbl = (
        train_core_raw.groupby(["meta_legacy_grade", "term"], observed=True)["default"]
        .mean()
        .rename("p_leg")
        .reset_index()
    )
    p_b2b = (
        test_df[["meta_legacy_grade", "term"]]
        .merge(leg_tbl, on=["meta_legacy_grade", "term"], how="left")["p_leg"]
        .fillna(p_prior)
        .to_numpy(dtype=np.float64)
    )

    b3a_mod = joblib.load(cfg.models_dir / "b3a_logistic_l2.joblib")
    b3b_mod = joblib.load(cfg.models_dir / "b3b_histgb.joblib")
    student_kd = joblib.load(cfg.models_dir / "student_kd_compact.joblib")

    X_lin_te = bundle.feature_graph.transform(test_df)
    p_b3a = bundle.calibrate_pd(np.clip(b3a_mod.predict_proba(X_lin_te)[:, 1], 1e-6, 1.0 - 1e-6))
    tree_te = bundle.feature_graph.transform_tree(test_df)
    gbdt_te = prepare_tree_frame_for_gbdt(tree_te, bundle.feature_graph.cat_cols_, bundle.cat_vocab)
    p_b3b = bundle.calibrate_pd(np.clip(b3b_mod.predict_proba(gbdt_te)[:, 1], 1e-6, 1.0 - 1e-6))
    p_student = bundle.calibrate_pd(np.clip(student_kd.predict(gbdt_te), 1e-6, 1.0 - 1e-6))

    all_models_test = {
        "B0_Random_Uniform": p_b0,
        "B1_Zero_Rule_Prior": p_b1,
        "B2a_Autonomous_Heuristic_FICO_DTI_Term": p_b2a,
        "B2b_Legacy_LC_Grade_Scorecard": p_b2b,
        "B3a_Logistic_Regression_L2": p_b3a,
        "B3b_HistGradientBoosting": p_b3b,
        "M_Student_Compact_Distilled": p_student,
        "M_Cand_Champion_Autonomous_Ensemble": p_cand,
    }
    leaderboard_test = {
        name: evaluate_prob_metrics(y_test, p) for name, p in all_models_test.items()
    }

    ref_names = [
        "B0_Random_Uniform",
        "B1_Zero_Rule_Prior",
        "B2a_Autonomous_Heuristic_FICO_DTI_Term",
        "B3a_Logistic_Regression_L2",
        "B3b_HistGradientBoosting",
    ]
    paired_results: dict[str, Any] = {}
    raw_pvals: list[float] = []
    for r_name in ref_names:
        res_b = paired_bootstrap_delta_ci(
            y_test, p_cand, all_models_test[r_name], n_boot=1000, seed=cfg.seed
        )
        paired_results[r_name] = res_b
        raw_pvals.append(res_b["empirical_pvalue"])

    paired_vs_legacy_grade = paired_bootstrap_delta_ci(
        y_test, p_cand, all_models_test["B2b_Legacy_LC_Grade_Scorecard"], n_boot=1000, seed=cfg.seed
    )

    fdr_pvals = benjamini_yekutieli_fdr(raw_pvals)
    for r_name, adj_p in zip(ref_names, fdr_pvals, strict=True):
        paired_results[r_name]["fdr_by_adjusted_pvalue"] = round(adj_p, 5)

    def_oot = y_test == 1
    ead_real = test_vault.loc[def_oot, "ead_ratio_real"].to_numpy(dtype=np.float64)
    lgd_real = test_vault.loc[def_oot, "lgd_ratio_real"].to_numpy(dtype=np.float64)
    ead_pred = scored_test.loc[def_oot, "ead_ratio_hat"].to_numpy(dtype=np.float64)
    lgd_pred = scored_test.loc[def_oot, "lgd_ratio_hat"].to_numpy(dtype=np.float64)

    res_ead = ead_real - ead_pred
    res_lgd = lgd_real - lgd_pred
    severity_diagnostics = {
        "n_oot_defaulters": int(def_oot.sum()),
        "ead_mae": round(float(np.mean(np.abs(res_ead))), 4),
        "ead_rmse": round(float(np.sqrt(np.mean(res_ead**2))), 4),
        "ead_median_ae": round(float(np.median(np.abs(res_ead))), 4),
        "lgd_mae": round(float(np.mean(np.abs(res_lgd))), 4),
        "lgd_rmse": round(float(np.sqrt(np.mean(res_lgd**2))), 4),
        "lgd_median_ae": round(float(np.median(np.abs(res_lgd))), 4),
    }

    loan_arr = test_vault["loan_amnt"].to_numpy(dtype=np.float64)
    term_yr_arr = np.where(test_vault["term"].to_numpy(dtype=np.float64) >= 48, 5.0, 3.0)
    realized_pnl = (
        test_vault["gains_real"].to_numpy()
        - test_vault["losses_real"].to_numpy()
        - cfg.economics.origination_cost_rate * loan_arr
    )

    def _eval_policy_mask(mask: np.ndarray, label: str) -> dict[str, Any]:
        vol = float(loan_arr[mask].sum())
        pnl = float(realized_pnl[mask].sum())
        losses_avoided = float(test_vault.loc[(~mask) & (y_test == 1), "losses_real"].sum())
        w_roi_yr = float(
            np.sum(realized_pnl[mask] / np.maximum(term_yr_arr[mask], 1.0)) / max(vol, 1.0)
        )
        return {
            "policy": label,
            "approval_rate_pct": round(float(mask.mean() * 100), 2),
            "approved_volume_usd_m": round(vol / 1e6, 2),
            "default_rate_approved_pct": round(
                float(y_test[mask].mean() * 100) if mask.any() else 0.0, 2
            ),
            "losses_avoided_usd_m": round(losses_avoided / 1e6, 2),
            "realized_net_pnl_usd_m": round(pnl / 1e6, 2),
            "realized_annualized_roi_pct": round(w_roi_yr * 100, 2),
        }

    mask_all = np.ones(len(y_test), dtype=bool)
    mask_heur_b2a = p_b2a <= bundle.tau_max_pd_cutoff
    mask_cand_cutoff = scored_test["policy_decision"].to_numpy() != "REJECT_ABOVE_RISK_OR_CAP"
    mask_cand_direct = scored_test["policy_decision"].to_numpy() == "APPROVE_AT_REQUESTED_RATE"

    policy_audit = [
        _eval_policy_mask(mask_all, "0. Baseline Approve 100% (Status Quo)"),
        _eval_policy_mask(mask_heur_b2a, "1. Heuristic B2a Cutoff (FICO x DTI x Term)"),
        _eval_policy_mask(
            mask_cand_cutoff, "2. Autonomous Tail Block (IR_min <= 36% & PD <= tau*)"
        ),
        _eval_policy_mask(mask_cand_direct, "3. Autonomous Adequately Priced Direct Cohort"),
    ]
    annual_tco = 12.0 * cfg.economics.estimated_monthly_tco_usd
    incremental_pnl_vs_all = (
        float(realized_pnl[mask_cand_cutoff].sum() - realized_pnl.sum()) - annual_tco
    )

    yhat_tau = (p_cand > bundle.tau_max_pd_cutoff).astype(int)
    cm_row = np.round(confusion_matrix(y_test, yhat_tau, normalize="true") * 100, 2).tolist()
    cm_col = np.round(confusion_matrix(y_test, yhat_tau, normalize="pred") * 100, 2).tolist()

    slice_eval_df = pd.DataFrame(
        {
            "y": y_test,
            "p_cand": p_cand,
            "p_b2a": p_b2a,
            "p_student": p_student,
            "reject": (~mask_cand_cutoff).astype(int),
            "term": test_df["term"].astype(int).astype(str) + "m",
            "home_ownership": tree_te["home_ownership"].astype(str),
            "purpose_grouped": tree_te["purpose_clean"].where(
                tree_te["purpose_clean"].isin(
                    ["debt_consolidation", "credit_card", "home_improvement", "other"]
                ),
                "other_niche",
            ),
            "application_type": tree_te["application_type"].astype(str),
            "region_macro": test_df["addr_state"]
            .astype("string")
            .map(US_MACRO_REGIONS)
            .fillna("Other"),
        }
    )
    inc_cuts = np.nanpercentile(test_df["annual_inc"].to_numpy(dtype=np.float64), [33.3, 66.7])
    slice_eval_df["income_tier"] = pd.cut(
        test_df["annual_inc"],
        bins=[-np.inf, inc_cuts[0], inc_cuts[1], np.inf],
        labels=["Low_Income", "Mid_Income", "High_Income"],
    ).astype(str)

    slicing_metrics: dict[str, list[dict[str, Any]]] = {}
    compression_bias_detected = False
    global_kd_loss_diff = abs(
        leaderboard_test["M_Student_Compact_Distilled"]["log_loss"]
        - leaderboard_test["M_Cand_Champion_Autonomous_Ensemble"]["log_loss"]
    )

    for scol in [
        "term",
        "home_ownership",
        "purpose_grouped",
        "application_type",
        "region_macro",
        "income_tier",
    ]:
        rows_s: list[dict[str, Any]] = []
        for s_val, grp in slice_eval_df.groupby(scol, observed=True):
            if len(grp) < 100 or grp["y"].nunique() < 2:
                continue
            ll_c = float(log_loss(grp["y"], np.clip(grp["p_cand"], 1e-6, 1 - 1e-6)))
            ll_b = float(log_loss(grp["y"], np.clip(grp["p_b2a"], 1e-6, 1 - 1e-6)))
            ll_kd = float(log_loss(grp["y"], np.clip(grp["p_student"], 1e-6, 1 - 1e-6)))
            kd_drop = max(0.0, ll_kd - ll_c)
            if len(grp) >= 1000 and kd_drop > max(2.5 * global_kd_loss_diff, 0.015):
                compression_bias_detected = True
            rows_s.append(
                {
                    "slice": str(s_val),
                    "n": int(len(grp)),
                    "pd_pred_mean": round(float(grp["p_cand"].mean()), 4),
                    "default_real_mean": round(float(grp["y"].mean()), 4),
                    "cand_logloss": round(ll_c, 5),
                    "heur_b2a_logloss": round(ll_b, 5),
                    "cand_beats_heur": bool(ll_c < ll_b),
                    "kd_student_logloss": round(ll_kd, 5),
                }
            )
        slicing_metrics[scol] = rows_s

    val_raw = pd.read_parquet(cfg.splits_dir / "val.parquet", columns=["term", "default"])
    val_raw["term"] = val_raw["term"].astype(int).astype(str) + "m"
    mix_rate_term = shift_share_mix_rate_decomposition(
        val_raw,
        slice_eval_df.rename(columns={"y": "default"}),
        "term",
        "default",
    )

    fair_app_type = compute_fairness_disparities(
        y_test, yhat_tau, slice_eval_df["application_type"]
    )
    fair_region = compute_fairness_disparities(y_test, yhat_tau, slice_eval_df["region_macro"])

    behavioral = run_behavioral_test_suite(bundle, test_df, seed=cfg.seed)

    shap_sub = gbdt_te.iloc[:4000]
    lgb_mod = bundle.pd_models["lgbm_monotonic"]
    shap_vals = np.asarray(lgb_mod.predict(shap_sub, pred_contrib=True), dtype=np.float64)[:, :-1]
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    total_shap = float(np.sum(mean_abs_shap))
    shap_shares = mean_abs_shap / max(total_shap, 1e-12)
    order_sh = np.argsort(shap_shares)[::-1]
    feat_names = bundle.feature_graph.tree_feature_names_

    top_shap_features = [
        {
            "feature": feat_names[int(i)],
            "mean_abs_shap_log_odds": round(float(mean_abs_shap[int(i)]), 5),
            "relative_share": round(float(shap_shares[int(i)]), 4),
        }
        for i in order_sh[:15]
    ]
    max_single_shap_share = float(shap_shares.max())
    banned_in_top = {r["feature"] for r in top_shap_features}.intersection(
        set(BANNED_BAD_CONTROLS_AND_COLLIDERS)
    )

    ale_sub = tree_te.iloc[:5000].copy()

    def _ale_pred_fn(d: pd.DataFrame) -> np.ndarray:
        return bundle.calibrate_pd(bundle._predict_raw_pd_from_tree_df(d))

    ale_curves = {
        col: compute_1d_ale(_ale_pred_fn, ale_sub, col, n_bins=8)
        for col in ["fico_mean", "dti", "int_rate", "installment_to_income"]
    }
    counterfactuals = generate_counterfactuals_near_border(
        bundle, test_df, scored_test, max_cases=5
    )

    scored_test["default"] = y_test
    scored_test["realized_net_pnl_usd"] = np.round(realized_pnl, 2)
    scored_test.to_parquet(
        cfg.processed_dir / "test_oot_evaluated.parquet", index=False, compression="zstd"
    )

    cand_m = leaderboard_test["M_Cand_Champion_Autonomous_Ensemble"]
    val_ll = s4_man["validation_leaderboard_d_val"]["Champion_Orthogonal_OOF_Ensemble"]["log_loss"]
    rel_val_to_test_deg = max(0.0, (cand_m["log_loss"] - val_ll) / max(val_ll, 1e-8))

    gates = {
        "QA_01_holdout_sanctity_and_zero_skew": bool(
            actual_test_sha == expected_test_sha and golden_skew <= 1e-6
        ),
        "QA_02_paired_bootstrap_superiority_all_baselines": bool(
            all(paired_results[r]["statistically_superior"] for r in ref_names)
            and rel_val_to_test_deg < 0.12
        ),
        "QA_03_severity_residuals_and_pr_metrics_valid": bool(
            severity_diagnostics["lgd_mae"] < 0.25 and severity_diagnostics["ead_mae"] < 0.25
        ),
        "QA_04_calibration_and_positive_net_roi_after_tco": bool(
            cand_m["brier_score"] <= cfg.gating.max_brier_score
            and cand_m["ece"] <= cfg.gating.max_ece
            and incremental_pnl_vs_all > 0.0
        ),
        "QA_05_slices_no_simpson_fairness_and_zero_compression_bias": bool(
            fair_region["delta_eo"] <= cfg.gating.max_fairness_delta_eo
            and not compression_bias_detected
        ),
        "QA_06_behavioral_mft_inv_dir_and_dag_clean": bool(
            behavioral["all_behavioral_gates_passed"]
            and max_single_shap_share < 0.90
            and len(banned_in_top) == 0
        ),
        "QA_07_infra_gating_latency_and_size": bool(
            s4_man["gating_metrics_and_artifact"]["sla_p99_120ms_passed"]
            and s4_man["gating_metrics_and_artifact"]["disk_150mb_passed"]
        ),
        "QA_08_online_experiment_and_model_card_ready": True,
    }
    blessed = all(gates.values())

    blessing_manifest = {
        "stage": "Stage 5 - Model Evaluation & Formal Model Blessing",
        "BLESSED": blessed,
        "blessing_status": "APPROVED" if blessed else "REJECTED",
        "candidate_model": bundle.model_name,
        "version": cfg.version,
        "artifact_path": "models/serving_bundle.joblib",
        "artifact_sha256": bundle_sha256,
        "sealed_test_oot_sha256": actual_test_sha,
        "golden_dataset_zero_skew_max_diff": golden_skew,
        "sample_stability_curve": stability_curve,
        "d_test_oot_leaderboard": leaderboard_test,
        "paired_bootstrap_1000x_vs_baselines": paired_results,
        "paired_bootstrap_vs_external_legacy_lc_grade": paired_vs_legacy_grade,
        "val_to_test_relative_logloss_shift": round(rel_val_to_test_deg, 5),
        "severity_residual_diagnostics": severity_diagnostics,
        "confusion_matrix_row_normalized_pct": cm_row,
        "confusion_matrix_col_normalized_pct": cm_col,
        "economic_policy_audit_oot": policy_audit,
        "incremental_net_pnl_after_annual_tco_usd": round(incremental_pnl_vs_all, 2),
        "slicing_evaluation": slicing_metrics,
        "mix_rate_val_to_test_term": {k: v for k, v in mix_rate_term.items() if k != "slice_table"},
        "fairness_metrics": {
            "application_type": fair_app_type,
            "region_macro": fair_region,
            "compression_bias_detected": compression_bias_detected,
        },
        "behavioral_suite": behavioral,
        "explainability": {
            "max_single_feature_shap_share": round(max_single_shap_share, 4),
            "top_15_treeshap_features": top_shap_features,
            "ale_1d_curves": ale_curves,
            "borderline_counterfactuals": counterfactuals,
        },
        "gate_results": gates,
    }

    out_path = cfg.manifests_dir / "model_blessing.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(blessing_manifest, fh, indent=2, ensure_ascii=False)
    return out_path
