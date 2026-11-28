"""Stateless inference engine coupling CreditFeatureGraph, PD Ensemble, Cascade LGD, EAD & DML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from loans_credit_policies.features import CreditFeatureGraph
from loans_credit_policies.framing import (
    compute_expected_net_profit,
    compute_min_interest_rate,
    compute_price_installment,
)


def prepare_tree_frame_for_gbdt(
    df_tree: pd.DataFrame,
    cat_cols: list[str],
    cat_vocab: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Applies frozen D_train CategoricalDtype vocabularies so batch & 1-row serving have 0.0 skew."""
    out = df_tree.copy()
    for c in cat_cols:
        if c in out.columns:
            s_str = out[c].astype(str)
            if cat_vocab is not None and c in cat_vocab:
                allowed = cat_vocab[c]
                dtype = pd.CategoricalDtype(categories=allowed, ordered=False)
                out[c] = s_str.where(s_str.isin(allowed), np.nan).astype(dtype)
            else:
                out[c] = s_str.astype("category")
    return out


@dataclass
class CascadeLGDModel(BaseEstimator):
    """Two-stage Cascade Pattern for zero-recovery-inflated LGD."""

    seed: int = 42

    def fit(
        self,
        X_num_train: np.ndarray,
        lgd_train: np.ndarray,
        X_num_cal: np.ndarray,
        lgd_cal: np.ndarray,
    ) -> CascadeLGDModel:
        rec_train = np.clip(1.0 - lgd_train, 0.0, 1.0)
        has_rec_train = (rec_train > 0.005).astype(int)

        rec_cal = np.clip(1.0 - lgd_cal, 0.0, 1.0)
        has_rec_cal = (rec_cal > 0.005).astype(int)

        self.stage1_clf_ = HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.05, random_state=self.seed
        ).fit(X_num_train, has_rec_train)

        raw_p_cal = self.stage1_clf_.predict_proba(X_num_cal)[:, 1]
        self.stage1_iso_ = IsotonicRegression(out_of_bounds="clip").fit(raw_p_cal, has_rec_cal)

        pos_mask = has_rec_train == 1
        if pos_mask.sum() >= 50:
            self.stage2_reg_ = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=self.seed,
            ).fit(X_num_train[pos_mask], rec_train[pos_mask])
        else:
            self.stage2_reg_ = None
            self.fallback_rec_ = float(rec_train[pos_mask].mean()) if pos_mask.any() else 0.10

        return self

    def predict(self, X_num: np.ndarray) -> np.ndarray:
        p_rec = self.stage1_iso_.predict(self.stage1_clf_.predict_proba(X_num)[:, 1])
        if self.stage2_reg_ is not None:
            amt_rec = np.clip(self.stage2_reg_.predict(X_num), 0.0, 0.90)
        else:
            amt_rec = np.full(len(X_num), self.fallback_rec_, dtype=np.float64)
        return np.clip(1.0 - p_rec * amt_rec, 0.10, 1.00)


@dataclass
class StatelessCreditPolicyBundle:
    """Self-contained stateless production artifact."""

    version: str
    model_name: str
    feature_graph: CreditFeatureGraph
    cat_vocab: dict[str, list[str]]
    pd_models: dict[str, Any]
    ensemble_weights: dict[str, float]
    calibrator_type: str
    isotonic_calibrator: IsotonicRegression
    platt_calibrator: LogisticRegression
    lgd_cascade: CascadeLGDModel
    ead_model: Any
    severity_num_cols: list[str]
    dml_theta_rate: float
    tau_max_pd_cutoff: float
    commercial_rate_cap: float
    hurdle_rate_annual: float
    origination_cost_rate: float
    rating_el_edges: np.ndarray
    rating_labels: list[str]
    b2_fallback_prior_pd: float

    def _predict_raw_pd_from_tree_df(self, tree_df: pd.DataFrame) -> np.ndarray:
        cat_cols = self.feature_graph.cat_cols_
        gbdt_df = prepare_tree_frame_for_gbdt(tree_df, cat_cols, self.cat_vocab)
        cb_df = tree_df.copy()
        for c in cat_cols:
            cb_df[c] = cb_df[c].astype(str)

        n_thr = 1 if len(tree_df) <= 256 else 4
        blended = np.zeros(len(tree_df), dtype=np.float64)
        for name, w in self.ensemble_weights.items():
            if w <= 0.0:
                continue
            mod = self.pd_models[name]
            if name == "catboost":
                p = mod.predict_proba(cb_df, thread_count=n_thr)[:, 1]
            elif name == "lgbm_monotonic":
                p = mod.predict_proba(gbdt_df, num_threads=n_thr)[:, 1]
            elif name == "xgboost_monotonic":
                mod.get_booster().set_param({"nthread": n_thr})
                p = mod.predict_proba(gbdt_df)[:, 1]
            else:
                p = mod.predict_proba(gbdt_df)[:, 1]
            blended += w * np.asarray(p, dtype=np.float64)
        return np.clip(blended, 1e-6, 1.0 - 1e-6)

    def calibrate_pd(self, raw_p: np.ndarray) -> np.ndarray:
        if self.calibrator_type == "platt":
            logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
            p_cal = self.platt_calibrator.predict_proba(logits)[:, 1]
        else:
            p_cal = self.isotonic_calibrator.predict(raw_p)
        return np.clip(np.asarray(p_cal, dtype=np.float64), 1e-5, 0.995)

    def score_applications(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        req_ids = (
            raw_df["request_id"].astype(str).to_numpy()
            if "request_id" in raw_df.columns
            else (
                raw_df["id"].astype(str).to_numpy()
                if "id" in raw_df.columns
                else np.asarray([f"req_{i}" for i in range(len(raw_df))], dtype=object)
            )
        )
        tree_df = self.feature_graph.transform_tree(raw_df)
        raw_pd = self._predict_raw_pd_from_tree_df(tree_df)
        pd_cal = self.calibrate_pd(raw_pd)

        X_sev = tree_df[self.severity_num_cols].to_numpy(dtype=np.float32)
        lgd_hat = self.lgd_cascade.predict(X_sev)
        ead_hat = np.clip(self.ead_model.predict(X_sev), 0.10, 1.00)

        loan_amnt = tree_df["loan_amnt"].to_numpy(dtype=np.float64)
        term_months = np.where(tree_df["term"].to_numpy(dtype=np.float64) >= 48, 60.0, 36.0)
        term_years = term_months / 12.0
        req_rate = tree_df["int_rate"].to_numpy(dtype=np.float64)

        el_ratio_static = np.clip(pd_cal * ead_hat * lgd_hat, 0.0, 0.95)
        ir_min_static = compute_min_interest_rate(
            term_years, el_ratio_static, self.origination_cost_rate, self.hurdle_rate_annual
        )

        r_star = np.maximum(req_rate, ir_min_static)
        pd_causal = pd_cal.copy()
        for _ in range(2):
            delta_r = np.maximum(0.0, np.minimum(r_star, 0.50) - req_rate)
            pd_causal = np.clip(pd_cal + max(self.dml_theta_rate, 0.0) * delta_r, 1e-5, 0.995)
            el_causal = np.clip(pd_causal * ead_hat * lgd_hat, 0.0, 0.95)
            ir_min_causal = compute_min_interest_rate(
                term_years, el_causal, self.origination_cost_rate, self.hurdle_rate_annual
            )
            r_star = np.maximum(req_rate, ir_min_causal)

        econ_orig = compute_expected_net_profit(
            loan_amnt, req_rate, pd_cal, ead_hat, lgd_hat, self.origination_cost_rate, term_years
        )
        recommended_rate = np.clip(r_star, 0.01, self.commercial_rate_cap)
        new_installment = compute_price_installment(loan_amnt, recommended_rate, term_months)

        reject_mask = (ir_min_causal > self.commercial_rate_cap) | (
            pd_causal > self.tau_max_pd_cutoff
        )
        approve_direct_mask = (~reject_mask) & (req_rate >= ir_min_causal)

        decision = np.select(
            [reject_mask, approve_direct_mask],
            ["REJECT_ABOVE_RISK_OR_CAP", "APPROVE_AT_REQUESTED_RATE"],
            default="APPROVE_WITH_CAUSAL_REPRICING",
        )

        ratings = pd.cut(
            econ_orig["expected_loss_usd"] / np.maximum(loan_amnt, 1.0),
            bins=self.rating_el_edges,
            labels=self.rating_labels,
        ).astype(str)

        return pd.DataFrame(
            {
                "request_id": req_ids,
                "loan_amnt": loan_amnt,
                "term_months": term_months.astype(int),
                "requested_int_rate": np.round(req_rate, 5),
                "pd_raw": np.round(raw_pd, 6),
                "pd_calibrated": np.round(pd_cal, 6),
                "pd_causal_repriced": np.round(pd_causal, 6),
                "ead_ratio_hat": np.round(ead_hat, 5),
                "lgd_ratio_hat": np.round(lgd_hat, 5),
                "expected_loss_usd": np.round(econ_orig["expected_loss_usd"], 2),
                "expected_net_profit_usd": np.round(econ_orig["expected_net_profit_usd"], 2),
                "expected_roi_annual": np.round(econ_orig["expected_roi_annual"], 5),
                "ir_min_causal": np.round(ir_min_causal, 5),
                "recommended_int_rate": np.round(recommended_rate, 5),
                "recommended_installment": np.round(new_installment, 2),
                "internal_rating": ratings,
                "policy_decision": decision,
                "model_version": self.version,
            }
        )
