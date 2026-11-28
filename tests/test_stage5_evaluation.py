"""Unit tests for Stage 5 (Model Evaluation): Paired Bootstrap, FDR, ALE & Fairness."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loans_credit_policies.modeling.evaluate import (
    benjamini_yekutieli_fdr,
    compute_1d_ale,
    compute_fairness_disparities,
    paired_bootstrap_delta_ci,
)


def test_paired_bootstrap_and_fdr_control() -> None:
    rng = np.random.RandomState(42)
    y = rng.binomial(1, 0.20, size=2000)
    p_cand = np.clip(0.15 + 0.55 * y + rng.normal(0, 0.10, size=len(y)), 0.01, 0.99)
    p_ref = np.full(len(y), 0.20)

    res = paired_bootstrap_delta_ci(y, p_cand, p_ref, n_boot=200, seed=42)
    assert res["statistically_superior"] is True
    assert res["delta_logloss_gain_ci95"][0] > 0.0

    fdr = benjamini_yekutieli_fdr([0.001, 0.01, 0.25])
    assert len(fdr) == 3
    assert fdr[0] <= fdr[1] <= fdr[2] <= 1.0


def test_1d_ale_and_fairness_disparities() -> None:
    df = pd.DataFrame({"x1": np.linspace(0.0, 10.0, 500), "x2": np.ones(500)})
    ale = compute_1d_ale(lambda d: 0.05 * d["x1"].to_numpy(), df, "x1", n_bins=5)
    assert len(ale) == 5
    assert ale[-1]["ale_effect"] > ale[0]["ale_effect"]

    y = np.array([0, 1] * 300)
    yh = np.array([0, 1] * 300)
    grp = pd.Series(["A"] * 300 + ["B"] * 300)
    fair = compute_fairness_disparities(y, yh, grp)
    assert fair["delta_eo"] == 0.0 and fair["delta_dp"] == 0.0
