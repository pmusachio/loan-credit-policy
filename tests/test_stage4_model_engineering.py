"""Unit tests for Stage 4 (Model Engineering): Sanity Check, Cascade LGD & Double ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loans_credit_policies.modeling.predict import CascadeLGDModel
from loans_credit_policies.modeling.train import (
    CausalDoubleMLEstimator,
    run_minibatch_sanity_check,
)


def test_minibatch_sanity_check_and_cascade_lgd_bounds() -> None:
    rng = np.random.RandomState(42)
    n = 240
    X_df = pd.DataFrame(
        {
            "loan_amnt": rng.uniform(5_000, 30_000, size=n),
            "int_rate": rng.uniform(0.06, 0.30, size=n),
            "dti": rng.uniform(5, 35, size=n),
            "fico_mean": rng.uniform(660, 800, size=n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE"], size=n),
        }
    )
    y = ((X_df["int_rate"] > 0.18) & (X_df["fico_mean"] < 720)).astype(int).to_numpy()
    loss_mb = run_minibatch_sanity_check(X_df, y, ["home_ownership"], seed=42)
    assert loss_mb < 0.05

    X_num = X_df[["loan_amnt", "int_rate", "dti", "fico_mean"]].to_numpy(dtype=np.float32)
    lgd_y = np.where(rng.rand(n) < 0.65, 1.0, rng.uniform(0.50, 0.95, size=n))
    casc = CascadeLGDModel(seed=42).fit(X_num[:160], lgd_y[:160], X_num[160:], lgd_y[160:])
    preds = casc.predict(X_num[160:])
    assert np.all((preds >= 0.10) & (preds <= 1.00))


def test_double_ml_recovers_positive_causal_rate_effect() -> None:
    rng = np.random.RandomState(7)
    n = 1500
    fico = rng.normal(700, 35, size=n)
    dti = rng.uniform(5, 35, size=n)
    # Confounded treatment D (int_rate depends on fico & dti) + structural causal effect 0.80 * D
    int_rate = np.clip(
        0.28 - 0.0002 * (fico - 660) + 0.002 * dti + rng.normal(0, 0.03, size=n), 0.05, 0.36
    )
    prob = np.clip(0.05 + 0.80 * int_rate - 0.0005 * (fico - 660) + 0.003 * dti, 0.01, 0.95)
    y = rng.binomial(1, prob, size=n)

    df = pd.DataFrame({"int_rate": int_rate, "fico_mean": fico, "dti": dti})
    dml = CausalDoubleMLEstimator.fit_cross_fitted(df, y, seed=7)
    assert dml.theta_hat > 0.25
    assert dml.ci95_low > 0.0
