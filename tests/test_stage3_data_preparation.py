"""Unit tests for Stage 3 (Data Preparation): INT64 Hash Precedence, OOV, Rank & Zero-Skew."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loans_credit_policies.features import CreditFeatureGraph, farmhash64_bucket_int64_safe


def test_farmhash64_mod_before_abs_prevents_int64_min_overflow() -> None:
    int64_min = -(2**63)  # -9223372036854775808
    b = farmhash64_bucket_int64_safe(None, 32, signed_override=int64_min)
    assert 0 <= b < 32
    assert b == 0

    b2 = farmhash64_bucket_int64_safe("Senior Nurse", 32)
    assert 0 <= b2 < 32
    assert b2 == farmhash64_bucket_int64_safe("  senior nurse ", 32)


def test_credit_feature_graph_oov_zero_nan_row_invariance_and_zero_skew() -> None:
    rng = np.random.RandomState(123)
    n = 400
    fico = rng.uniform(660, 800, size=n)
    df_train = pd.DataFrame(
        {
            "issue_d": pd.date_range("2013-01-01", periods=n, freq="D").astype(str),
            "loan_amnt": rng.uniform(5_000, 30_000, size=n),
            "term": rng.choice([36, 60], size=n),
            "int_rate": rng.uniform(0.06, 0.28, size=n),
            "installment": rng.uniform(150, 900, size=n),
            "annual_inc": rng.lognormal(11.0, 0.6, size=n),
            "dti": np.where(rng.rand(n) < 0.05, -999.0, rng.uniform(4.0, 35.0, size=n)),
            "fico_range_low": fico,
            "fico_range_high": fico + 4.0,
            "revol_bal": rng.lognormal(9.0, 1.0, size=n),
            "revol_util": np.where(rng.rand(n) < 0.05, np.nan, rng.uniform(0.0, 0.95, size=n)),
            "open_acc": rng.randint(2, 20, size=n).astype(float),
            "total_acc": rng.randint(5, 45, size=n).astype(float),
            "mort_acc": np.where(
                rng.rand(n) < 0.15, np.nan, rng.randint(0, 6, size=n).astype(float)
            ),
            "earliest_cr_line": ["Jan-2001"] * n,
            "emp_length": rng.choice(["< 1 year", "3 years", "10+ years", None], size=n),
            "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], size=n),
            "verification_status": rng.choice(
                ["Verified", "Source Verified", "Not Verified"], size=n
            ),
            "purpose": rng.choice(["debt_consolidation", "credit_card", "medical"], size=n),
            "initial_list_status": rng.choice(["w", "f"], size=n),
            "application_type": rng.choice(["Individual", "Joint App"], size=n),
            "addr_state": rng.choice(["CA", "NY", "TX"], size=n),
            "emp_title": rng.choice(["Engineer", "Teacher", "Manager", None], size=n),
            "zip_3": rng.choice(["900", "100", "750"], size=n),
        }
    )

    cols = [c for c in df_train.columns if c != "issue_d"]
    graph = CreditFeatureGraph(
        retained_raw_cols=cols,
        mnar_and_mar_flag_cols=["mort_acc", "dti"],
        modern_bureau_cols=["mort_acc"],
    ).fit(df_train)

    # Inject unseen OOV categories, missing fields, and banned column in serving payload
    df_serve = df_train.iloc[:12].copy()
    df_serve["purpose"] = "BRAND_NEW_UNSEEN_PURPOSE"
    df_serve["addr_state"] = "ZZ_UNSEEN"
    df_serve["emp_title"] = "Quantum Astrobiologist"
    df_serve["recoveries"] = 99999.0  # Must be ignored/stripped cleanly

    X_batch = graph.transform(df_serve)
    assert X_batch.shape[0] == 12
    assert not np.isnan(X_batch).any() and not np.isinf(X_batch).any()
    assert len(graph.get_feature_names_out()) == X_batch.shape[1]

    # Single-row vs batch Zero-Skew check
    X_single = np.vstack([graph.transform(df_serve.iloc[[i]]) for i in range(len(df_serve))])
    assert float(np.max(np.abs(X_batch - X_single))) <= 1e-6
