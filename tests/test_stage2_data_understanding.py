"""Unit tests for Stage 2 (Data Understanding): Contracts, Parity, Missingness & Rank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.errors
import pytest
from loans_credit_policies.contracts import validate_serving_dataframe, validate_train_dataframe
from loans_credit_policies.diagnostics import (
    classify_missing_mechanisms,
    compute_categorical_jsd_and_linf,
)


def _sample_clean_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    fico_low = rng.choice([670.0, 700.0, 730.0, 760.0], size=n)
    return pd.DataFrame(
        {
            "id": np.arange(1, n + 1, dtype=np.int64),
            "issue_d": pd.date_range("2014-01-01", periods=n, freq="D"),
            "default": rng.binomial(1, 0.16, size=n),
            "loan_amnt": rng.uniform(5_000, 25_000, size=n),
            "term": rng.choice([36, 60], size=n),
            "int_rate": rng.uniform(0.06, 0.28, size=n),
            "installment": rng.uniform(150, 800, size=n),
            "annual_inc": rng.uniform(35_000, 140_000, size=n),
            "dti": rng.uniform(5.0, 32.0, size=n),
            "fico_range_low": fico_low,
            "fico_range_high": fico_low + 4.0,
        }
    )


def test_pandera_train_and_serving_contracts_enforce_invariants_and_ban_leakage() -> None:
    df = _sample_clean_df(120)
    validate_train_dataframe(df)

    # Inject banned post-origination collider -> must raise SchemaErrors
    df_leaked = df.copy()
    df_leaked["recoveries"] = 0.0
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_train_dataframe(df_leaked)

    # Serving schema requires request_id and forbids default target
    srv = df.drop(columns=["id", "default"]).copy()
    srv.insert(0, "request_id", [f"req_{i}" for i in range(len(srv))])
    validate_serving_dataframe(srv)

    srv_bad = srv.copy()
    srv_bad["default"] = 0
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_serving_dataframe(srv_bad)


def test_jsd_and_missingness_classifier() -> None:
    s1 = pd.Series(["A", "B", "A", "C"] * 50)
    s2 = pd.Series(["A", "B", "A", "C"] * 50)
    jsd, linf = compute_categorical_jsd_and_linf(s1, s2)
    assert jsd < 1e-12 and linf < 1e-12

    df = _sample_clean_df(600)
    # Create an MNAR column where missingness strongly lifts default
    mnar_col = df["dti"].copy()
    mnar_col.loc[df["default"] == 1] = np.nan
    df["mnar_test"] = mnar_col
    # Create sparse >60% column with neutral lift
    rng = np.random.RandomState(7)
    df["sparse_noise"] = np.where(rng.rand(len(df)) < 0.70, np.nan, 1.0)

    res = {r["column"]: r for r in classify_missing_mechanisms(df, ["mnar_test", "sparse_noise"])}
    assert res["mnar_test"]["mechanism"] in {"MNAR", "MNAR_RARE_HIGH_VALUE_SIGNAL"}
    assert res["sparse_noise"]["stage3_action"] == "DROP_COLUMN_ABOVE_50PCT_NULL"
