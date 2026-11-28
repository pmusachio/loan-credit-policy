"""Unit tests for Stage 1 (Business Understanding) algebraic & causal contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loans_credit_policies.framing import (
    BANNED_BAD_CONTROLS_AND_COLLIDERS,
    LEGACY_BENCHMARK_ONLY_COLS,
    MANDATORY_CONFOUNDERS,
    compute_expected_net_profit,
    compute_max_viable_el_ratio,
    compute_min_interest_rate,
    compute_price_installment,
    compute_sample_size_mde,
    run_non_ml_triage,
    shift_share_mix_rate_decomposition,
)


def test_non_ml_triage_blocks_missing_lever_and_approves_viable_case() -> None:
    no_go = run_non_ml_triage(
        has_authorized_lever=False,
        solvable_by_static_rules=False,
        has_historical_labels=True,
        expected_annual_gross_lift_usd=5_000_000.0,
        monthly_tco_usd=4500.0,
    )
    assert no_go.decision == "NO-GO"

    go = run_non_ml_triage(
        has_authorized_lever=True,
        solvable_by_static_rules=False,
        has_historical_labels=True,
        expected_annual_gross_lift_usd=5_000_000.0,
        monthly_tco_usd=4500.0,
    )
    assert go.decision == "GO"
    assert go.net_benefit_after_tco_usd > 0.0


def test_min_interest_rate_exact_breakeven_identity() -> None:
    loan = np.array([10_000.0, 25_000.0])
    pd_prob = np.array([0.10, 0.22])
    ead_ratio = np.array([0.70, 0.82])
    lgd_ratio = np.array([0.85, 0.90])
    term_years = np.array([3.0, 5.0])
    lam = pd_prob * ead_ratio * lgd_ratio

    r_min = compute_min_interest_rate(
        term_years=term_years,
        el_ratio_principal=lam,
        origination_cost_rate=0.0020,
        hurdle_rate_annual=0.025,
    )
    econ = compute_expected_net_profit(
        loan_amnt=loan,
        int_rate=r_min,
        pd_prob=pd_prob,
        ead_ratio=ead_ratio,
        lgd_ratio=lgd_ratio,
        origination_cost_rate=0.0020,
        term_years=term_years,
    )
    np.testing.assert_allclose(econ["expected_roi_annual"], 0.025, atol=1e-10)

    lam_cap = compute_max_viable_el_ratio(3.0, 0.36, 0.0020, 0.025)
    r_at_cap = compute_min_interest_rate(3.0, lam_cap, 0.0020, 0.025)
    assert abs(float(r_at_cap) - 0.36) < 1e-10


def test_causal_dag_sets_are_strictly_disjoint() -> None:
    conf = set(MANDATORY_CONFOUNDERS)
    banned = set(BANNED_BAD_CONTROLS_AND_COLLIDERS)
    legacy = set(LEGACY_BENCHMARK_ONLY_COLS)
    assert conf.isdisjoint(banned)
    assert conf.isdisjoint(legacy)
    assert banned.isdisjoint(legacy)


def test_shift_share_mix_rate_exact_decomposition_and_simpson_detection() -> None:
    # Classic Simpson's paradox setup: Group B improves & Group A improves,
    # yet shifting weight toward higher-default Group B increases global default rate!
    df_ref = pd.DataFrame(
        {
            "term": ["36m"] * 900 + ["60m"] * 100,
            "default": [1] * 90 + [0] * 810 + [1] * 40 + [0] * 60,  # 10% and 40% -> global 13%
        }
    )
    df_comp = pd.DataFrame(
        {
            "term": ["36m"] * 200 + ["60m"] * 800,
            "default": [1] * 18 + [0] * 182 + [1] * 280 + [0] * 520,  # 9% and 35% -> global 29.8%
        }
    )
    res = shift_share_mix_rate_decomposition(df_ref, df_comp, "term", "default")
    assert abs(res["total_delta"] - res["reconstructed_delta"]) < 1e-12
    assert res["rate_effect"] < 0.0
    assert res["mix_effect"] > 0.0
    assert res["simpson_paradox_detected"] is True


def test_price_installment_and_mde_sample_size() -> None:
    pmt = compute_price_installment(12_000.0, 0.12, 36)
    assert 395.0 < float(pmt) < 402.0

    mde = compute_sample_size_mde(outcome_std=0.14, mde_absolute=0.005, alpha=0.05, power=0.80)
    assert mde["n_min_main_effect"] > 20_000
    assert mde["n_min_factorial_2x2_interaction"] == 4 * mde["n_min_main_effect"]
