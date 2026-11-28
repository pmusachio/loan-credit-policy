"""Unit tests for Stage 7 (Monitoring & Maintenance): RCA Gate, ADWIN & Kernel MMD^2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loans_credit_policies.monitoring.drift_and_ct import (
    adwin_detect_drift,
    compute_rbf_mmd2_with_permutation_test,
    run_software_first_rca_gate,
)


def test_software_first_rca_blocks_poisoned_batch() -> None:
    df_bad = pd.DataFrame(
        {
            "loan_amnt": [10_000.0] * 50,  # Zero variance stuck sensor!
            "dti": [-999.0] * 50,  # Hidden sentinel!
            "fico_range_low": np.linspace(660, 780, 50),
        }
    )
    res = run_software_first_rca_gate(df_bad, ["loan_amnt", "dti", "fico_range_low"])
    assert res["healthy"] is False
    assert "NO_RETRAINING" in res["action"]


def test_adwin_and_kernel_mmd2_detect_shift() -> None:
    rng = np.random.RandomState(42)
    stream = np.concatenate([rng.binomial(1, 0.12, size=2500), rng.binomial(1, 0.35, size=2500)])
    adw = adwin_detect_drift(stream.astype(float), delta=0.01, step=500)
    assert adw["drift_detected"] is True

    Z_ref = rng.normal(0.0, 1.0, size=(400, 5))
    Z_shift = rng.normal(1.2, 1.0, size=(400, 5))
    mmd = compute_rbf_mmd2_with_permutation_test(Z_ref, Z_shift, n_perm=50, max_n=400, seed=42)
    assert mmd["mmd2_stat"] > 0.05
    assert mmd["p_value"] < 0.05
