# Stage 3: Data Preparation — *Transform Pattern*, *Bridged Schema*, *INT64-Safe FarmHash* & *IPW* Weights

## 1. Executive Summary & Readiness Verdict (`READY FOR MODELING`)

* **Directive:** **`READY FOR MODELING`** (`QA-01` through `QA-08` 100% passed).
* **Dimensional Evolution (`N × P`):** `99` post-boundary candidate features $\to$ deterministic pruning of `34` sparse columns (`> 50%` missing without lift) $\to$ `65` retained inputs $\to$ **`86` clean predictors in the Tree/GBDT branch** (`77` numerics & deduplicated missingness flags + `9` OOV-safe categoricals) and **`185` dense `float32` predictors in the Linear/Logistic branch** (`0% NaN/Inf`).
* **Training-Serving Parity (*Zero-Skew*):** Maximum absolute discrepancy between batch and single-row online transformation across the `64` *Golden Dataset* records equals **exact `0.0`** ($\le 10^{-6}$), with single-row preprocessing latency $p50 = 9.72\text{ ms}$ and $p99 = 10.67\text{ ms}$ ($\ll \text{SLA}_{p99} = 120\text{ ms}$).

---

## 2. Boundary Governance & Anti-Leakage Isolation

* **Exclusive `.fit()` on `D_train_core`:** 100% of population statistics ($[p_1, p_{99}]$ *Winsorizing* bounds, imputation medians, *Bridged Schema* conditional expectations, `OneHotEncoder` vocabularies, `RobustScaler` moments, and *Reject Inference* propensity parameters) are estimated solely on `D_train_core` (`612,080` rows, `2007-06` to `2015-06`).
* **Sealed `D_test_oot` Protection:** `data/interim/sealed_test/test_oot.parquet` remained untouched throughout Stage 3 materialization.

---

## 3. Sentinel Sanitization, *Bridged Schema* & `MCAR / MAR / MNAR` Handling

1. **Sentinel & Out-of-Range Sanitization:** Hidden sentinel codes (`-999`, `-99.9`, `9999`) and physically invalid entries (`dti < 0` or `dti > 100`, `revol_util < 0`, `annual_inc < 0`) map to `NaN` prior to statistics without dropping rows in serving.
2. **Deduplicated `MAR / MNAR` Masks (`13` orthogonal indicators):** Informative missingness columns emit explicit binary `is_missing_<col>` flags deduplicated by bit signature on `D_train_core` to prevent collinear rank deficiency across pre-2012 bureau attributes.
3. **Bridged Schema Harmonization:** Pre-`2012-08` legacy contracts lacking expanded bureau attributes receive deterministic conditional expectations grouped by `(term × home_ownership)` fit on modern `D_train_core`, followed by $[p_1, p_{99}]$ *Winsorizing* and frozen global median fallback.

---

## 4. Variance Stabilization, `OOV`-Safe Encoding & `INT64`-Safe Hashing

* **Concave Pre-Scaling:** Heavy-tailed monetary features (`annual_inc`, `revol_bal`, `tot_cur_bal`, `avg_cur_bal`, `total_rev_hi_lim`, etc.) undergo $\log(x + 1)$ stabilization prior to `RobustScaler` in the linear branch, while preserving raw monotonic scales in the tree branch.
* **Categorical Encoding Without `pd.get_dummies()`:**
  * `emp_length` mapped ordinally to years (`0.5` to `10.0`).
  * Closed nominals (`home_ownership`, `verification_status`, `purpose_clean`, `initial_list_status`, `application_type`, `addr_state_clean` with `< 500` tail bucketed into `OTHER_STATE`): `OneHotEncoder(drop="first", handle_unknown="ignore")` + `VarianceThreshold(1e-7)`.
  * High-cardinality strings (`emp_title` $\to 32$ buckets; `zip_3` $\to 16$ buckets): deterministic 64-bit `farmhash64_bucket_int64_safe` in [features.py](../loans_credit_policies/features.py) enforcing **signed `MOD` prior to `ABS`**, unit-tested against `INT64_MIN = -9223372036854775808` without overflow.

---

## 5. Domain Feature Engineering & *Reject Inference* (**IPW**)

* **Epsilon-Guarded Financial Ratios:** `fico_mean`, `fico_spread`, `installment_to_income`, `loan_to_income`, `revol_bal_to_income`, `open_to_total_acc`, cyclical seasonality (`issue_month_sin`, `issue_month_cos`), `credit_age_months`, and Cartesian cross `term_x_home`.
* **Truncated Inverse Propensity Weighting (`IPW`):** Isotonically calibrated logistic propensity fit on `483,129` harmonized pre-`2015-06` applications (`accepted` vs. `rejected`) yields normalized weights $w_i = \min(1/\hat{p}_{\text{acc}}(\mathbf{x}_i), 10.0) / \bar{w}$ applied **solely to `D_train_core`** (`min = 0.7926`, `median = 0.8449`, `p95 = 1.5867`, `max = 7.4670`), preserving 100% natural population priors ($w_i \equiv 1.0$) on `D_val`, `D_cal`, and `D_test_oot`.

---

## 6. Quality Assurance Sign-Off Matrix (Stage 3 $\to$ Stage 4)

| Code | Audited Gating Criterion | Status | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **QA-01** | Exclusive `.fit()` and IPW weights on `D_train_core`; `D_test_oot` untouched | `PASSED` | `stage3_data_preparation_manifest.json` |
| **QA-02** | Row invariance $N_{\text{out}} == N_{\text{in}}$, `0% NaN/Inf`, and feature names | `PASSED` | `test_stage3_data_preparation.py` |
| **QA-03** | `MCAR/MAR/MNAR` imputation w/ deduplicated flags & $[p_1, p_{99}]$ *Winsorizing* | `PASSED` | `13` orthogonal flags + `RobustScaler` |
| **QA-04** | Zero `pd.get_dummies()`, `OOV` resilience, and `MOD` before `ABS` on `INT64` | `PASSED` | Verified at `INT64_MIN` |
| **QA-05** | Causal shield (44 *Bad Controls* and legacy `grade` excluded from $\mathbf{X}$) | `PASSED` | `FORBIDDEN_COLS_SET` enforced in graph |
| **QA-06** | Natural priors on `D_val`/`D_cal` and `JSD = 0.00109` parity | `PASSED` | `val_and_test_priors_untouched = True` |
| **QA-07** | Coupled *Transform Pattern* with `0.0` skew on *Golden Dataset* | `PASSED` | `max_abs_diff = 0.0 <= 1e-6` |
| **QA-08** | Single-row latency $p99 = 10.67\text{ ms} \ll 120\text{ ms}$ & `SHA-256` artifact | `PASSED` | `models/transform_artifact.joblib` |
