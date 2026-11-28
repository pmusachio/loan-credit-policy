# Stage 2: Data Understanding — Official Kaggle Ingestion, *Split-First* Isolation & `D_train` Forensics

## 1. Executive Summary & Empirical Feasibility Verdict (`GO`)

* **Empirical Directive:** **`GO TO STAGE 3 (DATA PREPARATION)`**.
* **Evidence on `D_train`:** Strictly isolated diagnostics on `D_train_core` (`612,080` matured contracts from `2007-06` to `2015-06`) confirm strong signal-to-noise ratio (SNR): the domain heuristic `FICO × DTI × Term` ($B_{2a}$) reduces `D_val` *Log-Loss* from `0.50088` (*Zero-Rule*) to `0.47066` ($\text{PR-AUC} = 0.33245$), while the external Lending Club `grade` benchmark ($B_{2b}$) reaches `0.46035` ($\text{PR-AUC} = 0.35051$, $\text{ROC-AUC} = 0.70715$). Data integrity is clean after pruning `34` sparse uninformative columns (`> 50%` null) and blocking `44` post-event *Bad Controls / Colliders*.

---

## 2. Ingestion Architecture, Lineage, Privacy & Point-in-Time Guarantees

* **Cryptographically Verified Primary Provenance:**
  * **Funded Contracts (`ethon0426/lending-club-20072020q1`):** `Loan_status_2007-2020Q3.gzip` (`SHA-256: 5878af2a088f8ab5214c9337289fb8b5eb6c6338fd3f417b6cdc18513dc6f35f`), yielding **`2,925,492` unique deduplicated contracts** keyed by `id` prior to any aggregation.
  * **Rejected Applications (`wordsforthewise/lending-club`):** `rejected_2007_to_2018Q4.csv.gz` (`SHA-256: c1f9f2a4ec5537ef0af44b24b2fb2f41f58fcaec45363ef32c6a2fb27347f6c5`).
* **Out-of-Core Memory Efficiency (`< 50%` of 8 GB Host):** Streamed via **DuckDB + PyArrow** (`memory_limit='3GB'`, `ZSTD` Parquet compression, `float32` downcasting), stripping PII (`member_id`, `url`, `desc`) and truncating `zip_code` to regional prefix `zip_3` at the ingestion boundary.
* **Selection Bias & Right-Censoring Audit:**
  * Matching `233,129` rejected applications against `250,000` funded applications in the training window (`<= 2015-06`), median credit score jumps from **`641.0` (rejected)** to **`692.0` (funded)** — demonstrating historical selection bias and motivating **IPW** weighting in Stage 3.
  * Across recent cohorts (`2018`: `197,074 / 495,242` matured; `2019`: `75,327 / 518,107`; `2020Q1–Q3`: only `4,284 / 146,717` matured with `1.31%` apparent default), right-censoring is severe, isolating these cohorts strictly for Stage 7 monitoring.

---

## 3. Deterministic Partitioning Protocol & Split Parity

| Physical Partition | Period (`issue_d`) | Contracts (`n`) | Matured | Default (`p_+`) | Methodological Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`D_train_core`** | `2007-06` to `2015-06` | `612,080` | `612,080` | `17.40%` | Exclusive `.fit()` of transformers, feature selection, and models |
| **`D_train_dev_modern`** | `2012-08` to `2015-06` | `29,098` | `29,098` | `17.41%` | Variance control vs. *Bridged Schema* mismatch |
| *Embargo 1* | `2015-07` to `2015-09` | *(purged)* | — | — | Anti-overlap temporal buffer |
| **`D_val`** | `2015-10` to `2016-06` | `337,305` | `337,305` | `19.88%` | Early stopping, HPO, and architecture selection |
| **`D_cal`** | `2016-07` to `2016-12` | `187,299` | `187,299` | `19.39%` | Post-training `PD` calibration, ex-ante severity, and $\tau^*$ optimization |
| *Embargo 2* | `2017-01` to `2017-02` | *(purged)* | — | — | Pre-holdout temporal buffer |
| **`D_test_oot` (Sealed)** | `2017-03` to `2017-09` | `193,482` | `193,482` | `21.08%` | Immutable holdout (`SHA-256: 9b918363...`, 100% 36m matured) |

* **Key Overlap:** `0` shared IDs across partitions (`zero_id_overlap_verified = True`).

---

## 4. Declarative Schema Contracts (`Pandera`) & Golden Dataset

* Formal contracts versioned in [schema_train.yaml](../contracts/schema_train.yaml) and [schema_serving.yaml](../contracts/schema_serving.yaml), enforced programmatically in [contracts.py](../loans_credit_policies/contracts.py) (`fico_range_high >= fico_range_low` invariant, target exclusion in serving, mandatory `request_id`, and automatic *Bad Control* rejection).
* **Golden Dataset:** `64` stratified canonical records sampled from `D_train_core` and persisted in `tests/fixtures/golden_dataset.parquet`.

---

## 5. Missing-Data Mechanisms (`MCAR`, `MAR`, `MNAR`) & Multivariate Outliers

* **Statistical Classification of `76` Columns with Missingness in `D_train_core`:**
  * `SPARSE_ABOVE_50PCT_NO_SIGNAL` (`34` columns, e.g., `sec_app_*`, `mths_since_last_record`): **Deterministic drop** (`> 50%` missing without target lift).
  * `MAR` (`33` columns, $\text{AUC}_{\text{aux}} \ge 0.60$, e.g., post-2012 bureau attributes): **No row deletion**; `is_missing_*` indicator + conditional *Bridged Schema* / frozen `D_train_core` median imputation.
  * `MNAR` (`6` columns, $|\text{Lift}_Y - 1| \ge 0.20$, e.g., `mths_since_last_delinq`): **Informative missingness signal**; mandatory binary flag + frozen median imputation.
  * `MCAR` (`3` residual columns, e.g., `revol_util`, `dti`): Frozen `D_train_core` median/mode imputation.
* **Multivariate Outlier Scan (`D_train_core`):** Mahalanobis ($D_M^2 > \chi^2_{7, 0.999} = 24.322$): `0.64%` of rows; Isolation Forest: `1.97%` — handled via $[p_1, p_{99}]$ *Winsorizing* without row deletion.

---

## 6. Leakage Forensics, Empirical Causal Check (`FWL`) & Matrix Rank

* **Anti-Leakage Audit:** Zero origination features exceed leakage suspicion thresholds (`origination_leakage_alerts_count = 0`), whereas vault probes confirm `acc_recoveries` ($\text{AUC} = 0.9108$) and `last_fico_range_low` ($\text{AUC} = 0.8958$) induce spurious post-event separation.
* **Frisch-Waugh-Lovell (`FWL`) Partial Correlation:** Raw correlation between `int_rate` and `default` ($r = +0.2292$) remains strictly positive after linearly residualizing bureau and income confounders ($r_{\text{FWL}} = +0.1308$, OLS slope $\hat{\theta}_{\text{FWL}} = +1.4404$), motivating nonlinear **Double ML** in Stage 4.
* **Temporal Non-Stationarity:** Across `97` monthly cohorts in `D_train_core`, **Durbin-Watson** ($DW = 1.0725$) and **Ljung-Box** ($p = 0.0207 < 0.05$) confirm positive serial autocorrelation, ruling out shuffled *K-Fold* CV.

---

## 7. Non-ML Baselines on `D_val` & Quality Sign-Off (Stage 2 $\to$ Stage 3)

| Non-ML Baseline (Fit on `D_train_core`) | Log-Loss (`D_val`) | 95% CI Log-Loss | PR-AUC (`D_val`) | ROC-AUC (`D_val`) | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0` — Random Uniform** | `0.96243` | `[0.9528, 0.9728]` | `0.19935` | `0.50066` | `0.33000` |
| **`B1` — Zero-Rule Prior (`17.40%`)** | `0.50088` | `[0.4933, 0.5078]` | `0.19882` | `0.50000` | `0.15992` |
| **`B2a` — Domain Heuristic (`FICO×DTI×Term`)** | `0.47066` | `[0.4634, 0.4778]` | `0.33245` | `0.67403` | `0.15020` |
| **`B2b` — Legacy Benchmark (`LC Grade×Term`)** | `0.46035` | `[0.4522, 0.4676]` | `0.35051` | `0.70715` | `0.14734` |
