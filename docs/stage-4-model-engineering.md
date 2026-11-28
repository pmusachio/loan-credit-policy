# Stage 4 — Machine Learning Model Engineering (`v3` — CRISP-ML(Q))

> **Candidate Status:** `CANDIDATE READY FOR EVALUATION`
> **Stateless Packaged Artifact:** `models/serving_bundle.joblib` (`~5.1 MB`)
> **Holdout Isolation (`D_test_oot`):** `100% SEALED AND UNREAD THROUGHOUT STAGE 4`

---

## 1. Executive Summary of Model Engineering

Stage 4 trained, regularized, calibrated, and packaged the decoupled credit-risk triad and causal interest-rate sensitivity estimator exclusively across `D_train_core` (`612,080` contracts), `D_train_dev_modern` (`29,098` contracts), `D_val` (`337,305` contracts), and `D_cal` (`187,299` contracts) — **without ever accessing `D_test_oot`**.

* **Selected Champion Architecture:**
  1. **Probability of Default ($\widehat{\text{PD}}$):** Out-of-Fold (OOF) stacked orthogonal ensemble combining **`CatBoost` SymmetricTree** (`OOF weight = 0.7852`) + **Monotonic `LightGBM`** (`0.1303`) + **Monotonic `XGBoost Hist`** (`0.0845`), post-calibrated on `D_cal` via **Platt Scaling**.
  2. **Loss Given Default ($\widehat{\text{LGD}}$):** Two-stage **Cascade Pattern** addressing zero-recovery inflation (`HistGradientBoostingClassifier` + `IsotonicRegression` for $P(\text{Rec} > 0.5\% \mid \text{Default}=1, \mathbf{x})$ coupled with an `L1` regressor for positive recovery magnitude).
  3. **Exposure at Default ($\widehat{\text{EAD}}$):** **`LightGBM` Huber Regressor** ($\alpha = 0.10$), robust to partial pre-default amortization outliers.
  4. **Causal Interest-Rate Elasticity ($\hat{\theta}_{\text{DML}}$):** **Double Machine Learning (DML)** with Neyman orthogonalization and *2-Fold Cross-Fitting*, estimating net causal effect $\partial \text{Default} / \partial r = +1.12385$ ($\text{95\% CI} = [1.04422,\; 1.20348]$).

| Operational Gating Metric | Required Target | Empirical Measurement (`v3`) | Status |
| :--- | :---: | :---: | :---: |
| **Single-Row End-to-End Latency ($p50$ / $p95$ / $p99$)** | $p99 \le 120.0\text{ ms}$ | **`49.93 ms` / `81.35 ms` / `99.03 ms`** | `PASSED` |
| **Stateless Bundle Disk Size** | $\le 150.0\text{ MB}$ | **`5.057 MB`** | `PASSED` |
| **Golden Dataset Numerical Parity (*Zero-Skew*)** | $\le 10^{-6}$ | **Exact `0.0`** | `PASSED` |
| **Calibration on `D_cal` (*Brier* / *ECE*)** | $\le 0.15$ / $\le 0.05$ | **`0.13637` / `0.01210`** | `PASSED` |

---

## 2. Validation Leaderboard on `D_val` (`n = 337,305`)

| Model / Anchor on `D_val` | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_0$ — Uniform Random** | `1.00174` | `0.33417` | — | `0.20377` | `0.49899` | — |
| **$B_1$ — Zero-Rule Empirical Prior** | `0.51084` | `0.16375` | — | `0.20359` | `0.50000` | — |
| **$B_{2a}$ — Domain Heuristic (`FICO × DTI × Term`)** | `0.46854` | `0.14925` | — | `0.35069` | `0.69322` | — |
| **$B_{3a}$ — $\ell_2$ Logistic Regression (`C = 0.5`)** | `0.45060` | `0.14386` | `0.04486` | `0.40543` | `0.73259` | `0.33868` |
| **$B_{3b}$ — `HistGradientBoostingClassifier`** | `0.45171` | `0.14426` | `0.04701` | `0.40285` | `0.73178` | `0.33731` |
| **Challenger 1 — Monotonic `LightGBM` (Tuned)** | `0.44837` | `0.14322` | `0.04573` | `0.40928` | `0.73681` | `0.34494` |
| **Challenger 2 — Monotonic `XGBoost Hist`** | `0.44905` | `0.14336` | `0.04729` | `0.40932` | `0.73651` | `0.34377` |
| **Challenger 3 — `CatBoost` SymmetricTree** | `0.44689` | `0.14282` | `0.04518` | `0.41380` | `0.73918` | `0.34694` |
| **Compact Student — *Knowledge Distillation*** | `0.45207` | `0.14350` | `0.04719` | `0.40868` | `0.73573` | `0.34331` |
| **Champion — OOF Orthogonal Ensemble (`v3`)** | **`0.44687`** | **`0.14281`** | **`0.04542`** | **`0.41419`** | **`0.73943`** | **`0.34811`** |

---

## 3. Probabilistic Calibration & Economic Cutoff ($\tau^*$) Optimization on `D_cal`

| Calibration Method (`D_cal` Holdout Half) | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE (10 bins) $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Ensemble (Uncalibrated)** | `0.43481` | `0.13704` | `0.02709` | `0.36459` | `0.71466` |
| **Platt Scaling (Selected)** | **`0.43256`** | **`0.13637`** | **`0.01210`** | **`0.36459`** | **`0.71466`** |
| **Isotonic Regression** | `0.43327` | `0.13643` | `0.01270` | `0.35855` | `0.71438` |
| **Venn-Abers Calibrator** | `0.43323` | `0.13658` | `0.01405` | `0.35396` | `0.71371` |

* **Rationale:** **Platt Scaling** cut `ECE` in half (`0.02709` $\to$ **`0.01210`**) and achieved the lowest `Log-Loss` (`0.43256`) while preserving `100%` of smooth monotonic ranking resolution (`PR-AUC = 0.36459`), avoiding the discrete step-ties introduced by isotonic PAV.
* **Optimal Risk Cutoff ($\tau^*$):** Direct maximization of realized net profit on `D_cal` identified **$\tau^* = 0.2000$** (`20.0%` maximum tolerated $\widehat{\text{PD}}$ paired with $\text{IR}_{\min} \le 36\%$).

---

## 4. Stateless Packaging & Quality Sign-Off (Stage 4 $\to$ Stage 5)

The `StatelessCreditPolicyBundle` serialized in `models/serving_bundle.joblib` encapsulates `CreditFeatureGraph`, frozen `cat_vocab`, the GBDT triad + `Platt` calibrator, `CascadeLGDModel`, `Huber EAD`, `dml_theta_rate = 1.12385`, $\tau^* = 0.2000$, and internal risk ratings `A_Very_Low` through `E_Extreme` behind a single `score_applications(raw_df)` call, verified at `0.0` skew against the *Golden Dataset*.
