# Approved Model Card — `Orthogonal_Monotonic_GBDT_Ensemble` (`v3.0.0`)

## 1. Identification & Cryptographic Lineage
* **System:** Credit Underwriting Policy & Causal Risk-Based Pricing Engine (`loans-credit-policies`)
* **Production Artifact:** `models/serving_bundle.joblib` (`~5.1 MB`) + R&D Cache `models/notebook_models_cache.joblib`
* **Approval Status (`ModelBlessing`):** `BLESSED = TRUE` (`reports/manifests/model_blessing.json`)
* **Primary Sources (Kaggle):** `ethon0426/lending-club-20072020q1` (`2,925,492` unique funded contracts) and `wordsforthewise/lending-club` (`Reject Inference`).
* **Licensing:** `100% MIT / Apache-2.0 / BSD-3-Clause` (`LightGBM`, `XGBoost`, `CatBoost`, `scikit-learn`, `FastAPI`).

## 2. Intended Use & Out-of-Scope Restrictions
* **Intended Use:** Unsecured personal loan underwriting decisions (`APPROVE_AT_REQUESTED_RATE`, `APPROVE_WITH_CAUSAL_REPRICING`, `REJECT_ABOVE_RISK_OR_CAP`) and minimum break-even interest rate ($\text{IR}_{\min}$) computation adjusted for causal rate sensitivity (`SLO p99 <= 120 ms`).
* **Prohibited Scope:** (1) Feeding external `grade`/`sub_grade` into feature matrix $\mathbf{X}$; (2) Retraining on right-censored open cohorts ($t_i + P > t_{\text{snapshot}}$); (3) Manually overriding cutoff thresholds without economic revalidation on `D_cal`.

## 3. Coupled Technical Architecture (*Transform Pattern*)
* **Preprocessing (`CreditFeatureGraph`):** `86` tree-branch predictors (`13` deduplicated `MAR/MNAR` indicators, post-2012 *Bridged Schema* imputation, $[p_1, p_{99}]$ *Winsorizing*, 64-bit *FarmHash* with strict `MOD`-before-`ABS` precedence).
* **Risk Triad + Causal Elasticity:** OOF Ensemble (`0.7852 CatBoost + 0.1303 Monotonic LightGBM + 0.0845 Monotonic XGBoost`) + **Platt Scaling** + **2-Stage Cascade LGD** + **Huber EAD** + **Cross-Fitted Double ML** ($\hat{\theta}_{\text{DML}} = +1.1239$).

## 4. Certified Performance on Sealed Holdout (`D_test_oot`: 2017 Cohort, `n = 193,482`)
* **Predictive Metrics:** `Log-Loss = 0.46241` | `Brier = 0.14900` | `ECE = 0.02266` | `PR-AUC = 0.40522` | `ROC-AUC = 0.72328` | `KS = 0.32167`.
* **Lift vs. Legacy Lending Club `Grade` ($B_{2b}$):** `+6.42 p.p.` in `PR-AUC` (`95% CI: [+5.85, +7.00] p.p.`).
* **Realized Financial Impact:** Turns `-US$ 137.97M` (100% approval baseline) into **`+US$ 24.13M` realized net profit** (`+US$ 162.05M` net incremental gain after TCO), cutting portfolio default rate from `21.08%` to **`10.51%`**.

## 5. Fairness, Robustness, and Longitudinal Governance (`2018–2020Q3`)
* **Fairness & Behavioral Suite:** Outperforms $B_{2a}$ across `19/19` slices; regional equalized odds gap $\Delta_{EO} = 0.0297 \le 0.10$; `INV = 100%`, `MFT = 100%`, `DIR = 99.6%`.
* **Right-Censoring & Regime-Shift Mitigation (`2018–2020Q3`):** Automatic suppression of supervised metrics on immature cohorts, leading proxy tracking (`hardship_flag`), `PCA-MMD²` + `FDR/SHAP` drift filtering, `80/20` *Active Learning* queue, and *Continual Training* with *Replay Buffer* + `IPW`.
