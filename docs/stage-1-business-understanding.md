# Stage 1: Business Understanding — Credit Underwriting Policy & Causal Risk-Based Pricing (`v3`)

## 1. Executive Summary & Feasibility Verdict (`GO`)

* **Executive Directive:** **`GO`** (Approved in ML Feasibility Triage and Economic Modeling).
* **Problem Summary:** In unsecured personal loan underwriting (*Lending Club*, 2007–2020Q3), binary classification without calibrated probabilities and loss severities destroys economic value: approving underpriced long-term contracts (`60 months`) generates negative net return even at high nominal rates, whereas indiscriminately rejecting intermediate-risk borrowers who could be repriced sacrifices positive net margin.
* **Non-ML Triage Verdict:** Static deterministic rules (fixed `FICO` and `DTI` cutoffs) fail because compound risk $\lambda(\mathbf{x}, r) = \text{PD}(\mathbf{x}, r) \cdot \text{EAD}_{\text{ratio}}(\mathbf{x}, r) \cdot \text{LGD}_{\text{ratio}}(\mathbf{x})$ exhibits strong nonlinear interactions across revolving utilization, credit history age, loan purpose, contract term, and causal sensitivity to the offered interest rate itself. With estimated net incremental benefit exceeding **US\$ 18.4M/year** on the reference portfolio against an **annual TCO of US\$ 54,000** (OCI Container + SQL Warehouse + Continual Training pipeline), the system clears its economic hurdle by over $300\times$.

---

## 2. Reverse Decision Mapping & Analytical Metric Decomposition

### 2.1. Closed Chain $\text{Uncertainty} \to \text{Prediction} \to \text{Action } A(\mathbf{x}) \to \text{Metric } M(A(\mathbf{x}))$

1. **Latent State (Uncertainty at Origination $t_p$):** Binary default outcome $Y \in \{0, 1\}$, fractional exposure at default ($\text{EAD}_{\text{ratio}} \in [0, 1]$), post-recovery loss severity ($\text{LGD}_{\text{ratio}} \in [0, 1]$), and causal rate elasticity ($\theta = \partial \text{PD} / \partial r$).
2. **Authorized Operational Levers ($A(\mathbf{x})$):**
   * **$A_1$ (*Underwriting Cutoff*):** Immediate automated decline when $\text{IR}_{\min}(\mathbf{x}) > 36\%$ (commercial/regulatory rate cap) or above the top-$k$ capital budget (`85%` of cohort).
   * **$A_2$ (*Risk-Based Repricing*):** Counter-offer at the risk-adjusted rate $r^*(\mathbf{x}) = \max(r_{\text{requested}}, \text{IR}_{\min}^{\text{causal}}(\mathbf{x})) \le 36\%$.
   * **$A_3$ (*Term & Credit Cap Restructuring*):** Mandatory migration from `60m` to `36m` and principal cap (`50%–85%`) in elevated-severity bands.
   * **$A_4$ (*Exploration Holdout* $\epsilon = 5\%$):** Controlled randomized sampling near cutoff boundaries with explicit propensity logging $p_t(a \mid \mathbf{x})$ to neutralize future *Reject Bias* via **IPW**.
3. **Primary KPI Audit ($M = \text{Annualized Realized Net PnL / RAROC}$):**
   * *Measurability:* Exact per-contract cashflow accounting (`gains - losses - origination_fee`).
   * *Actionability:* Directly governed by levers $A_1, A_2, A_3$.
   * *Relevance:* Measures net value creation above institutional cost of capital (*hurdle rate* $h = 2.5\%\text{ p.a.}$).
   * *Timeliness:* Because final labels mature over $\Delta t_{\text{label}} \in \{36, 60\}\text{ months}$, short-cycle leading proxies (`hardship_flag` activation and 90-day early delinquency) provide continuous early warning.

### 2.2. Algebraic *Shift-Share* (*Mix-Rate*) Decomposition
To prevent shifts in term composition (`36m` vs. `60m`) or acquisition channels from masking intrinsic model decay (Simpson's Paradox), every aggregate cohort delta $\Delta \bar{M}$ is decomposed into:

$$\Delta \bar{M} = \underbrace{\sum_{s} w_{s,0}\,\Delta m_s}_{\text{Rate Effect (Intrinsic)}} + \underbrace{\sum_{s} m_{s,0}\,\Delta w_s}_{\text{Mix Effect (Composition)}} + \underbrace{\sum_{s} \Delta w_s\,\Delta m_s}_{\text{Interaction}}$$

---

## 3. Ex-Ante Causal Modeling & Directed Acyclic Graph (DAG)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    C["Confounders C (Bureau, FICO, Income, DTI, Term)"] --> D["Treatment D (Offered int_rate & installment)"]
    C --> Y["Outcome Y (Default, EAD, LGD)"]
    G["Legacy Scorecard (grade / sub_grade)"] --> D
    C --> G
    D --> Y
    Y --> M["Post-Origination Bad Controls (recoveries, total_pymnt, last_fico)"]
    D --> K["Post-Event Collider (hardship_flag, debt_settlement_flag)"]
    Y --> K
```

| Causal Class (*Back-Door* Criterion) | Mapped Variables | Deterministic Rule in `v3` |
| :--- | :--- | :--- |
| **Mandatory Confounders ($C$)** | `fico_range_low/high`, `dti`, `annual_inc`, `revol_util`, `revol_bal`, `term`, `loan_amnt`, `emp_length`, `home_ownership`, `purpose`, `mort_acc`, `bc_util`, `inq_last_6mths`, `earliest_cr_line`, `tot_cur_bal` (32 variables) | **Mandatory Control** in $\mathbf{X}$ and *Double ML* orthogonalization |
| **External Legacy Policy** | `grade`, `sub_grade` | **Removed from predictor matrix $\mathbf{X}$** (retained strictly for external benchmark $B_{2b}$) |
| **Colliders ($D \to K \leftarrow Y$) & Bad Controls ($Y \to M$)** | `loan_status`, `total_pymnt*`, `out_prncp*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `last_fico_*`, `debt_settlement_flag*`, `hardship_*`, `settlement_*` (44 columns) | **Strict Ingestion Ban** (prevents quasi-complete separation and target leakage) |
| **Selection Bias (*Reject Bias*)** | Historical $Y$ observed only on funded Lending Club loans | **Mitigated via Reject Inference (IPW):** propensity estimated across funded (`ethon0426`) vs. rejected (`wordsforthewise`) + $\epsilon = 5\%$ production exploration slice |

---

## 4. Business Case, Expected Value Framework & Unit Economics

Anchoring the neutral baseline on **Decline Application ($\text{Payoff} = \text{US\$ } 0.00$, hence $b_{TP} = 0$ and $c_{FP} = 0$)** eliminates all double-counting risk:

$$\mathbb{E}[\text{Net Profit}(\mathbf{x}, r)] = r \cdot L - \underbrace{\text{PD}_{\text{cal}}(\mathbf{x}, r)\cdot \widehat{\text{EAD}}_{\text{ratio}}(\mathbf{x}, r)\cdot \widehat{\text{LGD}}_{\text{ratio}}(\mathbf{x})}_{\lambda(\mathbf{x}, r)} \cdot L(1 + r) - c \cdot L$$

Enforcing minimum annualized return $\frac{\mathbb{E}[\text{Net Profit}(\mathbf{x}, r)]}{L \cdot T} \ge h$ ($h = 2.5\%\text{ p.a.}$, $c = 0.20\%$, commercial cap $r_{\text{cap}} = 36\%$):

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r)}{1 - \lambda(\mathbf{x}, r)} \qquad \Big| \qquad \lambda_{\max}(T) = \frac{r_{\text{cap}} - h \cdot T - c}{1 + r_{\text{cap}}}$$

* **Risk-Free Floor ($\lambda = 0$):** `7.70% p.a.` for `36m` ($T=3$) and `12.70% p.a.` for `60m` ($T=5$).
* **Maximum Viable Expected Loss ($\lambda_{\max}$ under `36%` cap):** `20.81%` of principal for `36m` vs. only `17.13%` for `60m` — proving algebraically why long maturities require stricter risk cutoffs.

---

## 5. Technical Problem Framing, Windowing & Design Patterns

* **Unit of Analysis:** Individual loan application uniquely keyed by `id` (`request_id` in serving).
* **Windowing Contract:** Prediction point $t_p = \text{issue\_d}$; observation window $[t_p - O, t_p)$ restricted to pre-origination bureau/application covariates; horizon $P \in \{36\text{m}, 60\text{m}\}$; chronological splits across training (`2007-06` to `2015-06`), embargo 1 (`2015Q3`), validation (`2015-10` to `2016-06`), calibration (`2016-07` to `2016-12`), embargo 2 (`2017-01` to `2017-02`), sealed OOT holdout (`2017-03` to `2017-09`, 100% matured over 36m), and longitudinal monitoring cohorts (`2018`, `2019`, `2020Q1–Q3`).
* **Applied Design Patterns:**
  1. **Decoupling Objectives:** Separate estimators for $\widehat{\text{PD}}$, $\widehat{\text{EAD}}_{\text{ratio}}$, and $\widehat{\text{LGD}}_{\text{ratio}}$, allowing real-time adjustment of $h$, $c$, and $r_{\text{cap}}$ without retraining.
  2. **Cascade Pattern (LGD Severity):** Binary recovery-existence classifier coupled with an L1 severity regressor.
  3. **Double Machine Learning (DML):** Cross-fitted Neyman-orthogonal causal slope estimation $\hat{\theta} = \partial Y / \partial r$.
  4. **Bridged Schema Pattern:** Isolating modern `D_train_dev` (`post-2012-08`) to separate training variance from bureau schema expansion mismatch.

---

## 6. Architectural Specification & Gating Metrics

| Dimension | Metric / Requirement | Type | Gating Threshold (`SLA / SLO`) |
| :--- | :--- | :--- | :--- |
| **Online Infrastructure** | End-to-end latency $p50$ / $p95$ / $p99$ | *Gating* | $\le 60\text{ ms}$ / $\le 95\text{ ms}$ / $\le 120\text{ ms}$ |
| **Scalability & Footprint** | Throughput / Artifact Disk / Container RAM | *Gating* | $\ge 50\text{ QPS}$ / $\le 150\text{ MB}$ / $\le 512\text{ MB}$ |
| **Reliability & Parity** | Availability / *Zero-Skew* on *Golden Dataset* | *Gating* | $\ge 99.99\%$ / $\|\hat{y}_{\text{train}} - \hat{y}_{\text{serve}}\|_\infty \le 10^{-6}$ |
| **Probabilistic Fidelity** | Brier Score / Expected Calibration Error (ECE) | *Gating* | $\text{Brier} \le 0.15$ and $\text{ECE} \le 0.05$ |
| **Fairness** | $\Delta_{EO}$ / $\Delta_{DP}$ / Sensitive Invariance ($INV$) | *Gating* | $\Delta_{EO} \le 0.10$, $\Delta_{DP} \le 0.15$, $INV = 100\%$ |
| **Business Quality** | Log-Loss, PR-AUC, and Realized Net PnL | *Optimizing* | Beat $B_0\text{–}B_3$ with paired 95% CI $> 0$ |

---

## 7. Governance, Privacy, Explainability & Slicing Specs

* **PII Suppression:** Immediate boundary removal of `member_id`, `url`, and free-text descriptions (`desc`), retaining `id` strictly as a pass-through key outside $\mathbf{X}$.
* **Mandatory Slicing Specs:** Strategic (`term`, `home_ownership`, `purpose_grouped`) and Fairness (`application_type`, `region_macro`, `income_tier`).
* **Behavioral Tests:** `MFT` (extreme prime vs. distressed subprime profiles), `INV` (exact invariance to `request_id` and non-feature metadata), and `DIR` (monotonicity: higher `dti` or lower `fico_mean` *ceteris paribus* never lowers $\widehat{\text{PD}}$).

---

## 8. Baseline Ladder & Online Experiment Design ($MDE$ & *SUTVA*)

* **Baseline Ladder:** $B_0$ (Uniform random), $B_1$ (*Zero-Rule* training prevalence), $B_2$ (`FICO × DTI × Term` domain heuristic and external legacy `grade` lookup), and $B_3$ ($\ell_2$ Logistic Regression + `HistGradientBoosting`).
* **Online Rollout Protocol:** *Shadow Deployment* $\to$ *Canary* (`10% -> 25% -> 50%`) $\to$ **$2 \times 2$ Factorial Experiment** (`Policy Engine v3 vs. Legacy` $\times$ `Active Causal Repricing vs. Fixed Rate`), deterministically hashed by `request_id` ($P = 0.50$).
* **Sample Power Calculation ($\alpha = 0.05$, $1-\beta = 0.80$, $\sigma_{\text{ROI}} = 0.14$, $\text{MDE} = 0.50\text{ p.p.}$):**
  * Main Effect: $N_{\min} = 24,615$ matured applications ($12,308$ per arm).
  * $2 \times 2$ Interaction: $N_{\min,\text{2x2}} = 98,460$ applications ($24,615$ per cell).

---

## 9. Quality Assurance Sign-Off Matrix (Stage 1 $\to$ Stage 2)

| Code | Audited Gating Criterion | Status | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **QA-01** | Closed $M(A(\mathbf{x}))$ coupling across 4 concrete levers | `PASSED` | Section 2.1 & `framing.py::run_non_ml_triage` |
| **QA-02** | Unit of analysis `id` and temporal windowing ($t_p, O, P$, embargoes) | `PASSED` | `configs/config.yaml` & Section 5 |
| **QA-03** | Double-counting-free unit economics and $\Delta\text{Benefit} \gg \text{TCO}$ | `PASSED` | `framing.py::compute_expected_net_profit` + unit tests |
| **QA-04** | Loss/metric alignment, calibration (`ECE <= 0.05`), and *Decoupling* | `PASSED` | Sections 5 & 6 |
| **QA-05** | Ex-ante DAG with 32 *Confounders* and 44 banned *Bad Controls/Colliders* | `PASSED` | Disjoint sets verified in `test_stage1_business.py` |
| **QA-06** | Quantified *Gating Metrics* + *Transform Pattern* / *Smooth Failing* | `PASSED` | Section 6 & `configs/config.yaml` |
| **QA-07** | PII suppression, *Slicing Specs*, $\Delta_{EO} \le 0.10$, and `MFT/INV/DIR` | `PASSED` | Section 7 |
| **QA-08** | $B_0\text{–}B_3$ ladder, embargoed temporal splits, and $N_{\min}$ via $MDE$ | `PASSED` | $N_{\min} = 24,615$ (`compute_sample_size_mde`) |
