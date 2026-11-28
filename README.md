<p align="center">
  <img src="docs/assets/cover.jpg" alt="Credit Policy, Causal Pricing, and Continuous Monitoring" width="100%">
</p>

# Credit Policy, Causal Pricing, and Continuous Monitoring

End-to-end **unsecured personal loan underwriting, risk-based pricing, and longitudinal production monitoring (`2018–2020Q3`)** built on `2.93M` funded loans and `27.6M` rejected applications from **Lending Club (`2007–2020Q3`)**.

---

## 1. Business Problem and Objective

In unsecured consumer lending, a single default wipes out the net margin of dozens of performing borrowers. Our goal is to replace standalone default rankings and legacy scorecards with a credit policy that prices full expected loss and accounts for the causal impact of interest rates on borrower risk:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    A["Standalone PD Score"] --> B["Estimate Full Loss (PD × EAD × LGD)"]
    B --> C["Discount Causal Rate Effect (Double ML)"]
    C --> D["Set Break-Even Rate (IR_min) or Decline (> 36%)"]
```

---

## 2. Data, Temporal Isolation, and Exploratory Findings

We ingest the public **Funded (`ethon0426/lending-club-20072020q1`)** and **Rejected (`wordsforthewise/lending-club`)** datasets via `kagglehub` + `DuckDB`, enforcing strict chronological splits with embargo windows to prevent leakage from future economic cycles:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    RAW["Raw Data (2.93M funded + 27.6M rejected)"] --> CLEAN["Pre-Origination Hygiene"]
    CLEAN --> TR["Train (2007–2015Q2)"]
    TR --> VAL["Validation & Calibration (2015Q4–2016)"]
    VAL --> OOT["Blind OOT Test (2017)"]
    OOT --> MON["Monitoring (2018–2020Q3)"]
```

### What the Data Revealed (and How It Shaped Our Engineering)

![Selection Bias and Right-Censoring](reports/figures/fig02_reject_bias_and_censoring_en.png)

* **Severe selection bias:** Rejected applications cluster around `FICO < 660` and extreme `DTI` $\rightarrow$ training on funded loans alone underestimates risk near the approval boundary.
* **Long-term maturity trap:** `60m` contracts more than double realized default compared to `36m` (`17.34%` $\rightarrow$ **`35.35%`**) while amortizing principal much more slowly.
* **Right-censoring trap:** In the `2020` monitoring window, **`97.09%`** of originated loans were still open (`Current` $\neq$ performing).

![Structural Regime Shift in Longitudinal Monitoring](reports/figures/fig08_quarterly_regime_shift_en.png)

* **Abrupt regime shift (`2020Q2–Q3`):** A **`> 75%`** drop in origination volume, a defensive jump in approved `FICO` to **`715–724`** (*flight-to-quality*), and a surge in payment deferral/restructuring plans (`hardship_flag`) masked by right-censoring.

---

## 3. Data Preparation and Modeling: What Each Model Answers

Rather than relying on a single binary classifier, we pair stateless feature engineering with **four coupled models** — each answering a specific underwriting question:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    IN["Application at Origination"] --> PREP["Stateless Features + IPW Weights"]
    PREP --> MOD["Coupled Models (PD + LGD + EAD + Double ML)"]
    MOD --> EL["Compound Expected Loss"]
    EL --> IR["Minimum Viable Rate (IR_min)"]
```

| Component | Business Question Answered | Practical Advantage vs. Standard Approach |
| :--- | :--- | :--- |
| **Stateless Transform + MNAR Flags** | How do we prevent training-serving skew? | Identical pure function in batch and online API (`0.0` skew); treats missing credit history as signal rather than mean-imputing it away. |
| **Reject Inference (Truncated `IPW`)** | How do we correct for historically declined applicants? | Reweights the subprime boundary (`[0.79, 7.47]`) without fabricating synthetic labels and without distorting `Val`/`Test` priors. |
| **Monotonic GBDT Ensemble + Platt** | What is the calibrated probability of default (`PD`)? | Enforces `DTI ↑ ⇒ PD ↑` and `FICO ↑ ⇒ PD ↓`, delivering calibrated probabilities (`ECE = 0.0227`). |
| **2-Stage Cascade LGD + Huber EAD** | How much principal is lost when a loan defaults? | Separates recovery probability from recovery amount (`MedAE = 0.0706`), outperforming single-stage MSE regression. |
| **Double Machine Learning (`DML`)** | How much does raising the interest rate increase borrower risk? | Isolates confounders ($\hat{\theta}_{\text{DML}} = +1.1239$), preventing adverse-selection spirals during repricing. |

![OOT Calibration, SHAP Importance, and ALE Monotonicity](reports/figures/fig06_shap_ale_calibration_oot_en.png)

---

## 4. From Risk Score to Credit Policy and Financial Performance

To turn predictions into commercial underwriting rules, we combine calibrated default probability ($\widehat{\text{PD}}_{\text{cal}}$), exposure at default ($\widehat{\text{EAD}}$), and post-recovery loss severity ($\widehat{\text{LGD}}$) into compound expected loss $\lambda = \widehat{\text{PD}}_{\text{cal}} \times \widehat{\text{EAD}} \times \widehat{\text{LGD}}$. From $\lambda$, we derive the **minimum break-even interest rate ($\text{IR}_{\min}$)** covering servicing cost ($c = 0.20\%$), institutional hurdle rate ($h = 2.5\%\text{ p.a.}$), and expected credit loss:

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r^*)}{1 - \lambda(\mathbf{x}, r^*)}$$

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    S["Score Ranks Bands A..E"] --> G["Check PD <= 20% & IR_min <= 36%"]
    G --> D1["Rate >= IR_min: Approve Direct (10.7%)"]
    G --> D2["Rate < IR_min: Reprice or Shift to 36m (38.7%)"]
    G --> D3["Above Cap: Decline Tail (50.6%)"]
```

![Algebraic Viable Interest Rate Frontier](reports/figures/fig01_ir_min_frontier_en.png)

### 4.1. Step 1 — The Score Segments Applicants into 5 Risk Bands (`A` to `E`)

On the blind `2017` holdout cohort (`193,482` matured contracts | `US$ 2.70B`), the score ranks applications from lowest to highest expected loss. Examining **each band standalone** before and after applying our policy:

| Score Band (Rating) | Contracts | Mean Predicted `PD` | Realized Default | Requested Rate | Break-Even Rate (`IR_min`) | Standalone PnL (`100%` Approved) | What Our Policy Does in This Band | Realized PnL After Policy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Band A** *(Very Low)* | `45,184` | `5.31%` | `6.15%` | `8.03%` | `11.14%` | `+US$ 18.07M` | **Approves `99.7%`** (enforces `>= IR_min` floor) | **`+US$ 18.17M`** |
| **Band B** *(Low)* | `35,953` | `11.10%` | `13.04%` | `10.95%` | `14.06%` | `+US$ 3.02M` | **Approves `90.3%`** (reprices underpriced offers) | **`+US$ 5.22M`** |
| **Band C** *(Moderate)* | `36,559` | `16.56%` | `19.56%` | `12.92%` | `17.93%` | `-US$ 11.72M` | **Approves viable `45.5%`** (`r* >= IR_min` or `36m`) | **`+US$ 0.61M`** |
| **Band D** *(High)* | `37,697` | `23.92%` | `27.10%` | `15.16%` | `24.87%` | `-US$ 37.76M` | **Approves top `3.9%` only** (blocks `PD > 20%`) | **`+US$ 0.13M`** |
| **Band E** *(Extreme)* | `38,089` | `39.22%` | `41.87%` | `19.89%` | `41.17%` | `-US$ 109.57M` | **Declines `100%`** (`IR_min > 36% p.a.` unviable) | **`US$ 0.00M`** |

### 4.2. Step 2 — Which Policy to Choose (`A`, `A–B`, `A–C`, `A–D`, `A–E`) and How Expected Gain Is Preserved

In a traditional credit committee, underwriting appetite is chosen as a **cumulative rating cutoff** (e.g., approve `A` only, approve `A+B`, approve `A+B+C`...). The chart and table below show what happens at each step of that ladder — and **exactly where our recommended policy sits**:

![Policy Ladder A-E vs Recommended Policy](reports/figures/fig07_efficient_frontier_and_ratings_en.png)

| Policy Option on `OOT 2017` Portfolio | Included Bands | % Approved | Funded Volume | Realized Default | Realized Net `PnL` | Executive Takeaway (Volume × Profit Trade-off) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Policy A** *(Conservative)* | **`A`** only | `23.4%` | `US$ 590.1M` | `6.15%` | `+US$ 18.07M` | Safe, but turns away profitable borrowers in band `B`. |
| **Policy A–B** *(Moderate)* | **`A + B`** | `41.9%` | `US$ 1,033.5M` | `9.20%` | `+US$ 21.09M` | Best pure letter cutoff, yet discards all of band `C`. |
| **⭐ Our Recommended Policy** | **`A + B` + viable half of `C` (`45.5%`) & top of `D` (`3.9%`)** | **`49.4%`** | **`US$ 1,163.6M`** | **`10.51%`** | **`+US$ 24.13M`** | **Expands volume past `A–B` while keeping positive margin via `IR_min <= 36%` & `36m` term.** |
| **Policy A–C** *(Unrepriced)* | Full **`A + B + C`** | `60.8%` | `US$ 1,507.7M` | `12.42%` | `+US$ 9.36M` | Approving all of `C` blindly **cuts profit in half** (`C` loses `-US$ 11.72M`). |
| **Policy A–D** *(Expansive)* | **`A + B + C + D`** | `80.3%` | `US$ 2,047.4M` | `15.98%` | `-US$ 28.40M` | Losses in `D` wipe out all cumulative gains from `A` and `B`. |
| **Policy A–E** *(Approve `100%`)* | **`A + B + C + D + E`** | `100.0%` | `US$ 2,696.6M` | `21.08%` | `-US$ 137.97M` | Band `E` (`41.87%` default) destroys `-US$ 109.57M` on its own. |
| *Ref. 1 — Fixed Rule `FICO × DTI × Term`* | *No `A–E` bands* | `75.2%` | `US$ 1,864.3M` | `16.60%` | `-US$ 26.85M` | Static rules let underpriced long-term loans slip through. |
| *Ref. 2 — Official Lending Club `Grade`* | *Legacy external score* | `70.6%` | `US$ 1,695.7M` | `15.02%` | `-US$ 7.01M` | Even the platform's own legacy grade finishes in the red. |

**Key takeaway for business analysts — how expected gain is maintained in practice:**
1. **Protect the pricing floor in `A` and `B`:** We approve nearly everyone (`99.7%` of `A` and `90.3%` of `B`) while adjusting underpriced offers up to `IR_min` so good risk never erodes margin.
2. **Surgically unlock `C` (where the incremental upside lives):** Approving all of `A–C` blindly would drop profit from `+US$ 21.09M` down to `+US$ 9.36M`. Instead, our policy evaluates `C` loan by loan — approving only the `45.5%` where repricing to `IR_min` (already discounting the causal payment shock via *Double ML*) or shortening term from `60m` to `36m` preserves positive expected return, lifting net profit to **`+US$ 24.13M`**.
3. **Block `100%` of `E` and `96%` of `D`:** Above the `36% p.a.` rate cap or `PD > 20%`, charging higher rates only triggers adverse selection; declining this tail avoids **`US$ 386.8M`** in gross principal losses and leaves **every single rating band (`A` through `E`) with non-negative PnL**.

---

## 5. Production Serving, Drift Monitoring, and Continual Training (`2018–2020Q3`)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    API["Decision API"] --> GATE["Data Contract & Sensor Gate"]
    GATE --> DRIFT["Drift Filter (FDR × SHAP)"]
    DRIFT --> AUD["Open-Cohort Audit"]
    AUD --> CT["Continual Training (Challenger CT)"]
```

![Multivariate Drift and Anti-Fatigue Governance](reports/figures/fig09_multivariate_drift_and_shap_filter_en.png)

![Post-Drift Challenger CT Adaptation Without Catastrophic Forgetting](reports/figures/fig10_continual_training_en.png)

* **Zero alert fatigue:** `Benjamini-Yekutieli FDR × SHAP` suppresses `6` noisy low-impact covariates and focuses monitoring exclusively on `int_rate`, `fico_range_low`, and `annual_inc`, while `PCA-MMD²` (`+65%`) and *Spot-the-Diff* (`AUC = 0.8422`) capture joint distribution shifts across newer cohorts.
* **Adaptation without forgetting:** On matured post-drift cohorts (`2018H2`), **Challenger CT** (*Replay Buffer* + `IPW`) gains **`+1.20 p.p.` in `PR-AUC`** ($p = 0.001$) while preserving historical memory on the `2017` anchor slice ($\Delta\text{Log-Loss} = +0.0049 \le 0.0050$).

---

## 6. Running Locally with `uv`

```bash
# 1. Create/load the virtual environment (.venv) and install all required dependencies
uv sync --all-groups

# 2. Launch and run the notebook pre-configured with persisted models (USE_PRETRAINED_MODELS = True)
uv run jupyter lab notebooks/loans_credit_policies.ipynb
```
