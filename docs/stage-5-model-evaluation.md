# Stage 5 — Out-of-Time Model Evaluation & Formal Model Blessing (`v3`)

> **OFFICIAL HOMOLOGATION VERDICT:** `MODEL BLESSING: BLESSED = TRUE (APPROVED)`
> **Approved Candidate ($M_{\text{cand}}$):** `Orthogonal_Monotonic_GBDT_Ensemble` (`v3.0.0`)
> **Sealed Holdout Checksum (`D_test_oot`):** `9b918363bcc25c983b72b34cbe84cf5ff63c23cb05a77394c858f900543698d7`

---

## 1. Executive Summary & Formal Blessing Directive

Following strict CRISP-ML(Q) governance, the sealed *Out-of-Time* holdout **`D_test_oot` (`193,482` matured contracts originated between `2017-03` and `2017-09`, nominal volume `US$ 2.70B`)** had its `SHA-256` checksum verified and was unlocked for **a single immutable inference pass** with zero retroactive tuning of hyperparameters, features, or cutoff ($\tau^* = 0.2000$).

* **Unambiguous Statistical Superiority:** Beat every baseline ($B_0$, $B_1$, $B_{2a}$, $B_{3a}$, $B_{3b}$) with strictly positive 95% paired bootstrap confidence intervals ($B = 1,000$, $p_{\text{FDR-BY}} = 0.00228$), and outperformed Lending Club's proprietary `grade` scorecard ($B_{2b}$) by **`+6.42 p.p.` in `PR-AUC`** without ever receiving `grade` or `sub_grade` as input.
* **Realized Financial Turnaround:** While approving 100% of the 2017 cohort lost **`-US$ 137.97M`**, heuristic $B_{2a}$ lost **`-US$ 26.85M`**, and legacy `Grade` lost **`-US$ 7.01M`**, our risk-based credit policy cut portfolio default in half (`21.08%` $\to$ **`10.51%`**), avoided **`US$ 386.81M`** in gross principal losses, and delivered **`+US$ 24.13M` in realized net profit** (**`+US$ 162.05M` net incremental lift** after deducting `US$ 54k` annual TCO).

---

## 2. Global Benchmark on `D_test_oot` & Paired Bootstrap ($B = 1,000$)

| Evaluated Model on `D_test_oot` (`n = 193,482`) | Log-Loss $\downarrow$ | Brier $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ | $\Delta\text{PR-AUC}$ (`v3` - Ref) 95% CI | $p_{\text{FDR-BY}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_0$ — Uniform Random** | `0.96419` | `0.33040` | `0.33061` | `0.21049` | `0.49879` | `0.00355` | `[+0.18463, +0.20375]` | `0.00228` |
| **$B_1$ — Zero-Rule Prior** | `0.51953` | `0.16773` | `0.03705` | `0.21078` | `0.50000` | `0.00000` | `[+0.18503, +0.20321]` | `0.00228` |
| **$B_{2a}$ — Heuristic (`FICO × DTI × Term`)** | `0.49615` | `0.15988` | `0.04872` | `0.33166` | `0.65833` | `0.22000` | `[+0.06549, +0.08117]` | `0.00228` |
| **$B_{2b}$ — External `Grade` Scorecard** *(Ref)* | `0.48667` | `0.15731` | `0.05080` | `0.34097` | `0.68565` | `0.27139` | `[+0.05846, +0.07002]` | `0.00100` |
| **$B_{3a}$ — $\ell_2$ Logistic Regression** | `0.46595` | `0.15013` | `0.02290` | `0.39687` | `0.71745` | `0.31554` | `[+0.00498, +0.01140]` | `0.00228` |
| **$B_{3b}$ — `HistGradientBoosting`** | `0.46689` | `0.15045` | `0.02276` | `0.39247` | `0.71491` | `0.31027` | `[+0.00907, +0.01633]` | `0.00228` |
| **Compact Distilled Student** | `0.46743` | `0.14968` | `0.02179` | `0.39907` | `0.71867` | `0.31409` | — | — |
| **Champion Ensemble `v3`** | **`0.46241`** | **`0.14900`** | **`0.02266`** | **`0.40522`** | **`0.72328`** | **`0.32167`** | *Champion Reference* | — |

---

## 3. Score-to-Policy Financial Audit (`A–E` Ladder on `D_test_oot`)

| Policy Option on `D_test_oot` (`US$ 2,696.6M` Requested) | % Approved | Volume (`US$ M`) | Portfolio Default | Losses Avoided (`US$ M`) | Realized Net PnL (`US$ M`) | Annualized ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Policy A (`A` only)** | `23.4%` | `590.1` | `6.15%` | — | `+18.07` | `+1.02%` |
| **Policy A–B (`A + B`)** | `41.9%` | `1,033.5` | `9.20%` | — | `+21.09` | `+0.70%` |
| **⭐ Recommended Policy (`IR_min <= 36%` & `PD <= 20%`)** | **`49.4%`** | **`1,163.6`** | **`10.51%`** | **`386.81`** | **`+24.13`** | **`+0.69%`** |
| **Policy A–C (Full `A + B + C` unrepriced)** | `60.8%` | `1,507.7` | `12.42%` | — | `+9.36` | `+0.29%` |
| **Policy A–D (`A + B + C + D`)** | `80.3%` | `2,047.4` | `15.98%` | — | `-28.40` | `-0.24%` |
| **Policy A–E (Approve `100%` Status Quo)** | `100.0%` | `2,696.6` | `21.08%` | `0.00` | `-137.97` | `-1.13%` |
| **Heuristic Cutoff $B_{2a}$ (`FICO × DTI × Term`)** | `75.2%` | `1,864.3` | `16.60%` | `240.17` | `-26.85` | `-0.36%` |
| **Official Lending Club `Grade` Cutoff ($B_{2b}$)** | `70.6%` | `1,695.7` | `15.02%` | `297.15` | `-7.01` | `-0.07%` |

---

## 4. Granular Slicing, Fairness & Behavioral Suite ($MFT, INV, DIR$)

* **Unanimous Slice Superiority (`19/19` segments):** Champion `v3` beat $B_{2a}$ across `36m`, `60m`, `MORTGAGE`, `OWN`, `RENT`, all loan purposes, `Individual` and `Joint App`, all 4 US macro-regions (`Midwest`, `Northeast`, `South`, `West`), and all 3 income tiers (`Low`, `Mid`, `High`).
* **Mix-Rate Decomposition (`D_val` $\to$ `D_test_oot` by term):** $\Delta\text{Default} = +1.196\text{ p.p.} = +1.613\text{ p.p. (Rate)} - 0.441\text{ p.p. (Mix)} + 0.024\text{ p.p. (Interaction)}$ $\implies$ **No Simpson's Paradox (`False`)**.
* **Fairness & Behavioral Checks:** Regional $\Delta_{EO} = 0.0297 \le 0.10$; `MFT = 100%`, `INV = 100%`, `DIR = 99.6%`, `1%` Gaussian noise drop `= 0.0%`; top single-feature `|SHAP|` share `= 17.68% << 90%` (`int_rate`), confirming zero hidden leakage.

**Formal Handoff:** Candidate certified (`BLESSED = TRUE`) and promoted to production containerization and load validation in **Stage 6 — Model Deployment**.
