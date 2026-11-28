# Stage 7 — Longitudinal Monitoring, Forensic Observability & Continual Training (`v3`)

> **Consolidated Operational Status:** `CHALLENGER_PROMOTED_PROGRESSIVE_ROLLOUT`
> **Audited Initial Champion:** `Orthogonal_Monotonic_GBDT_Ensemble` (`v3.0.0`)
> **Approved Continual Challenger:** `v3.1-CT` (*Replay-Buffered IPW Continual Training*)
> **Audited Monitoring Cohorts:** `2018` (`61,906`), `2019` (`64,764`), and `2020Q1–Q3` (`73,359`)

---

## 1. Executive Summary of Operational Health & Continual Adaptation

Stage 7 evaluated the `v3.0.0` production engine across **`200,029` chronologically sampled applications** originated between `2018-01` and `2020-09`, validated the **Software-First RCA** gate against training-set poisoning, and executed a full **Continual Training (CT)** cycle combining historical *Replay Buffer* memory with **IPW** counterfactual reweighting:

* **Zero *Training-Serving Skew* & Zero Silent Collapse:** Maximum discrepancy $\|\mathbf{x}_{\text{served}} - \mathbf{x}_{\text{recomputed}}\|_\infty = 0.0$ across all three annual monitoring cohorts.
* **Right-Censoring Protection (*Ground Truth Delay*):** While `2018` had `39.79%` matured contracts (`n > 24,600`), `2019` had only `14.49%` and `2020 (Q1–Q3)` had just **`2.91%`** (`97.09%` still open). The system automatically suppressed biased supervised metrics on `2019–2020`, tracked the leading `hardship_flag` proxy (`7.23%` $\to$ `10.97%` $\to$ `6.72%` within early origination months), and dispatched **Active Learning** audit queues (`400` maximum Shannon entropy + `100` stratified random control with logged propensity).
* **Statistical Promotion of `Challenger v3.1-CT`:** Continual training on matured `2018H1` + historical *Replay Buffer* outperformed frozen `Champion v3.0` on `2018H2` (`n = 98,537`) by **$\Delta\text{PR-AUC} = +1.20\text{ p.p.}$** (`95% CI: [+0.91, +1.46] p.p.`, $p = 0.001$) with **zero catastrophic forgetting** on the `2017` anchor slice ($\Delta\text{Log-Loss} = +0.0049 \le 0.0050$).

---

## 2. Five-Layer Asynchronous Observability Architecture (*Observer Pattern*)

1. **Layer 1 — Physical Infrastructure:** Uptime, CPU/RAM (`~315 MB RSS`), HTTP $p50/p95/p99$ latency, QPS throughput, and `4xx/5xx` rates.
2. **Layer 2 — Upstream Data Contracts (`Schema_Serving`):** Type/range checks, *Collider* blocking, hidden sentinel detection (`-999`, `9999999`), and stuck-sensor checks ($\sigma = 0$).
3. **Layer 3 — *Log-and-Wait* Parity:** Zero-blocking asynchronous JSONL / SQL logging (`predictions_log_and_wait`) recording `request_key`, `raw_inputs`, calibrated scores, and `propensity_score_p`.
4. **Layer 4 — Predictive Semantics & Margin Density (`MD3`):** Tracking `[p5, p50, p95]` quantiles of $\widehat{\text{PD}}$, mean Shannon entropy, *Output Policy Guardrails*, and critical boundary density $|\hat{p} - \tau^*| \le 0.03$.
5. **Layer 5 — Matured Supervised Performance & Leading Proxies:** SQL view `vw_matured_cme_cohort` enforcing `CURRENT_TIMESTAMP >= origination_ts + maturity_months`, sequential **ADWIN** detector on Brier residuals, and leading `hardship_flag` surveillance.

---

## 3. Multi-Scale Data, Margin & Concept Drift Audit (`2018–2020Q3`)

| Monitoring Cohort | Sample | Matured Share | Mean Predicted PD | `Hardship` Proxy | `MD3` $|z|$ | `PCA-MMD²` ($p$-value) | *Spot-the-Diff* AUC | Escalated Critical Features (`FDR + SHAP`) | Suppressed Benign Features (*Anti-Fatigue*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`2018`** | `61,906` | `39.79%` | `18.39%` | `7.234%` | `1.149` | `0.02694` (`0.0124`) | `0.8042` | `3` (`int_rate`, `fico_range_low`, `column000`) | `6` suppressed |
| **`2019`** | `64,764` | `14.49%` | `18.38%` | `10.969%` | `0.610` | `0.02511` (`0.0124`) | `0.8015` | `4` (`+ verification_status`) | `7` suppressed |
| **`2020 (Q1–Q3)`** | `73,359` | **`2.91%`** | `17.62%` | **`6.719%`** | `0.531` | **`0.04147`** (`0.0124`) | **`0.8422`** | `4` (`int_rate`, `fico_range_low`, `verification_status`, `column000`) | `7` suppressed |

* **False Discovery Control & Anti-Alert-Fatigue:** Although secondary covariates (`revol_util`, `bc_open_to_buy`, `bc_util`, `initial_list_status`, `application_type`) yielded $p_{\text{FDR-BY}} < 0.05$ at large sample sizes, their low `|SHAP|` share (`< 1.5%`) automatically suppressed false P1 alarms, escalating only high-impact shifts (`int_rate` at `17.68%` SHAP share and `fico_range_low` at `4.25%`).
* **Latent Regime Shift in `2020 (Q1–Q3)`:** RBF-kernel `PCA-MMD²` jumped **`+65.1%`** (`0.02511` $\to$ **`0.04147`**) and *Spot-the-Diff* domain classification reached **`AUC = 0.8422`**, capturing the abrupt credit tightening and borrower mix shift in `2020Q2–Q3`.

---

## 4. *Champion vs. Challenger* Evaluation (`2018H2`) & Anchor Slice Protection

| Model Evaluated on Matured `2018H2` (`n = 98,537`) | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion v3.0` (Frozen in 2017)** | `0.49332` | `0.16123` | `0.04103` | `0.42871` | `0.72076` | `0.32467` |
| **`Challenger v3.1-CT` (`Replay + IPW`)** | **`0.48833`** | **`0.15967`** | **`0.03816`** | **`0.44067`** | **`0.72767`** | **`0.33753`** |
| **Paired Lift (`1,000x` Bootstrap, 95% CI)** | **`[+0.00412, +0.00587]`** | `-0.00156` | `-0.00287` | **`[+0.00905, +0.01463]`** | `+0.00691` | **`+0.01286`** |

* **Anti-Catastrophic-Forgetting Gate (`2017 Anchor Slice`, `n = 25,000`):** `Log-Loss` delta = **`+0.00490 <= 0.00500` (`PASSED`)**.
* **Operational Directive:** `challenger_blessed_for_canary = true` $\implies$ Progressive promotion via *Shadow* $\to$ *Canary* (`10% -> 25% -> 50% -> 100%`) with `v3.0` retained in *hot standby* and [incident_runbook.md](incident_runbook.md) active.
