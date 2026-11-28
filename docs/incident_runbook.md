# Operational Incident Response Runbook (`loans-credit-policies`)

## 1. Certified Operational Envelope (`SLAs / SLOs`)

* **Containerized Service:** `credit-policies-api` (`0.0.0.0:$PORT`, default port `8080`, non-root user `appuser`).
* **Gating SLOs:** Availability $\ge 99.99\%$, Latency $p99 \le 120\text{ ms}$, `5xx` error rate $= 0\%$, RSS memory $\le 512\text{ MB}$.
* **Built-In Deterministic Fallback (*Smooth Failing*):** Conservative heuristic `$B_2$` (`FICO × DTI × Term`) switchable in `< 1 ms` with zero dropped connections.

---

## 2. Triage & Immediate Action Matrix (P1 vs. P2)

| Alert | Trigger Condition | Automated System Action | On-Call SRE / MLOps Procedure |
| :--- | :--- | :--- | :--- |
| **P1 — SLO Breach / 5xx / Timeout** | `L_p99 > 120 ms` for `5 min` or `HTTP 5xx > 0.5%` | `ThreadPoolExecutor` triggers *Smooth Failing* serving `$B_2$` | Execute atomic rollback via in-memory slot or K8s/Docker orchestrator (Section 3) |
| **P1 — Semantic Guardrail Violation** | `pd_calibrated` $\notin [0,1]$, `NaN`/`Inf`, or recommended rate $> 36\%$ | Instant interception + fallback to `$B_2$` (`guardrail_intercepted=true`) | Audit `predictions_log_and_wait` and roll back canary image |
| **P1 — Schema Skew / Stuck Sensor** | Hidden sentinels (`-999`), `%NaN > 55%`, or zero variance | `run_software_first_rca_gate` blocks CT ingestion (**DO NOT retrain!**) | Quarantine batch in staging table and page upstream data engineering |
| **P2 — Margin Density (`MD3`) / `MMD²` Drift** | $|z_{\text{MD3}}| > 3.0$ or elevated `PCA-MMD²` | Prioritizes *Active Learning* dispatch (`80%` uncertainty + `20%` control) | Audit `FDR + SHAP`; if genuine macroeconomic regime shift is confirmed, trigger CT |

---

## 3. Deterministic Zero-Downtime Rollback Commands

### A. Instant In-Memory Slot Switch (`0.0 ms` downtime, no container restart)
```bash
curl -X POST "http://localhost:8080/admin/switch-slot?target_slot=standby_b2"
```

### B. Kubernetes Deployment Rollback (`RollingUpdate` with zero dropped connections)
```bash
kubectl rollout undo deployment/credit-policies-champion
kubectl rollout status deployment/credit-policies-champion
```
