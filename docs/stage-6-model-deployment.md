# Stage 6 — Operational Deployment, Production Engineering & Cloud-Agnostic Containers

> **Infrastructure Status (`InfraValidator`):** `INFRA_BLESSED_READY_FOR_PROGRESSIVE_ROLLOUT`
> **Production Microservice:** `loans_credit_policies.serving.app:get_asgi_app` (`0.0.0.0:${PORT:-8080}`)
> **Active Blessed Artifact:** `models/serving_bundle.joblib` (`BLESSED = TRUE` in `reports/manifests/model_blessing.json`)
> **Cloud-Agnostic Deployment Targets:** Multi-Stage OCI Docker (`uv`) + Docker Compose + Kubernetes (Deployment + HPA + Canary) + Prometheus (`deploy/`)

---

## 1. Executive Summary of Deployment & Immutable Lineage

Stage 6 operationalizes the structures validated in the R&D notebook ([loans_credit_policies.ipynb](../notebooks/loans_credit_policies.ipynb)) into an immutable, non-root, pre-warmed **FastAPI/Uvicorn** microservice (*Singleton + Model Warmup*), stress-tested by **`InfraValidator`** and packaged in a **100% cloud-vendor-agnostic** stack:

* **Cryptographic Startup Gate (`startup_verify_and_warmup`):** The service refuses to start (`RuntimeError: DEPLOY_BLOCKED`) if `reports/manifests/model_blessing.json` is missing, records `BLESSED != True`, or exhibits a `SHA-256` mismatch against `models/serving_bundle.joblib`.
* **Declared Downstream Consumers (Zero *Visibility Debt*):**
  1. `origination-api-gateway` (synchronous `POST /v1/underwrite`, `SLO p99 <= 120 ms`).
  2. `credit-committee-backoffice` (*Human-in-the-Loop* review and `60m -> 36m` counterfactual restructuring offers).
  3. `cme-sql-warehouse` (asynchronous consumer of `predictions_log_and_wait` via [log_and_wait_schema.sql](../deploy/observability/log_and_wait_schema.sql)).

---

## 2. Serving Paradigm, Thread Pinning & Latency Budget

* **Online Synchronous Microservice:** Because loan applications arrive on demand with borrower-selected contract parameters (`loan_amnt`, `term`) at origination $t_p$, synchronous online inference avoids unnecessary batch pre-computation.
* **Single-Thread Pinning Against *Thread Thrashing*:** For online micro-batches ($\le 256$ instances), `_predict_raw_pd_from_tree_df` pins `n_thr = 1` across `CatBoost`, `LightGBM`, and `XGBoost`, eliminating OpenMP/TBB synchronization overhead and keeping $p99$ latency comfortably below `120 ms` with `0.0` numerical skew.

---

## 3. HTTP Contracts, Prometheus Metrics, *Smooth Failing* & *Output Guardrails*

* **Exposed Endpoints:**
  * `GET /health/live` & `GET /health/ready`: Native liveness and post-*Warmup* readiness probes.
  * `GET /metrics`: Native **Prometheus** exporter (`credit_policy_requests_total`, `credit_policy_latency_ms`).
  * `POST /v1/underwrite`: Scores `1` to `256` applications, preserves `request_id` (*Keyed Predictions*), and rejects any *Collider* (`grade`, `recoveries`, `loan_status`) or domain violation (`fico_range_high < fico_range_low`) with **`HTTP 400`**.
  * `POST /admin/switch-slot`: Atomic in-memory Blue/Green rollback (`champion` $\leftrightarrow$ `standby_b2`) with **`0.0 ms` downtime**.
* **Active Resilience:** Strict timeout executor (`0.85 × SLO`) + *Output Policy Guardrails* intercepting `NaN`/`Inf`/out-of-range outputs with seamless failover to conservative heuristic `$B_2$`.

---

## 4. Portable Deployment Artifacts (`deploy/`)

* [Dockerfile](../deploy/Dockerfile): Multi-stage image built on `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` (`uv sync --frozen --no-dev`), running as non-root `UID 10001`.
* [docker-compose.yml](../deploy/docker-compose.yml): Local / on-premises orchestration with `healthcheck` and optional Prometheus scraper.
* [deployment-canary.yaml](../deploy/k8s/deployment-canary.yaml): Kubernetes `Deployment`, `Service`, and `HorizontalPodAutoscaler` (`2..20` replicas).
* [log_and_wait_schema.sql](../deploy/observability/log_and_wait_schema.sql) & [prometheus_alerts.yml](../deploy/observability/prometheus_alerts.yml): Right-censoring-safe ANSI/PostgreSQL/DuckDB DDL and P1/P2 alert rules.
