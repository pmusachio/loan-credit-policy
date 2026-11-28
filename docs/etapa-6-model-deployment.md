# Etapa 6 — Implantação Operacional, Engenharia de Produção e Containers Agnósticos

> **Status de Infraestrutura (`InfraValidator`):** `INFRA_BLESSED_READY_FOR_PROGRESSIVE_ROLLOUT`
> **Microsserviço Produtivo:** `loans_credit_policies.serving.app:get_asgi_app` (`0.0.0.0:${PORT:-8080}`)
> **Artefato Homologado Ativo:** `models/serving_bundle.joblib` (`BLESSED = TRUE` em `reports/manifests/model_blessing.json`)
> **Alvo de Implantação Agnóstico:** OCI Docker Multi-Stage (`uv`) + Docker Compose + Kubernetes (Deployment + HPA + Canary) + Prometheus (`deploy/`)

---

## 1. Sumário Executivo de Implantação e Linhagem Imutável

A Etapa 6 traduz as estruturas homologadas no caderno de P&D (`notebooks/loans_credit_policies.ipynb`) em um microsserviço **FastAPI/Uvicorn** orientado a objetos, imutável, não-root e pré-aquecido (*Singleton + Model Warmup*), validado por bateria de estresse no **`InfraValidator`** e empacotado de forma **100% agnóstica de provedor de nuvem**:

* **Portão Criptográfico de Inicialização (`startup_verify_and_warmup`):** O serviço recusa iniciar (`RuntimeError: DEPLOY_BLOCKED`) caso `reports/manifests/model_blessing.json` esteja ausente, registre `BLESSED != True` ou o checksum `SHA-256` calculado sobre `models/serving_bundle.joblib` divirja do manifesto assinado.
* **Consumidores *Downstream* Declarados (Zero *Visibility Debt*):**
  1. `origination-api-gateway` (chamadas síncronas `POST /v1/underwrite`, `SLO p99 <= 120 ms`).
  2. `credit-committee-backoffice` (revisão *Human-in-the-Loop* e ofertas contrafactuais `60m -> 36m`).
  3. `cme-sql-warehouse` (consumidor assíncrono dos logs `predictions_log_and_wait` via `deploy/observability/log_and_wait_schema.sql`).

---

## 2. Paradigma de *Serving*, Fixação de Threads e Orçamento de Latência

* **Online Synchronous Microservice:** Como propostas chegam sob demanda com parâmetros contratuais escolhidos no instante $t_p$ (`loan_amnt`, `term`) e fração ativa diária $f_{\text{ativa}} \ll 1\%$, o paradigma síncrono evita desperdício computacional em lote ($C_{\text{batch}} \gg C_{\text{online}}$).
* **Fixação de Threads Online contra *Thread Thrashing*:** Em cargas online ($\le 256$ instâncias), `_predict_raw_pd_from_tree_df` fixa `n_thr = 1` em `CatBoost`, `LightGBM` e `XGBoost`, eliminando barreiras de sincronização OpenMP/TBB e mantendo a latência $p99$ folgadamente abaixo de `120 ms` com paridade `0,0`.

---

## 3. Contratos HTTP, Métricas Prometheus, *Smooth Failing* e *Output Guardrails*

* **Endpoints Expostos:**
  * `GET /health/live` & `GET /health/ready`: Sondas nativas de vivacidade e prontidão pós-*Model Warmup*.
  * `GET /metrics`: Exportador nativo **Prometheus** (`credit_policy_requests_total`, `credit_policy_latency_ms`).
  * `POST /v1/underwrite`: Aceita lotes de `1` a `256` propostas, preserva `request_id` (*Keyed Predictions*) e rejeita com **`HTTP 400`** qualquer *Collider* (`grade`, `recoveries`, `loan_status`) ou violação de domínio (`fico_range_high < fico_range_low`).
  * `POST /admin/switch-slot`: *Rollback* Blue/Green atômico em memória (`champion` $\leftrightarrow$ `standby_b2`) com **`0,0 ms` de *downtime***.
* **Resiliência Ativa:** Executor com *timeout* estrito (`0,85 × SLO`) + *Output Policy Guardrails* interceptando `NaN`/`Inf`/limites fora de $[0, 1]$ com comutação transparente para a heurística conservadora `$B_2$`.

---

## 4. Artefatos Portáveis de Implantação (`deploy/`)

* [Dockerfile](file:///Users/pmusachio/Repos/99-loans-credit-policies/deploy/Dockerfile): Imagem *multi-stage* construída com `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` (`uv sync --frozen --no-dev`), usuário não-root `UID 10001`.
* [docker-compose.yml](file:///Users/pmusachio/Repos/99-loans-credit-policies/deploy/docker-compose.yml): Orquestração local / *on-premises* com `healthcheck` e *scraper* Prometheus opcional.
* [deployment-canary.yaml](file:///Users/pmusachio/Repos/99-loans-credit-policies/deploy/k8s/deployment-canary.yaml): Manifesto Kubernetes padrão (`Deployment`, `Service` e `HorizontalPodAutoscaler` `2..20` réplicas).
* [log_and_wait_schema.sql](file:///Users/pmusachio/Repos/99-loans-credit-policies/deploy/observability/log_and_wait_schema.sql) & [prometheus_alerts.yml](file:///Users/pmusachio/Repos/99-loans-credit-policies/deploy/observability/prometheus_alerts.yml): DDL SQL ANSI/PostgreSQL/DuckDB imune à censura à direita e regras de alerta P1/P2.

---

## 5. Checklist Eliminatório de Qualidade (`QA-01` a `QA-08`)

Todos os itens (`QA-01` a `QA-08`) encontram-se **`APROVADOS`** em `reports/manifests/stage6_deployment_infravalidation.json` (`golden_dataset_api_max_skew = 0,0`, `0` erros `5xx`, `HTTP 400` verificado, `/metrics` ativo e *rollback* em `0,0 ms`).
