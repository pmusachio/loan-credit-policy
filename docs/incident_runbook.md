# Runbook Operacional de Resposta a Incidentes (`loans-credit-policies`)

## 1. Envelope Operacional Homologado (`SLAs / SLOs`)

* **Serviço Containerizado:** `credit-policies-api` (`0.0.0.0:$PORT`, porta padrão `8080`, usuário não-root `appuser`).
* **SLOs Eliminatórios:** Disponibilidade $\ge 99{,}99\%$, Latência $p99 \le 120\text{ ms}$, Taxa de erro `5xx` $= 0\%$, Memória RSS $\le 512\text{ MB}$.
* **Fallback Determinístico Integrado (*Smooth Failing*):** Heurística conservadora `$B_2$` (`FICO × DTI × Prazo`) comutável em `< 1 ms` sem queda de conexões.

---

## 2. Matriz de Triagem e Ação Imediata (P1 vs. P2)

| Alerta | Condição de Disparo | Ação Automática do Sistema | Procedimento do Plantonista (SRE / MLOps) |
| :--- | :--- | :--- | :--- |
| **P1 — Estouro de SLO / 5xx / Timeout** | `L_p99 > 120 ms` por `5 min` ou `HTTP 5xx > 0,5%` | `ThreadPoolExecutor` aciona *Smooth Failing* servindo `$B_2$` | Executar *Rollback* atômico via slot ou orquestrador K8s/Docker (Seção 3) |
| **P1 — Violação Semântica (*Guardrail*)** | `pd_calibrated` $\notin [0,1]$, `NaN`/`Inf` ou taxa recomendada $> 36\%$ | Interceptação instantânea + substituição por `$B_2$` (`guardrail_intercepted=true`) | Auditar `predictions_log_and_wait` e reverter imagem canária |
| **P1 — *Schema Skew* / Sensor Travado** | Sentinelas `-999`, `%NaN > 55%` ou variância nula | `run_software_first_rca_gate` bloqueia ingestão de CT (**PROIBIDO retreinar!**) | Quarentenar lote na tabela de ingestão e acionar engenharia *upstream* |
| **P2 — *Margin Density Drift* (`MD3`) / `MMD²`** | $|z_{\text{MD3}}| > 3,0$ ou `PCA-MMD²` elevado | Prioriza despacho da fila *Active Learning* (`80%` incerteza + `20%` controle) | Auditar `FDR + SHAP`; se quebra macroeconômica real (ex.: COVID-19), disparar CT |

---

## 3. Comandos Determinísticos de *Rollback* Zero-Downtime

### A. Chaveamento Instantâneo em Memória (`0,0 ms` de *downtime*, sem reiniciar contêiner)
```bash
curl -X POST "http://localhost:8080/admin/switch-slot?target_slot=standby_b2"
```

### B. Reversão de Revisão no Kubernetes (`RollingUpdate` sem queda de conexões)
```bash
kubectl rollout undo deployment/credit-policies-champion
kubectl rollout status deployment/credit-policies-champion
```
