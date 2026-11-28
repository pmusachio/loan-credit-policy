# Etapa 7 — Monitoramento Contínuo, Observabilidade Forense e Manutenção Evolutiva (`v3`)

> **Status Operacional Consolidado:** `CHALLENGER_PROMOTED_PROGRESSIVE_ROLLOUT`
> **Champion Inicial Auditado:** `Orthogonal_Monotonic_GBDT_Ensemble_v3` (`v3.0.0`, `SHA-256: 64054a17...`)
> **Challenger Evolutivo Homologado:** `v3.1-CT` (*Replay-Buffered IPW Continual Training*)
> **Janelas Longitudinais Auditadas:** `2018` (`61.906`), `2019` (`64.764`) e `2020Q1–Q3 Choque COVID-19` (`73.359`)

---

## 1. Sumário Executivo de Saúde Operacional, Valor de Negócio e Linhagem Ativa

A Etapa 7 submeteu o motor produtivo `v3.0.0` a uma varredura longitudinal real sobre **`200.029` propostas amostradas cronologicamente** entre `2018-01` e `2020-09` (incluindo o choque macroeconômico pandêmico de `2020Q1–Q3`), validou ativamente o portão **Software-First RCA** contra envenenamento de retreinamento e executou o ciclo completo de **Continuous Training (CT)** com *Replay Buffer* e ponderação inversa de propensão (**IPW**):

* **Zero *Training-Serving Skew* e Zero Colapso Silencioso:** Diferença máxima $\|\mathbf{x}_{\text{served}} - \mathbf{x}_{\text{recomputed}}\|_\infty = 0{,}0$ nas três safras anuais; variância preditiva saudável sem *constant output*.
* **Proteção contra Censura à Direita (*Ground Truth Delay*):** Enquanto `2018` apresentava `39,79%` de contratos resolvidos (`n > 24.600`), `2019` tinha apenas `14,49%` e `2020 COVID` apenas **`2,91%`** (`97,09%` censurados). O sistema suprimiu automaticamente métricas supervisionadas enviesadas em `2019–2020`, rastreou o salto da *Proxy Metric* antecedente `hardship_flag` (`7,23%` $\to$ `10,97%` $\to$ `6,72%` já nos primeiros meses de originação de 2020) e despachou lotes **Active Learning** (`400` máxima entropia + `100` controle aleatório com propensão registrada).
* **Promoção Estatística do `Challenger v3.1-CT`:** O retreinamento contínuo sobre `2018H1` maturado + *Replay Buffer* histórico superou o `Champion v3.0` em `2018H2` (`n = 98.537`) com **$\Delta\text{PR-AUC} = +1{,}20\text{ p.p.}$** (`IC 95%: [+0,91; +1,46] p.p.`, $p = 0{,}001$) e **zero esquecimento catastrófico** na âncora histórica de `2017` ($\Delta\text{LogLoss} = +0{,}0049 \le 0{,}0050$).

---

## 2. Arquitetura de Observabilidade Assíncrona em Cinco Camadas (*Observer Pattern*)

1. **Camada 1 — Infraestrutura Física:** Uptime, CPU/RAM (`~315 MB RSS`), latência HTTP $p50/p95/p99$, vazão QPS e erros `4xx/5xx`.
2. **Camada 2 — Contratos de Dados Upstream (`Schema_Serving`):** Validação de tipos, faixas, ausência de *Colliders*, sentinelas ocultos (`-999`, `9999999`) e sensores travados ($\sigma = 0$).
3. **Camada 3 — Paridade *Log-and-Wait*:** Persistência assíncrona JSONL / SQL Warehouse (`credit_risk_v3.predictions_log_and_wait`) com `request_key`, `raw_inputs`, escores e `propensity_score_p` ($0\text{ ms}$ bloqueantes na rota síncrona).
4. **Camada 4 — Semântica Preditiva & Margem (`MD3`):** Monitoramento dos quantis `[p5, p50, p95]` de $\widehat{\text{PD}}$, entropia média de Shannon, *Output Policy Guardrails* e densidade na banda crítica $|\hat{p} - \tau^*| \le 0{,}03$.
5. **Camada 5 — Desempenho Supervisionado Maturado & *Proxy Metrics*:** View SQL Warehouse `vw_matured_cme_cohort` filtrando estritamente `CURRENT_TIMESTAMP() >= event_timestamp + maturity_months`, detector sequencial **ADWIN** sobre erro de Brier e indicador antecedente `hardship_flag`.

---

## 3. Auditoria Forense de Causa-Raiz (RCA *Software-First*) e Blindagem Anti-*Poisoning*

Seguindo a **Regra Empírica dos 60%–80%** (falhas de engenharia mascaradas de *drift*), o portão `run_software_first_rca_gate()` precede qualquer monitor estatístico ou buffer de CT:

* **Simulação Ativa de Corrupção de Sensor (`dti = -999,0`):**
  * Diagnóstico emitido: `SOFTWARE_OR_DATA_ENGINEERING_FAILURE` (`dti:STUCK_SENSOR_ZERO_VARIANCE`, `dti:HIDDEN_SENTINEL_DETECTED_500`).
  * Ação determinística executada: **`NO_RETRAINING | QUARANTINE_BATCH | ACTIVATE_SMOOTH_FAILING`**, barrando 100% do lote antes da esteira de treinamento contínuo.
* **Safras Reais (`2018`, `2019`, `2020 COVID`):** Aprovadas em integridade física (`INFRA_AND_DATA_CONTRACTS_HEALTHY`), confirmando que os desvios detectados decorrem de evolução macroeconômica genuína.

---

## 4. Dossiê Estatístico Multiescala de *Data, Margin & Concept Drift* (`2018–2020Q3`)

| Safra Longitudinal | Amostra | Maturação Resolvida | PD Predita Média | Proxy `Hardship` | `MD3` $|z|$ | `PCA-MMD²` ($p$-valor) | *Spot-the-Diff* AUC | Features Críticas (`FDR + SHAP`) | Features Benignas Suprimidas (*Anti-Fatigue*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2018`** | `61.906` | `39,79%` | `18,39%` | `7,234%` | `1,149` | `0,02694` (`0,0124`) | `0,8042` | `3` (`int_rate`, `fico_range_low`, `column000`) | `6` suprimidas |
| **`2019`** | `64.764` | `14,49%` | `18,38%` | `10,969%` | `0,610` | `0,02511` (`0,0124`) | `0,8015` | `4` (`+ verification_status`) | `7` suprimidas |
| **`2020 COVID`** | `73.359` | **`2,91%`** | `17,62%` | **`6,719%`** | `0,531` | **`0,04147`** (`0,0124`) | **`0,8422`** | `4` (`int_rate`, `fico_range_low`, `verification_status`, `column000`) | `7` suprimidas |

* **Controle de Falsas Descobertas e *Anti-Alert-Fatigue*:** Embora variáveis secundárias (`revol_util`, `bc_open_to_buy`, `bc_util`, `initial_list_status`, `application_type`) apresentassem $p_{\text{FDR-BY}} < 0{,}05$ em amostras grandes, sua baixa participação no `|SHAP|` (`< 1,5%`) suprimiu automaticamente falsos alarmes P1, escalonando apenas desvios com impacto real no KPI (`int_rate` com `17,68%` de SHAP e `fico_range_low` com `4,25%`).
* **Salto Estrutural na Pandemia (`2020 COVID`):** A discrepância máxima de médias em núcleo RBF após `PCA(10)` (`PCA-MMD²`) saltou **`+65,1%`** (`0,02511` $\to$ **`0,04147`**) e o classificador de domínio *Spot-the-Diff* atingiu **`AUC = 0,8422`**, refletindo o aperto súbito de crédito e mudança de perfil dos tomadores na eclosão da COVID-19.

---

## 5. Desempenho Supervisionado Maturado, `ADWIN`, *Mix-Rate* e *Active Learning*

1. **Coorte Maturada `2018` (`39,79%` resolvidos):**
   * Métricas do `Champion v3.0`: `Log-Loss = 0,49972` | `Brier = 0,16344` | `ECE = 0,04818 <= 0,05` | **`PR-AUC = 0,43475`** | `ROC-AUC = 0,71893` | `KS = 0,31757`.
   * **Detector Sequencial `ADWIN` ($\delta = 0{,}01$):** Estável dentro da janela de `2018` (`drift_detected = False`, $|\Delta\mu_{\text{Brier}}| = 0{,}01216 < \epsilon_{\text{cut}}$), indicando mudança gradual tratável por *Continuous Training* programado sem necessidade de *emergency rollback*.
   * **Decomposição *Mix-Rate* (`2017 OOT` $\to$ `2018`):** $\Delta\text{Default} = +2{,}63\text{ p.p.} = +1{,}82\text{ p.p. (Efeito Taxa)} + 0{,}97\text{ p.p. (Efeito Mix)} - 0{,}15\text{ p.p. (Interação)}$ $\implies$ **Paradoxo de Simpson ausente (`False`)**.
2. **Coortes Censuradas (`2019` e `2020 COVID`) — *Human-in-the-Loop Active Learning*:**
   * Métricas supervisionadas bloqueadas contra viés de censura à direita (`SUPPRESSED_RIGHT_CENSORED_COHORT_GROUND_TRUTH_DELAY`).
   * Despacho automático de `B = 500` contratos para auditoria rápida de crédito: `400` por **amostragem de incerteza** (entropia média `0,69304`, máxima incerteza binária na fronteira) + `100` por **controle aleatório estratificado** com propensão `p = 0,001371` persistida para reponderação imparcial.

---

## 6. Mitigação Contrafactual de *Feedback Loops* e Esteira de *Continuous Training (CT)*

* **Prevenção de *Degenerate Feedback Loops*:** Em produção, `5%` das requisições (`_deterministic_exploration_flag` via `blake2b` 64-bits) recebem marcação exploratória determinística com propensão exata $p_t(a \mid \mathbf{x}) \in \{0{,}05;\; 0{,}95\}$, alimentando o estimador **IPW truncado** ($w_i \le 10{,}0$).
* **Arquitetura de Retreinamento (`v3.1-CT`):**
  * Dados combinados (`n = 107.635`): `2018H1` estritamente maturado + **Replay Buffer Histórico** (`D_train_dev_modern`, `29.098` contratos) ponderados por `ipw_ct`.
  * Taxa de aprendizado atenuada (`learning_rate = 0,03`), restrições monotônicas preservadas e recalibração isotônica sobre fatia temporal isolada (`20.000` contratos finais de `2018H1`), seguida de mistura progressiva `50% Champion + 50% Continual Specialist`.

---

## 7. Homologação *Champion vs. Challenger* (`2018H2`) e Proteção de *Anchor Slice*

| Modelo Avaliado em `2018H2` Maturado (`n = 98.537`) | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion v3.0` (Congelado em 2017)** | `0,49332` | `0,16123` | `0,04103` | `0,42871` | `0,72076` | `0,32467` |
| **`Challenger v3.1-CT` (`Replay + IPW`)** | **`0,48833`** | **`0,15967`** | **`0,03816`** | **`0,44067`** | **`0,72767`** | **`0,33753`** |
| **Ganho Pareado (*Bootstrap* `1.000x`, IC 95%)** | **`[+0,00412; +0,00587]`** | `-0,00156` | `-0,00287` | **`[+0,00905; +0,01463]`** | `+0,00691` | **`+0,01286`** |

* **Teste Eliminatório contra *Catastrophic Forgetting* (`Anchor Slice 2017`, `n = 25.000`):** Variação de `Log-Loss` = **`+0,00490 <= 0,00500` (`APROVADO`)**.
* **Auditoria Anti-SRM na Alocação Hash 50/50 Online:** $\chi^2_{\text{SRM}} = 1{,}47316 \ll 10{,}828$ ($p > 0{,}22$, ausência confirmada de viés de roteamento).
* **Diretiva Operacional:** `challenger_blessed_for_canary = true` $\implies$ Promoção progressiva via *Shadow* $\to$ *Canary* (`10% -> 25% -> 50% -> 100%`) com `v3.0` mantido em *hot standby* e [incident_runbook.md](file:///Users/pmusachio/Repos/99-loans-credit-policies/docs/crisp/incident_runbook.md) ativo.

---

## 8. Governança de Dívida Técnica e Checklist Eliminatório (`QA-01` a `QA-10`)

* **Higiene contra *Visibility Debt* e *Pipeline Jungles*:** Consumidores restritos à rota autenticada versionada `/v1/underwrite`; artefatos experimentais legados (`v1`/`v2`) isolados fora do controle de versão produtivo.

| ID QA | Critério Eliminatório | Evidência Verificada em `stage7_monitoring_and_ct_manifest.json` | Status |
| :--- | :--- | :--- | :---: |
| **QA-01** | Cumprimento de SLAs e Telemetria Assíncrona *Observer* | JSONL / SQL Warehouse `Log-and-Wait` com `0 ms` bloqueantes e propensão $p_t$ | `APROVADO` |
| **QA-02** | Integridade `Schema_Serving` e Paridade *Zero-Skew* | `online_offline_feature_skew = 0,0` em todas as safras `2018–2020` | `APROVADO` |
| **QA-03** | Estabilidade de Predições, *Guardrails* e `MD3` | Zero colapso constante; `MD3 |z| <= 1,15 < 3,0`; *Guardrails* ativos | `APROVADO` |
| **QA-04** | Bateria de *Drift* (`KS`, `CvM`, `JSD`, `PCA-MMD²`) + `FDR` + `SHAP` | `6–7` features ruidosas suprimidas; `PCA-MMD²` e `Spot-the-Diff` ativos | `APROVADO` |
| **QA-05** | Triagem Forense `RCA` antes de Retreinamento | Lote corrompido `dti = -999` bloqueado (`NO_RETRAINING`) | `APROVADO` |
| **QA-06** | Maturação estrita, *Active Learning* e ponderação `IPW` | `2019/2020` censurados suprimidos; fila `500` itens (`80/20`) + `IPW` | `APROVADO` |
| **QA-07** | Isolamento temporal e prevenção de *Catastrophic Forgetting* | *Replay Buffer* ativo; âncora `2017` com $\Delta\text{LogLoss} = 0{,}0049 \le 0{,}005$ | `APROVADO` |
| **QA-08** | Homologação *Champion vs Challenger* + *Mix-Rate* | `v3.1-CT` vence `v3.0` (`p = 0,001`, `+1,20 p.p.` `PR-AUC`); Simpson `False` | `APROVADO` |
| **QA-09** | Entrega Progressiva, Anti-SRM e *Rollback* Zero-Downtime | $\chi^2_{\text{SRM}} = 1{,}47 < 10{,}83$; *rollback* atômico validado (`0,0 ms`) | `APROVADO` |
| **QA-10** | Linhagem Imutável, *Model Card* e *Runbook* Operacional | Manifestos `SHA-256`, [model_card.md](file:///Users/pmusachio/Repos/99-loans-credit-policies/docs/crisp/model_card.md) e [incident_runbook.md](file:///Users/pmusachio/Repos/99-loans-credit-policies/docs/crisp/incident_runbook.md) vigentes | `APROVADO` |
