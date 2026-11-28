# Etapa 1: Business Understanding — Subscrição Autônoma e Precificação Causal Baseada em Risco (`v3`)

## 1. Sumário Executivo e Veredito de Viabilidade (`GO`)

* **Diretiva Executiva:** **`GO`** (Aprovado na Triagem de Viabilidade de ML e Modelagem Econômica).
* **Síntese do Problema:** Na concessão de crédito pessoal não colateralizado (*Lending Club*, 2007–2020Q3), classificar binariamente quem atrasará sem calibrar probabilidades e severidades destrói valor econômico: aprovar contratos subprecificados em prazos longos (`60 meses`) gera retorno líquido negativo mesmo sob taxas nominais altas, enquanto recusar indiscriminadamente tomadores de risco intermediário re-precificáveis sacrifica margem líquida.
* **Resultado da Triagem Não-ML (`Triagem_Viabilidade_ML`):** Regras determinísticas estáticas (cortes fixos em `FICO` e `DTI`) falham porque o risco conjunto $\lambda(\mathbf{x}, r) = \text{PD}(\mathbf{x}, r) \cdot \text{EAD}_{\text{ratio}}(\mathbf{x}, r) \cdot \text{LGD}_{\text{ratio}}(\mathbf{x})$ exibe fortes interações não-lineares entre alavancagem rotativa, tempo de histórico bancário, finalidade, prazo contratual e sensibilidade causal à própria taxa de juros ofertada. Com retorno incremental líquido estimado superior a **US\$ 18,4M/ano** na carteira de referência frente a um **TCO anual de US\$ 54.000** (Container OCI + SQL Warehouse + pipeline de Continuous Training), o projeto supera o piso econômico em mais de $300\times$.

---

## 2. Mapeamento Decisório Reverso e Decomposição Analítica de Métricas

### 2.1. Cadeia Fechada $\text{Incerteza} \to \text{Predição} \to \text{Alavanca } A(\mathbf{x}) \to \text{Métrica } M(A(\mathbf{x}))$

1. **Estado Oculto (Incerteza na Originação $t_p$):** Desfecho de inadimplência $Y \in \{0, 1\}$, fração de exposição em aberto no *default* ($\text{EAD}_{\text{ratio}} \in [0, 1]$), severidade líquida pós-recuperação ($\text{LGD}_{\text{ratio}} \in [0, 1]$) e elasticidade causal do risco ao aumento da prestação ($\theta = \partial \text{PD} / \partial r$).
2. **Alavancas Operacionais Autorizadas ($A(\mathbf{x})$):**
   * **$A_1$ (*Underwriting Cutoff*):** Recusa automática imediata quando $\text{IR}_{\min}(\mathbf{x}) > 36\%$ (teto comercial/regulatório) ou acima do orçamento de capital *top-$k$* (`85%` da safra).
   * **$A_2$ (*Risk-Based Repricing*):** Oferta na taxa ajustada ao risco $r^*(\mathbf{x}) = \max(r_{\text{solicitada}}, \text{IR}_{\min}^{\text{causal}}(\mathbf{x})) \le 36\%$.
   * **$A_3$ (*Term & Credit Cap Restructuring*):** Migração compulsória de propostas de `60m` para `36m` e limitação de tíquete (`50%–85%`) nas faixas de severidade elevada.
   * **$A_4$ (*Exploration Holdout* $\epsilon = 5\%$):** Amostragem aleatória controlada nas fronteiras de corte com registro explícito de propensão $p_t(a \mid \mathbf{x})$ para neutralizar *Reject Bias* futuro via **IPW**.
3. **Auditoria das 4 Propriedades do KPI Principal ($M = \text{PnL Líquido Anualizado / RAROC}$):**
   * *Mensurabilidade:* Contabilidade exata auditável por contrato (`gains - losses - origination_fee`).
   * *Acionabilidade:* Diretamente governado por $A_1, A_2, A_3$.
   * *Relevância:* Mede criação real de caixa acima do custo de capital (*hurdle rate* $h = 2{,}5\%\text{ a.a.}$).
   * *Tempestividade:* Como o rótulo definitivo possui $\Delta t_{\text{label}} \in \{36, 60\}\text{ meses}$, acoplam-se *Proxy / Leading Metrics* de ciclo curto (acionamento de `hardship_flag` e inadimplência precoce em 90 dias) para vigilância contínua.

### 2.2. Decomposição Algébrica *Shift-Share* (*Mix-Rate*)
Para impedir que variações na composição de prazos (`36m` vs. `60m`) ou canais mascarem deterioração intrínseca do modelo (Paradoxo de Simpson), toda variação agregada $\Delta \bar{M}$ entre coortes é fatorada exatamente em:

$$\Delta \bar{M} = \underbrace{\sum_{s} w_{s,0}\,\Delta m_s}_{\text{Efeito Taxa (Intrínseco)}} + \underbrace{\sum_{s} m_{s,0}\,\Delta w_s}_{\text{Efeito Mix (Composição)}} + \underbrace{\sum_{s} \Delta w_s\,\Delta m_s}_{\text{Interação}}$$

---

## 3. Modelagem Causal Ex-Ante e Grafo Acíclico Direcionado (DAG)

```mermaid
flowchart LR
    C["Confounders C<br/>(Bureau, FICO, Renda, DTI, Prazo)"] --> D["Tratamento D<br/>(int_rate ofertada & installment)"]
    C --> Y["Desfecho Y<br/>(Default, EAD, LGD)"]
    G["Scorecard Legado<br/>(grade / sub_grade)"] --> D
    C --> G
    D -->|"Efeito Causal theta<br/>(Choque de Parcela / Seleção Adversa)"| Y
    Y --> M["Bad Controls Pós-Concessão<br/>(recoveries, total_pymnt, last_fico)"]
    D --> K["Collider Pós-Evento<br/>(hardship_flag, debt_settlement_flag)"]
    Y --> K
```

| Classe Causal (Critério *Back-Door*) | Variáveis Mapeadas | Regra Determinística na `v3` |
| :--- | :--- | :--- |
| **Confounders Obrigatórios ($C$)** | `fico_range_low/high`, `dti`, `annual_inc`, `revol_util`, `revol_bal`, `term`, `loan_amnt`, `emp_length`, `home_ownership`, `purpose`, `mort_acc`, `bc_util`, `inq_last_6mths`, `earliest_cr_line`, `tot_cur_bal` (32 variáveis) | **Coleta e Controle Obrigatórios** em $\mathbf{X}$ e na ortogonalização *Double ML* |
| **Política Legada Externa** | `grade`, `sub_grade` | **Removidas da matriz preditora $\mathbf{X}$** do motor autônomo `v3` (retidas apenas para o *Benchmark* $B_2$), garantindo autonomia de subscrição |
| **Colliders ($D \to K \leftarrow Y$) & Bad Controls ($Y \to M$)** | `loan_status`, `total_pymnt*`, `out_prncp*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `last_fico_*`, `debt_settlement_flag*`, `hardship_*`, `settlement_*` (44 colunas) | **Banimento Absoluto** na fronteira de preparação (prevenção de *Quasi-Complete Separation*) |
| **Viés de Seleção (*Reject Bias*)** | Observação histórica de `Y` restrita a contratos aprovados pela Lending Club | **Mitigação via Reject Inference (IPW):** modelagem de propensão de aceitação cruzando aceitos (`ethon0426`) vs. recusados (`wordsforthewise`) + fatia exploratória $\epsilon = 5\%$ em produção |

---

## 4. Business Case, Framework de Valor Esperado e *Unit Economics*

Ancorando o estado basal neutro em **Recusar o Contrato ($\text{Payoff} = \text{US\$ } 0{,}00$, logo $b_{TP} = 0$ e $c_{FP} = 0$)**, elimina-se 100% do risco de dupla contagem contábil:

$$\mathbb{E}[\text{Lucro Líquido}(\mathbf{x}, r)] = r \cdot L - \underbrace{\text{PD}_{\text{cal}}(\mathbf{x}, r)\cdot \widehat{\text{EAD}}_{\text{ratio}}(\mathbf{x}, r)\cdot \widehat{\text{LGD}}_{\text{ratio}}(\mathbf{x})}_{\lambda(\mathbf{x}, r)} \cdot L(1 + r) - c \cdot L$$

Impondo retorno anualizado mínimo $\frac{\mathbb{E}[\text{Lucro Líquido}(\mathbf{x}, r)]}{L \cdot T} \ge h$ (com $h = 2{,}5\%\text{ a.a.}$, $c = 0{,}20\%$ e teto comercial $r_{\text{cap}} = 36\%$):

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r)}{1 - \lambda(\mathbf{x}, r)} \qquad \Big| \qquad \lambda_{\max}(T) = \frac{r_{\text{cap}} - h \cdot T - c}{1 + r_{\text{cap}}}$$

* **Piso Livre de Risco ($\lambda = 0$):** `7,70% a.a.` para `36m` ($T=3$) e `12,70% a.a.` para `60m` ($T=5$).
* **Teto Máximo de Perda Esperada Viável ($\lambda_{\max}$ sob cap de `36%`):** `20,81%` do principal em `36m` vs. apenas `17,13%` do principal em `60m` — demonstrando algebricamente por que prazos longos exigem corte de risco mais severo.

---

## 5. Enquadramento Técnico (*Problem Framing*), Janelamento e Design Patterns

* **Unidade de Análise:** Solicitação individual identificada univocamente por `id` (`request_id` em produção).
* **Contrato de Janelamento (*Windowing*):** Ponto de predição $t_p = \text{issue\_d}$; observação $[t_p - O, t_p)$ restrita a dados cadastrais/bureau pré-emissão; horizonte preditivo contratual $P \in \{36\text{m}, 60\text{m}\}$; janelas de treino (`2007-06` a `2015-06`), embargo 1 (`2015Q3`), validação (`2015-10` a `2016-06`), calibração (`2016-07` a `2016-12`), embargo 2 (`2017-01` a `2017-02`) e teste *holdout* OOT lacrado (`2017-03` a `2017-09`, 100% maturado em 36m até `2020-09`), além das safras de monitoramento `2018`, `2019` e `2020Q1–Q3` (COVID-19).
* **Design Patterns Aplicados:**
  1. **Decoupling Objectives:** Separação entre estimadores de $\widehat{\text{PD}}$, $\widehat{\text{EAD}}_{\text{ratio}}$ e $\widehat{\text{LGD}}_{\text{ratio}}$, permitindo recalibrar $h$, $c$ e $r_{\text{cap}}$ em tempo real sem retreino.
  2. **Cascade Pattern (Severidade LGD):** Classificador binário de existência de recuperação pós-*default* acoplado a regressor robusto (*Huber Loss*) de severidade.
  3. **Double Machine Learning (DML):** Estimação causal ortogonalizada de $\hat{\theta} = \partial Y / \partial r$ com *Cross-Fitting*.
  4. **Bridged Schema Pattern:** Isolamento de `D_train_dev` moderno (`pós-2012-08`) para controlar *distribution mismatch* da expansão de atributos de bureau.

---

## 6. Especificação Arquitetural em 5 Perspectivas e *Gating Metrics*

| Dimensão | Métrica / Requisito | Tipo | Limiar Eliminatório (`SLA / SLO`) |
| :--- | :--- | :--- | :--- |
| **Infraestrutura Online** | Latência fim-a-fim $p50$ / $p95$ / $p99$ | *Gating* | $\le 35\text{ ms}$ / $\le 80\text{ ms}$ / $\le 120\text{ ms}$ |
| **Escalabilidade & Pegada** | Vazão / Disco do Artefato / RAM Container | *Gating* | $\ge 50\text{ QPS}$ / $\le 150\text{ MB}$ / $\le 512\text{ MB}$ |
| **Confiabilidade & Paridade** | Disponibilidade / *Zero-Skew* no *Golden Dataset* | *Gating* | $\ge 99{,}99\%$ / $\|\hat{y}_{\text{train}} - \hat{y}_{\text{serve}}\|_\infty \le 10^{-6}$ |
| **Fidelidade Probabilística** | Brier Score / Expected Calibration Error (ECE) | *Gating* | $\text{Brier} \le 0{,}15$ e $\text{ECE} \le 0{,}05$ |
| **Equidade (*Fairness*)** | $\Delta_{EO}$ / $\Delta_{DP}$ / Invariância Sensível ($INV$) | *Gating* | $\Delta_{EO} \le 0{,}10$, $\Delta_{DP} \le 0{,}15$, $INV = 100\%$ |
| **Qualidade & Negócio** | Log-Loss, PR-AUC (AP) e Lucro Líquido Anualizado | *Optimizing* | Superar $B_0\text{–}B_3$ com IC 95% pareado $> 0$ |

* **Topologia de *Serving*:** Microsserviço *stateless* contêinerizado no **Google Container OCI** (`0.0.0.0:$PORT`, REST/JSON tipado com validação `HTTP 400`, carregamento *Singleton* + *Model Warmup*, *Keyed Predictions*, *Smooth Failing* comutando para a heurística $B_2$ em timeout e *Observer Logger* assíncrono gravando em SQL Warehouse *Log-and-Wait*).

---

## 7. Governança, Privacidade, Explicabilidade e *Slicing Specs*

* **LGPD / CCPA / PII:** Supressão imediata na fronteira de `member_id`, `url` e textos livres identificáveis (`desc`), mantendo `id` apenas como chave *pass-through* fora de $\mathbf{X}$.
* **Slicing Specs Obrigatórias:** Estratégicas (`term`, `home_ownership`, `purpose_grouped`) e Equidade/Proteção (`application_type` Individual vs. Joint, `region_macro` derivada de `addr_state`, `income_tier`).
* **Testes Comportamentais:** `MFT` (perfis extremos prime vs. subprime), `INV` (invariância exata a permutações de `request_id` e metadados neutros fora de $\mathbf{X}$) e `DIR` (monotonicidade: maior `dti` ou menor `fico_mean` *ceteris paribus* jamais reduz $\widehat{\text{PD}}$).

---

## 8. Benchmark Heurístico Basal e Plano Experimental Online ($MDE$ & *SUTVA*)

* **Escada de Baselines:** $B_0$ (Aleatório estratificado), $B_1$ (*Zero-Rule* prevalência de `D_train`), $B_2$ (Heurística de Domínio FICO + DTI + Prazo e tabela histórica legada `grade`) e $B_3$ (Regressão Logística $\ell_2$ + `HistGradientBoosting`).
* **Protocolo Experimental Online (*Test in Production*):** Rollout via *Shadow Deployment* $\to$ *Canary* (`5% -> 25% -> 50%`) $\to$ **Experimento Fatorial $2 \times 2$** (`Motor Autônomo v3 vs. Legado` $\times$ `Repricing Ativo vs. Passivo`), alocado por hash determinístico `ABS(MOD(FARM_FINGERPRINT(request_id), 100))` ($P = 0{,}50$).
* **Memória de Cálculo de Poder Amostral ($\alpha = 0{,}05$, $1-\beta = 0{,}80$, $\sigma_{\text{ROI}} = 0{,}14$, $\text{MDE} = 0{,}50\text{ p.p.}$):**
  * Efeito Principal: $N_{\min} = 24.615$ propostas resolvidas ($12.308$ por braço).
  * Interação $2 \times 2$: $N_{\min,\text{2x2}} = 98.460$ propostas ($24.615$ por célula).
  * *SUTVA:* Tomadores PF são independentes entre si; o orçamento de capital é particionado simetricamente entre os braços para eliminar *spillover* de liquidez.

---

## 9. Registro de Riscos e Protótipo *MVP0 / Tracer Bullet*

| Risco Crítico | Impacto | Mitigação Determinística na `v3` |
| :--- | :--- | :--- |
| Censura à direita em safras recentes (`60m`) | Subestimação/distorção da `PD` | Janelas de embargo explícitas e auditoria de maturação contratual |
| *Reject Bias* (apenas aprovados têm $Y$) | Viés de seleção na fronteira subprime | Propensão estimada sobre `rejected_2007_to_2018Q4` + pesos **IPW** truncados |
| Estouro de memória RAM (nó local 8 GB) | *Out-of-Memory* na leitura do CSV bruto | Motor *out-of-core* **DuckDB + PyArrow** limitado a `< 4 GB` |
| Choque macroeconômico abrupto (COVID 2020) | Descalibração de `PD` e salto de *hardship* | Monitores $\text{MD3}$, $\text{MMD}^2$, ADWIN e retreino *Champion vs. Challenger* |

---

## 10. Matriz Eliminatória de Garantia de Qualidade (QA Sign-Off Etapa 1 $\to$ Etapa 2)

| Código | Critério Eliminatório Auditado | Status | Evidência Verificada |
| :--- | :--- | :---: | :--- |
| **QA-01** | Acoplamento fechado $M(A(\mathbf{x}))$ com 4 alavancas concretas | `APROVADO` | Seção 2.1 e `framing.py::run_non_ml_triage` |
| **QA-02** | Unidade de análise `id` e *Windowing* ($t_p, O, P$, embargos) | `APROVADO` | `configs/project_v3.yaml` & Seção 5 |
| **QA-03** | *Unit Economics* sem dupla contagem e $\Delta\text{Benefício} \gg \text{TCO}$ | `APROVADO` | `framing.py::compute_expected_net_profit` + testes unitários |
| **QA-04** | Coerência Loss/Métrica, calibração (`ECE <= 0.05`) e *Decoupling* | `APROVADO` | Seções 5 e 6 |
| **QA-05** | DAG ex-ante com 32 *Confounders* e 44 *Bad Controls/Colliders* banidos | `APROVADO` | Conjuntos disjuntos validados em `test_stage1_business.py` |
| **QA-06** | *Gating Metrics* quantificadas + *Transform Pattern* / *Smooth Failing* | `APROVADO` | Seção 6 e `configs/project_v3.yaml` |
| **QA-07** | Supressão PII, *Slicing Specs*, $\Delta_{EO} \le 0{,}10$ e `MFT/INV/DIR` | `APROVADO` | Seção 7 |
| **QA-08** | Escada $B_0\text{–}B_3$, split temporal c/ embargo e $N_{\min}$ via $MDE$ | `APROVADO` | $N_{\min} = 24.615$ (`compute_sample_size_mde`) |
