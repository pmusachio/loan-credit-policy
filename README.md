# Política Autônoma de Crédito, Precificação Causal e Resiliência Pós-COVID

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Managed by uv](https://img.shields.io/badge/uv-locked%20environment-DE5FE9)](uv.lock)
[![Cookiecutter DS](https://img.shields.io/badge/Structure-Cookiecutter%20Data%20Science-1f4e78)](Makefile)
[![CI Status](https://img.shields.io/badge/MLOps-FastAPI%20%7C%20Docker%20%7C%20Prometheus-1b9e77)](deploy/)

Motor autônomo de **concessão de crédito pessoal sem garantia, precificação baseada em risco (*Risk-Based Pricing*) e monitoramento pós-COVID** construído sobre `2,93M` de contratos aceitos e `27,6M` de propostas recusadas do **Lending Club (`2007–2020Q3`)**.

| Carteira Auditada (`OOT 2017`) | Virada de Resultado (`PnL` Realizado) | Autonomia vs. `Grade` Oficial | SLA de Produção & Pós-COVID |
| :---: | :---: | :---: | :---: |
| **`US$ 2,71 Bilhões`**<br>`193.482` contratos selados | **`-US$ 137,97M` $\rightarrow$ `+US$ 24,13M`**<br>`+US$ 162,05M` líquidos após TCO | **`+6,42 p.p.` em `PR-AUC`**<br>Zero uso de `grade` / `sub_grade` | **`p99 = 71,7 ms`** (`skew = 0`)<br>`+1,20 p.p.` no *Challenger CT* |

---

## 1. Problema de Negócio e Objetivo

No crédito sem garantia, um único *default* consome a margem de dezenas de bons pagadores. Nosso objetivo é substituir rankings simples de inadimplência e *scores* legados por uma política **100% autônoma** que precifique a perda esperada em dólares e o efeito causal dos juros sobre o cliente:

```mermaid
flowchart LR
    subgraph Falhas["Por Que Motores Comuns Quebram"]
        F1["Olhar apenas PD"] --> E1["Ignora saldo aberto (EAD) e perda pós-cobrança (LGD)"]
        F2["Subir juros no escuro"] --> E2["Parcela cara induz seleção adversa e mais default"]
        F3["Depender de Grade legado"] --> E3["Caixa-preta vulnerável a choques (COVID-19)"]
    end
    subgraph Solucao["Nossa Solução Autônoma"]
        S1["Estima EL = PD × EAD × LGD"] --> S2["Desconta elasticidade causal (Double ML)"]
        S2 --> S3["Corta cauda inviável (IR_min > 36%) + Adapta sob drift"]
    end
    Falhas ==> Solucao
```

---

## 2. Dados, Isolamento Temporal e Achados Exploratórios

Ingerimos via `kagglehub` + `DuckDB` as bases primárias de **Aceitos (`ethon0426/lending-club-20072020q1`)** e **Recusados (`wordsforthewise/lending-club`)**, aplicando corte cronológico com embargos para impedir vazamento de ciclos econômicos futuros:

```mermaid
flowchart LR
    RAW["Kaggle Bruto: 2,93M Aceitos + 27,6M Recusados"] --> DAG["Higienização Causal: Remove 43 vazamentos pós-originação e bane Grade"]
    DAG --> TR["Treino: 2007–2015Q2 (612k)"]
    TR --> E1["Embargo 1"]
    E1 --> VA["Validação OOT: 2015Q4–2016Q2 (321k)"]
    VA --> CA["Calibração D_cal: 2016H2 (184k)"]
    CA --> E2["Embargo 2"]
    E2 --> TE["Cofre Teste OOT: 2017 (193k | US$ 2,71B)"]
    TE --> MO["Produção & COVID-19: 2018Q1–2020Q3"]
```

### O Que os Dados Revelaram (e Mudou Nossa Engenharia)

![Viés de Seleção e Censura à Direita](reports/figures/fig02_reject_bias_and_censoring.png)

* **Viés severo de seleção:** Propostas recusadas concentram `FICO < 660` e `DTI` extremo $\rightarrow$ treinar só nos aprovados subestima o risco na borda de corte.
* **Armadilha do prazo longo:** Contratos de `60m` dobram o *default* real frente a `36m` (`17,34%` $\rightarrow$ **`35,35%`**) e amortizam mais devagar.
* **Censura à direita (*Right-Censoring*):** Em `2020`, **`97,09%`** da safra ainda estava em aberto (`Current` $\neq$ adimplente).

![Choque Estrutural da Pandemia de COVID-19](reports/figures/fig08_covid19_quarterly_regime_shift.png)

* **Ruptura na COVID-19 (`2020Q2`):** Queda **`> 75%`** nas originações, salto defensivo do `FICO` aprovado para **`715–724`** (*flight-to-quality*) e disparo de moratórias (`hardship_flag`) ocultado pela censura temporal.

---

## 3. Preparação e Modelagem: O Que Cada Modelo Responde

Em vez de um único classificador, combinamos pré-processamento *stateless* com **quatro modelos acoplados** — cada um respondendo a uma pergunta financeira específica:

```mermaid
flowchart TD
    IN["Proposta na Originação (65 variáveis válidas)"] --> PREP["Transform Stateless (86 features | skew = 0 | p99 = 6,8 ms)"]
    REJ["Base de Recusados (27,6M)"] --> IPW["Pesos Contrafactuais IPW (corrige viés de seleção)"]
    IPW -.-> M1

    PREP --> M1["1. Probabilidade de Quebra (PD): CatBoost + LightGBM + XGBoost Monotônicos + Platt"]
    PREP --> M2["2. Perda na Cobrança (LGD): Cascade 2 Estágios (Isotonic × Regressão L1)"]
    PREP --> M3["3. Saldo Exposto (EAD): LightGBM com Perda de Huber"]
    PREP --> M4["4. Elasticidade ao Preço: Double ML Cross-Fitted (θ = +1,12)"]

    M1 & M2 & M3 & M4 --> EL["Perda Esperada Composta: λ(x, r*) = PD × EAD × LGD"]
    EL --> IR["Taxa Mínima de Equilíbrio: IR_min"]
```

| Escolha Avançada | Pergunta que Resolve | Benefício Direto vs. Abordagem Comum |
| :--- | :--- | :--- |
| **Transform *Stateless* + Flags MNAR** | Como evitar divergência entre treino e API? | Mesma função pura no lote e no endpoint (`0,0` de *skew*); trata ausência de atraso como sinal real, não média. |
| **Reject Inference (`IPW` Truncado)** | Como corrigir clientes que nunca foram aprovados? | Repondera a fronteira *subprime* (`[0,79; 7,47]`) sem fabricar rótulos falsos e sem alterar `Val`/`Test`. |
| **Ensemble GBDT Monotônico + Platt** | Qual a `PD` exata em dinheiro (não só ranking)? | Garante `DTI ↑ ⇒ PD ↑` e `FICO ↑ ⇒ PD ↓`, baixa variância OOF e calibração limpa (`ECE = 0,0227`). |
| **Cascade LGD (2 Estágios) + Huber EAD** | Quanto perdemos quando há recuperação zero (`LGD = 100%`)? | Separa chance de recuperar da quantia recuperada (`MedAE = 0,0706`), superando regressão MSE comum. |
| **Double Machine Learning (`DML`)** | Subir os juros aumenta quanto o risco do próprio cliente? | Isola confundidores via ortogonalização de Neyman ($\hat{\theta}_{\text{DML}} = +1{,}1239$), evitando espiral de seleção adversa. |

![Calibração OOT, Importância SHAP e Monotonicidade ALE](reports/figures/fig06_shap_ale_calibration_oot.png)

---

## 4. Do Score à Política de Crédito e Resultado Financeiro

A severidade esperada $\lambda = \widehat{\text{PD}}_{\text{cal}} \times \widehat{\text{EAD}} \times \widehat{\text{LGD}}$ define a taxa mínima que cobre o *hurdle rate* ($h = 2{,}5\%\text{ a.a.}$), o custo operacional ($c = 0{,}20\%$) e a própria perda ajustada causalmente:

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r^*)}{1 - \lambda(\mathbf{x}, r^*)}$$

```mermaid
flowchart TD
    SCORE["Calcula λ e IR_min com ajuste causal de taxa"] --> GATE{"IR_min <= 36% a.a. e PD <= 20% (τ*)?"}
    GATE -- "Sim (49,4%)" --> A2["APROVA (A2): Enquadra Rating A+..E com r* = max(r_pedida, IR_min)"]
    GATE -- "Não" --> TERM{"Era 60m, mas passa em 36m (λ <= 20,81%)?"}
    TERM -- "Sim" --> A3["REESTRUTURA P/ 36m (A3): Salva o negócio com VPL > 0"]
    TERM -- "Não" --> EXP{"Fatia 5% Exploração (A4)?"}
    EXP -- "Sim (5%)" --> A4["APROVA CONTROLE IPW: Registra propensão p/ próximos treinos"]
    EXP -- "Não (95%)" --> A1["RECUSA CAUDA (A1): Bloqueia US$ 386,8M em perdas"]
```

![Fronteira Algébrica de Taxa Mínima Viável](reports/figures/fig01_ir_min_frontier.png)

![Fronteira Eficiente de Lucro Realizado e Escala de Ratings](reports/figures/fig07_efficient_frontier_and_ratings.png)

### Auditoria Cega no Cofre `OOT 2017` (`n = 193.482` contratos | `US$ 2,71B`)

| Modelo / Política | Log-Loss $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | KS $\uparrow$ | Aprovados | Default Carteira | Perdas Evitadas | PnL Líquido Realizado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_1$ — Aprovar 100% (Base)** | `0,5195` | `0,0371` | `0,2108` | `0,0000` | `100,0%` | `21,08%` | `US$ 0` | **`-US$ 137,97M`** |
| **$B_{2a}$ — Regra `FICO × DTI × Prazo`** | `0,4962` | `0,0487` | `0,3317` | `0,2200` | `75,2%` | `16,60%` | `US$ 240,2M` | **`-US$ 26,85M`** |
| **$B_{2b}$ — `Grade` Oficial Lending Club** | `0,4867` | `0,0508` | `0,3410` | `0,2714` | — | — | — | — |
| **$B_{3a}$ — Regressão Logística $\ell_2$** | `0,4660` | `0,0229` | `0,3969` | `0,3155` | — | — | — | — |
| **Student Compacto (*Distillation*)** | `0,4674` | `0,0218` | `0,3991` | `0,3141` | — | — | — | — |
| **Champion + Política `IR_min <= 36%`** | **`0,4624`** | **`0,0227`** | **`0,4052`** | **`0,3217`** | **`49,4%`** | **`10,51%`** | **`US$ 386,8M`** | **`+US$ 24,13M`** |

---

## 5. Produção, Drift na COVID-19 e Retreinamento Contínuo (`2018–2020Q3`)

```mermaid
flowchart LR
    REQ["API FastAPI (p50 = 33,8 ms | p99 = 71,7 ms)"] --> RCA{"Gate Software-First: Contratos e Sensores OK?"}
    RCA -- "Bug / Sentinela" --> FB["Quarentena + Fallback B2a (0 ms downtime | trava treino)"]
    RCA -- "Íntegro" --> DRIFT["Drift sem Fadiga: FDR-BY × SHAP + PCA-MMD²"]
    DRIFT --> MAT{"Safra já maturou?"}
    MAT -- "Não (COVID 2020: 97% aberta)" --> AL["Active Learning: Audita 500 contratos de máxima entropia"]
    MAT -- "Sim (ADWIN acusa erro)" --> CT["Challenger CT: Replay Buffer + IPW (sem esquecer 2017)"]
```

![Deriva Multivariada na Pandemia e Governança Anti-Fadiga](reports/figures/fig09_multivariate_drift_and_shap_filter.png)

![Adaptação Pós-Drift do Challenger CT sem Esquecimento Catastrófico](reports/figures/fig10_continual_training_champion_vs_challenger.png)

* **Zero fadiga de alertas:** `FDR Benjamini-Yekutieli × SHAP` suprime `6` variáveis ruidosas inócuas e foca o time apenas em `int_rate`, `fico_range_low` e `annual_inc`, enquanto `PCA-MMD²` (`+65%`) e *Spot-the-Diff* (`AUC = 0,8422`) capturam a virada da pandemia.
* **Evolução sem esquecimento:** Nas safras maturadas pós-drift (`2018H2`), o **Challenger CT** (*Replay Buffer* + `IPW`) ganha **`+1,20 p.p.` de `PR-AUC`** ($p = 0{,}001$) mantendo memória intacta na âncora de `2017` ($\Delta\text{Log-Loss} = +0{,}0049 \le 0{,}0050$).

---

## 6. Navegação Rápida pelo Repositório

* **Estudo Completo Autocontido:** [notebooks/loans_credit_policies.ipynb](notebooks/loans_credit_policies.ipynb) *(chave `USE_PRETRAINED_MODELS = True` executa em `~2 min` usando [models/](models/), ou `False` para treinar do zero)*.
* **Governança & Operação:** [Model Card](docs/model_card.md) · [Runbook de Incidentes](docs/incident_runbook.md) · [Dicionário de Dados](references/data_dictionary.md) · [Manifestos Auditados](reports/manifests/).

<details>
<summary><strong>Expandir estrutura Cookiecutter Data Science e dossiês das 7 etapas</strong></summary>

```text
├── Makefile                     # Atalhos padronizados via `uv` (sync, lint, test, pipeline, serve, notebook)
├── pyproject.toml / uv.lock     # Ambiente determinístico gerenciado pelo `uv` (Python 3.12)
├── configs/ & contracts/        # Parâmetros econômicos, janelas temporais e schemas declarativos
├── data/                        # Partições cronológicas, recusados e cofre OOT (gitignored)
├── docs/                        # Dossiês técnicos das Etapas 1..7, Model Card e Runbook
├── models/                      # Artefatos treinados persistidos (~9 MB) p/ inferência e execução rápida
├── notebooks/                   # Caderno principal autocontido (experimentos, ablações e análise COVID-19)
├── reports/                     # Figuras exportadas (fig01..fig10) e manifestos JSON auditáveis
├── deploy/                      # Dockerfile uv, docker-compose, K8s HPA/Canary, SQL ANSI e Prometheus
├── loans_credit_policies/       # Pacote Python orientado a objetos (modelagem, FastAPI e monitoramento)
└── tests/                       # Suíte pytest + fixtures de paridade (Golden Dataset)
```

1. [Etapa 1 — Entendimento do Negócio e Equação Econômica](docs/etapa-1-business-understanding.md)
2. [Etapa 2 — Ingestão Primária, Isolamento Temporal e Diagnósticos](docs/etapa-2-data-understanding.md)
3. [Etapa 3 — Preparação Stateless e Reject Inference (IPW)](docs/etapa-3-data-preparation.md)
4. [Etapa 4 — Engenharia de Modelos, Cascade LGD/EAD e Double ML](docs/etapa-4-model-engineering.md)
5. [Etapa 5 — Avaliação Out-of-Time, Fairness e Model Blessing](docs/etapa-5-model-evaluation.md)
6. [Etapa 6 — Implantação Agnóstica, Resiliência e InfraValidator](docs/etapa-6-model-deployment.md)
7. [Etapa 7 — Monitoramento Pós-COVID, Active Learning e Continuous Training](docs/etapa-7-monitoring-and-maintenance.md)

</details>

---

## 7. Como Executar Localmente com `uv`

### 7.1. Sincronizar o Ambiente Virtual (`Python 3.12`)
```bash
uv sync --all-groups
```

### 7.2. Executar Pipeline, Validação de Qualidade e Notebook
```bash
# Reexecuta o pipeline aproveitando os modelos já persistidos em models/ (ou --force-retrain p/ treinar do zero)
uv run credit-policies pipeline

# Valida lint, formatação, tipagem estática, suíte pytest e InfraValidator
make lint
make test
uv run credit-policies validate-infra

# Abre o JupyterLab localmente com o ambiente uv já configurado
uv run jupyter lab notebooks/loans_credit_policies.ipynb
```

### 7.3. Subir a API de Subscrição Localmente ou via Docker Compose
```bash
# Diretamente via uv
make serve

# Ou via container OCI imutável não-root
docker compose -f deploy/docker-compose.yml up --build
```
