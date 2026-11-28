# Política Autônoma de Crédito, Precificação Causal e Resiliência Pós-COVID

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Managed by uv](https://img.shields.io/badge/uv-locked%20environment-DE5FE9)](uv.lock)
[![Cookiecutter DS](https://img.shields.io/badge/Structure-Cookiecutter%20Data%20Science-1f4e78)](Makefile)
[![CRISP-ML(Q)](https://img.shields.io/badge/Governance-End--to--End%20ML%20Engineering-1b9e77)](docs/)

Motor ponta a ponta de **subscrição autônoma de crédito pessoal sem garantia (*unsecured lending*), precificação baseada em risco (*Risk-Based Pricing*) e monitoramento adaptativo de *drift*** construído sobre `2.925.492` contratos originados e `27,6 milhões` de propostas recusadas do **Lending Club (`2007–2020Q3`)**.

Auditado em carteira *out-of-time* lacrada de **`US$ 2,71 bilhões`** (`193.482` contratos em `2017`), o sistema substitui regras estáticas e elimina a dependência do *scorecard* proprietário legado (`grade`/`sub_grade`), revertendo um prejuízo histórico de **`-US$ 137,97M`** em **`+US$ 24,13M` de lucro líquido efetivamente realizado** (**`+US$ 162,05M`** de resultado incremental líquido após TCO) e mantendo governança estatística durante a ruptura estrutural da **pandemia de COVID-19 (`2020`)**.

---

## 1. Problema de Negócio e Objetivo Estratégico

Em crédito pessoal sem garantia colateral, a assimetria econômica é severa: enquanto um contrato adimplente rende apenas o *spread* líquido de juros ao longo de `36` ou `60` meses, um único *default* pode destruir até `100%` do principal desembolsado. Na prática, motores tradicionais de crédito falham em três frentes financeiras críticas:

1. **Confundir ordenação de risco com rentabilidade:** Ranquear clientes apenas pela probabilidade de inadimplência (`PD`) ignora quanto saldo ainda restará aberto no momento da quebra (`EAD`) e quanto será recuperado na cobrança (`LGD`). Dois clientes com a mesma `PD` de `18%` em prazos de `36m` vs. `60m` geram perdas financeiras radicalmente distintas.
2. **Ignorar a seleção adversa induzida pelo próprio preço:** Elevar a taxa de juros para compensar o risco encarece a prestação mensal (*Tabela Price*) e **aumenta causalmente** a probabilidade de o tomador inadimplir. Precificar sem descontar essa elasticidade cria espirais de inadimplência na cauda de risco.
3. **Dependência de *scores* legados e vulnerabilidade a choques macroeconômicos:** Apoiar decisões em notas externas ou regras fixas (`FICO × DTI`) acopla o portfólio a caixas-pretas defasadas que colapsam silenciosamente sob mudanças abruptas de regime — como a parada súbita e as moratórias da COVID-19 em `2020`.

**Objetivo:** Desenvolver uma política de subscrição e precificação **100% autônoma** que estime a perda esperada em dólares (`EL = PD × EAD × LGD`), calcule a taxa mínima de equilíbrio econômico (`IR_min`) incorporando a sensibilidade causal do cliente aos juros, corte propostas comercialmente inviáveis acima do teto de `36% a.a.` e opere continuamente sob *drift* severo e atraso de maturação de rótulos.

---

## 2. Dados de Entrada, Isolamento Temporal e Higienização Causal

O projeto ingere diretamente as duas bases primárias oficiais via `kagglehub`, processadas *out-of-core* em `DuckDB`:

* **Contratos Originados (`ethon0426/lending-club-20072020q1`):** `2.925.492` empréstimos concedidos entre `2007Q2` e `2020Q3` (`142` atributos brutos de cadastro, renda, estrutura da operação, histórico de bureau de crédito e fluxos de pagamento).
* **Propostas Recusadas (`wordsforthewise/lending-club`):** `27,6 milhões` de solicitações negadas (`2007–2018Q4`), integradas para mensurar e corrigir o viés de seleção (*Sample Selection Bias*) da carteira aprovada.

### Tratamento Inicial e Governança Anti-Vazamento
* **Expurgo Causal de *Target Leakage* e *Bad Controls*:** Mapeamento via grafo causal (DAG) removendo `43` *colliders* pós-originação (`total_pymnt`, `recoveries`, `collection_recovery_fee`, `out_prncp`, `last_pymnt_d`, `last_fico_range_*`), campos de identificação/texto livre sem governança (`member_id`, `url`, `desc`) e proibindo explicitamente `grade` e `sub_grade` na matriz de atributos preditivos — preservando `grade` exclusivamente fora do modelo como *benchmark* externo ($B_{2b}$).
* **Particionamento Cronológico Estrito (*Split-First*) com Janelas de Embargo:**
  * **Treino (`2007–2015Q2`):** `612.080` contratos maturados + fatia âncora `train_dev_modern` (`20.000`) para diagnóstico de mudança de *schema* vs. variância;
  * **Embargo Temporal 1 (`2015Q3`)** $\rightarrow$ **Validação `OOT` (`2015Q4–2016Q2`):** `320.996` contratos;
  * **Calibração Independente `D_cal` (`2016H2`):** `183.758` contratos dedicados à calibração probabilística e corte ótimo;
  * **Embargo Temporal 2 (`2017Q1`)** $\rightarrow$ **Cofre Lacrado de Teste `D_test_oot` (`2017`):** `193.482` contratos (`US$ 2,71B`);
  * **Monitoramento Longitudinal Pós-Treino (`2018Q1–2020Q3`):** safras trimestrais acompanhando o pré-pandemia e o choque da COVID-19.
  * **Por que essa escolha:** Em contratos de `36` e `60` meses, divisão aleatória (*random K-Fold*) vaza o ciclo macroeconômico futuro para o passado e superestima ganhos financeiros; o corte cronológico com embargos reproduz exatamente a informação disponível no instante da concessão.

---

## 3. Exploração e Principais Achados Empíricos

A investigação exploratória revelou quatro fenômenos estruturais que determinaram toda a arquitetura subsequente:

1. **Censura à Direita (*Right-Censoring*) vs. Inadimplência Real:** Contratos com status `Current` ou `In Grace Period` em safras recentes não são adimplentes confirmados — são observações truncadas no tempo. Nas originações de `2020`, **`97,09%`** da carteira estava censurada à direita; tratar contratos em aberto como `default = 0` fabricaria uma queda ilusória de inadimplência.
2. **Ruptura de *Schema* em Agosto/2012 e Ausência Informativa (MNAR):** Dezenas de variáveis granulares de bureau (`mort_acc`, `bc_util`, `tot_cur_bal`, `mths_since_recent_bc`) passaram a ser coletadas apenas a partir de `2012-08`, enquanto ausências em `mths_since_last_delinq` indicam histórico limpo de atrasos (*Missing Not At Random*), proibindo imputação ingênua pela média.
3. **Viés de Sobrevivência dos Aprovados e Armadilha do Prazo de `60` Meses ([fig02](reports/figures/fig02_reject_bias_and_censoring.png)):** A população recusada apresenta compressão severa de `FICO` e explosão de `DTI` frente aos aceitos. Entre os aprovados, alongar o prazo de `36` para `60` meses duplica a taxa real de *default* em `2017` (**`17,34%` $\rightarrow$ `35,35%`**), além de postergar a amortização do principal.
4. **Anatomia Bimodal da Perda e Choque da COVID-19 ([fig08](reports/figures/fig08_covid19_quarterly_regime_shift.png)):** Entre os inadimplentes, a recuperação de caixa concentra massa pontual em zero (`LGD ≈ 100%`) seguida de cauda assimétrica. Já na janela `2018Q1–2020Q3`, a chegada da pandemia em `2020Q2` provocou queda **`> 75%`** no volume originado, salto defensivo do `FICO` médio aprovado para **`715–724`** (*flight-to-quality*) e disparo de acordos emergenciais (`hardship_flag`), mascarando o estresse de crédito sob a censura temporal.

---

## 4. Preparação de Dados e Escolhas de Engenharia

| Técnica Adotada | O Que Faz | Por Que Foi Escolhida e Benefício Prático |
| :--- | :--- | :--- |
| **Transform Pattern *Stateless* Único** | Converte `65` entradas válidas em `86` variáveis para árvores (`185` no ramo linear): *ratios* de comprometimento (`installment_to_income`, utilização de limite rotativo, maturidade de crédito), `13` *flags* desduplicadas de ausência informativa e *hashing* determinístico (`emp_title`, `zip_3`). | Congela toda a estatística de pré-processamento no treino e aplica a mesma função pura em lote e na API online, garantindo **paridade exata (`skew = 0,0`)** e latência de preparação `p99 = 6,85 ms`. |
| **Reject Inference via *Inverse Probability Weighting* (`IPW`)** ([fig04](reports/figures/fig04_ipw_weights.png)) | Estima a propensão de aprovação $P(\text{Aceito}\mid\mathbf{x}_{\text{comum}})$ sobre aceitos vs. recusados e pondera o treino por pesos inversos estabilizados e truncados (`[0,79; 7,47]`), mantendo `D_val` e `D_test_oot` sem pesos artificiais. | Corrige o otimismo do modelo na borda de recusa sem inventar rótulos falsos (*pseudo-labeling* rígido), calibrando melhor a cauda de risco sem distorcer a auditoria financeira em carteira real. |
| **Fatia Âncora `train_dev_modern`** | Isola `20.000` contratos pós-`2012` do mesmo domínio de treino antes de olhar `D_val`. | Permite decompor matematicamente se a degradação de *Log-Loss* vem de sobreajuste (*variância*), mudança de *schema* pré/pós-`2012` ou *drift* temporal genuíno (`0,3714 → 0,4244 → 0,4484`). |

---

## 5. Modelagem: Qual Pergunta de Negócio Cada Modelo Responde

Em vez de um classificador isolado, a decisão econômica exige responder **quatro perguntas complementares** sobre cada proposta:

### 5.1. *"Qual a probabilidade real de o cliente inadimplir?"* $\rightarrow$ Ensemble GBDT Ortogonal com Restrições Monotônicas + Calibração de Platt
* **Arquitetura:** Combinação *Out-of-Fold Stacking* de três famílias estruturalmente distintas — **CatBoost SymmetricTree** (`peso 0,7852`, árvores oblíquas com estatísticas ordenadas), **LightGBM Monotônico** (`0,1303`, crescimento *leaf-wise* otimizado via Optuna TPE) e **XGBoost Hist Monotônico** (`0,0845`, crescimento *depth-wise* regularizado) — acompanhada de um modelo compacto via **Knowledge Distillation** (`Student LightGBM`) para contingência de ultrabaixa latência.
* **Por que escolhemos (e por que descartamos alternativas pesadas):** Árvores oblíquas e assimétricas erram em regiões diferentes do espaço tabular, reduzindo variância fora da amostra e superando regressão logística $\ell_2$ ($B_{3a}$) e `HistGradientBoosting` ($B_{3b}$). A imposição de **restrições monotônicas nativas** (`DTI ↑ ⇒ PD ↑`, `FICO ↑ ⇒ PD ↓`, `Consultas Recentes ↑ ⇒ PD ↑`) impede inversões econômicas espúrias em faixas raras e assegura explicabilidade direta auditada via **SHAP** e **Accumulated Local Effects (`ALE`)** ([fig06](reports/figures/fig06_shap_ale_calibration_oot.png)). Arquiteturas *foundation* tabulares (`TabPFN` / *stacks* multi-camada `AutoGluon`) foram formalmente descartadas no *gatekeeper* de engenharia por violarem os limites de escala (`612k` linhas), disco (`< 150 MB`) e latência online (`p99 <= 120 ms`).
* **Por que calibrar com Platt Scaling ([fig05](reports/figures/fig05_calibration_and_tau.png)):** Em precificação financeira, *ranking* (`ROC-AUC`) não basta — a probabilidade entra multiplicando dólares. No duelo cego em `D_cal` contra *Isotonic Regression* e *Venn-Abers*, o **Platt Scaling (sigmoide em *log-odds*)** entregou excelente aderência probabilística (`ECE = 0,02266`, `Brier = 0,14900` em `OOT`) preservando continuidade monotônica sem degraus de sobreajuste na cauda.

### 5.2. *"Se quebrar, quanto do principal ainda estará exposto (`EAD`) e quanto será perdido após cobrança (`LGD`)?"* $\rightarrow$ Cascade LGD (2 Estágios) + Huber EAD
* **Arquitetura:** A `LGD` é decomposta em um **Cascade Pattern de 2 estágios** (`Classificador Calibrado P(Recuperação > 0)` $\times$ `Regressor L1 de Magnitude de Recuperação`), enquanto a `EAD` é estimada via **LightGBM com perda de Huber** ($\alpha = 0{,}10$).
* **Por que escolhemos:** Regressores de estágio único com erro quadrático (`MSE`) falham diante do pico massivo em `recuperação = 0` (`LGD = 100%`), puxando todas as previsões para a média e subestimando perdas severas. O modelo em cascata respeita a natureza inflacionada em zero da cobrança, atingindo erro absoluto mediano **`MedAE = 0,0706`** (`MAE = 0,1226`) nos `40.783` inadimplentes reais de `2017`, enquanto a perda de **Huber** protege a `EAD` (`MedAE = 0,1734`) contra pré-pagamentos e amortizações extremas.

### 5.3. *"Se aumentarmos os juros da proposta, quanto o próprio encarecimento da parcela eleva o risco de default?"* $\rightarrow$ Double / Debiased Machine Learning (`DML`)
* **Arquitetura:** Estimação semiparamétrica com **Ortogonalização de Neyman e *Cross-Fitting* em 2 Folds**, isolando os resíduos de `PD` e de `int_rate` frente aos confundidores observáveis de originação.
* **Por que escolhemos:** Na base histórica, clientes mais arriscados recebiam juros maiores; logo, a correlação bruta mistura perfil de risco com efeito causal do preço. O **Double ML** remove não-linearmente o viés de confundimento e identifica a elasticidade causal pura **$\hat{\theta}_{\text{DML}} = +1{,}1239$** (`IC 95% Robusto HC1: [1,0442; 1,2035]`), permitindo recalcular a `PD` endogenamente sempre que a política propõe reprecificar a taxa do contrato.

---

## 6. Do Score à Política de Crédito e Resultados Financeiros (`OOT 2017`)

As saídas acopladas não param em um *score*: elas alimentam diretamente uma equação de viabilidade microeconômica por contrato ([fig01](reports/figures/fig01_ir_min_frontier.png), [fig07](reports/figures/fig07_efficient_frontier_and_ratings.png)).

### Como a Política Decide e Precifica
1. **Perda Esperada Composta ($\lambda$):** Calcula-se a severidade esperada como fração do principal, $\lambda(\mathbf{x}, r) = \widehat{\text{PD}}_{\text{cal}}(\mathbf{x}, r) \times \widehat{\text{EAD}}(\mathbf{x}, r) \times \widehat{\text{LGD}}(\mathbf{x})$.
2. **Taxa Mínima Viável Sem Dupla Contagem ($\text{IR}_{\min}$):** Exige-se cobertura exata do *hurdle rate* institucional ($h = 2{,}5\%\text{ a.a.}$ pelo prazo $T$), do custo operacional de originação ($c = 0{,}20\%$) e da perda esperada ajustada pelo efeito causal $\hat{\theta}_{\text{DML}}$:

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r^*)}{1 - \lambda(\mathbf{x}, r^*)}$$

3. **Quatro Alavancas Executivas (`A1–A4`):**
   * **Bloqueio de Cauda Inviável (`A1`):** Recusa imediata se $\text{IR}_{\min} > 36\%\text{ a.a.}$ (o que impõe teto matemático de perda máxima tolerável $\lambda_{\max} = 20{,}81\%$ em `36m` e $\lambda_{\max} = 17{,}13\%$ em `60m`) ou se $\widehat{\text{PD}}_{\text{cal}} > \tau^*$ (corte econômico ótimo obtido em `D_cal`).
   * **Precificação por Rating Autônomo (`A2`):** Enquadramento em faixas `A+` a `E` com taxa recomendada $r^* = \max(r_{\text{solicitada}}, \text{IR}_{\min}) \le 36\%\text{ a.a.}$
   * **Reestruturação de Prazo (`A3`):** Propostas de `60m` com $\lambda \in (17{,}13\%, 20{,}81\%]$ recebem contraproposta automática em `36m`, recuperando negócios rentáveis sem extrapolar o teto de juros.
   * **Exploração Contrafactual Controlada (`A4`):** Reserva de `5%` com registro explícito da propensão de decisão para alimentar retreinamentos futuros via `IPW` sem cegar a fronteira da política.

### Desempenho Auditado no Holdout Lacrado `2017` (`n = 193.482`, `US$ 2,71B`)

| Modelo / Política Avaliada em `D_test_oot` | Log-Loss $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ | Aprovação | Default Carteira | PnL Líquido Realizado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_1$ — Status Quo (Aprovar 100%)** | `0,51953` | `0,03705` | `0,21078` | `0,50000` | `0,00000` | `100,0%` | `21,08%` | **`-US$ 137,97M`** |
| **$B_{2a}$ — Heurística (`FICO × DTI × Prazo`)** | `0,49615` | `0,04872` | `0,33166` | `0,65833` | `0,22000` | `75,18%` | `16,60%` | **`-US$ 26,85M`** |
| **$B_{2b}$ — Scorecard Legado `grade` Lending Club** | `0,48667` | `0,05080` | `0,34097` | `0,68565` | `0,27139` | — | — | — |
| **$B_{3a}$ — Regressão Logística $\ell_2$** | `0,46595` | `0,02290` | `0,39687` | `0,71745` | `0,31554` | — | — | — |
| **$B_{3b}$ — HistGradientBoosting Clássico** | `0,46689` | `0,02276` | `0,39247` | `0,71491` | `0,31027` | — | — | — |
| **Student Compacto (*Knowledge Distillation*)** | `0,46743` | `0,02179` | `0,39907` | `0,71867` | `0,31409` | — | — | — |
| **Champion Autônomo + Política `IR_min <= 36%`** | **`0,46241`** | **`0,02266`** | **`0,40522`** | **`0,72328`** | **`0,32167`** | **`49,40%`** | **`10,51%`** | **`+US$ 24,13M`** |

* **Superioridade sobre o Scorecard Proprietário:** Sem utilizar `grade` nem `sub_grade`, o ensemble autônomo supera o *scorecard* oficial da plataforma em **`+6,42 p.p.` de `PR-AUC`** (`IC 95% Bootstrap Pareado 1.000x: [+5,85; +7,00] p.p.`, $p = 0{,}001$) e vence a heurística $B_{2a}$ em **todas** as subfatias auditadas (`36m`, `60m`, `RENT`, `MORTGAGE`, `OWN` e finalidades).
* **Geração Real de Caixa:** A política autônoma preserva `US$ 1,17B` em originações saudáveis, corta a inadimplência pela metade (`21,08% → 10,51%`), evita **`US$ 386,81M`** em perdas diretas de principal e gera **`+US$ 162,05M` de ganho incremental líquido** frente ao *status quo* já descontado o TCO operacional anual (`US$ 54k/ano`).

---

## 7. Operação, Monitoramento Pós-COVID (`2018–2020Q3`) e Retreinamento Contínuo

Modelos de crédito não quebram apenas no *backtest*; eles degradam quando o ambiente macroeconômico ou os pipelines de dados mudam. A arquitetura de produção e pós-implantação blinda três riscos operacionais reais:

1. **Defesa *Software-First*, *Smooth Failing* e SLA de Baixa Latência:**
   * Antes de qualquer diagnóstico estatístico, contratos estritos de entrada (`Pydantic` / `schema_serving.yaml`) barram payloads corrompidos ou variáveis proibidas (`HTTP 400`) e detectam falhas de engenharia (*sensores travados com variância zero* ou *valores sentinela ocultos*), acionando quarentena e *fallback* gracioso ($B_{2a}$) **sem disparar retreinamento sobre dados envenenados**.
   * API `FastAPI` instrumentada com `Prometheus`, validada sob estresse com **`0` erros `5xx`**, latência **`p50 = 33,8 ms` / `p99 = 71,7 ms`** (`<= 120 ms`), projeção de `1.737 QPS` por pod de 4 *workers* e *rollback* atômico em **`0,0 ms`** de indisponibilidade.
2. **Detecção Multivariada de Drift Sem Fadiga de Alertas ([fig09](reports/figures/fig09_multivariate_drift_and_shap_filter.png)):**
   * Em safras volumosas (`n > 60k`), testes univariados clássicos acusam $p \approx 0$ até para flutuações irrelevantes. Combinamos controle de falsas descobertas **Benjamini-Yekutieli (`FDR-BY`)** com **ponderação de impacto `SHAP`**, silenciando `6` variáveis de baixo peso preditivo e isolando os vetores reais de risco (`int_rate`, `fico_range_low`, `annual_inc`), enquanto **`PCA-MMD²`** (`+65%` em `2020`) e classificador de domínio ***Spot-the-Diff*** (`AUC = 0,8422`) capturam a mudança conjunta da carteira na pandemia.
3. **Resposta ao Atraso de Rótulos na COVID-19 (`Active Learning` + `Continuous Training com Replay Buffer`) ([fig10](reports/figures/fig10_continual_training_champion_vs_challenger.png)):**
   * Quando `97,09%` dos contratos de `2020` ainda não maturaram, o sistema suprime métricas supervisionadas distorcidas, monitora a densidade da margem de decisão (`MD3`) e seleciona via **Active Learning** `500` contratos prioritários (`400` por máxima entropia preditiva de Shannon + `100` de controle aleatório com propensão registrada) para auditoria precoce de *hardship* pela mesa de cobrança.
   * Nas coortes maturadas pós-drift (`2018`), após sinalização sequencial do **ADWIN** sobre o fluxo de erro de Brier, a esteira de **Continuous Training (`Replay Buffer` histórico + novos dados ponderados por `IPW`)** promove o **Challenger CT**, elevando o `PR-AUC` em `2018H2` (`n = 98.537`) de `0,4287` para **`0,4407`** (`+1,20 p.p.`, $p = 0{,}001$) **sem esquecimento catastrófico** na âncora histórica de `2017` ($\Delta\text{Log-Loss} = +0{,}0049 \le 0{,}0050$).

---

## 8. Organização do Projeto e Documentação Técnica

```text
├── LICENSE
├── Makefile                     # Atalhos padronizados via `uv` (sync, lint, test, pipeline, serve, notebook)
├── pyproject.toml               # Dependências e ferramentas de qualidade (Ruff, Black, Mypy, Pytest)
├── uv.lock                      # Lockfile determinístico de reprodutibilidade (`Python 3.12`)
├── configs/                     # Parâmetros econômicos, janelas temporais, SLAs e logging (config.yaml)
├── contracts/                   # Contratos declarativos de dados (schema_train.yaml, schema_serving.yaml)
├── data/                        # Partições cronológicas, recusados harmonizados e cofre OOT (gitignored)
├── docs/                        # Dossiês técnicos das Etapas 1..7, Model Card e Runbook de Incidentes
├── models/                      # Artefatos treinados persistidos (~9 MB) p/ inferência e execução ágil
├── notebooks/
│   └── loans_credit_policies.ipynb  # Estudo completo autocontido (experimentos, ablações e análise COVID-19)
├── references/                  # Dicionário de dados e taxonomia causal (data_dictionary.md)
├── reports/
│   ├── figures/                 # Painéis visuais exportados em alta resolução (fig01..fig10)
│   └── manifests/               # Manifestos JSON auditáveis de métricas, testes e Model Blessing
├── deploy/                      # Container OCI (Dockerfile uv), docker-compose, K8s HPA/Canary, SQL e Prometheus
├── loans_credit_policies/       # Pacote Python orientado a objetos (modelagem, API FastAPI e monitoramento)
└── tests/                       # Suíte automatizada pytest + fixtures de paridade (Golden Dataset)
```

* **Caderno Analítico Completo:** [notebooks/loans_credit_policies.ipynb](notebooks/loans_credit_policies.ipynb) *(possui chave `USE_PRETRAINED_MODELS = True` para reprodução rápida em `~2 min` usando [models/](models/), ou `False` para retreinamento integral do zero)*.
* **Dossiês de Engenharia e Governança (`docs/`):**
  1. [Etapa 1 — Entendimento do Negócio e Equação Econômica](docs/etapa-1-business-understanding.md)
  2. [Etapa 2 — Ingestão Primária, Isolamento Temporal e Diagnósticos](docs/etapa-2-data-understanding.md)
  3. [Etapa 3 — Preparação Stateless e Reject Inference (IPW)](docs/etapa-3-data-preparation.md)
  4. [Etapa 4 — Engenharia de Modelos, Cascade LGD/EAD e Double ML](docs/etapa-4-model-engineering.md)
  5. [Etapa 5 — Avaliação Out-of-Time, Fairness e Model Blessing](docs/etapa-5-model-evaluation.md)
  6. [Etapa 6 — Implantação Agnóstica, Resiliência e InfraValidator](docs/etapa-6-model-deployment.md)
  7. [Etapa 7 — Monitoramento Pós-COVID, Active Learning e Continuous Training](docs/etapa-7-monitoring-and-maintenance.md)
  * Governança: [Model Card Homologado](docs/model_card.md) | [Runbook de Resposta a Incidentes](docs/incident_runbook.md) | [Dicionário de Dados](references/data_dictionary.md)

---

## 9. Como Executar Localmente com `uv`

### 9.1. Sincronizar o Ambiente Virtual (`Python 3.12`)
```bash
uv sync --all-groups
```

### 9.2. Executar Pipeline, Validação de Qualidade e Notebook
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

### 9.3. Subir a API de Subscrição Localmente ou via Docker Compose
```bash
# Diretamente via uv
make serve

# Ou via container OCI imutável não-root
docker compose -f deploy/docker-compose.yml up --build
```
