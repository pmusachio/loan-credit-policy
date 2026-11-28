# Etapa 2: Data Understanding — Ingestão Oficial Kaggle, Isolamento *Split-First* e Diagnóstico em `D_train`

## 1. Sumário Executivo e Parecer Empírico de Viabilidade (`GO`)

* **Diretiva Empírica:** **`GO PARA ETAPA 3 (DATA PREPARATION)`**.
* **Síntese das Evidências em `D_train`:** A auditoria estritamente isolada sobre `D_train_core` (`612.080` contratos resolvidos entre `2007-06` e `2015-06`) confirma forte relação sinal-ruído (SNR): a heurística autônoma `FICO × DTI × Term` ($B_{2a}$) reduz o *Log-Loss* em `D_val` de `0,50088` (*Zero-Rule*) para `0,47066` ($\text{PR-AUC} = 0{,}33245$), enquanto o *benchmark* legado externo da Lending Club ($B_{2b}$) atinge `0,46035` ($\text{PR-AUC} = 0{,}35051$, $\text{ROC-AUC} = 0{,}70715$). Não há impedimento de integridade após expurgo de `34` colunas esparsas sem sinal (`> 50%` nulos) e bloqueio de `44` *Bad Controls / Colliders*.

---

## 2. Arquitetura de Ingestão, Linhagem (*Urn Model*), Privacidade e *Point-in-Time*

* **Proveniência Primária Criptografada (Zero Hugging Face):**
  * **Contratos Aceitos (`ethon0426/lending-club-20072020q1`):** `Loan_status_2007-2020Q3.gzip` (`SHA-256: 5878af2a088f8ab5214c9337289fb8b5eb6c6338fd3f417b6cdc18513dc6f35f`), totalizando **`2.925.492` contratos únicos deduplicados** por `id` antes de qualquer estatística.
  * **Propostas Recusadas (`wordsforthewise/lending-club`):** `rejected_2007_to_2018Q4.csv.gz` (`SHA-256: c1f9f2a4ec5537ef0af44b24b2fb2f41f58fcaec45363ef32c6a2fb27347f6c5`).
* **Eficiência de Memória (`< 50%` dos 8 GB do Nó):** Processamento *out-of-core* em **DuckDB + PyArrow** (`memory_limit='3GB'`, compressão colunar `ZSTD`, `float32` e inteiros anuláveis), suprimindo PII (`member_id`, `url`, `desc`) e truncando `zip_code` em prefixo regional `zip_3` na fronteira.
* **Auditoria do Modelo de Urna (*Reject Bias* e Censura à Direita):**
  * Cruzando `233.129` propostas recusadas com `250.000` aceitas na mesma janela de treino (`<= 2015-06`), o score mediano salta de **`641,0` (recusados)** para **`692,0` (aceitos)** — comprovando viés de seleção histórica e justificando pesos **IPW** na Etapa 3.
  * Nas janelas recentes (`2018`: `197.074 / 495.242` resolvidos; `2019`: `75.327 / 518.107`; `2020Q1–Q3`: apenas `4.284 / 146.717` com `1,31%` de default aparente), comprova-se o severo viés de censura à direita ($\Delta t_{\text{label}}$), isolando essas safras para a Etapa 7.

---

## 3. Protocolo de Particionamento Determinístico e Paridade dos Splits

| Partição Física | Período (`issue_d`) | Contratos (`n`) | Resolvidos | Default (`p_+`) | Papel Metodológico |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`D_train_core`** | `2007-06` a `2015-06` | `612.080` | `612.080` | `17,40%` | `.fit()` exclusivo de transformadores, seleção e modelos |
| **`D_train_dev_modern`** | `2012-08` a `2015-06` | `29.098` | `29.098` | `17,41%` | Controle de variância vs. *Bridged Schema mismatch* |
| *Embargo 1* | `2015-07` a `2015-09` | *(purgado)* | — | — | Barreira temporal anti-sobreposição |
| **`D_val`** | `2015-10` a `2016-06` | `337.305` | `337.305` | `19,88%` | *Early stopping*, HPO e comparação de arquiteturas |
| **`D_cal`** | `2016-07` a `2016-12` | `187.299` | `187.299` | `19,39%` | Calibração pós-treino de `PD`, severidade ex-ante e corte $\tau^*$ |
| *Embargo 2* | `2017-01` a `2017-02` | *(purgado)* | — | — | Barreira temporal pré-holdout |
| **`D_test_oot` (Lacrado)** | `2017-03` a `2017-09` | `193.482` | `193.482` | `21,08%` | Holdout imutável (`SHA-256: 9b918363...`, 100% maturado em 36m) |

* **Interseção de Chaves:** `0` IDs compartilhados entre todas as partições (`zero_id_overlap_verified = True`).
* **Paridade `D_train_dev_modern` vs. `D_val`:** Divergência máxima de cobertura entre o esquema moderno de treino e validação inferior a `6,5%`, enquanto o histórico pré-2012 exibe ausência estrutural de variáveis de bureau introduzidas em `2012-08` (acionando o padrão **Bridged Schema** na Etapa 3).

---

## 4. Contrato Declarativo de Esquema Curado (`Pandera`) e *Golden Dataset*

* Contratos formais versionados em [schema_train.yaml](file:///Users/pmusachio/Repos/99-loans-credit-policies/contracts/schema_train.yaml), [schema_serving.yaml](file:///Users/pmusachio/Repos/99-loans-credit-policies/contracts/schema_serving.yaml) e validados programaticamente em [contracts.py](file:///Users/pmusachio/Repos/99-loans-credit-policies/src/credit_policy_v3/data/contracts.py) (invariante `fico_range_high >= fico_range_low`, bloqueio de `default` no *serving*, obrigatoriedade de `request_id` e rejeição automática de *Bad Controls*).
* **Golden Dataset:** `64` registros canônicos estratificados extraídos de `D_train_core` e persistidos em `tests/fixtures/golden_dataset_v3.parquet`.

---

## 5. Análise Exploratória Univariada, Caudas Pesadas e Truncamentos (em `D_train_core`)

* **Alvo `default`:** Desbalanceamento moderado ($p_+ = 17{,}40\%$, `106.481` eventos positivos em `D_train_core` — suporte amplo $> 5.000$, dispensando SMOTE sintético e priorizando escala natural + calibração).
* **Assimetria e Curtose Severas ($|g_1| > 1, g_2 > 3$):** `annual_inc`, `revol_bal`, `tot_cur_bal` e `avg_cur_bal` rejeitam normalidade ($p < 10^{-16}$), exigindo estabilização côncava $\log(x+1)$ + *Winsorizing* $[p_1, p_{99}]$ antes de escalonadores lineares.
* **Truncamento/Piso Cadastral:** Concentração pontual no piso `fico_range_low = 660` (política histórica de elegibilidade mínima da plataforma).

---

## 6. Mecanismos de Dados Ausentes (`MCAR`, `MAR`, `MNAR`) e *Outliers*

* **Classificação Estatística das `76` Colunas com Ausência em `D_train_core`:**
  * `SPARSE_ABOVE_50PCT_NO_SIGNAL` (`34` colunas, ex.: `sec_app_*`, `mths_since_last_record`): **Descarte determinístico** (`> 50%` nulos sem Lift relevante).
  * `MAR` (`33` colunas, $\text{AUC}_{\text{aux}} \ge 0{,}60$, ex.: atributos de bureau pós-2012): **Proibida deleção de linhas**; flag `is_missing_*` + imputação condicional *Bridged Schema* / mediana congelada de `D_train_core`.
  * `MNAR` (`6` colunas, $|\text{Lift}_Y - 1| \ge 0{,}20$, ex.: `mths_since_last_delinq`): **Sinal informativo de auto-censura**; flag binária obrigatória + constante/mediana congelada.
  * `MCAR` (`3` colunas residuais, ex.: `revol_util`, `dti` pontual): Imputação por mediana/moda congelada em `D_train_core`.
* **Varredura Multivariada de *Outliers* (`D_train_core`):**
  * Mahalanobis ($D_M^2 > \chi^2_{7, 0.999} = 24{,}322$): `0,64%` das instâncias; GMM corte 2%: $\log p(\mathbf{x}) < -13{,}359$; Isolation Forest: `1,97%`.
  * `0` erros impossíveis em `dti` fora de `[0, 100]` em `D_train_core` e `11` casos de `revol_util > 150%` (crédito rotativo estourado — evento real de alto risco, tratado por *Winsorizing* sem deleção).

---

## 7. Exploração Multivariada, Inferência Causal Empírica (`FWL`) e Posto Matricial

* **Auditoria Forense Anti-Leakage:** Nenhuma das `65` variáveis de originação retidas ultrapassa o gatilho de suspeita (`origination_leakage_alerts_count = 0`). Em contrapartida, o teste forense sobre o *vault* confirma que `acc_recoveries` ($\text{AUC} = 0{,}9108$) e `last_fico_range_low` ($\text{AUC} = 0{,}8958$) induzem separação pós-evento espúria — validando seu banimento.
* **Teorema de Frisch-Waugh-Lovell (`FWL`):** A correlação bruta entre `int_rate` e `default` ($r = +0{,}2292$) mantém sinal estritamente positivo após expurgar linearmente os confundidores de bureau e renda ($r_{\text{FWL}} = +0{,}1308$, inclinação $\hat{\theta}_{\text{FWL}} = +1{,}4404$), motivando o estimador não-linear **Double ML** na Etapa 4.
* **Posto Matricial ($\text{rank}(\mathbf{X})$):** Comprovada matematicamente a *Dummy Variable Trap* (`6` colunas com intercepto $\to \text{rank} = 5$) e restauração de posto completo (`5` colunas $\to \text{rank} = 5$) com codificação $(K - 1)$.

---

## 8. Dinâmica Temporal e *Slicing Specs*

* **Não-Estacionariedade Confirmada:** Nas `97` safras mensais de `D_train_core`, o teste de **Durbin-Watson** ($DW = 1{,}0725$) e **Ljung-Box** ($p = 0{,}0207 < 0{,}05$) confirmam autocorrelação serial positiva ($\hat{\beta}_t = +0{,}000528$/mês), vedando *K-Fold* aleatório.
* **Disparidade Basal em Fatias:** Contratos de `60 meses` apresentam quase o dobro do risco de `36 meses`, e faixas de renda baixa possuem *Lift* superior de inadimplência — exigindo avaliação desagregada e decomposição *Mix-Rate* na Etapa 5.

---

## 9. Baselines Sem ML em `D_val` e Contrato Prescritivo para a Etapa 3

| Referencial Sem ML (Ajustado em `D_train_core`) | Log-Loss (`D_val`) | IC 95% Log-Loss | PR-AUC (`D_val`) | ROC-AUC (`D_val`) | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0` — Random Uniform** | `0,96243` | `[0,9528, 0,9728]` | `0,19935` | `0,50066` | `0,33000` |
| **`B1` — Zero-Rule Prior (`17,40%`)** | `0,50088` | `[0,4933, 0,5078]` | `0,19882` | `0,50000` | `0,15992` |
| **`B2a` — Heurística Domínio (`FICO×DTI×Term`)** | `0,47066` | `[0,4634, 0,4778]` | `0,33245` | `0,67403` | `0,15020` |
| **`B2b` — Benchmark Legado (`LC Grade×Term`)** | `0,46035` | `[0,4522, 0,4676]` | `0,35051` | `0,70715` | `0,14734` |

---

## 10. Matriz Eliminatória de Garantia de Qualidade (QA Sign-Off Etapa 2 $\to$ Etapa 3)

| Código | Critério Eliminatório Auditado | Status | Evidência Verificada |
| :--- | :--- | :---: | :--- |
| **QA-01** | Deduplicação pré-split, `D_test_oot` lacrado e paridade aferida | `APROVADO` | `zero_id_overlap_verified = True`, `stage2_ingestion_and_splits.json` |
| **QA-02** | Hashes `SHA-256` Kaggle, supressão PII e *point-in-time* `< t_p` | `APROVADO` | `kaggle_ingest.py` + `stage2_data_understanding_report.json` |
| **QA-03** | Contratos `Pandera` (`Train` vs `Serving`) + *Golden Dataset* (`n=64`) | `APROVADO` | `contracts.py` + `tests/fixtures/golden_dataset_v3.parquet` |
| **QA-04** | Classificação `MCAR/MAR/MNAR` (`65` retidas, `34` descartadas) + *Outliers* | `APROVADO` | `diagnostics.py::classify_missing_mechanisms` |
| **QA-05** | Blindagem `FWL`, posto matricial pleno e `0` alertas de *leakage* em $\mathbf{X}$ | `APROVADO` | `origination_leakage_alerts_count = 0` |
| **QA-06** | Auditoria `DW = 1,0725` / `Ljung-Box p = 0,0207` e *Slicing Specs* | `APROVADO` | `diagnostics.py::audit_temporal_slices_and_baselines` |
| **QA-07** | Baselines $B_0\text{–}B_2$ medidos c/ IC 95% e separação *Instance vs Full-Pass* | `APROVADO` | Tabela Seção 9 |
