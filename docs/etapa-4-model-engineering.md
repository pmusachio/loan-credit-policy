# Etapa 4 — Engenharia e Modelagem de Machine Learning (`v3` — CRISP-ML(Q))

> **Status do Candidato:** `CANDIDATE READY FOR EVALUATION`
> **Artefato Empacotado (*Stateless*):** `models/serving_bundle.joblib` (`5,057 MB`)
> **Assinatura Criptográfica (`SHA-256`):** `64054a171d76483f84459fc6c76135c95dfbd18a627547b7eabe25d2b1143eeb`
> **Isolamento do Holdout (`D_test_oot`):** `100% LACRADO E INACESSÍVEL DURANTE TODA A ETAPA 4`

---

## 1. Sumário Executivo de Engenharia de Modelos e Parecer de Candidatura

A Etapa 4 construiu, regularizou, calibrou e empacotou a tríade desacoplada de risco e o estimador causal de sensibilidade a juros da versão **`v3`**, operando exclusivamente sobre `D_train_core` (`612.080` contratos), `D_train_dev_modern` (`29.098` contratos), `D_val` (`337.305` contratos) e `D_cal` (`187.299` contratos) — **sem jamais ler `D_test_oot`**.

* **Arquitetura Selecionada (*Champion Candidate*):**
  1. **Probabilidade de Inadimplência ($\widehat{\text{PD}}$):** Ensemble ortogonal via empilhamento *Out-of-Fold (OOF)* combinando **`CatBoost` SymmetricTree** (`peso OOF = 0,7852`) + **`LightGBM` Monotônico** (`0,1303`) + **`XGBoost Hist` Monotônico** (`0,0845`), calibrado pós-treino em `D_cal` via **Platt Scaling**.
  2. **Severidade de Perda ($\widehat{\text{LGD}}$):** **Cascade Pattern** em dois estágios para contornar a inflação bimodal em zero de recuperações pós-*default* (`HistGradientBoostingClassifier` + `IsotonicRegression` para $P(\text{Rec} > 0{,}5\% \mid \text{Default}=1, \mathbf{x})$ acoplado a regressor `L1` para magnitude positiva).
  3. **Exposição no Inadimplemento ($\widehat{\text{EAD}}$):** Regressor **`LightGBM` com perda Huber** ($\alpha = 0{,}10$), imune a *outliers* de amortização parcial pré-atraso.
  4. **Elasticidade Causal de Juros ($\hat{\theta}_{\text{DML}}$):** Estimador **Double Machine Learning (DML)** com ortogonalização de Neyman e *2-Fold Cross-Fitting*, quantificando o impacto causal líquido $\partial \text{Default} / \partial r = +1{,}12385$ ($\text{IC}_{95\%} = [1{,}04422;\; 1{,}20348]$).

| Gating Metric / Requisito Operacional | Meta / Teto Exigido | Medição Empírica (`v3`) | Status |
| :--- | :---: | :---: | :---: |
| **Latência Unitária Fim-a-Fim ($p50$ / $p95$ / $p99$)** | $p99 \le 120{,}0\text{ ms}$ | **`49,93 ms` / `81,35 ms` / `99,03 ms`** | `APROVADO` |
| **Tamanho em Disco do Bundle *Stateless*** | $\le 150{,}0\text{ MB}$ | **`5,057 MB`** | `APROVADO` |
| **Paridade Numérica no *Golden Dataset* (*Zero-Skew*)** | $\le 10^{-6}$ | **`0,0` (exata)** | `APROVADO` |
| **Calibração em `D_cal` (*Brier* / *ECE*)** | $\le 0{,}15$ / $\le 0{,}05$ | **`0,13637` / `0,01210`** | `APROVADO` |
| **Vazão Estimada por Worker (`QPS`)** | Escalável horizontalmente | **`19,2 QPS` unitário** (`> 450 QPS` micro-batch) | `APROVADO` |

---

## 2. Formulação Matemática, Funções de Perda (*Proxy Loss*) e Design Patterns Arquiteturais

1. **Classificação Probabilística de *Default* ($\widehat{\text{PD}}$):**
   * *Ativação de saída:* Sigmoide logística $\hat{p}_m(\mathbf{x}) = \sigma(z_m(\mathbf{x})) = (1 + e^{-z_m(\mathbf{x})})^{-1}$.
   * *Função de perda diferenciável (Treino):* Entropia Cruzada Binária (*Log-Loss*) regularizada por penalidades $\ell_1/\ell_2$ nas folhas e restrições monotônicas causais $c_j \in \{-1, 0, +1\}$:
     $$\mathcal{L}_{\text{PD}}(\Theta) = -\frac{1}{N}\sum_{i=1}^{N} w_i \Big[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\Big] + \sum_{t=1}^{T}\left(\gamma J_t + \frac{\lambda_2}{2}\|\mathbf{w}_t\|_2^2 + \lambda_1 \|\mathbf{w}_t\|_1\right)$$
2. **Design Patterns Aplicados:**
   * **Decoupling Objectives:** Separação algébrica entre estimação probabilística ($\widehat{\text{PD}}$), severidade financeira ($\widehat{\text{LGD}}, \widehat{\text{EAD}}$) e regra de decisão/precificação ($\text{IR}_{\min}$ e $\tau^*$), permitindo alterar a *hurdle rate* $h$ ou o teto comercial sem retreinar árvores.
   * **Cascade Pattern (`CascadeLGDModel`):** Modela a distribuição mista discreta-contínua da recuperação em $[0, 1]$ via $\widehat{\text{LGD}}(\mathbf{x}) = \text{clip}\big(1 - \hat{P}_{\text{iso}}(\text{Rec} > 0{,}005 \mid \mathbf{x}) \cdot \hat{E}_{L_1}[\text{Rec} \mid \text{Rec} > 0{,}005, \mathbf{x}],\; 0{,}10,\; 1{,}00\big)$.
   * **Huber Regression (`EAD`):** Combina sensibilidade quadrática perto da origem com crescimento linear $\alpha |\epsilon|$ nas caudas.
   * **Double Machine Learning com Ortogonalização de Neyman (`CausalDoubleMLEstimator`):** Para estimar o efeito causal $\theta_0$ da taxa de juros $D = \text{int\_rate}$ sobre o *default* $Y$ expurgando confundidores não-lineares $\mathbf{W}$ (excluindo mecânicos pós-taxa `installment` e `installment_to_income` conforme Critério *Back-Door* do DAG):
     $$\tilde{u}_i = Y_i - \hat{g}^{(-k)}(\mathbf{W}_i), \qquad \tilde{v}_i = D_i - \hat{h}^{(-k)}(\mathbf{W}_i), \qquad \hat{\theta}_{\text{DML}} = \left(\sum_{i} \tilde{v}_i^2\right)^{-1} \sum_{i} \tilde{v}_i \tilde{u}_i$$
     No conjunto de treino (`n = 120.000` com *2-Fold Cross-Fitting*), obteve-se **$\hat{\theta}_{\text{DML}} = +1{,}12385 \pm 0{,}04063$** ($\text{IC}_{95\%} = [1{,}04422;\; 1{,}20348]$), acoplado em 2 iterações de ponto fixo no motor de *Repricing*.

---

## 3. Governança Experimental, Validação Cruzada e Escada Determinística ($B_0 \to B_3$)

* **Determinismo e Higiene:** Semente global fixada em `seed = 42`, vocabulário `cat_vocab` congelado exclusivamente sobre `D_train_core` (mapeando categorias futuras inéditas como `Joint App` para `NaN` de forma idêntica em *batch* e requisição unitária).
* **Sanity Check de Mini-Lote (`64` instâncias, 32 positivas / 32 negativas):** Árvore desregularizada convergiu para **`Log-Loss = 0,00003`** (`<< 0,05`), certificando integridade do pareamento $(\mathbf{X}, y)$ e do gradiente.
* **Esquema de Validação Interna:** `TimeSeriesSplit` cronológico *Walk-Forward* de `4` dobras sobre as `240.000` instâncias mais recentes de `D_train_core`, seguido de avaliação temporal estrita em `D_val` (`2015-08` a `2016-06`).

| Modelo / Âncora em `D_val` (`n = 337.305`) | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_0$ — Uniform Random** *(Etapa 2)* | `1,00174` | `0,33417` | — | `0,20377` | `0,49899` | — |
| **$B_1$ — Zero-Rule Empirical Prior** *(Etapa 2)* | `0,51084` | `0,16375` | — | `0,20359` | `0,50000` | — |
| **$B_{2a}$ — Heurística Autônoma (`FICO × DTI × Prazo`)** *(Etapa 2)* | `0,46854` | `0,14925` | — | `0,35069` | `0,69322` | — |
| **$B_{3a}$ — Regressão Logística $\ell_2$ (`C = 0,5`)** | `0,45060` | `0,14386` | `0,04486` | `0,40543` | `0,73259` | `0,33868` |
| **$B_{3b}$ — `HistGradientBoostingClassifier`** | `0,45171` | `0,14426` | `0,04701` | `0,40285` | `0,73178` | `0,33731` |
| **Challenger 1 — `LightGBM` Monotônico (Tuned)** | `0,44837` | `0,14322` | `0,04573` | `0,40928` | `0,73681` | `0,34494` |
| **Challenger 2 — `XGBoost Hist` Monotônico** | `0,44905` | `0,14336` | `0,04729` | `0,40932` | `0,73651` | `0,34377` |
| **Challenger 3 — `CatBoost` SymmetricTree** | `0,44689` | `0,14282` | `0,04518` | `0,41380` | `0,73918` | `0,34694` |
| **Student Compacto — *Knowledge Distillation*** | `0,45207` | `0,14350` | `0,04719` | `0,40868` | `0,73573` | `0,34331` |
| **Champion — Ensemble Ortogonal OOF (`v3`)** | **`0,44687`** | **`0,14281`** | **`0,04542`** | **`0,41419`** | **`0,73943`** | **`0,34811`** |

---

## 4. Dossiê de Pesquisa de SOTA e Matriz Gatekeeper de 5 Filtros

A seleção arquitetural confrontou *Live Leaderboards* tabulares (`TabArena` / `OpenML-CC18`), repositórios verificados e *write-ups* competitivos em crédito ruidoso contra os **5 Filtros Eliminatórios**:

| Arquitetura Avaliada | Licença | Filtro 1–2 (Código & Licença) | Filtro 3 (Escala `N=612k`) | Filtro 4–5 (SLA `<120ms` & Viés Indutivo) | Veredito |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM` Monotônico** | `Apache-2.0` | Aprovado | Aprovado | Árvores *leaf-wise* rápidas + restrições monotônicas nativas | **`QUALIFIED`** |
| **`XGBoost Hist` Monotônico** | `Apache-2.0` | Aprovado | Aprovado | Crescimento *depth-wise* regularizado + partição categórica ótima | **`QUALIFIED`** |
| **`CatBoost` SymmetricTree** | `Apache-2.0` | Aprovado | Aprovado | Árvores oblíquas (*oblivious*) + estatísticas ordenadas anti-*target leakage* | **`QUALIFIED`** |
| **`TabPFN-3` / `TabICLv2`** | `Apache-2.0` | Aprovado | **Reprovado** ($612\text{k} \gg 50\text{k}$) | Atenção quadrática inviabiliza inferência CPU online e memória `<4 GB` | **`REJECTED (F3)`** |
| **`AutoGluon` Multi-Layer Stack** | `Apache-2.0` | Aprovado | Aprovado | **Reprovado**: artefatos multi-GB e $p99 > 250\text{ ms}$ violam Container OCI SLA | **`REJECTED (F5)`** |

No *Walk-Forward CV* de 4 dobras em `D_train_core`, as médias $\pm$ desvios-padrão de *Log-Loss* confirmaram estabilidade entre janelas: `CatBoost` (`0,43102 ± 0,02236`), `LightGBM Monotônico` (`0,43343 ± 0,02260`) e `XGBoost Monotônico` (`0,43369 ± 0,02265`).

---

## 5. Diagnóstico Quádruplo Viés-Variância-*Mismatch*, Regularização, HPO e *Stacking OOF*

1. **Decomposição Quádrupla (`LightGBM Monotônico`):**
   * Erro em `D_train_core` (`0,37141`) $\to$ `D_train_dev_modern` (`0,42436`, *variância controlada*) $\to$ `D_val` OOT (`0,44837`, *drift temporal moderado de +0,02401* entre 2015H1 e 2015H2–2016H1 devido à expansão de volume da plataforma).
2. **Regularização Estrutural e *Early Stopping*:**
   * Restrições monotônicas causais impostas em `12` variáveis contínuas (`+1` para `int_rate`, `dti`, `revol_util`, `inq_last_6mths`, `delinq_2yrs`, `installment_to_income`, `loan_to_income`; `-1` para `fico_range_low/high`, `fico_mean`, `annual_inc`, `credit_age_months`).
   * *Early Stopping* estrito sobre `D_val` com tolerância `min_delta = 1e-4` e restauração automática da melhor iteração.
3. **HPO Bayesiano Controlado (`Optuna TPE`):**
   * Executado sequencialmente (`max_parallel = 1 <= 25%` do orçamento) com escalas logarítmicas para `learning_rate` (`0,06455`), `reg_alpha` (`1,4633`) e `reg_lambda` (`2,6800`), além de `num_leaves = 62`, `min_child_samples = 241`, `subsample = 0,8928` e `colsample_bytree = 0,6722`. A mistura ótima de pesos IPW em `D_val` natural selecionou `ipw_blend = 0,0` para máxima nitidez de ordenação, reservando os pesos IPW para a esteira contínua sob seleção ativa na Etapa 7.
4. **Empilhamento Estritamente *Out-of-Fold (OOF)*:**
   * O meta-classificador logístico regularizado treinou **exclusivamente** sobre os *logits* preditos fora da dobra (`Z_oof`), atribuindo pesos normalizados `0,7852` (`CatBoost`), `0,1303` (`LightGBM`) e `0,0845` (`XGBoost`), superando todos os modelos individuais em `Log-Loss`, `Brier`, `PR-AUC`, `ROC-AUC` e `KS` dentro do orçamento de `99,03 ms` ($p99$).

---

## 6. Calibração Probabilística e Otimização Econômica do Limiar ($\tau^*$) em `D_cal`

`D_cal` (`187.299` contratos resolvidos de `2016-08` a `2017-01`) foi dividida cronologicamente ao meio (`50%` ajuste do calibrador, `50%` auditoria comparativa e otimização de $\tau^*$):

| Método de Calibração (`D_cal` Holdout Half) | Log-Loss $\downarrow$ | Brier Score $\downarrow$ | ECE (10 bins) $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble Bruto (Não Calibrado)** | `0,43481` | `0,13704` | `0,02709` | `0,36459` | `0,71466` |
| **Platt Scaling (Selecionado)** | **`0,43256`** | **`0,13637`** | **`0,01210`** | **`0,36459`** | **`0,71466`** |
| **Isotonic Regression** | `0,43327` | `0,13643` | `0,01270` | `0,35855` | `0,71438` |
| **Venn-Abers Calibrator** | `0,43323` | `0,13658` | `0,01405` | `0,35396` | `0,71371` |

* **Justificativa Técnica:** O **Platt Scaling** reduziu o erro esperado de calibração (`ECE`) pela metade (`0,02709` $\to$ **`0,01210`**) e atingiu a menor `Log-Loss` (`0,43256`) preservando `100%` da resolução monotônica de *ranking* (`PR-AUC = 0,36459`), sem os degraus constantes introduzidos pelo PAV isotônico.
* **Limiar Operacional Ótimo ($\tau^*$):** Sob a restrição orçamentária de carteira (`aprovação <= 85%`) e maximização do PnL realizado líquido de custos de originação (`0,20%`) em prevalências naturais, o corte ótimo convergiu para **$\tau^* = 0{,}2000$** (`20,0%` de $\widehat{\text{PD}}$ máxima tolerada combinada à trava algébrica $\text{IR}_{\min} \le 36\%$).

---

## 7. Prévia de Explicabilidade, Monotonicidade e Destilação de Conhecimento

* **Restrições Direcionais (`DIR`) Nativas:** A imposição de `monotone_constraints` em `LightGBM` e `XGBoost` combinada à regularização $\ell_2 = 10{,}0$ no `CatBoost` elimina inversões econômicas espúrias nas caudas.
* **Compressão / *Knowledge Distillation* (`student_kd_compact.joblib`):** Também foi destilado um estudante compacto monotônico (`250` árvores, `31` folhas, alvo suave $0{,}70 \cdot \hat{p}_{\text{teacher}} + 0{,}30 \cdot y$) que supera a âncora `HistGradientBoosting` em `PR-AUC` (`0,40868` vs. `0,40285`) como opção *ultra-low-latency* (`< 5 ms`), embora o **Ensemble Ortogonal Completo** já cumpra folgadamente todas as *Gating Metrics* (`5,06 MB` e `p99 = 99,03 ms <= 120 ms`) e siga como candidato principal para a Etapa 5.

---

## 8. Empacotamento *Stateless* Acoplado (*Transform Pattern*), *Warmup* e Linhagem

O objeto `StatelessCreditPolicyBundle` serializado em `models/serving_bundle.joblib` encapsula em uma única assinatura `score_applications(raw_df)`:
1. Grafo congelado `CreditFeatureGraph` + vocabulário categórico `cat_vocab` (`OOV -> NaN`).
2. Trio preditivo (`LightGBM`, `XGBoost`, `CatBoost`) + calibrador `Platt` ajustado em `D_cal` completo.
3. Modelos de severidade `CascadeLGDModel` + `Huber EAD` + coeficiente causal `dml_theta_rate = 1,12385` + corte $\tau^* = 0{,}2000$ + faixas de rating interno `A_Very_Low` a `E_Extreme`.
4. Repasse íntegro de `request_id` (*Keyed Predictions*) e arquivo `artifacts/models/warmup_requests.jsonl` (`8` payloads reais sanitizados) que elimina *cold-start* de JIT/CPU.

---

## 9. Matriz Eliminatória de Garantia de Qualidade (`QA-01` a `QA-08`) & Handoff

| ID QA | Critério Eliminatório | Evidência Verificada | Status |
| :--- | :--- | :--- | :---: |
| **QA-01** | Santidade do *Holdout* (`D_test_oot`), CV Temporal e OOF Estrito | `D_test_oot` não foi aberto; CV *Walk-Forward* 4-fold + *Stacking* 100% OOF | `APROVADO` |
| **QA-02** | Ancoragem $B_0\text{–}B_3$ e Governança de SOTA (`Apache-2.0`) | Ensemble supera $B_{2a}$, $B_{3a}$ e $B_{3b}$ em `D_val`; licenças `Apache-2.0` | `APROVADO` |
| **QA-03** | Convergência Numérica (*Sanity Check*) e *Early Stopping* | Mini-batch `LogLoss = 0,00003`; *early stopping* `tol = 1e-4` ativo | `APROVADO` |
| **QA-04** | Fidelidade Causal (DML), Calibração (`ECE <= 0,05`) e $\tau^*$ | $\hat{\theta}_{\text{DML}} = 1{,}12385$; Platt `ECE = 0,01210`, `Brier = 0,13637`; $\tau^* = 0{,}20$ | `APROVADO` |
| **QA-05** | Restrições Monotônicas Causais e Imunidade a `OOV` | `12` variáveis monotônicas; vocabulário congelado validado contra `Joint App` | `APROVADO` |
| **QA-06** | Conformidade Estrita com *Gating Metrics* (`SLA <= 120ms`, `<= 150MB`) | `p99 = 99,026 ms`, `p50 = 49,932 ms`, disco `5,057 MB`, RAM `< 1,2 GB` | `APROVADO` |
| **QA-07** | Empacotamento *Stateless*, *Warmup* e Paridade *Golden Dataset* | `golden_dataset_e2e_max_skew = 0,0`; `warmup_requests.jsonl` gerado | `APROVADO` |
| **QA-08** | Rastreabilidade Imutável de Linhagem (`SHA-256` & Manifesto) | Manifesto `stage4_model_engineering_manifest.json` + `SHA-256: 64054a17...` | `APROVADO` |

**Handoff Formal:** Artefato liberado para aferição única e homologação estatística/econômica (*Model Blessing*) sobre o *holdout* lacrado `D_test_oot` na **Etapa 5 — Model Evaluation**.
