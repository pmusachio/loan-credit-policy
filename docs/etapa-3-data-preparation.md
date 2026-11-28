# Etapa 3: Data Preparation — *Transform Pattern*, *Bridged Schema*, *FarmHash INT64-Safe* e Pesos *IPW*

## 1. Sumário Executivo e Parecer de Prontidão (`READY FOR MODELING`)

* **Diretiva:** **`READY FOR MODELING`** (`QA-01` a `QA-08` 100% aprovados).
* **Evolução Dimensional (`N × P`):** `99` candidatas brutas pós-fronteira $\to$ descarte determinístico de `34` colunas esparsas (`> 50%` nulos sem sinal) $\to$ `65` entradas retidas $\to$ **`86` features limpas no ramo de Árvores/GBDT** (`77` numéricas/flags deduplicadas + `9` categóricas resilientes a `OOV`) e **`185` features densas `float32` no ramo Linear/Logístico** (`0% NaN/Inf`).
* **Paridade Matemática Treino-Serviço (*Zero-Skew*):** Erro máximo absoluto entre lote (`batch`) e requisição unitária (`online`) sobre os `64` contratos do *Golden Dataset* igual a **`0,0` exato** ($\le 10^{-6}$), com latência unitária de pré-processamento $p50 = 9{,}72\text{ ms}$ e $p99 = 10{,}67\text{ ms}$ (folga $> 109\text{ ms}$ perante o $\text{SLA}_{p99} = 120\text{ ms}$).

---

## 2. Governança de Fronteira, Isolamento Anti-Leakage e Motor Computacional

* **Exclusividade de `.fit()` em `D_train_core`:** 100% das constantes populacionais (quantis de *Winsorizing* $[p_1, p_{99}]$, medianas de imputação, expectativas *Bridged Schema*, vocabulários `OneHotEncoder`, momentos `RobustScaler` e propensão *Reject Inference*) foram estimadas exclusivamente sobre `D_train_core` (`612.080` linhas, `2007-06` a `2015-06`).
* **Blindagem de `D_test_oot`:** O *holdout* `data/sealed_test/test_oot.parquet` permaneceu fisicamente intocado e fora da esteira de materialização da Etapa 3.

---

## 3. Sanitização de Sentinelas, *Bridged Schema* e Matriz `MCAR / MAR / MNAR`

1. **Sanitização de Sentinelas e Erros Físicos:** Códigos ocultos (`-999`, `-99.9`, `9999`) e valores fora de domínio físico (`dti < 0` ou `dti > 100`, `revol_util < 0`, `annual_inc < 0`) são convertidos em `NaN` antes de qualquer estatística, sem deleção de linhas no grafo de *serving*.
2. **Flags Deduplicadas `MAR / MNAR` (`13` máscaras ortogonais):** Atributos com ausência informativa recebem indicadores binários explícitos `is_missing_<col>` deduplicados por assinatura binária em `D_train_core` para impedir colapso de posto por máscaras idênticas da era pré-2012.
3. **Harmonização *Bridged Schema*:** Para contratos legados pré-`2012-08` sem cobertura estendida de bureau, imputam-se expectativas condicionais determinísticas agrupadas por `(term × home_ownership)` extraídas exclusivamente da fatia moderna de `D_train_core`, seguidas de *Winsorizing* $[p_1, p_{99}]$ e *fallback* de mediana global congelada.

---

## 4. Estabilização de Variância, Codificação `OOV` e *Hashed Features* (`MOD` antes de `ABS`)

* **Estabilização Côncava Pré-Escala:** Atributos monetários de cauda pesada (`annual_inc`, `revol_bal`, `tot_cur_bal`, `avg_cur_bal`, `total_rev_hi_lim`, etc.) recebem $\log(x + 1)$ antes de `RobustScaler` no ramo linear, enquanto o ramo de árvores preserva escala monotônica nativa.
* **Codificação Categórica Sem `pd.get_dummies()`:**
  * `emp_length` convertido ordinalmente em anos (`0.5` a `10.0`).
  * Nominais fechadas (`home_ownership`, `verification_status`, `purpose_clean`, `initial_list_status`, `application_type`, `addr_state_clean` com cauda `< 500` agrupada em `OTHER_STATE`): `OneHotEncoder(drop="first", handle_unknown="ignore")` + `VarianceThreshold(1e-7)`.
  * Alta cardinalidade (`emp_title` $\to 32$ baldes; `zip_3` $\to 16$ baldes): função determinística `farmhash64_bucket_int64_safe` em [pipeline.py](file:///Users/pmusachio/Repos/99-loans-credit-policies/src/credit_policy_v3/features/pipeline.py) aplicando estritamente **`MOD` assinado antes de `ABS`**, testada unitariamente contra `INT64_MIN = -9223372036854775808` sem *overflow*.

---

## 5. Engenharia Multimodal de Domínio e *Feature Crosses*

* **Razões Financeiras Protegidas ($+\epsilon$):** `fico_mean`, `fico_spread`, `installment_to_income`, `loan_to_income`, `revol_bal_to_income`, `open_to_total_acc` e `credit_age_months` (`issue_d - earliest_cr_line`, estritamente $< t_p$).
* **Sazonalidade Cíclica & Interação:** `issue_month_sin`, `issue_month_cos` e cruzamento cartesiano `term_x_home` (`36/60 × MORTGAGE/RENT/OWN`).

---

## 6. Protocolo de *Reject Inference* via **IPW** e Invariância de *Priors*

* Modelo logístico calibrado via regressão isotônica sobre as `483.129` propostas harmonizadas pré-`2015-06` (`accepted` vs `rejected` do Kaggle), gerando pesos truncados normalizados $w_i = \min(1/\hat{p}_{\text{acc}}(\mathbf{x}_i), 10{,}0) / \bar{w}$ aplicados **exclusivamente em `D_train_core`** (`min = 0,7926`, `mediana = 0,8449`, `p95 = 1,5867`, `max = 7,4670`).
* As partições `D_val`, `D_cal` e `D_test_oot` mantêm **100% das prevalências populacionais naturais ($w_i \equiv 1,0$)**.

---

## 7. Otimização de Latência (Desfragmentação Vetorizada) e Artefato Serializado

* **Otimização Crítica Executada:** A substituição de inserções sequenciais em `DataFrame` por montagem direta em dicionário vetorizado reduziu a latência unitária $p99$ de `134,25 ms` para **`10,67 ms`** (`12,6x` mais rápido, zero `PerformanceWarning`).
* **Artefato Congelado:** `models/transform_artifact.joblib` (`0,01 MB`, `SHA-256: dbcbfb7728e9934f19034e8891e891de8c563c481c0d9592b9d64ee4db819b17`).

---

## 8. Matriz Eliminatória de Garantia de Qualidade (QA Sign-Off Etapa 3 $\to$ Etapa 4)

| Código | Critério Eliminatório Auditado | Status | Evidência Verificada |
| :--- | :--- | :---: | :--- |
| **QA-01** | `.fit()` e pesos IPW exclusivos em `D_train_core`; `D_test_oot` intocado | `APROVADO` | `stage3_data_preparation_manifest.json` |
| **QA-02** | Invariância $N_{\text{out}} == N_{\text{in}}$, `0% NaN/Inf` e `.get_feature_names_out()` | `APROVADO` | `test_stage3_data_preparation.py` |
| **QA-03** | Imputação `MCAR/MAR/MNAR` c/ flags deduplicadas e *Winsorizing* $[p_1, p_{99}]$ | `APROVADO` | `13` flags ortogonais + `RobustScaler` |
| **QA-04** | Zero `pd.get_dummies()`, resiliência `OOV` e `MOD` antes de `ABS` em `INT64` | `APROVADO` | Testado em `INT64_MIN` |
| **QA-05** | Blindagem causal (44 *Bad Controls* e `grade` legado excluídos de $\mathbf{X}$) | `APROVADO` | `FORBIDDEN_COLS_SET` ativo no grafo |
| **QA-06** | *Priors* naturais em `D_val`/`D_cal` e paridade `JSD = 0,00109` | `APROVADO` | `val_and_test_priors_untouched = True` |
| **QA-07** | *Transform Pattern* acoplado e erro `0,0` no *Golden Dataset* | `APROVADO` | `max_abs_diff = 0.0 <= 1e-6` |
| **QA-08** | Latência $p99 = 10{,}67\text{ ms} \ll 120\text{ ms}$ e artefato versionado `SHA-256` | `APROVADO` | `sla_p99_budget_respected = True` |
