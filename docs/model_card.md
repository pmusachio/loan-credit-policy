# Model Card Homologado — `Orthogonal_Monotonic_GBDT_Ensemble` (`v3.0.0`)

## 1. Identificação e Linhagem Criptográfica
* **Sistema:** Motor Autônomo de Subscrição e Precificação Causal Baseada em Risco (`loans-credit-policies`)
* **Artefato Produtivo:** `models/serving_bundle.joblib` (`~2,4 MB`) + Cache de P&D `models/notebook_models_cache.joblib` (`~3,1 MB`)
* **Status de Homologação (`ModelBlessing`):** `BLESSED = TRUE` (`reports/manifests/model_blessing.json`)
* **Fontes Primárias (Kaggle):** `ethon0426/lending-club-20072020q1` (`2.925.492` contratos únicos) e `wordsforthewise/lending-club` (`Reject Inference`).
* **Licenciamento:** `100% MIT / Apache-2.0 / BSD-3-Clause` (`LightGBM`, `XGBoost`, `CatBoost`, `scikit-learn`, `FastAPI`).

## 2. Uso Pretendido e Escopo Proibido
* **Uso Pretendido:** Decisão de subscrição de crédito pessoal sem garantia (`APPROVE_AT_REQUESTED_RATE`, `APPROVE_WITH_CAUSAL_REPRICING`, `REJECT_ABOVE_RISK_OR_CAP`) e cálculo de taxa mínima $\text{IR}_{\min}$ ajustada ao efeito causal de juros (`SLO p99 <= 120 ms`).
* **Escopo Proibido:** (1) Uso de `grade`/`sub_grade` externos na matriz $\mathbf{X}$; (2) Retreinamento sobre coortes censuradas à direita ($t_i + P > t_{\text{snapshot}}$); (3) Alteração manual de limiares sem revalidação econômica em `D_cal`.

## 3. Arquitetura Técnica Acoplada (*Transform Pattern*)
* **Pré-Processamento (`CreditFeatureGraph`):** `99` preditores tabulares (`13` máscaras `MAR/MNAR` deduplicadas, *Bridged Schema* pós-2012, *Winsorizing* $[p_1, p_{99}]$, *FarmHash* 64-bits com precedência `MOD` antes de `ABS`).
* **Tríade + Elasticidade Causal:** Ensemble OOF (`0,7852 CatBoost + 0,1303 LightGBM Monotônico + 0,0845 XGBoost Monotônico`) + **Platt Scaling** + **Cascade LGD (2 estágios)** + **Huber EAD** + **Double ML Cross-Fitted** ($\hat{\theta}_{\text{DML}} = +1{,}1239$).

## 4. Desempenho Homologado no Holdout Lacrado (`D_test_oot`: Safra 2017, `n = 193.482`)
* **Métricas Preditivas:** `Log-Loss = 0,46241` | `Brier = 0,14900` | `ECE = 0,02266` | `PR-AUC = 0,40522` | `ROC-AUC = 0,72328` | `KS = 0,32167`.
* **Ganho Autônomo sobre `grade` Lending Club ($B_{2b}$):** `+6,42 p.p.` em `PR-AUC` (`IC 95%: [+5,85; +7,00] p.p.`).
* **Impacto Financeiro Realizado:** Reverte `-US$ 137,97M` (aprovação 100%) em **`+US$ 24,13M` de lucro líquido realizado** (`+US$ 162,05M` de ganho incremental pós-TCO), cortando a inadimplência de `21,08%` para **`10,51%`**.

## 5. Equidade, Robustez e Governança Pós-COVID
* **Equidade e Testes Comportamentais:** Vitória em `19/19` fatias sobre $B_{2a}$; disparidade regional $\Delta_{EO} = 0{,}0297 \le 0{,}10$; `INV = 100%`, `MFT = 100%`, `DIR = 99,6%`.
* **Mitigação de Censura e Mudança de Regime (`2018–2020 COVID`):** Supressão automática de métricas supervisionadas em coortes abertas, acompanhamento de `hardship_flag`, `PCA-MMD²` + `FDR/SHAP`, fila *Active Learning* (`80/20`) e *Continuous Training* com *Replay Buffer* + `IPW`.
