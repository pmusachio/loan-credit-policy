# Dicionário de Dados & Glossário de Domínio (`loans-credit-policies`)

## 1. Fontes Primárias (Kaggle)
1. **Propostas Aceitas / Originadas (`2007-06` a `2020-09`, `2.925.492` contratos únicos):**
   * Dataset Kaggle: `ethon0426/lending-club-20072020q1` (`Loan_status_2007-2020Q3.gzip`).
   * Rótulo supervisionado (`default`): `Fully Paid -> 0` (adimplente maturado), `Charged Off -> 1` (inadimplente maturado). Contratos `Current`, `In Grace Period` e `Late` permanecem `NULL` contra viés de censura à direita.
2. **Propostas Recusadas na Originação (`2007` a `2018Q4`, `27,6M` registros):**
   * Dataset Kaggle: `wordsforthewise/lending-club` (`rejected_2007_to_2018Q4.csv.gz`).
   * Utilizado exclusivamente para estimar propensão de seleção $P(\text{Aceito}=1 \mid \mathbf{x}_{\text{comum}})$ e derivar pesos **IPW truncados** (*Reject Inference*).

## 2. Taxonomia Causal de Atributos (`Schema_Serving` vs. Variáveis Banidas)

| Grupo | Exemplos de Variáveis | Regra de Governança |
| :--- | :--- | :--- |
| **Contrato & Solicitação ($t \le t_p$)** | `loan_amnt`, `term` (`36`/`60`), `int_rate`, `installment`, `purpose`, `application_type` | Permitidas na entrada online (`Schema_Serving`). |
| **Bureau & Capacidade ($t \le t_p$)** | `fico_range_low/high`, `annual_inc`, `dti`, `revol_bal`, `revol_util`, `earliest_cr_line`, `acc_open_past_24mths`, `mort_acc`, `bc_util` | Permitidas; colunas criadas pós-`2012-08` reconciliadas via *Bridged Schema*. |
| **Benchmarks Proprietários Externos** | `grade`, `sub_grade` (`meta_legacy_grade`) | **Banidas de $\mathbf{X}$** (autonomia de subscrição); retidas apenas no cofre para comparação contra $B_{2b}$. |
| **Vazamentos / *Colliders* Pós-Evento ($t > t_p$)** | `total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_fico_range_*`, `hardship_flag`, `debt_settlement_flag` | **Estritamente banidas de $\mathbf{X}$**; isoladas nos *vaults* contábeis para apurar `EAD`, `LGD`, PnL realizado e *Proxy Metrics* de monitoramento. |
