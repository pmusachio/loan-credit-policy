# Data Dictionary & Domain Glossary (`loans-credit-policies`)

## 1. Primary Data Sources (Kaggle)
1. **Funded / Originated Loans (`2007-06` to `2020-09`, `2,925,492` unique deduplicated contracts):**
   * Kaggle Dataset: `ethon0426/lending-club-20072020q1` (`Loan_status_2007-2020Q3.gzip`).
   * Supervised target (`default`): `Fully Paid -> 0` (matured performing), `Charged Off -> 1` (matured default). Open contracts (`Current`, `In Grace Period`, `Late`) remain `NULL` to prevent right-censoring bias.
2. **Rejected Loan Applications (`2007` to `2018Q4`, `27.6M` records):**
   * Kaggle Dataset: `wordsforthewise/lending-club` (`rejected_2007_to_2018Q4.csv.gz`).
   * Used exclusively to estimate acceptance propensity $P(\text{Accepted}=1 \mid \mathbf{x}_{\text{shared}})$ and derive **truncated IPW weights** (*Reject Inference*).

## 2. Causal Feature Taxonomy (`Schema_Serving` vs. Banned Features)

| Group | Example Features | Governance Rule |
| :--- | :--- | :--- |
| **Contract & Application ($t \le t_p$)** | `loan_amnt`, `term` (`36`/`60`), `int_rate`, `installment`, `purpose`, `application_type` | Permitted in online serving payload (`Schema_Serving`). |
| **Credit Bureau & Capacity ($t \le t_p$)** | `fico_range_low/high`, `annual_inc`, `dti`, `revol_bal`, `revol_util`, `earliest_cr_line`, `acc_open_past_24mths`, `mort_acc`, `bc_util` | Permitted; expanded bureau attributes introduced post-`2012-08` are harmonized via the *Bridged Schema* pattern. |
| **External Proprietary Benchmarks** | `grade`, `sub_grade` (`meta_legacy_grade`) | **Banned from $\mathbf{X}$** (independent underwriting); retained only in offline evaluation vaults to benchmark against $B_{2b}$. |
| **Post-Event Leakage / Colliders ($t > t_p$)** | `total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_fico_range_*`, `hardship_flag`, `debt_settlement_flag` | **Strictly banned from $\mathbf{X}$**; isolated in accounting vaults to compute realized `EAD`, `LGD`, realized PnL, and leading monitoring proxies. |
