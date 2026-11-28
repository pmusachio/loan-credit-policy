# Etapa 5 — Avaliação de Modelos e Homologação Formal (`Model Blessing` — `v3`)

> **VEREDITO OFICIAL DE HOMOLOGAÇÃO:** `MODEL BLESSING: BLESSED = TRUE (APPROVED)`
> **Candidato Homologado ($M_{\text{cand}}$):** `Orthogonal_Monotonic_GBDT_Ensemble_v3` (`v3.0.0`)
> **Checksum do Artefato (`SHA-256`):** `64054a171d76483f84459fc6c76135c95dfbd18a627547b7eabe25d2b1143eeb`
> **Checksum do Holdout Lacrado (`D_test_oot`):** `9b918363bcc25c983b72b34cbe84cf5ff63c23cb05a77394c858f900543698d7`

---

## 1. Sumário Executivo e Diretiva Formal de Homologação

Em conformidade estrita com o protocolo CRISP-ML(Q), o conjunto *Out-of-Time* lacrado **`D_test_oot` (`193.482` contratos resolvidos originados entre `2017-03` e `2017-09`, volume nominal de `US$ 2,712 bilhões`)** teve sua integridade criptográfica `SHA-256` verificada e foi desbloqueado para **uma única passagem imutável de inferência**, sem qualquer ajuste retroativo de hiperparâmetros, atributos ou ponto de corte ($\tau^* = 0{,}2000$).

* **Ganho Estatístico Inequívoco:** Superou toda a escada determinística ($B_0$, $B_1$, $B_{2a}$, $B_{3a}$, $B_{3b}$) com Intervalos de Confiança de 95% via *Bootstrapping* pareado ($B = 1.000$) estritamente positivos e $p_{\text{FDR-BY}} = 0{,}00228$, além de superar em **`+6,42 p.p.` de `PR-AUC`** o *scorecard* proprietário `grade` da própria Lending Club ($B_{2b}$) **sem jamais receber `grade` ou `sub_grade` na entrada**.
* **Transformação Econômica Realizada (Livre de Dupla Contagem e Líquida de TCO):** Enquanto aprovar 100% da safra 2017 gerou prejuízo realizado de **`-US$ 137,97M`** e o corte heurístico $B_{2a}$ ainda resultou em **`-US$ 26,85M`**, a política autônoma `v3` reduziu a inadimplência pela metade (`21,08%` $\to$ **`10,51%`**), evitou **`US$ 386,81M`** em perdas brutas e reverteu o resultado para **lucro líquido realizado de `+US$ 24,13M`** (**`+US$ 162,05M` de ganho líquido incremental** após deduzir `US$ 54 mil` de TCO anual).

---

## 2. Auditoria Forense de Isolamento do *Holdout*, Estabilidade Amostral e *Zero-Skew*

1. **Verificação Criptográfica Pré-Leitura:** O hash `9b918363...` de `data/sealed_test/test_oot.parquet` coincidiu bit a bit com o manifesto de ingestão da Etapa 2 (`QA-01`). Prevalência natural preservada (`21,08%` de *default*).
2. **Paridade Determinística no *Golden Dataset*:** $\|\hat{\mathbf{p}}_{\text{train}} - \hat{\mathbf{p}}_{\text{bundle}}\|_\infty = 0{,}0 \le 10^{-6}$, com `100%` dos identificadores `request_id` preservados (*Keyed Predictions*).
3. **Curva de Estabilidade da Variância Amostral ($s_{\text{PR-AUC}}(n)$ em `D_test_oot`):**
   * $n = 2.000 \implies s = 0{,}01991$ | $n = 10.000 \implies s = 0{,}01191$ | $n = 40.000 \implies s = 0{,}00480$ | $n = 100.000 \implies s = 0{,}00314$ | $n = 193.482 \implies \mathbf{s = 0{,}00233}$ (platô assintótico atingido).

---

## 3. Benchmarking Global em `D_test_oot` e *Bootstrapping* Pareado ($B = 1.000$)

| Modelo Avaliado em `D_test_oot` (`n = 193.482`) | Log-Loss $\downarrow$ | Brier $\downarrow$ | ECE $\downarrow$ | PR-AUC $\uparrow$ | ROC-AUC $\uparrow$ | KS $\uparrow$ | $\Delta\text{PR-AUC}$ (`v3` - Ref) IC 95% | $p_{\text{FDR-BY}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_0$ — Uniform Random** | `0,96419` | `0,33040` | `0,33061` | `0,21049` | `0,49879` | `0,00355` | `[+0,18463; +0,20375]` | `0,00228` |
| **$B_1$ — Zero-Rule Prior** | `0,51953` | `0,16773` | `0,03705` | `0,21078` | `0,50000` | `0,00000` | `[+0,18503; +0,20321]` | `0,00228` |
| **$B_{2a}$ — Heurística (`FICO × DTI × Prazo`)** | `0,49615` | `0,15988` | `0,04872` | `0,33166` | `0,65833` | `0,22000` | `[+0,06549; +0,08117]` | `0,00228` |
| **$B_{2b}$ — Scorecard Externo `grade` LC** *(Ref)* | `0,48667` | `0,15731` | `0,05080` | `0,34097` | `0,68565` | `0,27139` | `[+0,05846; +0,07002]` | `0,00100` |
| **$B_{3a}$ — Regressão Logística $\ell_2$** | `0,46595` | `0,15013` | `0,02290` | `0,39687` | `0,71745` | `0,31554` | `[+0,00498; +0,01140]` | `0,00228` |
| **$B_{3b}$ — `HistGradientBoosting`** | `0,46689` | `0,15045` | `0,02276` | `0,39247` | `0,71491` | `0,31027` | `[+0,00907; +0,01633]` | `0,00228` |
| **Student Destilado Compacto** | `0,46743` | `0,14968` | `0,02179` | `0,39907` | `0,71867` | `0,31409` | — | — |
| **Champion Autônomo Ensemble `v3`** | **`0,46241`** | **`0,14900`** | **`0,02266`** | **`0,40522`** | **`0,72328`** | **`0,32167`** | *Referência Campeã* | — |

* **Controle contra *Overfitting the Dev Set*:** O deslocamento relativo de `Log-Loss` entre `D_val` (`0,44687`) e `D_test_oot` (`0,46241`, um ano depois e com prevalência base superior) foi de apenas **`3,48%`** (`<< 12%`), integralmente explicado pelo aumento de taxa base de inadimplência da safra 2017.

---

## 4. Diagnóstico de Matrizes de Confusão Duplas e Resíduos de Severidade (`LGD` & `EAD`)

1. **Matrizes de Confusão Normalizadas no Limiar Congelado $\tau^* = 0{,}2000$ (`Alto Risco = 1`):**
   * *Normalizada por Linha (Sensibilidade / Especificidade):* Bons pagadores aprovados (`TNR`) = **`68,59%`** (`FPR = 31,41%`); Inadimplentes barrados no corte puro de PD (`TPR`) = **`63,40%`** (`FNR = 36,60%`).
   * *Normalizada por Coluna (Valor Preditivo):* Adimplência na carteira abaixo de $\tau^*$ (`NPV`) = **`87,53%`** (`default = 12,47%`); Inadimplência real nos barrados (`PPV`) = **`35,03%`** (`1,66x` o prior base).
2. **Diagnóstico de Resíduos de Severidade nos `40.783` Inadimplentes Reais de `D_test_oot`:**
   * **`CascadeLGDModel`:** `MAE = 0,1226`, `MedAE = 0,0706`, `RMSE = 0,2175` — excelente aderência mediana diante da bimodalidade de recuperações.
   * **`Huber EAD Regressor`:** `MAE = 0,1873`, `MedAE = 0,1734`, `RMSE = 0,2246` — erros limitados e bem-comportados em $[0, 1]$.

---

## 5. Certificação de Calibração e Viabilidade Financeira pelo Valor Esperado

* **Calibração OOT Certificada:** `Brier Score = 0,14900 <= 0,15` e **`ECE = 0,02266 <= 0,05`** (enquanto o *scorecard* legado da plataforma $B_{2b}$ violou o teto com `ECE = 0,05080`).

| Política Avaliada em `D_test_oot` (`US$ 2.712,33M` Solicitados) | % Aprovado | Volume (`US$ M`) | Default Carteira | Perdas Evitadas (`US$ M`) | PnL Líquido Realizado (`US$ M`) | ROI Anualizado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Status Quo — Aprovar 100%** | `100,00%` | `2.712,33` | `21,08%` | `0,00` | `-137,97` | `-1,12%` |
| **1. Corte Heurístico $B_{2a}$ (`FICO × DTI × Prazo`)** | `75,18%` | `1.876,24` | `16,60%` | `240,17` | `-26,85` | `-0,36%` |
| **2. Política Autônoma `v3` (`IR_min <= 36%` & `PD <= 20%`)** | **`49,40%`** | **`1.171,03`** | **`10,51%`** | **`386,81`** | **`+24,13`** | **`+0,68%`** |
| **3. Coorte Direta Já Precificada Acima de $\text{IR}_{\min}$** | `10,66%` | `236,18` | `12,83%` | `443,25` | `+7,13` | `+1,00%` |

*(Nota metodológica anti-dupla-contagem: `Perdas Evitadas` é reportado apenas como indicador informativo de risco; o `PnL Líquido Realizado` contabiliza exclusivamente fluxos reais de caixa dos contratos aprovados contra o estado basal neutro `Recusar = US$ 0`.)*

---

## 6. Avaliação Granular por Fatias (*Slicing*), *Mix-Rate* e Equidade (*Fairness*)

* **Vitória Unânime em 100% das Fatias (`19/19` segmentos):** O `Champion v3` superou $B_{2a}$ em `36m` (`0,42332` vs `0,45449`), `60m` (`0,61158` vs `0,65514`), `MORTGAGE`, `OWN`, `RENT`, todas as finalidades (`debt_consolidation`, `credit_card`, `home_improvement`, `other`), `Individual`, `Joint App`, todas as 4 macrorregiões dos EUA (`Midwest`, `Northeast`, `South`, `West`) e todas as 3 faixas de renda (`Low`, `Mid`, `High`).
* **Decomposição *Mix-Rate* (`D_val` $\to$ `D_test_oot` por prazo):** $\Delta\text{Default} = +1{,}196\text{ p.p.} = +1{,}613\text{ p.p. (Efeito Taxa)} - 0{,}441\text{ p.p. (Efeito Mix)} + 0{,}024\text{ p.p. (Interação)}$ $\implies$ **Paradoxo de Simpson ausente (`False`)**.
* **Equidade & *Anti-Compression-Bias*:** Nas macrorregiões geográficas, $\Delta_{DP} = 0{,}0372$, **$\Delta_{EO} = 0{,}0297 \le 0{,}10$** e $\Delta_{PP} = 0{,}0258$. Em `application_type` (`Individual` vs `Joint App`), a paridade preditiva manteve-se estrita ($\Delta_{PP} = 0{,}0151$), refletindo fielmente a maior alavancagem real de propostas conjuntas (`24,43%` vs `20,81%`). Zero *Compression Bias* detectado no estudante destilado (`False`).

---

## 7. Suíte Comportamental ($MFT, INV, DIR$), `TreeSHAP`, `1D ALE` e Contrafactuais

1. **Testes Comportamentais Caixa-Preta:**
   * **`MFT` (`100%` aprovado):** Perfil *Super-Prime* recebeu `PD = 8,23%` (`APPROVE_AT_REQUESTED_RATE`), enquanto perfil *Subprime* estressado recebeu `PD = 75,75%` (`REJECT`).
   * **`INV` (`100,0%` de invariância estrita):** Alterar `request_id`, injetar `meta_legacy_grade = 'G'` ou proxy sintético produziu variação máxima `0,0` nos scores.
   * **`DIR` (`99,6%` de conformidade direcional):** `100,0%` de monotonicidade sob `+50 pts` de FICO e `99,2%` sob `+10 p.p.` de DTI.
   * **Estresse de Ruído (`1%` Gaussiano):** Queda relativa de `PR-AUC` = **`0,0%`** (`<= 20%`).
2. **Auditoria Causal `TreeSHAP` e `1D ALE`:**
   * Maior participação individual no `|SHAP|`: `int_rate` (`17,68%` `<< 90%`), seguida por `term` (`6,50%`), `acc_open_past_24mths` (`5,60%`), `dti` (`4,26%`), `fico_range_low` (`4,25%`), `term_x_home` (`3,93%`), `addr_state_clean` (`3,81%`) e `annual_inc` (`3,56%`). **Zero presença de *Colliders* ou *Bad Controls***.
   * As curvas **1D ALE** confirmaram efeito puro estritamente decrescente para `fico_mean` (`+0,33 p.p.` em `664` $\to$ `-0,50 p.p.` em `765`) e estritamente crescente para `dti` (`-1,99 p.p.` em `5%` $\to$ `+3,66 p.p.` em `32,5%`) e `installment_to_income`, sem viés de extrapolação sob colinearidade.
3. **Explicações Contrafactuais de Fronteira:**
   * Exemplo real (`loan_id = 24284394`): Proposta de `60 meses` e `US$ 16.000` (`PD = 15,56%`, $\text{IR}_{\min} = 24{,}40\%$, `REJECT`) converte-se imediatamente para **`APPROVE_AT_REQUESTED_RATE`** ao reestruturar para `36 meses` e `US$ 12.000` (`PD = 8,90%`, $\text{IR}_{\min} = 11{,}51\%$).

---

## 8. Protocolo de Avaliação Online (*Test in Production*) e Governança

* **Estratégia de Liberação:** *Shadow Deployment* (`48h` auditando $D_{\text{KS}}$ e latência) $\to$ *Canary Release* (`10% -> 25% -> 50%`) $\to$ **Experimento Controlado Fatorial $2 \times 2$** (`Modelo v3 vs Champion/B2` $\times$ `Oferta de Repricing Causal vs Taxa Fixa`), alocado por hash criptográfico determinístico do `applicant_id` (*SUTVA* preservada).
* **Tamanho Amostral Travado Ex-Ante:** $N_{\min} = 24.615$ contratos resolvidos por comparação principal e $N_{2\times 2} = 98.460$ contratos para interação ($\alpha = 0{,}05$, poder $80\%$, $MDE = 0{,}50\text{ p.p.}$), acompanhado de auditoria $\chi^2$ diária contra *Sample Ratio Mismatch (SRM)* e *Circuit Breakers* automáticos.

---

## 9. Checklist Eliminatório de Garantia de Qualidade (`QA-01` a `QA-08`)

| ID QA | Critério Eliminatório | Evidência Auditada em `model_blessing_v3.json` | Status |
| :--- | :--- | :--- | :---: |
| **QA-01** | Consumo único de `D_test_oot`, *Priors* naturais e *Zero-Skew* | `SHA-256` íntegro; leitura única; *Golden Skew* = `0,0` | `APROVADO` |
| **QA-02** | Superioridade via *Bootstrapping* pareado ($B=1.000$) + FDR | Supera $B_0\text{–}B_3$ e $B_{2b}$ (`p_FDR = 0,00228`); shift `3,48%` | `APROVADO` |
| **QA-03** | Diagnóstico de `PR-AUC` e resíduos de severidade `LGD`/`EAD` | `PR-AUC = 0,40522`; `LGD MAE = 0,1226`; `EAD MAE = 0,1873` | `APROVADO` |
| **QA-04** | Calibração certificada, $\tau^*$ congelado e ROI líquido $> 0$ | `Brier = 0,1490`, `ECE = 0,0227`; ganho `+US$ 162,05M` pós-TCO | `APROVADO` |
| **QA-05** | Aprovação em todas as fatias, *Mix-Rate* e *Fairness* | `19/19` fatias vencidas; Simpson `False`; $\Delta_{EO} = 0{,}0297 \le 0{,}10$ | `APROVADO` |
| **QA-06** | Suíte Comportamental ($MFT, INV, DIR$) e DAG limpo | `MFT=1,0`, `INV=1,0`, `DIR=0,996`, ruído `0,0%`; máx SHAP `17,68%` | `APROVADO` |
| **QA-07** | Conformidade física nas *Gating Metrics* | `p99 = 99,03 ms <= 120 ms`; artefato `5,06 MB <= 150 MB` | `APROVADO` |
| **QA-08** | Diretiva `ModelBlessing`, *Model Card* e Plano A/B dimensionado | `BLESSED = true` emitido + [model_card.md](file:///Users/pmusachio/Repos/99-loans-credit-policies/docs/crisp/model_card.md) publicado | `APROVADO` |

**Handoff Formal:** Candidato homologado (`BLESSED = TRUE`) e liberado para ativação no microsserviço produtivo e certificação sob carga na **Etapa 6 — Model Deployment**.
