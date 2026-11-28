<p align="center">
  <img src="docs/assets/cover.jpg" alt="Política de Crédito, Precificação Causal e Monitoramento Contínuo" width="100%">
</p>

# Política de Crédito, Precificação Causal e Monitoramento Contínuo

Sistema de **concessão de crédito pessoal sem garantia, precificação baseada em risco (*Risk-Based Pricing*) e monitoramento longitudinal (`2018–2020Q3`)** construído sobre `2,93M` de contratos aceitos e `27,6M` de propostas recusadas do **Lending Club (`2007–2020Q3`)**.

---

## 1. Problema de Negócio e Objetivo

No crédito sem garantia, um único *default* consome a margem de dezenas de bons pagadores. Nosso objetivo é substituir rankings simples de inadimplência e *scores* legados por uma política de crédito que precifique a perda esperada e o efeito causal dos juros sobre o cliente:

```mermaid
flowchart LR
    A["Score isolado de PD"] --> B["Estima perda completa (PD × EAD × LGD)"]
    B --> C["Desconta efeito causal dos juros (Double ML)"]
    C --> D["Define taxa mínima (IR_min) ou recusa (> 36%)"]
```

---

## 2. Dados, Isolamento Temporal e Achados Exploratórios

Ingerimos via `kagglehub` + `DuckDB` as bases públicas de **Aceitos (`ethon0426/lending-club-20072020q1`)** e **Recusados (`wordsforthewise/lending-club`)**, aplicando corte cronológico com embargos para impedir vazamento de ciclos futuros:

```mermaid
flowchart LR
    RAW["Base Bruta (2,93M aceitos + 27,6M recusados)"] --> CLEAN["Higienização pré-originação"]
    CLEAN --> TR["Treino (2007–2015Q2)"]
    TR --> VAL["Validação e Calibração (2015Q4–2016)"]
    VAL --> OOT["Teste Cego OOT (2017)"]
    OOT --> MON["Monitoramento (2018–2020Q3)"]
```

### O Que os Dados Revelaram (e Mudou Nossa Engenharia)

![Viés de Seleção e Censura à Direita](reports/figures/fig02_reject_bias_and_censoring.png)

* **Viés severo de seleção:** Propostas recusadas concentram `FICO < 660` e `DTI` extremo $\rightarrow$ treinar só nos aprovados subestima o risco na borda de corte.
* **Armadilha do prazo longo:** Contratos de `60m` dobram o *default* real frente a `36m` (`17,34%` $\rightarrow$ **`35,35%`**) e amortizam mais devagar.
* **Censura à direita (*Right-Censoring*):** Na janela de monitoramento `2020`, **`97,09%`** da safra ainda estava em aberto (`Current` $\neq$ adimplente).

![Mudança Estrutural de Regime no Monitoramento](reports/figures/fig08_quarterly_regime_shift.png)

* **Mudança brusca de regime (`2020Q2–Q3`):** Retração **`> 75%`** no volume originado, salto defensivo do `FICO` aprovado para **`715–724`** (*flight-to-quality*) e disparo de renegociações/acordos (`hardship_flag`) ocultado pela censura temporal.

---

## 3. Preparação e Modelagem: O Que Cada Modelo Responde

Em vez de um único classificador, combinamos pré-processamento *stateless* com **quatro modelos acoplados** — cada um respondendo a uma pergunta de negócio específica:

```mermaid
flowchart LR
    IN["Proposta na Originação"] --> PREP["Features Stateless + Pesos IPW"]
    PREP --> MOD["Modelos Acoplados (PD + LGD + EAD + Double ML)"]
    MOD --> EL["Perda Esperada Composta"]
    EL --> IR["Taxa Mínima Viável (IR_min)"]
```

| Componente | Pergunta que Resolve | Benefício Prático vs. Abordagem Comum |
| :--- | :--- | :--- |
| **Transform *Stateless* + Flags MNAR** | Como evitar divergência entre treino e produção? | Mesma função pura no lote e na API (`0,0` de *skew*); trata ausência de histórico como sinal real, não média. |
| **Reject Inference (`IPW` Truncado)** | Como corrigir o viés de quem nunca foi aprovado? | Repondera a fronteira *subprime* (`[0,79; 7,47]`) sem inventar rótulos falsos e sem distorcer `Val`/`Test`. |
| **Ensemble GBDT Monotônico + Platt** | Qual a chance real de inadimplência (`PD`)? | Garante `DTI ↑ ⇒ PD ↑` e `FICO ↑ ⇒ PD ↓`, com probabilidade calibrada (`ECE = 0,0227`). |
| **Cascade LGD (2 Estágios) + Huber EAD** | Quanto do saldo se perde quando o contrato quebra? | Separa a chance de recuperar algum valor da quantia recuperada (`MedAE = 0,0706`), superando regressão comum. |
| **Double Machine Learning (`DML`)** | Subir os juros aumenta quanto o risco do cliente? | Isola confundidores ($\hat{\theta}_{\text{DML}} = +1{,}1239$), evitando espiral de seleção adversa ao reajustar a taxa. |

![Calibração OOT, Importância SHAP e Monotonicidade ALE](reports/figures/fig06_shap_ale_calibration_oot.png)

---

## 4. Do Score à Política de Crédito e Resultado Financeiro

Para transformar previsão em decisão comercial, combinamos probabilidade calibrada ($\widehat{\text{PD}}_{\text{cal}}$), exposição no atraso ($\widehat{\text{EAD}}$) e perda pós-cobrança ($\widehat{\text{LGD}}$) na severidade esperada $\lambda = \widehat{\text{PD}}_{\text{cal}} \times \widehat{\text{EAD}} \times \widehat{\text{LGD}}$. A partir dela, calculamos a **taxa mínima de equilíbrio ($\text{IR}_{\min}$)** que paga o custo operacional ($c = 0{,}20\%$), o retorno mínimo sobre o capital ($h = 2{,}5\%\text{ a.a.}$) e a própria perda esperada:

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r^*)}{1 - \lambda(\mathbf{x}, r^*)}$$

```mermaid
flowchart LR
    S["Score Calibrado + IR_min"] --> G{"PD <= 20% e IR_min <= 36% a.a.?"}
    G -- "Taxa pedida já cobre risco" --> D1["Aprova na Taxa Pedida (10,7%)"]
    G -- "Taxa abaixo do piso" --> D2["Aprova c/ Reajuste ou 36m (38,7%)"]
    G -- "Acima do limite" --> D3["Recusa Proposta (50,6%)"]
```

![Fronteira Algébrica de Taxa Mínima Viável](reports/figures/fig01_ir_min_frontier.png)

### 4.1. Como o Score Vira Regra de Negócio (`OOT 2017` | `193.482` contratos)

Agrupando os contratos da safra cega de `2017` em cinco faixas de risco (`A` a `E`), fica claro por que a carteira original dava prejuízo e como cada faixa é tratada pela política:

| Faixa de Risco (Rating) | Contratos | Score `PD` Médio | Inadimplência Real | Taxa Pedida | Taxa Mínima (`IR_min`) | Regra Prática da Política | Resultado Antes (`100%` Aprov.) | Resultado Após a Política |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **A — Muito Baixo** | `45.184` | `5,31%` | `6,15%` | `8,03%` | `11,14%` | **Aprova `99,7%`** (`12,4%` direto + `87,3%` c/ ajuste de piso) | `+US$ 18,07M` | **`+US$ 18,17M`** |
| **B — Baixo** | `35.953` | `11,10%` | `13,04%` | `10,95%` | `14,06%` | **Aprova `90,3%`** (`21,4%` direto + `68,9%` c/ reajuste) | `+US$ 3,02M` | **`+US$ 5,22M`** |
| **C — Moderado** | `36.559` | `16,56%` | `19,56%` | `12,92%` | `17,93%` | **Seletiva (`45,5%` aprov.)**: exige `r* >= IR_min` ou migra `60m → 36m` | `-US$ 11,72M` | **`+US$ 0,61M`** |
| **D — Alto** | `37.697` | `23,92%` | `27,10%` | `15,16%` | `24,87%` | **Restritiva (`3,9%` aprov.)**: barra contratos com `PD > 20%` | `-US$ 37,76M` | **`+US$ 0,13M`** |
| **E — Extremo** | `38.089` | `39,22%` | `41,87%` | `19,89%` | `41,17%` | **Bloqueio total (`0,0%` aprov.)**: nem `36% a.a.` paga o risco | `-US$ 109,57M` | **`US$ 0,00M`** |
| **Total da Carteira** | **`193.482`** | **`18,82%`** | **`21,08%`** | **`13,44%`** | **`22,06%`** | **`49,4%` aprovados \| `10,51%` de inadimplência final** | **`-US$ 137,97M`** | **`+US$ 24,13M`** |

### 4.2. Como Mantemos o Ganho Esperado em Cada Decisão

* **Não perdemos bons clientes por preço mal calibrado (`A` e `B`):** Nas duas melhores faixas (`81 mil` contratos), a inadimplência é baixa, mas parte dos clientes pedia taxas abaixo do piso operacional. Em vez de recusar, ajustamos a oferta para a taxa mínima recomendada, elevando o ganho dessas faixas de `+US$ 21,09M` para **`+US$ 23,39M`**.
* **Revertemos o prejuízo da faixa intermediária sem seleção adversa (`C`):** A faixa `C` perdia `-US$ 11,72M` porque cobrava `12,92%` quando o risco exigia `17,93%`. Ao recalcular a taxa já descontando o aumento causal de risco da parcela maior (*Double ML*: cada `+1 p.p.` de juros soma `+1,12 p.p.` na `PD`) ou encurtar prazos de `60m` para `36m`, aprovamos os `45,5%` viáveis e viramos a faixa para **`+US$ 0,61M`**.
* **Estancamos a cauda onde subir juros não funciona (`D` e `E`):** Nos `50,6%` recusados pela política, a inadimplência real comprovada foi de **`31,39%`** (`-US$ 162,10M` de resultado líquido negativo evitado). Nessa região, cobrar mais caro apenas agrava a quebra; o bloqueio protege o capital e deixa **todas as cinco faixas de rating no azul (`PnL >= 0`)**.

![Fronteira Eficiente de Lucro Realizado e Escala de Ratings](reports/figures/fig07_efficient_frontier_and_ratings.png)

### 4.3. Comparativo Direto entre Políticas na Mesma Carteira (`US$ 2,70 Bilhões`)

| Política Aplicada na Safra `OOT 2017` | % Aprovados | Volume Concedido | Inadimplência Real | Perdas Brutas Evitadas | Resultado Líquido (`PnL`) | Retorno Anual (`ROI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Status Quo — Aprovar `100%` da Safra** | `100,0%` | `US$ 2.696,6M` | `21,08%` | `US$ 0,0M` | **`-US$ 137,97M`** | `-1,13% a.a.` |
| **Regra Tradicional (`FICO × DTI × Prazo`)** | `75,2%` | `US$ 1.864,3M` | `16,60%` | `US$ 240,2M` | **`-US$ 26,85M`** | `-0,36% a.a.` |
| **Política pelo `Grade` Oficial (Lending Club)** | `70,6%` | `US$ 1.695,7M` | `15,02%` | `US$ 297,2M` | **`-US$ 7,01M`** | `-0,07% a.a.` |
| **Nossa Política (`Score + IR_min <= 36%`)** | **`49,4%`** | **`US$ 1.163,6M`** | **`10,51%`** | **`US$ 386,8M`** | **`+US$ 24,13M`** | **`+0,69% a.a.`** |
| ↳ *Aprovados direto na taxa pedida* | `10,7%` | `US$ 235,2M` | `12,83%` | — | `+US$ 7,13M` | `+1,01% a.a.` |
| ↳ *Aprovados com reajuste de taxa/prazo* | `38,7%` | `US$ 928,4M` | `9,87%` | — | `+US$ 17,00M` | `+0,61% a.a.` |

---

## 5. Produção, Monitoramento de Deriva e Retreinamento Contínuo (`2018–2020Q3`)

```mermaid
flowchart LR
    API["API de Decisão"] --> GATE["Validação de Contratos e Sensores"]
    GATE --> DRIFT["Filtro de Deriva (FDR × SHAP)"]
    DRIFT --> AUD["Auditoria de Safra em Maturação"]
    AUD --> CT["Retreinamento Contínuo (Challenger CT)"]
```

![Deriva Multivariada e Governança Anti-Fadiga](reports/figures/fig09_multivariate_drift_and_shap_filter.png)

![Adaptação Pós-Drift do Challenger CT sem Esquecimento Catastrófico](reports/figures/fig10_continual_training_champion_vs_challenger.png)

* **Zero fadiga de alertas:** `FDR Benjamini-Yekutieli × SHAP` suprime `6` variáveis ruidosas sem impacto relevante no score e foca a operação apenas em `int_rate`, `fico_range_low` e `annual_inc`, enquanto `PCA-MMD²` (`+65%`) e *Spot-the-Diff* (`AUC = 0,8422`) capturam mudanças conjuntas no perfil das novas safras.
* **Evolução sem esquecimento:** Nas safras maturadas pós-deriva (`2018H2`), o **Challenger CT** (*Replay Buffer* + `IPW`) ganha **`+1,20 p.p.` de `PR-AUC`** ($p = 0{,}001$) mantendo a memória intacta na âncora histórica de `2017` ($\Delta\text{Log-Loss} = +0{,}0049 \le 0{,}0050$).

---

## 6. Como Executar Localmente com `uv`

```bash
# 1. Cria/carrega o ambiente virtual (.venv) e instala todas as dependências necessárias
uv sync --all-groups

# 2. Abre e executa o notebook já configurado com os modelos pré-treinados (USE_PRETRAINED_MODELS = True)
uv run jupyter lab notebooks/loans_credit_policies.ipynb
```
