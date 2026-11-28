<p align="center">
  <img src="docs/assets/cover.jpg" alt="Política de Crédito, Precificação Causal e Monitoramento Contínuo" width="100%">
</p>

# Política de Crédito, Precificação Causal e Monitoramento Contínuo

Sistema de **concessão de crédito pessoal sem garantia, precificação baseada em risco (*Risk-Based Pricing*) e monitoramento longitudinal (`2018–2020Q3`)** construído sobre `2,93M` de contratos aceitos e `27,6M` de propostas recusadas do **Lending Club (`2007–2020Q3`)**.

---

## 1. Problema de Negócio e Objetivo

No crédito sem garantia, um único *default* consome a margem de dezenas de bons pagadores. Nosso objetivo é substituir rankings simples de inadimplência e *scores* legados por uma política de crédito que precifique a perda esperada e o efeito causal dos juros sobre o cliente:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    A["Score isolado de PD"] --> B["Estima perda completa (PD × EAD × LGD)"]
    B --> C["Desconta efeito causal dos juros (Double ML)"]
    C --> D["Define taxa mínima (IR_min) ou recusa (> 36%)"]
```

---

## 2. Dados, Isolamento Temporal e Achados Exploratórios

Ingerimos via `kagglehub` + `DuckDB` as bases públicas de **Aceitos (`ethon0426/lending-club-20072020q1`)** e **Recusados (`wordsforthewise/lending-club`)**, aplicando corte cronológico com embargos para impedir vazamento de ciclos futuros:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    RAW["Base Bruta (2,93M aceitos + 27,6M recusados)"] --> CLEAN["Higienização pré-originação"]
    CLEAN --> TR["Treino (2007–2015Q2)"]
    TR --> VAL["Validação e Calibração (2015Q4–2016)"]
    VAL --> OOT["Teste Cego OOT (2017)"]
    OOT --> MON["Monitoramento (2018–2020Q3)"]
```

### O Que os Dados Revelaram (e Mudou Nossa Engenharia)

![Viés de Seleção e Censura à Direita](reports/figures/fig02_reject_bias_and_censoring_dracula.png)

* **Viés severo de seleção:** Propostas recusadas concentram `FICO < 660` e `DTI` extremo $\rightarrow$ treinar só nos aprovados subestima o risco na borda de corte.
* **Armadilha do prazo longo:** Contratos de `60m` dobram o *default* real frente a `36m` (`17,34%` $\rightarrow$ **`35,35%`**) e amortizam mais devagar.
* **Censura à direita (*Right-Censoring*):** Na janela de monitoramento `2020`, **`97,09%`** da safra ainda estava em aberto (`Current` $\neq$ adimplente).

![Mudança Estrutural de Regime no Monitoramento](reports/figures/fig08_quarterly_regime_shift_dracula.png)

* **Mudança brusca de regime (`2020Q2–Q3`):** Retração **`> 75%`** no volume originado, salto defensivo do `FICO` aprovado para **`715–724`** (*flight-to-quality*) e disparo de renegociações/acordos (`hardship_flag`) ocultado pela censura temporal.

---

## 3. Preparação e Modelagem: O Que Cada Modelo Responde

Em vez de um único classificador, combinamos pré-processamento *stateless* com **quatro modelos acoplados** — cada um respondendo a uma pergunta de negócio específica:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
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

![Calibração OOT, Importância SHAP e Monotonicidade ALE](reports/figures/fig06_shap_ale_calibration_oot_dracula.png)

---

## 4. Do Score à Política de Crédito e Resultado Financeiro

Para transformar previsão em decisão comercial, combinamos probabilidade calibrada ($\widehat{\text{PD}}_{\text{cal}}$), exposição no atraso ($\widehat{\text{EAD}}$) e perda pós-cobrança ($\widehat{\text{LGD}}$) na severidade esperada $\lambda = \widehat{\text{PD}}_{\text{cal}} \times \widehat{\text{EAD}} \times \widehat{\text{LGD}}$. A partir dela, calculamos a **taxa mínima de equilíbrio ($\text{IR}_{\min}$)** que paga o custo operacional ($c = 0{,}20\%$), o retorno mínimo sobre o capital ($h = 2{,}5\%\text{ a.a.}$) e a própria perda esperada:

$$\text{IR}_{\min}(\mathbf{x}) = \frac{h \cdot T + c + \lambda(\mathbf{x}, r^*)}{1 - \lambda(\mathbf{x}, r^*)}$$

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    S["Score ordena faixas A..E"] --> G["Verifica PD <= 20% e IR_min <= 36%"]
    G --> D1["Taxa >= IR_min: Aprova Direto (10,7%)"]
    G --> D2["Taxa < IR_min: Reajusta Taxa ou 36m (38,7%)"]
    G --> D3["Acima do Teto: Recusa Cauda (50,6%)"]
```

![Fronteira Algébrica de Taxa Mínima Viável](reports/figures/fig01_ir_min_frontier_dracula.png)

### 4.1. Passo 1 — O Score Divide os Clientes em 5 Faixas de Risco (`A` a `E`)

Na safra cega de `2017` (`193.482` contratos | `US$ 2,70 Bilhões`), o *score* ordena os clientes da menor para a maior perda esperada. Olhando cada faixa **isoladamente** antes e depois da nossa regra:

| Faixa do Score | Contratos | Score `PD` Médio | Inadimplência Real | Taxa Pedida | Taxa Mínima (`IR_min`) | Resultado Sem Filtro (`100%` Aprov.) | O Que Nossa Política Faz na Faixa | Resultado Após Nossa Política |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Faixa A** *(Muito Baixo)* | `45.184` | `5,31%` | `6,15%` | `8,03%` | `11,14%` | `+US$ 18,07M` | **Aprova `99,7%`** (garante piso `>= IR_min`) | **`+US$ 18,17M`** |
| **Faixa B** *(Baixo)* | `35.953` | `11,10%` | `13,04%` | `10,95%` | `14,06%` | `+US$ 3,02M` | **Aprova `90,3%`** (reajusta subprecificados) | **`+US$ 5,22M`** |
| **Faixa C** *(Moderado)* | `36.559` | `16,56%` | `19,56%` | `12,92%` | `17,93%` | `-US$ 11,72M` | **Aprova os `45,5%` viáveis** (`r* >= IR_min` ou `36m`) | **`+US$ 0,61M`** |
| **Faixa D** *(Alto)* | `37.697` | `23,92%` | `27,10%` | `15,16%` | `24,87%` | `-US$ 37,76M` | **Aprova só `3,9%`** (barra `PD > 20%`) | **`+US$ 0,13M`** |
| **Faixa E** *(Extremo)* | `38.089` | `39,22%` | `41,87%` | `19,89%` | `41,17%` | `-US$ 109,57M` | **Recusa `100%`** (`IR_min > 36% a.a.` inviável) | **`US$ 0,00M`** |

### 4.2. Passo 2 — Qual Política Escolher (`A`, `A–B`, `A–C`, `A–D`, `A–E`) e Como Manter o Ganho?

Em um comitê de crédito tradicional, define-se uma **política de corte acumulado pelas letras** (ex.: aprovar só `A`, aprovar `A+B`, aprovar `A+B+C`...). Veja na tabela e no gráfico abaixo o que acontece em cada degrau e **exatamente onde nossa política entra**:

![Escada de Políticas A-E vs Política Recomendada](reports/figures/fig07_efficient_frontier_and_ratings_dracula.png)

| Opção de Política na Carteira `OOT 2017` | Quais Faixas Entram? | % Aprovados | Volume Concedido | Inadimplência Real | Resultado Líquido (`PnL`) | Leitura Executiva (Trade-off Volume × Lucro) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Política A** *(Conservadora)* | Só **`A`** | `23,4%` | `US$ 590,1M` | `6,15%` | `+US$ 18,07M` | Segura, mas recusa bons clientes da faixa `B`. |
| **Política A–B** *(Moderada)* | **`A + B`** | `41,9%` | `US$ 1.033,5M` | `9,20%` | `+US$ 21,09M` | Melhor corte fixo puro, mas descarta toda a faixa `C`. |
| **⭐ Nossa Política Recomendada** | **`A + B` + metade viável de `C` (`45,5%`) e topo de `D` (`3,9%`)** | **`49,4%`** | **`US$ 1.163,6M`** | **`10,51%`** | **`+US$ 24,13M`** | **Expande volume além de `A–B` mantendo margem positiva via `IR_min <= 36%` e prazo `36m`.** |
| **Política A–C** *(Sem reajuste)* | **`A + B + C`** inteiras | `60,8%` | `US$ 1.507,7M` | `12,42%` | `+US$ 9,36M` | Aprovar `C` inteira sem filtro **derruba metade do lucro** (`C` perde `-US$ 11,72M`). |
| **Política A–D** *(Expansiva)* | **`A + B + C + D`** | `80,3%` | `US$ 2.047,4M` | `15,98%` | `-US$ 28,40M` | `D` consome todo o lucro acumulado de `A` e `B`. |
| **Política A–E** *(Aprovar `100%`)* | **`A + B + C + D + E`** | `100,0%` | `US$ 2.696,6M` | `21,08%` | `-US$ 137,97M` | `E` (`41,87%` de quebra) destrói `-US$ 109,57M` sozinha. |
| *Ref. 1 — Regra Fixa `FICO × DTI × Prazo`* | *Sem faixas `A–E`* | `75,2%` | `US$ 1.864,3M` | `16,60%` | `-US$ 26,85M` | Regras fixas deixam passar contratos longos subprecificados. |
| *Ref. 2 — `Grade` Oficial Lending Club* | *Score legado externo* | `70,6%` | `US$ 1.695,7M` | `15,02%` | `-US$ 7,01M` | Mesmo o *score* original da plataforma fecha no vermelho. |

**Resumo prático para o analista de negócios — como o ganho esperado é mantido:**
1. **Base sólida em `A` e `B`:** Aprovamos quase todos (`99,7%` de `A` e `90,3%` de `B`), garantindo que nenhum contrato saia abaixo da taxa mínima `IR_min`.
2. **Destravamento cirúrgico de `C` (onde mora o ganho extra):** Aprovar `A–C` inteira derrubaria o lucro de `+US$ 21,09M` para `+US$ 9,36M`. Em vez disso, nossa política filtra contrato a contrato dentro de `C`: aprova apenas os `45,5%` em que reajustar a taxa para `IR_min` (já descontando o impacto causal da parcela maior via *Double ML*) ou reduzir o prazo de `60m` para `36m` mantém retorno positivo — elevando o lucro total para **`+US$ 24,13M`**.
3. **Corte integral de `E` e `96%` de `D`:** Acima do teto de `36% a.a.` ou `PD > 20%`, subir juros só gera seleção adversa; recusar essa cauda evita **`US$ 386,8M`** em perdas brutas.

---

## 5. Produção, Monitoramento de Deriva e Retreinamento Contínuo (`2018–2020Q3`)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'background': '#282a36', 'mainBkg': '#44475a', 'primaryColor': '#44475a', 'primaryTextColor': '#f8f8f2', 'primaryBorderColor': '#bd93f9', 'lineColor': '#6272a4', 'secondaryColor': '#44475a', 'tertiaryColor': '#282a36'}}}%%
flowchart LR
    API["API de Decisão"] --> GATE["Validação de Contratos e Sensores"]
    GATE --> DRIFT["Filtro de Deriva (FDR × SHAP)"]
    DRIFT --> AUD["Auditoria de Safra em Maturação"]
    AUD --> CT["Retreinamento Contínuo (Challenger CT)"]
```

![Deriva Multivariada e Governança Anti-Fadiga](reports/figures/fig09_multivariate_drift_and_shap_filter_dracula.png)

![Adaptação Pós-Drift do Challenger CT sem Esquecimento Catastrófico](reports/figures/fig10_continual_training_dracula.png)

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
