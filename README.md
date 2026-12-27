# 💳 Previsão de Inadimplência em Cartões de Crédito

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4)
![SHAP](https://img.shields.io/badge/SHAP-explicabilidade-8A2BE2)
![Licença](https://img.shields.io/badge/Licença-MIT-green)

> Modelo completo de risco de crédito que prevê a inadimplência no mês seguinte, ajusta o limiar de decisão conforme os custos do negócio e explica cada previsão com SHAP.

## 📋 Índice
- [Problema de negócio](#-problema-de-negócio)
- [Base de dados](#-base-de-dados)
- [Estrutura do projeto](#️-estrutura-do-projeto)
- [Metodologia](#-metodologia)
- [Resultados](#-resultados)
- [Explicabilidade do modelo (SHAP)](#-explicabilidade-do-modelo-shap)
- [Como executar](#-como-executar)
- [Principais conclusões](#-principais-conclusões)
- [Licença](#-licença)

## 🎯 Problema de negócio
Emissores de cartões de crédito perdem dinheiro quando um cliente deixa de pagar. Identificar clientes de alto risco antes da inadimplência permite que o banco reduza limites de crédito, ofereça renegociação ou priorize cobranças — ações que podem custar bem menos do que assumir uma dívida não paga.

Um modelo de inadimplência classifica os clientes de acordo com a probabilidade de não pagamento. A decisão de negócio é **onde definir o limite de classificação**. Um limiar baixo identifica mais inadimplentes (*recall* alto), mas também sinaliza mais clientes que pagariam (*precisão* baixa); um limiar alto faz o contrário. Com classes desbalanceadas e custos de erro assimétricos, o corte padrão de 0,5 raramente é a melhor escolha.

Este projeto implementa o fluxo completo — dos dados brutos a uma política de decisão — e expressa a escolha do limiar em termos de **custo financeiro esperado** (R$).

## 📊 Base de dados
**[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)** — 30 mil clientes de cartão de crédito de Taiwan, entre abril e setembro de 2005.

| Grupo | Variáveis |
|---|---|
| Crédito | `LIMIT_BAL` (limite de crédito) |
| Dados demográficos | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` |
| Situação dos pagamentos | `PAY_1`…`PAY_6` (meses de atraso, de setembro a abril) |
| Faturas | `BILL_AMT1`…`BILL_AMT6` |
| Pagamentos realizados | `PAY_AMT1`…`PAY_AMT6` |
| **Alvo** | `DEFAULT` — inadimplência no mês seguinte (1 = sim) |

Após a remoção de 35 linhas duplicadas exatas, restam **29.965 clientes**, com uma **taxa de inadimplência de 22,1%** (classes desbalanceadas).

![Distribuição do alvo](images/01_target_distribution.png)

<details>
<summary>Mais gráficos da análise exploratória</summary>

![Distribuição por idade](images/02_age_distribution.png)
![Mapa de calor das correlações](images/03_correlation_heatmap.png)
![Importância das variáveis](images/07_feature_importance.png)
</details>

## 🏗️ Estrutura do projeto
```text
credit_default_project/
├── data/
│   └── raw/                  # Base da UCI, baixada automaticamente e ignorada pelo Git
├── notebooks/
│   └── credit_default_analysis.ipynb    # Notebook com a análise detalhada
├── src/
│   ├── __init__.py
│   ├── data_processing.py    # Carregamento, limpeza, criação de variáveis e divisão dos dados
│   ├── train.py              # Pipelines, validação cruzada, ajuste do limiar e salvamento dos modelos
│   └── evaluate.py           # Métricas de teste, análise de limiar e custo, geração de gráficos
├── images/                   # Gráficos gerados e incluídos neste README
├── reports/
│   ├── model_card.md         # Ficha do modelo
│   └── metrics.json          # Métricas completas do conjunto de teste, geradas pelo projeto
├── requirements.txt
├── .gitignore
└── README.md
```

## 🔬 Metodologia

### Prevenção de vazamento de dados
- A coluna `ID` é removida, pois não tem significado preditivo.
- O **conjunto de teste (20%) é separado** antes da modelagem e usado apenas uma vez, na avaliação final.
- A normalização fica **dentro de um `Pipeline` do scikit-learn**, sendo reajustada em cada partição de treinamento.
- O limiar de decisão é ajustado com **previsões fora da amostra (*out-of-fold*) do conjunto de treinamento**, sem usar o conjunto de teste.
- Todas as variáveis derivadas são calculadas a partir do histórico individual de cada cliente, sem estatísticas globais do conjunto de dados.

### Engenharia de variáveis
| Variável | Descrição |
|---|---|
| `UTIL_RATE` | Média das faturas dividida pelo limite de crédito, restringida ao intervalo [0, 1] |
| `PAY_TREND` | Soma de `PAY_1`…`PAY_6` — medida acumulada dos atrasos nos pagamentos |
| `AVG_BILL_AMT` | Média das seis faturas |
| `AVG_PAY_AMT` | Média dos seis pagamentos |
| `HIGH_EDUCATION` | 1 se a escolaridade for pós-graduação ou universidade |

Códigos de categoria sem documentação (`EDUCATION` 0/5/6 e `MARRIAGE` 0) são agrupados na categoria “outros”.

### Seleção de modelos
| Modelo | Motivo |
|---|---|
| Regressão Logística (`C=0.1`) | Base interpretável e adequada a contextos regulatórios |
| Random Forest (200 árvores, profundidade 8) | Captura relações não lineares e interações; é robusto a valores extremos |
| XGBoost (200 árvores, profundidade 5, taxa de aprendizado 0,05) | Algoritmo de *gradient boosting* para dados tabulares |

Os modelos são comparados com **validação cruzada estratificada de 5 partições**, usando ROC-AUC. O melhor resultado médio de validação cruzada determina o modelo selecionado.

### Otimização do limiar
Em vez de usar o padrão 0,5, são avaliados limiares entre 0,10 e 0,90. O limiar escolhido maximiza o F1 nas previsões *out-of-fold* — **0,28 para o Random Forest selecionado**.

### Análise de custos do negócio
Cada tipo de erro recebe um custo:
- **Falso negativo** (inadimplente aprovado): **R$ 5.000**
- **Falso positivo** (cliente que pagaria tem o crédito negado): **R$ 200**

O custo esperado total é calculado para cada limiar: falsos negativos × 5.000 + falsos positivos × 200. A análise é feita no conjunto de teste.

## 📈 Resultados

### Comparação dos modelos
Conjunto de teste (5.993 clientes); métricas calculadas no limiar ótimo de cada modelo:

| Modelo | ROC-AUC na validação cruzada | ROC-AUC no teste | Limiar | F1 | Precisão | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística | 0,724 ± 0,010 | 0,716 | 0,29 | 0,493 | 0,527 | 0,463 |
| **Random Forest** ⭐ | **0,785 ± 0,008** | 0,772 | 0,28 | **0,537** | 0,527 | **0,548** |
| XGBoost | 0,784 ± 0,008 | **0,777** | 0,29 | 0,530 | 0,525 | 0,535 |

O Random Forest foi selecionado com base na ROC-AUC média da validação cruzada. O XGBoost apresenta resultado próximo; a diferença está dentro de um desvio-padrão.

### Curvas ROC
![Curvas ROC](images/04_roc_curves.png)

### Matriz de confusão do melhor modelo
![Matriz de confusão](images/05_confusion_matrix.png)

### Curva precisão-recall
![Curva precisão-recall](images/06_precision_recall_curve.png)

### Análise do limiar
![Análise do limiar](images/09_threshold_analysis.png)

### Análise de custo do negócio
![Custo do negócio](images/10_business_cost_analysis.png)

| Política (Random Forest) | Limiar | Recall | Precisão | Custo esperado |
|---|---:|---:|---:|---:|
| Corte padrão | 0,50 | 0,361 | — | R$ 4.287.000 |
| Ótimo para F1 | 0,28 | 0,548 | 0,527 | R$ 3.125.600 |
| Ótimo para custo | 0,10 | 0,904 | 0,277 | **R$ 1.259.800** |

## 🔍 Explicabilidade do modelo (SHAP)
SHAP (*SHapley Additive exPlanations*) atribui a cada variável uma contribuição para a previsão, com base na teoria dos jogos cooperativos. O gráfico *beeswarm* abaixo apresenta, para 2.000 clientes do conjunto de teste, como valores altos ou baixos de cada variável elevam ou reduzem a probabilidade prevista de inadimplência.

![Resumo SHAP](images/08_shap_summary.png)

## 🚀 Como executar
```bash
git clone https://github.com/<seu-usuario>/credit_default_project.git
cd credit_default_project
pip install -r requirements.txt
python src/train.py      # baixa os dados, executa a validação cruzada e salva os modelos
python src/evaluate.py   # calcula métricas de teste e gera os gráficos em images/
```

## 📁 Principais conclusões
- **O comportamento recente de pagamento é o principal fator:** `PAY_1` (situação de setembro) e `PAY_TREND` são as duas variáveis mais importantes no Random Forest (24,9% e 15,9% da importância).
- **Um mês de atraso já faz diferença:** a taxa de inadimplência é de aproximadamente 13% para clientes sem atraso (`PAY_1` ≤ 0), 34% para um mês de atraso e 69% para dois meses.
- **Os modelos baseados em árvores superam o modelo linear:** ROC-AUC de validação cruzada de 0,785, em comparação com 0,724, indicando padrões de risco não lineares.
- **O limiar de 0,5 tem custo elevado:** identifica apenas 36% dos inadimplentes. Reduzir o limiar para o ótimo de F1, 0,28, eleva o *recall* para 55% e reduz o custo esperado em **27%** (de R$ 4,29 milhões para R$ 3,13 milhões).
- **Com custos assimétricos (25:1), uma triagem mais rigorosa compensa:** o limiar de 0,10 identifica 90% dos inadimplentes e reduz o custo esperado em **71%** em relação ao corte padrão.

## 📝 Licença
Este projeto está licenciado sob a licença MIT.
