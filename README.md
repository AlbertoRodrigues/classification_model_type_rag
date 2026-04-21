# Intro

Protótipo de classificador de intenção para um fluxo de RAG financeiro. Dada uma pergunta do usuário, decide se ela fala sobre um **ativo específico** (ex.: "vale a pena investir em PETR4?") ou é uma **pergunta geral** (ex.: "o que é renda fixa?"). O objetivo é rotear a consulta para o recuperador correto no RAG.

## Estrutura do repositório

| Arquivo | Papel |
|---|---|
| `data.py` | Gera dados sintéticos a partir de listas de ativos e templates de perguntas. Rótulo `1` = ativo específico, `0` = pergunta geral. |
| `models.py` | Fábrica de `TfidfVectorizer` e de três classificadores: `LogisticRegression` e `MultinomialNB` (ambos calibrados via `CalibratedClassifierCV`) e `RandomForestClassifier`. |
| `evaluation.py` | Métricas: accuracy, Brier score, precision/recall em threshold 0.5 e análise de extremos (precision e coverage em thresholds 0.8, 0.85, 0.9, 0.95). |
| `main.py` | Pipeline ponta a ponta: gera dados → split → treina cada modelo → mede latência de treino e inferência → imprime tabela comparativa. |
| `main.ipynb` | Versão em notebook do `main.py`. |

## Como rodar

```bash
python main.py
```

## Resultado da tabela final

Saída do `main.py` (50 exemplos sintéticos, split 70/30, `random_state=42`). Valores podem variar entre execuções pois a geração de dados não fixa seed.

```
Resumo comparativo (extremos em prob > 0.9 e prob < 0.1)
modelo           prec_pos(>0.9)  prec_neg(<0.1)   train_lat(s)   infer_lat(s)   cov_pos   cov_neg
-------------------------------------------------------------------------------------------------
logreg                    1.000           1.000       0.037071       0.002290     0.067     0.200
naive_bayes               1.000             n/a       0.037376       0.002969     0.067     0.000
random_forest             1.000           1.000       0.156377       0.016550     0.067     0.267
```

### Leitura das colunas

- **prec_pos(>0.9)**: precision da classe 1 quando o modelo prevê com probabilidade acima de 0.9.
- **prec_neg(<0.1)**: precision da classe 0 quando a probabilidade está abaixo de 0.1.
- **train_lat(s)** / **infer_lat(s)**: latências medidas com `time.perf_counter()` em segundos.
- **cov_pos** / **cov_neg**: fração do conjunto de teste que cai em cada zona de alta confiança.
- **n/a**: nenhum exemplo do teste atingiu aquele extremo de probabilidade.

### Observações

- Os três modelos acertam 100% nos extremos quando há exemplos — indicando que as regiões de alta confiança são confiáveis para roteamento direto no RAG.
- `random_forest` é o mais lento em treino e inferência (~4× o logreg/NB) e tende a cobrir mais a zona negativa.
- `naive_bayes` empurra menos amostras para o extremo negativo (cov_neg baixa ou zero) — é mais "tímido" para afirmar com alta confiança que a pergunta é geral.
- Com apenas 50 exemplos, os números têm variância alta. Para decisões de produção, aumentar `n` em `gerar_dados()` e usar validação cruzada.
