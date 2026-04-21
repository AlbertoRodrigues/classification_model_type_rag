import random
import numpy as np

ATIVOS = [
    "PETR4", "VALE3", "ITUB4", "BBAS3", "MGLU3",
    "ações da Petrobras", "ações da Vale", "ações do Itaú",
    "ETF BOVA11", "ETF IVVB11", "Tesouro Selic", "Tesouro IPCA",
    "fundos imobiliários", "FII HGLG11", "criptomoeda bitcoin",
    "ethereum", "ouro", "dólar", "renda fixa", "CDB"
]

TEMPLATES_ATIVOS = [
    "vale a pena investir em {}?",
    "qual o preço atual de {}?",
    "é um bom momento para comprar {}?",
    "qual a previsão para {}?",
    "devo vender {} agora?",
    "qual o rendimento de {}?",
    "{} está valorizando?",
    "{} paga dividendos?",
    "qual o histórico de {}?",
    "{} é um bom investimento?"
]

TEMPLATES_GERAIS = [
    "como começar a investir?",
    "o que é renda fixa?",
    "o que é renda variável?",
    "qual a diferença entre ações e fundos?",
    "como funciona o mercado financeiro?",
    "o que é diversificação?",
    "vale a pena investir no longo prazo?",
    "como reduzir risco nos investimentos?",
    "o que é liquidez?",
    "como montar uma carteira?"
]


def gerar_dados(n=50):
    texts = []
    labels = []

    for _ in range(n // 2):
        ativo = random.choice(ATIVOS)
        template = random.choice(TEMPLATES_ATIVOS)
        texts.append(template.format(ativo))
        labels.append(1)  # ativos_especificos

    for _ in range(n // 2):
        texts.append(random.choice(TEMPLATES_GERAIS))
        labels.append(0)  # perguntas_gerais

    return texts, np.array(labels)
