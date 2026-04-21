from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data import gerar_dados
from models import create_tfidf, create_models
from evaluation import evaluate_model


def main():
    X, y = gerar_dados(50)

    print("=========================")
    print("Dados gerados")
    print("=========================")
    print(f"Total de exemplos: {len(X)}")
    print(f"Classe 1 (ativos específicos): {(y == 1).sum()}")
    print(f"Classe 0 (perguntas gerais):   {(y == 0).sum()}")
    print("\nAmostras de texto:")
    for i in range(3):
        print(f"  [{y[i]}] {X[i]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print("\n=========================")
    print("Split treino/teste")
    print("=========================")
    print(f"Treino: {len(X_train)} exemplos")
    print(f"Teste:  {len(X_test)} exemplos")

    tfidf = create_tfidf()
    models = create_models()

    print("\nModelos disponíveis:", list(models.keys()))

    for name, model in models.items():
        print(f"\n====================")
        print(f"Modelo: {name}")
        print(f"====================")

        pipeline = Pipeline([
            ("tfidf", tfidf),
            ("clf", model)
        ])

        print("Treinando pipeline (TF-IDF + classificador)...")
        pipeline.fit(X_train, y_train)
        print("Treino concluído.")

        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = (probs > 0.5).astype(int)

        print(f"\nProbabilidades (primeiras 5): {probs[:5].round(3)}")
        print(f"Predições (primeiras 5):      {preds[:5]}")
        print(f"Valores reais (primeiros 5):  {y_test[:5]}\n")

        evaluate_model(y_test, probs)

    print("\n=========================")
    print("Avaliação finalizada para todos os modelos")
    print("=========================")


if __name__ == "__main__":
    main()
