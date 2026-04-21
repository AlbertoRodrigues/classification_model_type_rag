import time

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

    # Threshold usado para os extremos "próximo de 1 ou 0"
    extreme_t = 0.9
    summary = []

    for name, model in models.items():
        print(f"\n====================")
        print(f"Modelo: {name}")
        print(f"====================")

        pipeline = Pipeline([
            ("tfidf", tfidf),
            ("clf", model)
        ])

        print("Treinando pipeline (TF-IDF + classificador)...")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_latency = time.perf_counter() - t0
        print(f"Treino concluído em {train_latency:.6f} s")

        t0 = time.perf_counter()
        probs = pipeline.predict_proba(X_test)[:, 1]
        infer_latency = time.perf_counter() - t0
        preds = (probs > 0.5).astype(int)

        n_test = len(X_test)
        print(
            f"Inferência: {infer_latency:.6f} s total "
            f"({infer_latency / n_test:.6f} s/exemplo em {n_test} exemplos)"
        )

        print(f"\nProbabilidades (primeiras 5): {probs[:5].round(3)}")
        print(f"Predições (primeiras 5):      {preds[:5]}")
        print(f"Valores reais (primeiros 5):  {y_test[:5]}\n")

        evaluate_model(y_test, probs)

        pos_mask = probs > extreme_t
        neg_mask = probs < (1 - extreme_t)
        precision_pos = (y_test[pos_mask] == 1).mean() if pos_mask.sum() > 0 else float("nan")
        precision_neg = (y_test[neg_mask] == 0).mean() if neg_mask.sum() > 0 else float("nan")
        coverage_pos = pos_mask.mean()
        coverage_neg = neg_mask.mean()

        summary.append({
            "model": name,
            "precision_pos": precision_pos,
            "precision_neg": precision_neg,
            "train_latency": train_latency,
            "infer_latency": infer_latency,
            "coverage_pos": coverage_pos,
            "coverage_neg": coverage_neg,
        })

    print("\n=========================")
    print("Avaliação finalizada para todos os modelos")
    print("=========================")

    print(f"\nResumo comparativo (extremos em prob > {extreme_t} e prob < {1 - extreme_t:.1f})")
    header = (
        f"{'modelo':<15}"
        f"{'prec_pos(>0.9)':>16}"
        f"{'prec_neg(<0.1)':>16}"
        f"{'train_lat(s)':>15}"
        f"{'infer_lat(s)':>15}"
        f"{'cov_pos':>10}"
        f"{'cov_neg':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in summary:
        def fmt(v, nd):
            return "   n/a" if v != v else f"{v:.{nd}f}"
        print(
            f"{r['model']:<15}"
            f"{fmt(r['precision_pos'], 3):>16}"
            f"{fmt(r['precision_neg'], 3):>16}"
            f"{r['train_latency']:>15.6f}"
            f"{r['infer_latency']:>15.6f}"
            f"{r['coverage_pos']:>10.3f}"
            f"{r['coverage_neg']:>10.3f}"
        )


if __name__ == "__main__":
    main()
