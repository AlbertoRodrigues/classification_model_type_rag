import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, precision_score, recall_score


def evaluate_extremes(y_true, probs):
    thresholds = [0.8, 0.85, 0.9, 0.95]

    for t in thresholds:
        pos_mask = probs > t
        neg_mask = probs < (1 - t)

        print(f"\nThreshold {t}")

        if pos_mask.sum() > 0:
            precision_pos = (y_true[pos_mask] == 1).mean()
            coverage_pos = pos_mask.mean()
            print(f"  Pos -> Precision: {precision_pos:.3f}, Coverage: {coverage_pos:.2f}")
        else:
            print("  Pos -> Sem exemplos")

        if neg_mask.sum() > 0:
            precision_neg = (y_true[neg_mask] == 0).mean()
            coverage_neg = neg_mask.mean()
            print(f"  Neg -> Precision: {precision_neg:.3f}, Coverage: {coverage_neg:.2f}")
        else:
            print("  Neg -> Sem exemplos")


def evaluate_model(y_test, probs):
    preds = (probs > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    brier = brier_score_loss(y_test, probs)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)

    print(f"Accuracy:    {acc:.3f}")
    print(f"Brier Score: {brier:.3f}")
    print(f"Precision (threshold=0.5): {precision:.3f}")
    print(f"Recall    (threshold=0.5): {recall:.3f}")

    evaluate_extremes(y_test, probs)
