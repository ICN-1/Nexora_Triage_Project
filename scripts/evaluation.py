import pandas as pd, numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score)

names = ["Low", "Moderate", "High", "Critical"]
labels = [0, 1, 2, 3]

def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    # Recall for each urgency level separately
    per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for name, value in zip(names, per_class):
        results[f"recall_{name}"] = value

    # Under-triage: the model predicted LOWER urgency than the truth
    high_critical = y_true >= 2
    results["under_triage_rate"] = (y_pred < y_true).mean()
    results["severe_under_triage_rate"] = ((y_pred <= 1) & high_critical).sum() / high_critical.sum()
    return pd.Series(results).round(3)