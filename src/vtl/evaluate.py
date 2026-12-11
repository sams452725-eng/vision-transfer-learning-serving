"""Evaluation: accuracy, macro-F1, classification report, confusion matrix plot."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def predict_dataset(model, ds) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_prob = [], []
    for x, y in ds:
        y_prob.append(model.predict_on_batch(x))
        y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_prob)


def plot_confusion(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.2 * len(class_names) + 3, 1.2 * len(class_names) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_model(model, ds, class_names: list[str], out: Path) -> dict:
    y_true, y_prob = predict_dataset(model, ds)
    y_pred = y_prob.argmax(1)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    (out / "classification_report.txt").write_text(report)
    plot_confusion(confusion_matrix(y_true, y_pred), class_names, out / "confusion_matrix.png")
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}
