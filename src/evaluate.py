"""Intent-routing metrics and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    top_k_accuracy_score,
)

from .config import INTENT_LABELS, INTENT_NAMES


def evaluate_model(model, texts, target) -> dict:
    probabilities = model.predict_proba(texts)
    predicted = model.predict(texts)
    report = classification_report(
        target, predicted, labels=INTENT_LABELS, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "label": label,
            "name": INTENT_NAMES[label],
            "precision": round(float(report[str(label)]["precision"]), 4),
            "recall": round(float(report[str(label)]["recall"]), 4),
            "f1": round(float(report[str(label)]["f1-score"]), 4),
            "support": int(report[str(label)]["support"]),
        }
        for label in INTENT_LABELS
    ]
    return {
        "accuracy": round(float(accuracy_score(target, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(target, predicted)), 4),
        "macro_f1": round(float(f1_score(target, predicted, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(target, predicted, average="weighted", zero_division=0)), 4),
        "top2_accuracy": round(
            float(top_k_accuracy_score(target, probabilities, k=2, labels=INTENT_LABELS)), 4
        ),
        "roc_auc_ovr": round(
            float(
                roc_auc_score(
                    target,
                    probabilities,
                    multi_class="ovr",
                    average="macro",
                    labels=INTENT_LABELS,
                )
            ),
            4,
        ),
        "log_loss": round(float(log_loss(target, probabilities, labels=INTENT_LABELS)), 4),
        "confusion_matrix": confusion_matrix(target, predicted, labels=INTENT_LABELS).tolist(),
        "per_class": per_class,
    }


def save_confusion_matrix(matrix: list[list[int]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    image = ax.imshow(values, cmap="YlGnBu")
    labels = [INTENT_NAMES[label] for label in INTENT_LABELS]
    ax.set_xticks(range(4), labels, rotation=18)
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("Observed intent")
    ax.set_title("Holdout routing confusion matrix")
    threshold = values.max() / 2 if values.max() else 0
    for row in range(4):
        for column in range(4):
            color = "white" if values[row, column] > threshold else "#16202a"
            ax.text(column, row, str(values[row, column]), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_class_metrics(per_class: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(per_class)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    positions = np.arange(len(frame))
    for offset, metric, color in [
        (-0.22, "precision", "#2f6f8f"),
        (0.0, "recall", "#d08a2e"),
        (0.22, "f1", "#3c7a5a"),
    ]:
        ax.bar(positions + offset, frame[metric], width=0.22, label=metric.title(), color=color)
    ax.set_xticks(positions, frame["name"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-queue routing quality")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_cv_comparison(scores: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for offset, metric, color in [(-0.18, "accuracy", "#3c7a5a"), (0.18, "macro_f1", "#d08a2e")]:
        values = [scores[name][metric] for name in names]
        bars = ax.bar(positions + offset, values, width=0.34, label=metric.replace("_", " ").title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(positions, [name.replace("_", " ").title() for name in names])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Cross-validation score")
    ax.set_title("Intent classifier comparison")
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
