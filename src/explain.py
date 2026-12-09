"""Feature-block ablations, keyword evidence and message diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score

from .config import INTENT_NAMES
from .features import STATS_NAMES, block_sizes, message_stats


def block_importance(model, texts, target) -> list[dict]:
    """Measure how far each feature block routes tickets on its own, over chance."""
    union = model.named_steps["features"]
    classifier = model.named_steps["clf"]
    matrix = sparse.csr_matrix(union.transform(texts))
    blocks = block_sizes(model, texts)
    chance = 1.0 / 4.0
    rows = []
    for name, (start, end) in blocks.items():
        mask = np.zeros(matrix.shape[1], dtype=np.float64)
        mask[start:end] = 1.0
        isolated = sparse.csr_matrix(matrix.multiply(mask))
        accuracy = accuracy_score(target, classifier.predict(isolated))
        rows.append(
            {
                "group": name,
                "width": end - start,
                "accuracy": round(float(accuracy), 4),
                "importance": round(max(float(accuracy) - chance, 0.0), 4),
            }
        )
    total = sum(row["importance"] for row in rows) or 1.0
    for row in rows:
        row["share"] = round(row["importance"] / total, 4)
    rows.sort(key=lambda row: row["importance"], reverse=True)
    return rows


def top_token_weights(model, top_n: int = 8) -> dict[str, list[dict]]:
    classifier = model.named_steps["clf"]
    word = model.named_steps["features"].named_transformers["word"]
    if not hasattr(classifier, "coef_"):
        return {}
    vocabulary = word.get_feature_names_out()
    output = {}
    for label in range(4):
        row = classifier.coef_[label][: len(vocabulary)]
        indices = np.argsort(row)[::-1][:top_n]
        output[INTENT_NAMES[label]] = [
            {"token": str(vocabulary[index]), "weight": round(float(row[index]), 4)}
            for index in indices
        ]
    return output


def top_tokens_for_text(model, text: str, label: int, top_n: int = 6) -> list[dict]:
    classifier = model.named_steps["clf"]
    word = model.named_steps["features"].named_transformers["word"]
    if not hasattr(classifier, "coef_"):
        return []
    row = word.transform([text])
    values = row.data * classifier.coef_[label][row.indices]
    order = np.argsort(values)[::-1][:top_n]
    vocabulary = word.get_feature_names_out()
    return [
        {
            "token": str(vocabulary[row.indices[index]]),
            "weight": round(float(values[index]), 4),
        }
        for index in order
        if values[index] > 0
    ]


def message_diagnostics(text: str) -> dict:
    stats = dict(zip(STATS_NAMES, message_stats(text), strict=True))
    diagnostics = {
        "character_count": int(stats["char_count"]),
        "word_count": int(stats["word_count"]),
        "avg_word_length": round(stats["avg_word_length"], 2),
        "uppercase_ratio": round(stats["uppercase_ratio"], 4),
        "digit_count": int(stats["digit_count"]),
        "question_marks": int(stats["question_marks"]),
        "exclamation_marks": int(stats["exclamation_marks"]),
        "urgency_hits": int(stats["urgency_hits"]),
    }
    diagnostics["urgency"] = (
        "high" if stats["urgency_hits"] >= 3 else "medium" if stats["urgency_hits"] >= 1 else "low"
    )
    return diagnostics


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#2f6f8f", "#3c7a5a", "#d08a2e"]
    bars = ax.barh(
        [row["group"].replace("_", " ").title() for row in groups][::-1],
        [row["share"] for row in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of ablation importance")
    ax.set_title("Which feature block routes tickets")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_top_tokens(tokens: dict[str, list[dict]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"intent": intent, "rank": rank, "token": item["token"], "weight": item["weight"]}
        for intent, items in tokens.items()
        for rank, item in enumerate(items, start=1)
    ]
    pd.DataFrame(rows).to_csv(output, index=False)
    return output
