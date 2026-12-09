"""Train and export the support-intent routing pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np

from .config import (
    ARTIFACTS_DIR,
    DEFAULT_CV_FOLDS,
    INTENT_LABELS,
    INTENT_NAMES,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_dataset, texts_and_labels
from .evaluate import evaluate_model, save_class_metrics, save_confusion_matrix, save_cv_comparison
from .explain import (
    block_importance,
    message_diagnostics,
    save_group_importance,
    save_top_tokens,
    top_token_weights,
    top_tokens_for_text,
)
from .features import feature_manifest
from .models import build_models, cross_validate_models, select_best_model
from .utils import save_json, seed_everything, timer


def _examples(texts, target, predictions, probabilities, model) -> list[dict]:
    examples = []
    target = np.asarray(target)
    for label in INTENT_LABELS:
        for index in np.where(target == label)[0][:2]:
            examples.append(
                {
                    "text": texts[index],
                    "label": int(label),
                    "intent": INTENT_NAMES[int(label)],
                    "predicted": int(predictions[index]),
                    "predicted_intent": INTENT_NAMES[int(predictions[index])],
                    "confidence": round(float(probabilities[index, int(predictions[index])]), 4),
                    "tokens": top_tokens_for_text(model, texts[index], int(predictions[index]), 4),
                    "diagnostics": message_diagnostics(texts[index]),
                }
            )
    return examples


def train_pipeline(
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    seed_everything(random_state)
    data = load_dataset()
    summary = dataset_summary(data)
    x_train, y_train = texts_and_labels(data["train"])
    x_test, y_test = texts_and_labels(data["test"])

    models = build_models(random_state=random_state)
    with timer("cross-validation"):
        cv_scores = cross_validate_models(models, x_train, y_train, cv_folds=cv_folds)
    best_name = select_best_model(cv_scores)
    best_model = models[best_name]
    with timer("final fit"):
        best_model.fit(x_train, y_train)

    metrics = evaluate_model(best_model, x_test, y_test)
    predictions = best_model.predict(x_test)
    probabilities = best_model.predict_proba(x_test)
    with timer("feature-block isolation"):
        groups = block_importance(best_model, x_test, y_test)
    tokens = top_token_weights(best_model)
    examples = _examples(x_test, y_test, predictions, probabilities, best_model)
    trained_at = datetime.now(timezone.utc).isoformat()

    artifacts = Path(artifacts_dir)
    reports = Path(reports_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    save_json(cv_scores, reports / "cv_scores.json")
    save_json(metrics, reports / "metrics.json")
    save_json(summary, reports / "dataset_summary.json")
    save_json(feature_manifest(), reports / "feature_manifest.json")
    save_json(tokens, reports / "top_tokens.json")
    save_json(groups, reports / "group_importance.json")
    save_confusion_matrix(metrics["confusion_matrix"], reports / "confusion_matrix.png")
    save_class_metrics(metrics["per_class"], reports / "class_metrics.png")
    save_cv_comparison(cv_scores, reports / "cv_comparison.png")
    save_group_importance(groups, reports / "group_importance.png")
    save_top_tokens(tokens, reports / "top_tokens.csv")

    metadata = {
        "project": "support-intent-routing-pipeline",
        "task": "four-queue synthetic support ticket routing",
        "best_model": best_name,
        "trained_at": trained_at,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "dataset": summary,
        "features": feature_manifest(),
        "cv_scores": cv_scores,
        "metrics": metrics,
        "group_importance": groups,
        "top_tokens": tokens,
    }
    payload = {
        "model": best_model,
        "best_model": best_name,
        "class_names": INTENT_NAMES,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "group_importance": groups,
        "top_tokens": tokens,
        "examples": examples,
        "trained_at": trained_at,
    }
    joblib.dump(payload, artifacts / "model.joblib")
    save_json(metadata, artifacts / "metadata.json")

    print(f"best model: {best_name}")
    print(f"holdout accuracy: {metrics['accuracy']:.4f}")
    print(f"holdout macro F1: {metrics['macro_f1']:.4f}")
    print(f"holdout top-2 accuracy: {metrics['top2_accuracy']:.4f}")
    print(f"reports: {reports}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the support intent router")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    train_pipeline(cv_folds=args.cv_folds, random_state=args.random_state)


if __name__ == "__main__":
    main()
