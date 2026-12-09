"""Candidate support-intent classifiers and stratified cross-validation."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from .config import RANDOM_STATE
from .features import build_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=6.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "sgd_log_loss": build_pipeline(
            SGDClassifier(
                loss="modified_huber",
                alpha=1e-4,
                max_iter=2_500,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "complement_nb": build_pipeline(ComplementNB(alpha=0.5)),
        "multinomial_nb": build_pipeline(MultinomialNB(alpha=0.3)),
    }


def cross_validate_models(models: dict, texts, target, cv_folds: int = 3) -> dict:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, texts, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(scores["test_accuracy"].mean()), 4),
            "macro_f1": round(float(scores["test_macro_f1"].mean()), 4),
            "macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
            "fit_seconds": round(float(scores["fit_time"].mean()), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
