"""Shared fixtures for the intent-routing test suite."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

from src.config import INTENT_NAMES
from src.data import load_dataset, texts_and_labels
from src.models import build_models


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def sample(dataset):
    x_train, y_train = texts_and_labels(dataset["train"])
    x_test, y_test = texts_and_labels(dataset["test"])
    train_indices = np.concatenate([np.where(np.asarray(y_train) == label)[0][:80] for label in range(4)])
    test_indices = np.concatenate([np.where(np.asarray(y_test) == label)[0][:20] for label in range(4)])
    return (
        [x_train[index] for index in train_indices],
        [y_train[index] for index in train_indices],
        [x_test[index] for index in test_indices],
        [y_test[index] for index in test_indices],
    )


@pytest.fixture(scope="session")
def trained_model(sample):
    x_train, y_train, _, _ = sample
    model = build_models()["logistic_regression"]
    return model.fit(x_train, y_train)


@pytest.fixture(scope="session")
def payload(trained_model, sample):
    _, _, x_test, y_test = sample
    probabilities = trained_model.predict_proba(x_test)
    predictions = trained_model.predict(x_test)
    examples = [
        {
            "text": x_test[index],
            "label": int(y_test[index]),
            "intent": INTENT_NAMES[int(y_test[index])],
            "predicted": int(predictions[index]),
            "predicted_intent": INTENT_NAMES[int(predictions[index])],
            "confidence": round(float(probabilities[index, int(predictions[index])]), 4),
            "tokens": [],
            "diagnostics": {},
        }
        for index in range(4)
    ]
    return {
        "model": trained_model,
        "best_model": "logistic_regression",
        "class_names": INTENT_NAMES,
        "metrics": {"accuracy": 1.0},
        "group_importance": [{"group": "word", "importance": 0.7, "share": 0.7}],
        "top_tokens": {},
        "examples": examples,
        "trained_at": "test",
    }


@pytest.fixture()
def model_file(payload, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(payload, path)
    return path
