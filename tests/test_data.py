from __future__ import annotations

import json
import random

import pytest

from src.data import dataset_summary, load_dataset, texts_and_labels
from src.generator import build_dataset, generate_ticket


def test_dataset_has_balanced_splits(dataset):
    assert len(dataset["train"]) == 1200
    assert len(dataset["test"]) == 300
    for split, per_class in [("train", 300), ("test", 75)]:
        counts = [sum(row["label"] == label for row in dataset[split]) for label in range(4)]
        assert counts == [per_class] * 4


def test_generator_is_deterministic():
    first = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    second = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    assert first == second
    assert len(first["train"]) == 8
    assert len(first["test"]) == 4


def test_generator_rejects_unknown_intent():
    with pytest.raises(ValueError, match="unknown intent"):
        generate_ticket(random.Random(1), 9)


def test_texts_and_labels(dataset):
    texts, labels = texts_and_labels(dataset["train"])
    assert len(texts) == len(labels) == 1200
    assert set(labels) == {0, 1, 2, 3}
    assert all(isinstance(text, str) and text for text in texts)


def test_dataset_summary(dataset):
    summary = dataset_summary(dataset)
    assert summary["train_rows"] == 1200
    assert summary["test_rows"] == 300
    assert {item["name"] for item in summary["classes"]} == {
        "billing",
        "shipping",
        "account",
        "technical",
    }
    assert summary["avg_words_train"] > 5


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_dataset(tmp_path / "missing.jsonl")


def test_invalid_label_is_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"text": "hello", "label": 7, "split": "train"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid label"):
        load_dataset(path)
