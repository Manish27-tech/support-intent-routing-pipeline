"""Dataset loading and validation for text tickets."""

from __future__ import annotations

import json
from pathlib import Path

from .config import DATASET_PATH, INTENT_LABELS, INTENT_NAMES


def _read_split(path: Path, split: str) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"empty text on line {line_number}")
            if record.get("label") not in INTENT_LABELS:
                raise ValueError(f"invalid label on line {line_number}")
            if record.get("split") not in {None, split}:
                raise ValueError(f"unexpected split on line {line_number}")
            records.append({"text": record["text"].strip(), "label": int(record["label"])})
    return records


def load_dataset(path: str | Path | None = None) -> dict[str, list]:
    dataset_path = Path(path or DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run `python scripts/build_dataset.py`."
        )
    splits = {"train": [], "test": []}
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            split = record.get("split")
            if split not in splits:
                raise ValueError(f"invalid split on line {line_number}")
            if record.get("label") not in INTENT_LABELS:
                raise ValueError(f"invalid label on line {line_number}")
            if not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"empty text on line {line_number}")
            splits[split].append({"text": record["text"].strip(), "label": int(record["label"])})
    if not splits["train"] or not splits["test"]:
        raise ValueError("dataset must contain non-empty train and test splits")
    return splits


def texts_and_labels(records: list[dict]) -> tuple[list[str], list[int]]:
    return [record["text"] for record in records], [record["label"] for record in records]


def dataset_summary(data: dict[str, list]) -> dict:
    def counts(records):
        values = {name: 0 for name in INTENT_NAMES.values()}
        for record in records:
            values[INTENT_NAMES[record["label"]]] += 1
        return values

    train_counts = counts(data["train"])
    lengths = [len(record["text"].split()) for record in data["train"]]
    return {
        "train_rows": len(data["train"]),
        "test_rows": len(data["test"]),
        "classes": [
            {"label": label, "name": INTENT_NAMES[label], "train_rows": train_counts[INTENT_NAMES[label]]}
            for label in INTENT_LABELS
        ],
        "avg_words_train": round(sum(lengths) / max(len(lengths), 1), 2),
        "max_words_train": max(lengths) if lengths else 0,
        "total_words_train": sum(lengths),
    }
