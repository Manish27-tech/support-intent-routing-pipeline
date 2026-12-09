"""Check dataset, feature extraction and optional model artifact."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH, MODEL_PATH
from src.data import dataset_summary, load_dataset, texts_and_labels
from src.features import STATS_NAMES, build_feature_union, message_stats
from src.predict import load_router


def main() -> int:
    failures: list[str] = []

    if DATASET_PATH.exists():
        data = load_dataset(DATASET_PATH)
        summary = dataset_summary(data)
        if summary["train_rows"] != 1_200 or summary["test_rows"] != 300:
            failures.append(f"unexpected split sizes: {summary['train_rows']}/{summary['test_rows']}")
        else:
            print(f"[ok] dataset {DATASET_PATH.name}: 1200 train / 300 test tickets")
    else:
        failures.append(f"missing dataset: {DATASET_PATH}")

    if not failures:
        texts, _ = texts_and_labels(data["train"])
        matrix = build_feature_union().fit_transform(texts[:50])
        if matrix.shape[0] != 50 or matrix.shape[1] < 1_000:
            failures.append(f"unexpected feature matrix: {matrix.shape}")
        else:
            print(f"[ok] features: {matrix.shape[1]} word/char/stat columns on 50 tickets")
        if len(message_stats(texts[0])) != len(STATS_NAMES):
            failures.append("message statistics width mismatch")

    if MODEL_PATH.exists():
        router = load_router(MODEL_PATH)
        print(f"[ok] model artifact: {router.best_model}")
    else:
        print("[skip] model artifact not found; run `python -m src.train`")

    if failures:
        for failure in failures:
            print(f"[fail] {failure}")
        return 1
    print("[ok] pipeline is ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
