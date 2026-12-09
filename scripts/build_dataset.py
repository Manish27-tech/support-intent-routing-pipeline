"""Build the committed synthetic support-ticket dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH
from src.generator import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic support tickets")
    parser.add_argument("--output", default=str(DATASET_PATH))
    parser.add_argument("--per-class-train", type=int, default=300)
    parser.add_argument("--per-class-test", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = build_dataset(
        per_class_train=args.per_class_train,
        per_class_test=args.per_class_test,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for split in ("train", "test"):
            for record in data[split]:
                handle.write(
                    json.dumps(
                        {"text": record["text"], "label": record["label"], "split": split},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    train_counts = [sum(row["label"] == label for row in data["train"]) for label in range(4)]
    print(f"wrote {len(data['train'])} train and {len(data['test'])} test tickets to {output}")
    print(f"train per intent: {train_counts}")


if __name__ == "__main__":
    main()
