"""Inference for support ticket text."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .config import INTENT_NAMES, MODEL_PATH
from .explain import message_diagnostics, top_tokens_for_text


class SupportRouter:
    def __init__(self, payload: dict):
        self.model = payload["model"]
        self.best_model = payload.get("best_model", "unknown")
        self.metrics = payload.get("metrics", {})
        self.groups = payload.get("group_importance", [])
        self.top_tokens = payload.get("top_tokens", {})
        self.examples = payload.get("examples", [])
        self.trained_at = payload.get("trained_at", "")
        self.class_names = {
            int(key): value for key, value in payload.get("class_names", INTENT_NAMES).items()
        }

    @classmethod
    def from_file(cls, path: str | Path = MODEL_PATH) -> "SupportRouter":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(model_path))

    def predict_texts(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        probabilities = self.model.predict_proba(texts)
        classes = [int(value) for value in self.model.classes_]
        output = []
        for text, row in zip(texts, probabilities, strict=True):
            order = np.argsort(row)[::-1]
            label = int(classes[int(order[0])])
            output.append(
                {
                    "label": label,
                    "intent": self.class_names[label],
                    "confidence": round(float(row[int(order[0])]), 4),
                    "probabilities": {
                        self.class_names[class_id]: round(float(row[index]), 4)
                        for index, class_id in enumerate(classes)
                    },
                    "top_intents": [
                        {
                            "label": int(classes[int(index)]),
                            "intent": self.class_names[int(classes[int(index)])],
                            "probability": round(float(row[int(index)]), 4),
                        }
                        for index in order[:2]
                    ],
                    "tokens": top_tokens_for_text(self.model, text, label, 6),
                    "diagnostics": message_diagnostics(text),
                }
            )
        return output

    def predict_text(self, text: str) -> dict:
        return self.predict_texts([text])[0]

    def info(self) -> dict:
        return {
            "best_model": self.best_model,
            "metrics": self.metrics,
            "group_importance": self.groups,
            "top_tokens": self.top_tokens,
            "examples": self.examples,
            "class_names": {str(key): value for key, value in self.class_names.items()},
            "trained_at": self.trained_at,
        }


def load_router(path: str | Path = MODEL_PATH) -> SupportRouter:
    return SupportRouter.from_file(path)
