"""Word, character and message-shape features for intent routing."""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

from .config import URGENCY_TERMS

STATS_NAMES = [
    "char_count",
    "word_count",
    "avg_word_length",
    "uppercase_ratio",
    "digit_count",
    "question_marks",
    "exclamation_marks",
    "urgency_hits",
]
FEATURE_GROUPS = ("word", "char", "stats")


def message_stats(text: str) -> list[float]:
    words = re.findall(r"[A-Za-z']+", text)
    letters = [char for char in text if char.isalpha()]
    lowered = text.lower()
    return [
        float(len(text)),
        float(len(words)),
        float(np.mean([len(word) for word in words])) if words else 0.0,
        float(sum(char.isupper() for char in letters)) / max(len(letters), 1),
        float(sum(char.isdigit() for char in text)),
        float(text.count("?")),
        float(text.count("!")),
        float(sum(lowered.count(term) for term in URGENCY_TERMS)),
    ]


class TextStatsExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([message_stats(text) for text in X], dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(STATS_NAMES, dtype=object)


def build_feature_union() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=6_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=8_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "stats",
                Pipeline(
                    [
                        ("extract", TextStatsExtractor()),
                        ("scale", MinMaxScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": 0.7, "stats": 0.35},
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", build_feature_union()),
            ("clf", classifier),
        ]
    )


def block_sizes(model, texts) -> dict[str, tuple[int, int]]:
    union = model.named_steps["features"]
    blocks = {}
    start = 0
    for name, transformer in union.transformer_list:
        width = int(transformer.transform(texts).shape[1])
        blocks[name] = (start, start + width)
        start += width
    return blocks


def feature_manifest() -> dict:
    return {
        "word": {"ngrams": [1, 2], "max_features": 6_000, "weight": 1.0},
        "char": {"analyzer": "char_wb", "ngrams": [3, 5], "max_features": 8_000, "weight": 0.7},
        "stats": {"names": STATS_NAMES, "weight": 0.35},
    }
