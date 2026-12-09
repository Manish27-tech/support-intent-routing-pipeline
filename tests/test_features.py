from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import (
    STATS_NAMES,
    TextStatsExtractor,
    build_feature_union,
    build_pipeline,
    feature_manifest,
    message_stats,
)


def test_message_stats_shape_and_urgency():
    values = message_stats("Urgent! I cannot log in to my account?")
    assert len(values) == len(STATS_NAMES) == 8
    stats = dict(zip(STATS_NAMES, values, strict=True))
    assert stats["question_marks"] == 1
    assert stats["exclamation_marks"] == 1
    assert stats["urgency_hits"] >= 2


def test_stats_extractor_batch():
    matrix = TextStatsExtractor().fit_transform(["hello", "a longer support ticket"])
    assert matrix.shape == (2, 8)
    assert np.isfinite(matrix).all()


def test_feature_union_is_sparse_and_nonnegative(sample):
    x_train, _, _, _ = sample
    matrix = build_feature_union().fit_transform(x_train[:40])
    assert matrix.shape[0] == 40
    assert matrix.shape[1] > 1_000
    assert matrix.min() >= 0


def test_pipeline_fit_predict_proba(sample):
    x_train, y_train, x_test, _ = sample
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test[:3])
    assert probabilities.shape == (3, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_feature_manifest_describes_blocks():
    manifest = feature_manifest()
    assert set(manifest) == {"word", "char", "stats"}
    assert manifest["word"]["ngrams"] == [1, 2]
    assert manifest["stats"]["names"] == STATS_NAMES
