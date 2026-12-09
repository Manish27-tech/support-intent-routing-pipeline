from __future__ import annotations

import pytest

from src.predict import load_router


def test_predict_texts_returns_routing_details(model_file, sample):
    _, _, x_test, _ = sample
    router = load_router(model_file)
    results = router.predict_texts(x_test[:2])
    assert len(results) == 2
    for result in results:
        assert result["intent"] in {"billing", "shipping", "account", "technical"}
        assert 0 <= result["confidence"] <= 1
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
        assert len(result["top_intents"]) == 2
        assert result["diagnostics"]["word_count"] > 0


def test_predict_empty_batch(model_file):
    assert load_router(model_file).predict_texts([]) == []


def test_predict_single_text(model_file):
    router = load_router(model_file)
    result = router.predict_text("I was charged twice and need a refund for my invoice.")
    assert result["label"] in {0, 1, 2, 3}


def test_info_exposes_model_context(model_file):
    info = load_router(model_file).info()
    assert info["best_model"] == "logistic_regression"
    assert set(info["class_names"]) == {"0", "1", "2", "3"}
    assert info["examples"]


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_router(tmp_path / "absent.joblib")
