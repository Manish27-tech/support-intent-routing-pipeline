from __future__ import annotations

import csv

from src.explain import (
    block_importance,
    message_diagnostics,
    save_group_importance,
    save_top_tokens,
    top_token_weights,
    top_tokens_for_text,
)


def test_block_importance_reports_all_blocks(trained_model, sample):
    _, _, x_test, y_test = sample
    groups = block_importance(trained_model, x_test, y_test)
    assert {item["group"] for item in groups} == {"word", "char", "stats"}
    assert all(0 <= item["accuracy"] <= 1 for item in groups)
    assert abs(sum(item["share"] for item in groups) - 1.0) < 0.01
    assert all(item["width"] > 0 for item in groups)


def test_top_token_weights_cover_each_intent(trained_model):
    tokens = top_token_weights(trained_model, top_n=5)
    assert set(tokens) == {"billing", "shipping", "account", "technical"}
    assert all(len(items) == 5 for items in tokens.values())
    assert all({"token", "weight"} <= set(item) for items in tokens.values() for item in items)


def test_message_tokens_and_diagnostics(trained_model, sample):
    _, _, x_test, _ = sample
    label = int(trained_model.predict([x_test[0]])[0])
    tokens = top_tokens_for_text(trained_model, x_test[0], label)
    assert len(tokens) <= 6
    assert all(item["weight"] > 0 for item in tokens)
    diagnostics = message_diagnostics(x_test[0])
    assert diagnostics["word_count"] > 0
    assert diagnostics["urgency"] in {"low", "medium", "high"}


def test_explain_reports_are_written(trained_model, sample, tmp_path):
    _, _, x_test, y_test = sample
    groups = block_importance(trained_model, x_test, y_test)
    tokens = top_token_weights(trained_model, top_n=4)
    assert save_group_importance(groups, tmp_path / "groups.png").exists()
    output = save_top_tokens(tokens, tmp_path / "tokens.csv")
    with output.open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 16
