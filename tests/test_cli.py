from __future__ import annotations

import json

import pytest

from src.__main__ import main


def test_info_prints_model_context(model_file, tmp_path, capsys):
    code = main(["info", "--model", str(model_file), "--metadata", str(tmp_path / "absent.json")])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["best_model"] == "logistic_regression"


def test_info_prefers_metadata_file(model_file, tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"project": "support-intent-routing-pipeline"}), encoding="utf-8")
    code = main(["info", "--model", str(model_file), "--metadata", str(metadata)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["project"] == "support-intent-routing-pipeline"


def test_predict_command(model_file, capsys):
    code = main(
        [
            "predict",
            "I was charged twice for my subscription and need a refund.",
            "--model",
            str(model_file),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["intent"] in {"billing", "shipping", "account", "technical"}


def test_predict_from_file(model_file, tmp_path, capsys):
    text_file = tmp_path / "ticket.txt"
    text_file.write_text("The courier delivered my parcel to the wrong address.", encoding="utf-8")
    code = main(["predict", "--file", str(text_file), "--model", str(model_file)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert "confidence" in payload


def test_predict_requires_text(model_file):
    with pytest.raises(ValueError, match="provide ticket text"):
        main(["predict", "--model", str(model_file)])


def test_parser_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])


def test_parser_type_validation():
    with pytest.raises(SystemExit):
        main(["serve", "--port", "not-a-number"])
