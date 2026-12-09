"""Project paths and intent-routing settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "support_tickets.jsonl"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3

INTENT_NAMES = {0: "billing", 1: "shipping", 2: "account", 3: "technical"}
INTENT_LABELS = [0, 1, 2, 3]

URGENCY_TERMS = (
    "urgent",
    "asap",
    "immediately",
    "blocked",
    "locked",
    "crash",
    "failed",
    "missing",
    "late",
    "cannot",
    "can't",
    "need",
)
