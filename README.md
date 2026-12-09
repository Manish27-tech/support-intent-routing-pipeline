# Support Intent Routing Pipeline

End-to-end classical NLP pipeline that routes support tickets into four queues:
**billing**, **shipping**, **account** and **technical**. It covers deterministic
data generation, word/character TF-IDF plus message-shape features, four
classifier candidates, stratified cross-validation, holdout evaluation,
feature-block isolation, token evidence, a FastAPI service, a browser UI, tests,
CI and Docker.

The dataset is synthetic and generated offline from a fixed seed, so the repo
runs without external downloads. Holdout scores are near ceiling by
construction: this validates the pipeline, **not** real-world support routing.
Replace the generator with real, reviewed tickets before deployment.

![Feature-block contribution](docs/assets/group_importance.png)

## Results

Reference run with `python -m src.train --cv-folds 3` (1,200 train / 300 test
tickets, balanced 300/75 per intent, 15.8 average words):

| Metric | Holdout value |
| --- | ---: |
| Accuracy | 1.0000 |
| Balanced accuracy | 1.0000 |
| Macro F1 | 1.0000 |
| Top-2 accuracy | 1.0000 |
| Macro ROC AUC (OvR) | 1.0000 |
| Log loss | 0.0196 |

Selected model: `logistic_regression`. 3-fold CV:

| Candidate | CV accuracy | CV macro F1 | Fit seconds |
| --- | ---: | ---: | ---: |
| Logistic regression | 1.0000 | 1.0000 | 0.92 |
| SGD log loss | 1.0000 | 1.0000 | 0.27 |
| Complement NB | 1.0000 | 1.0000 | 0.81 |
| Multinomial NB | 1.0000 | 1.0000 | 0.71 |

Feature-block isolation (each block used alone, above 0.25 chance):

| Block | Dimensions | Standalone accuracy | Share |
| --- | ---: | ---: | ---: |
| Word TF-IDF | 989 | 1.0000 | 0.490 |
| Character TF-IDF | 3,533 | 0.9767 | 0.475 |
| Message stats | 8 | 0.3033 | 0.035 |

Word and character n-grams are both sufficient on this clean synthetic set;
message shape adds only a little. That redundancy is expected and is exactly
what a benchmark should expose.

## Pipeline

```
synthetic tickets → word TF-IDF + char TF-IDF + message stats → four classifiers
                              │
                              ├── 1–2 word n-grams (6k features, weight 1.0)
                              ├── 3–5 char_wb n-grams (8k features, weight 0.7)
                              └── 8 message stats (weight 0.35):
                                  length, words, punctuation, digits,
                                  uppercase ratio, urgency terms
```

1. `scripts/build_dataset.py` writes `data/support_tickets.jsonl` deterministically.
2. `src/features.py` builds the three-block `FeatureUnion`; stats use `MinMaxScaler`
   so the sparse matrix stays non-negative for Naive Bayes.
3. `src/models.py` compares logistic regression, SGD, Complement NB and
   Multinomial NB with stratified 3-fold CV and macro-F1 selection.
4. `src/train.py` refits the winner, evaluates the holdout split, isolates feature
   blocks, extracts top tokens per queue and exports reports + `artifacts/model.joblib`.
5. `src/predict.py` returns ranked queues, confidence, token evidence and message
   diagnostics. `src/api.py` exposes it over HTTP and serves the browser UI.

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the API and UI:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

CLI:

```bash
python -m src info
python -m src predict "I was charged twice and need a refund"
python -m src serve --port 8000
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | readiness and selected model |
| GET | `/api/classes` | queue id → intent |
| GET | `/api/model` | metrics, block importance, top tokens, examples |
| GET | `/api/examples` | reference tickets |
| POST | `/api/predict` | `{"text": "..."}` |
| POST | `/api/predict/batch` | `{"texts": ["...", "..."]}` up to 32 |

Trimmed response:

```json
{
  "label": 0,
  "intent": "billing",
  "confidence": 0.9997,
  "probabilities": {"billing": 0.9997, "shipping": 0.0001, "account": 0.0001, "technical": 0.0001},
  "top_intents": [
    {"label": 0, "intent": "billing", "probability": 0.9997},
    {"label": 2, "intent": "account", "probability": 0.0001}
  ],
  "tokens": [
    {"token": "invoice", "weight": 1.59},
    {"token": "payment", "weight": 1.55},
    {"token": "billing", "weight": 1.32}
  ],
  "diagnostics": {
    "character_count": 58,
    "word_count": 11,
    "avg_word_length": 4.82,
    "uppercase_ratio": 0.0,
    "digit_count": 0,
    "question_marks": 0,
    "exclamation_marks": 0,
    "urgency_hits": 1,
    "urgency": "medium"
  }
}
```

## Project structure

```
.
├── .github/workflows/ci.yml     lint, rebuild dataset, tests, train, readiness
├── artifacts/                   model.joblib + metadata.json (git-ignored)
├── data/support_tickets.jsonl   committed deterministic dataset
├── docs/                        architecture, model card, evidence figure
├── reports/                     metrics, CV, top tokens (git-ignored)
├── scripts/                     dataset builder + readiness check
├── src/
│   ├── config.py                paths, intents, seeds
│   ├── generator.py             deterministic ticket renderer
│   ├── data.py                  JSONL loading and validation
│   ├── features.py              word/char TF-IDF + message stats
│   ├── models.py                candidates, CV, selection
│   ├── evaluate.py              metrics + figures
│   ├── explain.py               block isolation, tokens, diagnostics
│   ├── train.py                 orchestration
│   ├── predict.py               inference object
│   ├── schemas.py               Pydantic contracts
│   ├── api.py                   FastAPI app + static UI
│   └── __main__.py              info / predict / serve CLI
├── tests/                       39 pytest cases
└── web/                         browser UI
```

## Notes

- Model artifacts and generated reports are git-ignored; train after cloning,
  then start the service.
- Synthetic tickets use templates plus slot fillers (orders, amounts, devices,
  error codes) with shared prefixes and suffixes, deliberately including
  cross-domain surface words such as “order” and “payment”.
- Reproducibility: data seed 42, model seed 42, deterministic splits.
- MIT licensed. Synthetic data only; route real traffic with a reviewed model.
