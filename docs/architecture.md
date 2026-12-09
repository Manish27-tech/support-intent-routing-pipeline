# Architecture

## Data flow

```
scripts/build_dataset.py
        │  deterministic Python generator (seed 42)
        ▼
data/support_tickets.jsonl     1,200 train · 300 holdout · 4 balanced intents
        │
        ▼
src/data.py                    JSONL validation, text/label extraction
        │
        ▼
src/features.py                FeatureUnion
        │                        word TF-IDF 1–2 grams (6k)
        │                        char_wb TF-IDF 3–5 grams (8k)
        │                        message stats (8, MinMax-scaled)
        ▼
classifier                     logistic · SGD · Complement NB · Multinomial NB
        │
        ├── 3-fold stratified CV (macro-F1 selection)
        ├── holdout metrics + confusion matrix + per-class bars
        ├── feature-block isolation + top tokens per queue
        └── artifacts/model.joblib + artifacts/metadata.json
                │
                ▼
src/predict.py                 ranked queues + token evidence + diagnostics
        │
        ├── FastAPI routes (src/api.py)
        └── browser UI (web/)
```

## Design choices

- **Synthetic-first.** External datasets were unnecessary and slow. Templates
  per intent are filled with orders, amounts, devices, error codes and dates,
  then wrapped in shared prefixes/suffixes to prevent the router from relying on
  greetings. It stays offline and reproducible.
- **Two text views.** Word n-grams capture queue vocabulary; character n-grams
  stay robust to typos, IDs and morphology. Both are standard TF-IDF with
  sublinear scaling.
- **Non-negative stats.** Message statistics are MinMax-scaled rather than
  standardised because Complement NB and Multinomial NB reject negative inputs.
- **Proper CV.** Unlike cached-feature CV, every fold refits both vectorisers
  and classifier, so vocabulary is never learned from the validation fold.
- **Block isolation.** `explain.block_importance` keeps one feature block and
  zeros the rest, reporting standalone accuracy above chance. This reveals
  redundancy that leave-one-out ablation on a ceiling dataset would hide.
- **Token evidence.** For linear models, per-ticket TF-IDF values are multiplied
  by the predicted class's coefficients to rank the words that pushed the route.
- **Graceful untrained startup.** `src/api.py` still imports without an artifact
  and returns HTTP 503 from `/api/health` until training is run.

## Failure modes

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `Dataset not found` | fresh clone without data | `python scripts/build_dataset.py` |
| `Model artifact not found` | artifact git-ignored | `python -m src.train` |
| 503 `/api/health` | service started before training | train, then restart |
| Low real-ticket accuracy | domain shift from synthetic templates | retrain on reviewed tickets |
| Confident wrong queue | novel vocabulary or mixed-intent ticket | inspect tokens, add human fallback |
