"""FastAPI support-intent routing service."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_PATH, WEB_DIR
from .predict import load_router
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionResponse,
    TextPredictionRequest,
)


def create_app(model_path: str | Path = MODEL_PATH) -> FastAPI:
    app = FastAPI(
        title="Support Intent Routing API",
        description="Route billing, shipping, account and technical tickets with classical NLP.",
        version="1.0.0",
    )
    router = load_router(model_path)
    app.state.router = router

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": router.best_model}

    @app.get("/api/classes")
    def classes() -> dict:
        return {"classes": router.class_names}

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": router.examples}

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> dict:
        return router.info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(request: TextPredictionRequest) -> dict:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text must not be blank")
        return router.predict_text(request.text)

    @app.post("/api/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(request: BatchPredictionRequest) -> dict:
        texts = [text.strip() for text in request.texts]
        if any(not text for text in texts):
            raise HTTPException(status_code=400, detail="Every ticket must contain text")
        return {"predictions": router.predict_texts(texts)}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


try:
    app = create_app()
except FileNotFoundError as exc:  # pragma: no cover - fresh clone before training
    startup_error = str(exc)
    app = FastAPI(title="Support Intent Routing API (untrained)")
    app.state.startup_error = startup_error

    @app.get("/api/health")
    def missing_model() -> dict:
        raise HTTPException(status_code=503, detail=startup_error)
