"""Request and response contracts for the routing API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

TicketText = Annotated[str, Field(min_length=3, max_length=5_000)]


class TextPredictionRequest(BaseModel):
    text: TicketText


class BatchPredictionRequest(BaseModel):
    texts: list[TicketText] = Field(min_length=1, max_length=32)


class IntentProbability(BaseModel):
    label: int
    intent: str
    probability: float


class TokenEvidence(BaseModel):
    token: str
    weight: float


class PredictionResponse(BaseModel):
    label: int
    intent: str
    confidence: float
    probabilities: dict[str, float]
    top_intents: list[IntentProbability]
    tokens: list[TokenEvidence]
    diagnostics: dict[str, float | int | str]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    best_model: str
    metrics: dict
    group_importance: list[dict]
    top_tokens: dict
    examples: list[dict]
    class_names: dict[str, str]
    trained_at: str
