from typing import List, Optional
from pydantic import BaseModel


class SauDialSegment(BaseModel):
    concept_id: str
    segment_id: str

    dialect: str
    scenario: str
    game_type: str
    tone: str
    age_rating: int

    english_text: str
    msa_translation: Optional[str] = None
    dialect_translation: Optional[str] = None

    context_and_rating: Optional[str] = None
    dialect_notes: Optional[str] = None
    localization_difficulty: int
    in_game_context: Optional[str] = None

    split: str = "train"


class SuggestionRequest(BaseModel):
    source_text: str
    target_language: str
    dialect: Optional[str] = None
    scenario: Optional[str] = None
    game_type: Optional[str] = None
    tone: Optional[str] = None
    age_rating: Optional[int] = None
    mode: Optional[str] = None


class RetrievedSegment(BaseModel):
    concept_id: str
    segment_id: str
    dialect: str
    score: float

    scenario: str
    game_type: str
    tone: str
    age_rating: int

    english_text: str
    msa_translation: Optional[str] = None
    dialect_translation: Optional[str] = None

    context_and_rating: Optional[str] = None
    dialect_notes: Optional[str] = None
    localization_difficulty: int
    in_game_context: Optional[str] = None


class SuggestionResponse(BaseModel):
    proposed_translation: str
    retrieved_segments: List[RetrievedSegment]
    model_used: str