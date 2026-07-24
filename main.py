import os
from typing import Optional, List

from fastapi import FastAPI, Query
from pydantic import BaseModel

from openai import OpenAI

from retrieval import SauDialRetriever
from nmt_llm import HybridTranslator
from models import SuggestionRequest, SauDialSegment
from config import EXPERIMENT_MODE, COSINE_THRESHOLD
from database import load_segments_by_split


# --------------- LLM client (gpt-4o) -----------------


def build_openai_llm() -> Optional[callable]:
    """
    Създава callable, който вика gpt-4o през OpenAI API.
    Връща функция: prompt (str) -> response (str).
    Ако няма ключ, връща None и Proposed-LLM ще пада към MT.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("WARNING: OPENAI_API_KEY not set; LLM will be disabled.")
        return None

    client = OpenAI(api_key=api_key)

    def llm_call(prompt: str) -> str:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional game localization assistant "
                        "specialized in Saudi Arabic (MSA and dialects) for "
                        "educational games."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=256,
        )
        return resp.choices[0].message.content.strip()

    return llm_call


# --------------- FastAPI модел за HTTP заявката -------


class APISuggestionRequest(BaseModel):
    source_text: str
    target_language: str
    dialect: Optional[str] = None
    scenario: Optional[str] = None
    game_type: Optional[str] = None
    tone: Optional[str] = None
    age_rating: Optional[int] = 0


# --------------- Глобални обекти ----------------------


app = FastAPI()

retriever: Optional[SauDialRetriever] = None
translator: Optional[HybridTranslator] = None
current_mode: str = EXPERIMENT_MODE  # default от config


# --------------- Startup: зареждане на SauDial + модели --------


def load_saudial_memory() -> List[SauDialSegment]:
    """
    Зарежда SauDial сегментите за TM/ретривър само от train split.
    Това избягва leakage на test сегментите към TM.
    """
    train_segments = load_segments_by_split("train")
    print(f"Loaded {len(train_segments)} TM segments (train split only)")
    return train_segments


def build_translator(mode: str) -> HybridTranslator:
    """
    Създава HybridTranslator.
    - При proposed_llm подава реален gpt-4o LLM.
    - При други режими LLM е None.
    """
    if mode == "proposed_llm":
        llm = build_openai_llm()
    else:
        llm = None
    return HybridTranslator(gpt_llm=llm)


@app.on_event("startup")
def startup_event():
    global retriever, translator, current_mode

    saudial_segs = load_saudial_memory()
    retriever = SauDialRetriever(saudial_segs)

    translator = build_translator(current_mode)

    print(
        f"Backend startup complete. Initial mode={current_mode}, "
        f"TM segments={len(saudial_segs)} (train split)"
    )


# --------------- /suggest_translation endpoint ------------------


@app.post("/suggest_translation")
def suggest_translation(
    req: APISuggestionRequest,
    mode: str = Query(
        default=None,
        description="Experiment mode: baseline/proposed_nmt/proposed_llm",
    ),
):
    """
    Връща предложен превод + извлечени сегменти.
    Mode може да се подаде като query параметър (?mode=...), както прави Streamlit.
    """
    global translator, retriever, current_mode

    if mode is None:
        mode = current_mode
    else:
        if mode != current_mode:
            current_mode = mode
            translator = build_translator(current_mode)

    # превръщаме APISuggestionRequest в SuggestionRequest
    core_req = SuggestionRequest(
        source_text=req.source_text,
        target_language=req.target_language,
        dialect=req.dialect or "",
        scenario=req.scenario or "",
        game_type=req.game_type or "",
        tone=req.tone or "",
        age_rating=req.age_rating or 0,
        mode=mode,
    )

    # retrieval
    retrieved_segments, max_cosine = retriever.retrieve_with_max_cosine(core_req)

    # Hybrid MT/LLM превод
    proposed_translation = translator.translate_with_cosine_threshold(
        core_req,
        retrieved_segments,
        max_cosine=max_cosine,
        threshold=COSINE_THRESHOLD,
    )

    # Резултат към Streamlit/experiments
    return {
        "proposed_translation": proposed_translation,
        "mode": mode,
        "max_cosine": max_cosine,
        "retrieved_segments": [
            {
                "concept_id": s.concept_id,
                "segment_id": s.segment_id,
                "dialect": s.dialect,
                "scenario": s.scenario,
                "game_type": s.game_type,
                "tone": s.tone,
                "age_rating": s.age_rating,
                "english_text": s.english_text,
                "msa_translation": s.msa_translation,
                "dialect_translation": s.dialect_translation,
                "context_and_rating": s.context_and_rating,
                "dialect_notes": s.dialect_notes,
                "localization_difficulty": s.localization_difficulty,
                "in_game_context": s.in_game_context,
                "score": getattr(s, "score", None),
            }
            for s in retrieved_segments
        ],
    }