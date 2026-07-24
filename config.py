import os

DB_URL = os.getenv("SAUDIAL_DB_URL", "sqlite:///./saudial.db")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/distiluse-base-multilingual-cased-v1",
)

# NMT EN->MSA (Baseline и Proposed-NMT/LLM)
NMT_MODEL_NAME_EN_AR = os.getenv(
    "NMT_MODEL_NAME_EN_AR",
    "Helsinki-NLP/opus-mt-en-ar",
)

# Експериментален режим:
# "baseline"      -> TM + OPUS-MT (без metadata)
# "proposed_nmt"  -> TM + OPUS-MT + metadata + incremental adaptation
# "proposed_llm"  -> LLM TM + MT + metadata (prompt-based hybrid)
EXPERIMENT_MODE = os.getenv("EXPERIMENT_MODE", "baseline")

TOP_K = int(os.getenv("TOP_K", "5"))

# Тегла за комбинирания retrieval score
ALPHA = float(os.getenv("ALPHA", "0.6"))   # cosine similarity
BETA = float(os.getenv("BETA", "0.3"))     # metadata match
GAMMA = float(os.getenv("GAMMA", "0.1"))   # fuzzy string

# Праг за cosine similarity (решение TM vs MT)
COSINE_THRESHOLD = float(os.getenv("COSINE_THRESHOLD", "0.5"))

# SauDial колони
COLUMN_DIALECT = "Dialect"
COLUMN_SCENARIO = "Scenario"
COLUMN_GAME_TYPE = "Game Type"
COLUMN_TONE = "Tone"
COLUMN_AGE_RATING = "Age Rating"
COLUMN_ENGLISH_TEXT = "English Text"
COLUMN_MSA_TRANSLATION = "Modern Standard Arabic (MSA) Translation"
COLUMN_DIALECT_TRANSLATION = "Dialect Translation"
COLUMN_CONTEXT_AND_RATING = "Context and Rating"
COLUMN_DIALECT_NOTES = "Dialect Notes"
COLUMN_LOCALIZATION_DIFFICULTY = "Localization Difficulty"
COLUMN_IN_GAME_CONTEXT = "In-Game Context"
COLUMN_CONCEPT_ID = "ConceptID"
COLUMN_SEGMENT_ID = "SegmentID"