from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from models import SauDialSegment, RetrievedSegment, SuggestionRequest
from config import EMBEDDING_MODEL_NAME, TOP_K, ALPHA, BETA, GAMMA


class SauDialRetriever:
    """
    Semantic + (по избор) metadata-aware retriever върху SauDial сегменти

    Режим-специфично поведение:

    - baseline:
        използва само семантичен cosine (без metadata и fuzzy)

    - proposed_nmt:
        cosine + силно влияние на metadata, умерено fuzzy

    - proposed_llm:
        cosine + умерено metadata, силно fuzzy
    """

    def __init__(self, segments: List[SauDialSegment]):
        self.segments = segments
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._build_index()

    def _build_index(self):
        texts = [s.english_text for s in self.segments]
        self.embeddings = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True
        )

    @staticmethod
    def _get_mode(query: SuggestionRequest) -> str:
        """
        Извличане на режима от заявката
        """
        return (getattr(query, "mode", "") or "").lower()

    def _metadata_score(self, query: SuggestionRequest, seg: SauDialSegment) -> float:
        """
        Metadata скор: по-висок, ако сегментът споделя сценарий, тип игра, тон,
        възрастов рейтинг и диалект с query
        """
        score = 0.0
        if query.scenario and seg.scenario and query.scenario.lower() in seg.scenario.lower():
            score += 1.0
        if query.game_type and seg.game_type and query.game_type.lower() == seg.game_type.lower():
            score += 1.0
        if query.tone and seg.tone and query.tone.lower() == seg.tone.lower():
            score += 1.0
        if query.age_rating and seg.age_rating and query.age_rating == seg.age_rating:
            score += 1.0
        if query.dialect and seg.dialect and query.dialect.lower() == seg.dialect.lower():
            score += 1.0
        return score

    def _string_fuzzy(self, source_text: str, seg: SauDialSegment) -> float:
        """
        Fuzzy string similarity на базата на 3-грамове
        """

        def char_ngrams(s: str, n: int = 3):
            s = s.lower()
            return {s[i: i + n] for i in range(max(len(s) - n + 1, 1))}

        a = char_ngrams(source_text)
        b = char_ngrams(seg.english_text)
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def retrieve_with_max_cosine(
        self, query: SuggestionRequest
    ) -> Tuple[List[RetrievedSegment], float]:
        mode = self._get_mode(query)

        # 1. Семантичен embedding за query
        q_emb = self.model.encode([query.source_text], convert_to_numpy=True)
        cos = cosine_similarity(q_emb, self.embeddings)[0]

        max_cosine = float(cos.max())

        scored: List[Tuple[int, float]] = []

        for idx, seg in enumerate(self.segments):
            base_cos = cos[idx]

            if mode == "baseline":
                # само семантичен cosine, без metadata/fuzzy
                score = base_cos

            elif mode == "proposed_nmt":
                # по-силно влияние на metadata, умерено fuzzy
                meta = self._metadata_score(query, seg)
                fuzzy = self._string_fuzzy(query.source_text, seg)

                # примерни тежести:
                # - ALPHA: базова тежест на cosine (от config)
                # - metadata_weight: по-силен фактор
                # - fuzzy_weight: по-умерен фактор
                metadata_weight = 2.0  # усилваме metadata
                fuzzy_weight = 0.5     # по-слабо fuzzy за стабилен NMT хибрид

                score = (
                    ALPHA * base_cos
                    + metadata_weight * BETA * meta
                    + fuzzy_weight * GAMMA * fuzzy
                )

            elif mode == "proposed_llm":
                # умерено metadata, по-силно fuzzy (важно за LLM prompts)
                meta = self._metadata_score(query, seg)
                fuzzy = self._string_fuzzy(query.source_text, seg)

                metadata_weight = 1.0  # нормално metadata влияние
                fuzzy_weight = 2.0     # усилен fuzzy за лексикална близост

                score = (
                    ALPHA * base_cos
                    + metadata_weight * BETA * meta
                    + fuzzy_weight * GAMMA * fuzzy
                )

            else:
                # неизвестен режим -> fallback към стандартния хибрид
                meta = self._metadata_score(query, seg)
                fuzzy = self._string_fuzzy(query.source_text, seg)
                score = ALPHA * base_cos + BETA * meta + GAMMA * fuzzy

            scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:TOP_K]

        # 3. Построяване на RetrievedSegment с concept_id
        retrieved_segments: List[RetrievedSegment] = []
        for idx, score in top:
            s = self.segments[idx]
            concept_id = s.concept_id or s.segment_id or ""

            retrieved_segments.append(
                RetrievedSegment(
                    concept_id=concept_id,
                    segment_id=s.segment_id,
                    dialect=s.dialect,
                    score=float(score),
                    scenario=s.scenario,
                    game_type=s.game_type,
                    tone=s.tone,
                    age_rating=s.age_rating,
                    english_text=s.english_text,
                    msa_translation=s.msa_translation,
                    dialect_translation=s.dialect_translation,
                    context_and_rating=s.context_and_rating,
                    dialect_notes=s.dialect_notes,
                    localization_difficulty=s.localization_difficulty,
                    in_game_context=s.in_game_context,
                )
            )

        return retrieved_segments, max_cosine