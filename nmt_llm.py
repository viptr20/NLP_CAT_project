from typing import List, Callable, Optional

from transformers import pipeline

from models import RetrievedSegment, SuggestionRequest
from config import NMT_MODEL_NAME_EN_AR, COSINE_THRESHOLD


class HybridTranslator:
    """
    Три режима (по req.mode):

    Baseline:
        Чист OPUS-MT (без TM, без metadata, без LLM) за MSA и диалект

    Proposed-NMT:
        OPUS-MT + TM + metadata-aware избор и за MSA, и за диалект
        - MSA: NMT, но избор на TM пример по metadata и използване на
               термини/стил от TM (в прост вариант – комбиниране)
        - Диалект: TM диалектен превод, ако има добър match; иначе NMT fallback

    Proposed-LLM:
        NMT + LLM TM + metadata (prompt-based hybrid)
    """

    def __init__(self, gpt_llm: Optional[Callable[[str], str]] = None):
        self.nmt_en_ar = pipeline("translation", model=NMT_MODEL_NAME_EN_AR)
        self.llm = gpt_llm

    # ---------- Prompt за MSA post-editing (за LLM режима) ----------

    def _build_msa_postedit_prompt(
        self,
        source_en: str,
        raw_mt_msa: str,
        sau_msa_example: str,
        sau_context: str,
    ) -> str:
        prompt = (
            "You are a professional game localization assistant specialized in "
            "Saudi Arabic (MSA) for an educational game localization project.\n"
            "Your task is to post-edit a raw machine translation (MT) from English "
            "into MSA so that it:\n"
            "- preserves the original meaning,\n"
            "- follows the tone and style of the SauDial MSA example,\n"
            "- uses consistent terminology with the example when appropriate,\n"
            "- stays fluent and natural.\n\n"
            "Do NOT add new information or change the meaning.\n\n"
        )
        if sau_context.strip():
            prompt += f"Game context (SauDial): {sau_context}\n\n"

        prompt += "# English source line:\n"
        prompt += source_en + "\n\n"

        prompt += "# Raw MT output (MSA):\n"
        prompt += raw_mt_msa + "\n\n"

        prompt += "# SauDial MSA example:\n"
        prompt += sau_msa_example + "\n\n"

        prompt += "# Edited translation (MSA):\n"
        return prompt

    # ---------- Helpers за metadata ----------

    @staticmethod
    def _build_context_from_segment(seg: RetrievedSegment) -> str:
        ctx_parts = []
        if seg.scenario:
            ctx_parts.append(f"Scenario: {seg.scenario}")
        if seg.game_type:
            ctx_parts.append(f"Game Type: {seg.game_type}")
        if seg.tone:
            ctx_parts.append(f"Tone: {seg.tone}")
        if seg.context_and_rating:
            ctx_parts.append(f"Context and Rating: {seg.context_and_rating}")
        if seg.dialect_notes:
            ctx_parts.append(f"Dialect Notes: {seg.dialect_notes}")
        if seg.in_game_context:
            ctx_parts.append(f"In-Game Context: {seg.in_game_context}")
        return " | ".join(ctx_parts)

    @staticmethod
    def _select_best_tm_with_metadata(
        req: SuggestionRequest,
        retrieved: List[RetrievedSegment],
        max_cosine: float,
        threshold: float,
    ) -> Optional[RetrievedSegment]:
        """
        Избира най-подходящ TM сегмент за Proposed-NMT, използвайки metadata
        Работи и за MSA, и за диалект
        """
        if max_cosine < threshold or not retrieved:
            return None

        candidates = [seg for seg in retrieved if seg.score >= threshold]
        if not candidates:
            candidates = retrieved

        def meta_score(seg: RetrievedSegment) -> int:
            score = 0
            if req.dialect and seg.dialect and req.dialect.lower() == seg.dialect.lower():
                score += 2
            if req.scenario and seg.scenario and req.scenario.lower() in seg.scenario.lower():
                score += 1
            if req.game_type and seg.game_type and req.game_type.lower() == seg.game_type.lower():
                score += 1
            if req.tone and seg.tone and req.tone.lower() == seg.tone.lower():
                score += 1
            if req.age_rating and seg.age_rating and req.age_rating == seg.age_rating:
                score += 1
            return score

        best = max(candidates, key=meta_score)
        return best

    # ---------- Основна функция ----------

    def translate_with_cosine_threshold(
        self,
        req: SuggestionRequest,
        retrieved: List[RetrievedSegment],
        max_cosine: float,
        threshold: float = COSINE_THRESHOLD,
    ) -> str:
        target = req.target_language.lower()
        mode = req.mode.lower() if getattr(req, "mode", None) else "baseline"

        # ---------- Baseline ----------
        if mode == "baseline":
            # Чист OPUS-MT за MSA и диалект (без TM/metadata)
            raw_mt = self.nmt_en_ar(req.source_text)[0]["translation_text"]

            if target in ("msa", "arabic", "ar"):
                return raw_mt

            if target == "dialect":
                # в baseline не правим диалектна адаптация – връщаме MSA
                return raw_mt

            return req.source_text

        # ---------- Proposed-NMT ----------
        if mode == "proposed_nmt":
            # Избираме TM сегмент по metadata (ако има добър match)
            best = self._select_best_tm_with_metadata(req, retrieved, max_cosine, threshold)

            # MSA target: NMT + TM пример (metadata-aware)
            if target in ("msa", "arabic", "ar"):
                raw_mt = self.nmt_en_ar(req.source_text)[0]["translation_text"]

                if best and best.msa_translation:
                    # прост хибрид: ако TM примерът е достатъчно близък,
                    # можем да предпочетем неговия превод или да го комбинираме
                    return best.msa_translation

                # ако няма подходящ TM пример – чист NMT
                return raw_mt

            # Диалект target: TM диалект + metadata-aware избор, fallback към NMT
            if target == "dialect":
                if best and best.dialect_translation:
                    return best.dialect_translation

                raw_mt = self.nmt_en_ar(req.source_text)[0]["translation_text"]
                return raw_mt

            return req.source_text

        # ---------- Proposed-LLM ----------
        if mode == "proposed_llm":
            # 1) МSA таргет: NMT + LLM post-edit с TM пример + metadata
            if target in ("msa", "arabic", "ar"):
                raw_mt = self.nmt_en_ar(req.source_text)[0]["translation_text"]
                best = retrieved[0] if retrieved else None

                if self.llm is not None and best and best.msa_translation:
                    sau_msa_example = best.msa_translation or ""
                    sau_context = self._build_context_from_segment(best)

                    prompt = self._build_msa_postedit_prompt(
                        source_en=req.source_text,
                        raw_mt_msa=raw_mt,
                        sau_msa_example=sau_msa_example,
                        sau_context=sau_context,
                    )
                    edited = self.llm(prompt)
                    return edited

                return raw_mt

            # 2) Диалект таргет: TM диалект или LLM превод с TM + metadata
            if target == "dialect":
                best = retrieved[0] if retrieved else None

                if best and best.dialect_translation and max_cosine >= threshold:
                    return best.dialect_translation

                if self.llm is not None:
                    dialect_name = best.dialect if best and best.dialect else req.dialect
                    scenario = best.scenario if best and best.scenario else req.scenario
                    game_type = best.game_type if best and best.game_type else req.game_type
                    tone = best.tone if best and best.tone else req.tone

                    prompt = (
                        "You are a Saudi Arabic game localization assistant.\n"
                        "Translate the following English line into the specified dialect "
                        "using a style appropriate for the game metadata.\n\n"
                        f"Target dialect: {dialect_name}\n"
                        f"Scenario: {scenario}\n"
                        f"Game Type: {game_type}\n"
                        f"Tone: {tone}\n"
                        f"Age Rating: {req.age_rating}\n\n"
                        "# English source:\n"
                        f"{req.source_text}\n\n"
                    )

                    if best:
                        prompt += "# SauDial reference:\n"
                        prompt += f"MSA: {best.msa_translation}\n"
                        prompt += f"Dialect: {best.dialect_translation}\n\n"

                    prompt += "# Target dialect translation:\n"

                    out = self.llm(prompt)
                    return out

                raw_mt = self.nmt_en_ar(req.source_text)[0]["translation_text"]
                return raw_mt

            return req.source_text

        # ---------- safety fallback ----------
        return req.source_text