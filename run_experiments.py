import json
from typing import List, Dict, Set

import pandas as pd
import requests

from models import SauDialSegment, SuggestionRequest
from retrieval import SauDialRetriever
from database import load_segments_by_split

import sacrebleu

try:
    from bert_score import score as bertscore
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False


def normalize_id(value) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.lower() in {"", "none", "nan"}:
        return ""
    return s


def debug_split_overlap(
    train_segments: List[SauDialSegment],
    test_segments: List[SauDialSegment],
) -> None:
    train_concepts: Set[str] = {
        normalize_id(s.concept_id) for s in train_segments if normalize_id(s.concept_id)
    }
    test_concepts: Set[str] = {
        normalize_id(s.concept_id) for s in test_segments if normalize_id(s.concept_id)
    }

    overlap = train_concepts & test_concepts

    print(f"Unique train concept_id: {len(train_concepts)}")
    print(f"Unique test concept_id: {len(test_concepts)}")
    print(f"Overlap concept_id: {len(overlap)}")

    if not overlap:
        print(
            "WARNING: No overlapping concept_id between train and test. "
            "Exact-match retrieval metrics (Recall@k/MRR by concept_id) are not applicable."
        )


def compute_retrieval_quality(
    retriever: SauDialRetriever,
    test_segments: List[SauDialSegment],
    k: int = 5,
    mode: str = "baseline",
) -> Dict[str, float]:
    """
    Алтернативен retrieval evaluation за split без overlap по concept_id

    Метрики:
    - avg_score_top1: среден retrieval score на top-1 сегмента
    - avg_score_topk: среден retrieval score за top-k
    - avg_max_cosine: среден max cosine similarity
    - metadata_match@k: дял test сегменти, за които има поне 1 retrieved сегмент
      в top-k със силно metadata съвпадение (>= 2 metadata полета)
    - dialect_match@k: дял test сегменти, за които има поне 1 retrieved сегмент
      в top-k със същия dialect
    - scenario_match@k: дял test сегменти, за които има поне 1 retrieved сегмент
      в top-k със същия / близък scenario
    """
    n = 0
    sum_score_top1 = 0.0
    sum_score_topk = 0.0
    sum_max_cosine = 0.0

    metadata_hits = 0
    dialect_hits = 0
    scenario_hits = 0

    for seg in test_segments:
        req = SuggestionRequest(
            source_text=seg.english_text,
            target_language="msa",
            dialect=seg.dialect,
            scenario=seg.scenario,
            game_type=seg.game_type,
            tone=seg.tone,
            age_rating=seg.age_rating,
            mode=mode,
        )

        retrieved, max_cosine = retriever.retrieve_with_max_cosine(req)
        top_k = retrieved[:k]

        if not top_k:
            continue

        n += 1
        sum_max_cosine += float(max_cosine)
        sum_score_top1 += float(top_k[0].score)
        sum_score_topk += sum(float(r.score) for r in top_k) / len(top_k)

        has_metadata_match = False
        has_dialect_match = False
        has_scenario_match = False

        for r in top_k:
            dialect_match = (
                bool(seg.dialect and r.dialect)
                and seg.dialect.strip().lower() == r.dialect.strip().lower()
            )

            scenario_match = (
                bool(seg.scenario and r.scenario)
                and (
                    seg.scenario.strip().lower() in r.scenario.strip().lower()
                    or r.scenario.strip().lower() in seg.scenario.strip().lower()
                )
            )

            game_type_match = (
                bool(seg.game_type and r.game_type)
                and seg.game_type.strip().lower() == r.game_type.strip().lower()
            )

            tone_match = (
                bool(seg.tone and r.tone)
                and seg.tone.strip().lower() == r.tone.strip().lower()
            )

            age_match = (
                seg.age_rating is not None
                and r.age_rating is not None
                and seg.age_rating == r.age_rating
            )

            match_count = sum([
                dialect_match,
                scenario_match,
                game_type_match,
                tone_match,
                age_match,
            ])

            if dialect_match:
                has_dialect_match = True
            if scenario_match:
                has_scenario_match = True
            if match_count >= 2:
                has_metadata_match = True

        if has_metadata_match:
            metadata_hits += 1
        if has_dialect_match:
            dialect_hits += 1
        if has_scenario_match:
            scenario_hits += 1

    if n == 0:
        return {
            "avg_score_top1": 0.0,
            f"avg_score_top{k}": 0.0,
            "avg_max_cosine": 0.0,
            f"metadata_match@{k}": 0.0,
            f"dialect_match@{k}": 0.0,
            f"scenario_match@{k}": 0.0,
        }

    return {
        "avg_score_top1": sum_score_top1 / n,
        f"avg_score_top{k}": sum_score_topk / n,
        "avg_max_cosine": sum_max_cosine / n,
        f"metadata_match@{k}": metadata_hits / n,
        f"dialect_match@{k}": dialect_hits / n,
        f"scenario_match@{k}": scenario_hits / n,
    }


def call_backend_for_segment(
    seg: SauDialSegment,
    target_language: str,
    backend_url: str,
    mode: str,
) -> str:
    req = {
        "source_text": seg.english_text,
        "target_language": target_language,
        "dialect": seg.dialect,
        "scenario": seg.scenario,
        "game_type": seg.game_type,
        "tone": seg.tone,
        "age_rating": seg.age_rating,
    }
    url = f"{backend_url}?mode={mode}"

    timeout = 30
    if mode == "proposed_llm":
        timeout = 120

    resp = requests.post(url, json=req, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["proposed_translation"]


def evaluate_mt(
    test_segments: List[SauDialSegment],
    target_language: str,
    backend_url: str,
    mode: str,
    lang_for_bert: str = "ar",
    max_segments_llm: int = 100,
) -> Dict[str, float]:
    refs = []
    hyps = []

    segments_to_use = test_segments
    if mode == "proposed_llm" and max_segments_llm is not None:
        segments_to_use = test_segments[:max_segments_llm]

    for seg in segments_to_use:
        if target_language == "msa":
            ref = seg.msa_translation
        elif target_language == "dialect":
            ref = seg.dialect_translation
        else:
            continue

        if not ref:
            continue

        hyp = call_backend_for_segment(seg, target_language, backend_url, mode)
        refs.append(ref)
        hyps.append(hyp)

    if not refs:
        return {"BLEU": 0.0, "chrF": 0.0, "COMET": 0.0, "BERTScore_F": 0.0}

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])

    metrics = {
        "BLEU": float(bleu.score),
        "chrF": float(chrf.score),
        "COMET": 0.0,
    }

    if HAS_BERTSCORE:
        P, R, F = bertscore(hyps, refs, lang=lang_for_bert)
        metrics["BERTScore_F"] = float(F.mean().item())
    else:
        metrics["BERTScore_F"] = 0.0

    return metrics


def run_for_mode(mode: str, backend_url: str) -> Dict[str, float]:
    print(f"\n=== Running experiments for mode={mode} ===")

    train_segments = load_segments_by_split("train")
    test_segments = load_segments_by_split("test")

    print(f"Train segments: {len(train_segments)}, Test segments: {len(test_segments)}")

    if not train_segments or not test_segments:
        raise ValueError(
            "Train/test split not found in DB. Check ETL and split population."
        )

    debug_split_overlap(train_segments, test_segments)

    retriever = SauDialRetriever(train_segments)
    retrieval_metrics = compute_retrieval_quality(
        retriever,
        test_segments,
        k=5,
        mode=mode,
    )
    print("Retrieval:", retrieval_metrics)

    mt_msa = evaluate_mt(
        test_segments,
        target_language="msa",
        backend_url=backend_url,
        mode=mode,
        lang_for_bert="ar",
    )
    print("MT (MSA):", mt_msa)

    mt_dialect = evaluate_mt(
        test_segments,
        target_language="dialect",
        backend_url=backend_url,
        mode=mode,
        lang_for_bert="ar",
    )
    print("MT (Dialect):", mt_dialect)

    result = {
        **retrieval_metrics,
        "BLEU_MSA": mt_msa["BLEU"],
        "chrF_MSA": mt_msa["chrF"],
        "COMET_MSA": mt_msa["COMET"],
        "BERTScore_F_MSA": mt_msa["BERTScore_F"],
        "BLEU_DIALECT": mt_dialect["BLEU"],
        "chrF_DIALECT": mt_dialect["chrF"],
        "COMET_DIALECT": mt_dialect["COMET"],
        "BERTScore_F_DIALECT": mt_dialect["BERTScore_F"],
        "mode": mode,
    }

    return result


def main():
    backend_url = "http://localhost:8000/suggest_translation"

    modes = ["baseline", "proposed_nmt", "proposed_llm"]
    rows = []

    for mode in modes:
        res = run_for_mode(mode, backend_url)
        rows.append(res)

    df_res = pd.DataFrame(rows)
    df_res.to_csv("experiment_results.csv", index=False)

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\nSaved experiment_results.csv and experiment_results.json")


if __name__ == "__main__":
    main()