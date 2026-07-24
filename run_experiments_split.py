import os
import json
from typing import List, Dict

import pandas as pd
import requests

from models import SauDialSegment, SuggestionRequest
from retrieval import SauDialRetriever
from config import (
    COLUMN_DIALECT,
    COLUMN_SCENARIO,
    COLUMN_GAME_TYPE,
    COLUMN_TONE,
    COLUMN_AGE_RATING,
    COLUMN_ENGLISH_TEXT,
    COLUMN_MSA_TRANSLATION,
    COLUMN_DIALECT_TRANSLATION,
    COLUMN_CONTEXT_AND_RATING,
    COLUMN_DIALECT_NOTES,
    COLUMN_LOCALIZATION_DIFFICULTY,
    COLUMN_IN_GAME_CONTEXT,
    COLUMN_CONCEPT_ID,
    COLUMN_SEGMENT_ID,
)

# sacrebleu за BLEU/chrF
import sacrebleu

# BERTScore
try:
    from bert_score import score as bertscore
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False


# ---------- 1. Зареждане и concept-based split на SauDial ----------

SPLIT_RATIOS = {"train": 0.7, "test": 0.3}


def load_full_saudial(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def concept_based_train_test_split(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    if COLUMN_CONCEPT_ID not in df.columns:
        df[COLUMN_CONCEPT_ID] = df.index.astype(str)

    concepts = df[COLUMN_CONCEPT_ID].unique()
    rng = pd.Series(concepts).sample(frac=1.0, random_state=123)
    n_concepts = len(rng)

    n_train = int(n_concepts * SPLIT_RATIOS["train"])

    train_concepts = set(rng.iloc[:n_train])
    test_concepts = set(rng.iloc[n_train:])

    df_train = df[df[COLUMN_CONCEPT_ID].isin(train_concepts)].copy()
    df_test = df[df[COLUMN_CONCEPT_ID].isin(test_concepts)].copy()

    return df_train, df_test


def _parse_age_rating(value) -> int:
    """
    Преобразува стойности като '12+' или '7' в int.
    Ако не може, връща 0.
    """
    if pd.isna(value):
        return 0
    s = str(value).strip()
    if s.endswith("+"):
        s = s[:-1]
    try:
        return int(s)
    except ValueError:
        return 0


def _parse_localization_difficulty(value) -> int:
    if pd.isna(value):
        return 0
    s = str(value).strip()
    try:
        return int(s)
    except ValueError:
        return 0


def df_to_segments(df: pd.DataFrame) -> List[SauDialSegment]:
    segs: List[SauDialSegment] = []
    for _, row in df.iterrows():
        segs.append(
            SauDialSegment(
                concept_id=str(row.get(COLUMN_CONCEPT_ID, "")),
                segment_id=str(row.get(COLUMN_SEGMENT_ID, "")),
                dialect=str(row.get(COLUMN_DIALECT, "")),
                scenario=str(row.get(COLUMN_SCENARIO, "")),
                game_type=str(row.get(COLUMN_GAME_TYPE, "")),
                tone=str(row.get(COLUMN_TONE, "")),
                age_rating=_parse_age_rating(row.get(COLUMN_AGE_RATING, 0)),
                english_text=str(row.get(COLUMN_ENGLISH_TEXT, "")),
                msa_translation=str(row.get(COLUMN_MSA_TRANSLATION, "")),
                dialect_translation=str(row.get(COLUMN_DIALECT_TRANSLATION, "")),
                context_and_rating=str(row.get(COLUMN_CONTEXT_AND_RATING, "")),
                dialect_notes=str(row.get(COLUMN_DIALECT_NOTES, "")),
                localization_difficulty=_parse_localization_difficulty(
                    row.get(COLUMN_LOCALIZATION_DIFFICULTY, 0)
                ),
                in_game_context=str(row.get(COLUMN_IN_GAME_CONTEXT, "")),
                split="train", 
            )
        )
    return segs


# ---------- 2. Retrieval метрики: Recall@k, MRR ----------

def compute_recall_mrr(
    retriever: SauDialRetriever,
    test_segments: List[SauDialSegment],
    k: int = 5,
) -> Dict[str, float]:
    hits = 0
    rr_sum = 0.0
    n = len(test_segments)

    for seg in test_segments:
        req = SuggestionRequest(
            source_text=seg.english_text,
            target_language="msa",
            dialect=seg.dialect,
            scenario=seg.scenario,
            game_type=seg.game_type,
            tone=seg.tone,
            age_rating=seg.age_rating,
        )

        retrieved, _ = retriever.retrieve_with_max_cosine(req)

        ranks = [
            idx + 1
            for idx, r in enumerate(retrieved)
            if r.segment_id == seg.segment_id or r.concept_id == seg.concept_id
        ]

        if ranks:
            rank = min(ranks)
            if rank <= k:
                hits += 1
            rr_sum += 1.0 / rank

    recall_at_k = hits / n if n > 0 else 0.0
    mrr = rr_sum / n if n > 0 else 0.0
    return {"recall@{}".format(k): recall_at_k, "mrr": mrr}


# ---------- 3. MT метрики: BLEU, chrF, BERTScore (MSA и Dialect) ----------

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
    resp = requests.post(url, json=req, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["proposed_translation"]


def evaluate_mt(
    test_segments: List[SauDialSegment],
    target_language: str,
    backend_url: str,
    mode: str,
    lang_for_bert: str = "ar",
) -> Dict[str, float]:
    refs = []
    hyps = []
    srcs = []

    for seg in test_segments:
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
        srcs.append(seg.english_text)

    if not refs:
        return {"BLEU": 0.0, "chrF": 0.0, "COMET": 0.0, "BERTScore_F": 0.0}

    # BLEU и chrF
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])

    metrics = {
        "BLEU": float(bleu.score),
        "chrF": float(chrf.score),
    }

    # COMET не се използва в този проект
    metrics["COMET"] = 0.0

    # BERTScore
    if HAS_BERTSCORE:
        P, R, F = bertscore(hyps, refs, lang=lang_for_bert)
        metrics["BERTScore_F"] = float(F.mean().item())
    else:
        metrics["BERTScore_F"] = 0.0

    return metrics


# ---------- 4. Главна функция за трите режима ----------

def run_for_mode(mode: str, saudial_xlsx: str, backend_url: str) -> Dict[str, float]:
    print(f"\n=== Running experiments for mode={mode} ===")

    # 1. Зареждане и split на SauDial
    df = load_full_saudial(saudial_xlsx)
    df_train, df_test = concept_based_train_test_split(df)

    train_segs = df_to_segments(df_train)
    test_segs = df_to_segments(df_test)

    # 2. Retrieval оценка (локален retriever върху train)
    retriever = SauDialRetriever(train_segs)
    retrieval_metrics = compute_recall_mrr(retriever, test_segs, k=5)
    print("Retrieval:", retrieval_metrics)

    # 3. MT оценка за MSA
    mt_msa = evaluate_mt(
        test_segs,
        target_language="msa",
        backend_url=backend_url,
        mode=mode,
        lang_for_bert="ar",
    )
    print("MT (MSA):", mt_msa)

    # 4. MT оценка за диалект
    mt_dialect = evaluate_mt(
        test_segs,
        target_language="dialect",
        backend_url=backend_url,
        mode=mode,
        lang_for_bert="ar",
    )
    print("MT (Dialect):", mt_dialect)

    # събираме всичко в един резултат с отделни колони за MSA/Dialect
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
    saudial_xlsx = "SauDial-Dataset.xlsx"
    backend_url = "http://localhost:8000/suggest_translation"

    modes = ["baseline", "proposed_nmt", "proposed_llm"]
    rows = []

    for mode in modes:
        res = run_for_mode(mode, saudial_xlsx, backend_url)
        rows.append(res)

    df_res = pd.DataFrame(rows)
    df_res.to_csv("experiment_results.csv", index=False)

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\nSaved experiment_results.csv and experiment_results.json")


if __name__ == "__main__":
    main()