import pandas as pd
from typing import List

from models import SauDialSegment
from database import insert_segments, init_db, clear_segments_table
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

SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def parse_age_rating(value) -> int:
    if value is None:
        return 0
    try:
        if isinstance(value, (int, float)):
            return int(value)
        s = str(value).strip()
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            return int(digits)
        return 0
    except Exception:
        return 0


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Concept-based split: всички сегменти от един ConceptID
    отиват в един и същи split (train / val / test).
    """
    if COLUMN_CONCEPT_ID not in df.columns:
        df[COLUMN_CONCEPT_ID] = df.index.astype(str)

    concepts = df[COLUMN_CONCEPT_ID].unique()
    rng = pd.Series(concepts).sample(frac=1.0, random_state=42)
    n_concepts = len(rng)

    n_train = int(n_concepts * SPLIT_RATIOS["train"])
    n_val = int(n_concepts * SPLIT_RATIOS["val"])

    train_concepts = set(rng.iloc[:n_train])
    val_concepts = set(rng.iloc[n_train:n_train + n_val])
    test_concepts = set(rng.iloc[n_train + n_val:])

    def split_for_concept(cid: str) -> str:
        if cid in train_concepts:
            return "train"
        elif cid in val_concepts:
            return "val"
        else:
            return "test"

    df["split"] = df[COLUMN_CONCEPT_ID].astype(str).apply(split_for_concept)
    return df


def load_xlsx_to_segments(path: str) -> List[SauDialSegment]:
    """
    Чете SauDial-Dataset.xlsx и го конвертира в списък SauDialSegment
    с concept-based split
    """
    df = pd.read_excel(path)

    if COLUMN_CONCEPT_ID not in df.columns:
        df[COLUMN_CONCEPT_ID] = df.index.astype(str)
    if COLUMN_SEGMENT_ID not in df.columns:
        df[COLUMN_SEGMENT_ID] = df.index.astype(str)

    df = assign_splits(df)

    segments: List[SauDialSegment] = []

    for _, row in df.iterrows():
        segments.append(
            SauDialSegment(
                concept_id=str(row.get(COLUMN_CONCEPT_ID, "")),
                segment_id=str(row.get(COLUMN_SEGMENT_ID, "")),
                dialect=str(row.get(COLUMN_DIALECT, "")),
                scenario=str(row.get(COLUMN_SCENARIO, "")),
                game_type=str(row.get(COLUMN_GAME_TYPE, "")),
                tone=str(row.get(COLUMN_TONE, "")),
                age_rating=parse_age_rating(row.get(COLUMN_AGE_RATING, 0)),
                english_text=str(row.get(COLUMN_ENGLISH_TEXT, "")),
                msa_translation=str(row.get(COLUMN_MSA_TRANSLATION, "")),
                dialect_translation=str(row.get(COLUMN_DIALECT_TRANSLATION, "")),
                context_and_rating=str(row.get(COLUMN_CONTEXT_AND_RATING, "")),
                dialect_notes=str(row.get(COLUMN_DIALECT_NOTES, "")),
                localization_difficulty=int(
                    row.get(COLUMN_LOCALIZATION_DIFFICULTY, 0) or 0
                ),
                in_game_context=str(row.get(COLUMN_IN_GAME_CONTEXT, "")),
                split=str(row.get("split", "train")),
            )
        )

    return segments


if __name__ == "__main__":
    # 1) Създаваме таблицата, ако я няма
    init_db()

    # 2) Четем SauDial-Dataset.xlsx
    segments = load_xlsx_to_segments("SauDial-Dataset.xlsx")

    # 3) Изчистваме старата таблица, за да няма дублирани записи
    clear_segments_table()

    # 4) Вкарваме сегментите в DB
    insert_segments(segments)

    print(
        f"Inserted {len(segments)} SauDial segments into DB "
        "with concept-based train/val/test splits."
    )