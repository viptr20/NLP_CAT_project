from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from typing import List

from config import DB_URL
from models import SauDialSegment

Base = declarative_base()
engine = create_engine(DB_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class SauDialSegmentORM(Base):
    __tablename__ = "saudial_segments"

    id = Column(Integer, primary_key=True, index=True)

    concept_id = Column(String(64), index=True)
    segment_id = Column(String(64), index=True)

    dialect = Column(String(32), index=True)
    scenario = Column(String(256), index=True)
    game_type = Column(String(64), index=True)
    tone = Column(String(64), index=True)
    age_rating = Column(Integer)

    english_text = Column(Text)
    msa_translation = Column(Text)
    dialect_translation = Column(Text)

    context_and_rating = Column(Text)
    dialect_notes = Column(Text)
    localization_difficulty = Column(Integer)
    in_game_context = Column(Text)

    split = Column(String(16), index=True)  # 'train' / 'val' / 'test'


def init_db():
    Base.metadata.create_all(bind=engine)


def insert_segments(segments: List[SauDialSegment]):
    session = SessionLocal()
    try:
        for s in segments:
            orm = SauDialSegmentORM(
                concept_id=s.concept_id,
                segment_id=s.segment_id,
                dialect=s.dialect,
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
                split=s.split,
            )
            session.add(orm)
        session.commit()
    finally:
        session.close()


def load_segments_by_split(split: str) -> List[SauDialSegment]:
    session = SessionLocal()
    try:
        rows = session.query(SauDialSegmentORM).filter(
            SauDialSegmentORM.split == split
        ).all()
        return [
            SauDialSegment(
                concept_id=r.concept_id,
                segment_id=r.segment_id,
                dialect=r.dialect,
                scenario=r.scenario,
                game_type=r.game_type,
                tone=r.tone,
                age_rating=r.age_rating,
                english_text=r.english_text,
                msa_translation=r.msa_translation,
                dialect_translation=r.dialect_translation,
                context_and_rating=r.context_and_rating,
                dialect_notes=r.dialect_notes,
                localization_difficulty=r.localization_difficulty,
                in_game_context=r.in_game_context,
                split=r.split,
            )
            for r in rows
        ]
    finally:
        session.close()


def load_all_segments() -> List[SauDialSegment]:
    """
    Връща всички SauDial сегменти от преводаческата памет,
    независимо дали са train/val/test.
    Използва се от /export_tm_csv за експорт на цялата TM.
    """
    session = SessionLocal()
    try:
        rows = session.query(SauDialSegmentORM).all()
        return [
            SauDialSegment(
                concept_id=r.concept_id,
                segment_id=r.segment_id,
                dialect=r.dialect,
                scenario=r.scenario,
                game_type=r.game_type,
                tone=r.tone,
                age_rating=r.age_rating,
                english_text=r.english_text,
                msa_translation=r.msa_translation,
                dialect_translation=r.dialect_translation,
                context_and_rating=r.context_and_rating,
                dialect_notes=r.dialect_notes,
                localization_difficulty=r.localization_difficulty,
                in_game_context=r.in_game_context,
                split=r.split,
            )
            for r in rows
        ]
    finally:
        session.close()


def clear_segments_table():
    """
    Изтрива всички редове от таблицата saudial_segments.
    Полезно за ETL, за да избегнем дубли при повторно зареждане.
    """
    session = SessionLocal()
    try:
        session.query(SauDialSegmentORM).delete()
        session.commit()
    finally:
        session.close()