"""
Database layer for M3 (SQLAlchemy). Works with PostgreSQL (real) or SQLite (local test).
Set the connection with an environment variable, e.g.
    DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/fedamr
Default (no variable): sqlite:///fedamr.db
"""
import os
from typing import Optional

from sqlalchemy import (CheckConstraint, Column, DateTime, Float, ForeignKey, Integer,
                        String, create_engine, func, select)
from sqlalchemy.orm import Session, declarative_base

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///fedamr.db")
engine = create_engine(DATABASE_URL, future=True)
Base = declarative_base()


class ASTRecord(Base):                      # existing AST data (per-institution partition)
    __tablename__ = "ast_record"
    case_id = Column(String, primary_key=True)
    institution_id = Column(String, nullable=False)
    organism = Column(String, nullable=False)
    antibiotic = Column(String, nullable=False)
    mic = Column(Float)
    true_label = Column(String)             # lab-confirmed S/I/R, used ONLY for evaluation
    __table_args__ = (CheckConstraint("true_label IN ('S','I','R')", name="ck_label"),)


class PredictionCase(Base):                 # "Prediction Case" entity from your DB design
    __tablename__ = "prediction_case"
    id = Column(Integer, primary_key=True, autoincrement=True)
    case_id = Column(String, ForeignKey("ast_record.case_id"), nullable=False)
    prediction = Column(String, nullable=False)
    confidence_flag = Column(String, nullable=False)
    entropy = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=False)
    explanation = Column(String)
    fallback = Column(String)
    model_version = Column(String)
    created_at = Column(DateTime, server_default=func.now())


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_case(case_id: str) -> Optional[dict]:
    with Session(engine) as s:
        row = s.execute(select(ASTRecord).where(ASTRecord.case_id == case_id)).scalar_one_or_none()
        if row is None:
            return None
        return {"organism": row.organism, "antibiotic": row.antibiotic,
                "mic": row.mic, "true_label": row.true_label}


def save_prediction(pred) -> None:          # plugged in as log_fn -> FR-12
    with Session(engine) as s:
        s.add(PredictionCase(
            case_id=pred.case_id, prediction=pred.prediction,
            confidence_flag=pred.confidence_flag, entropy=pred.entropy,
            confidence_score=pred.confidence_score, explanation=pred.explanation,
            fallback=pred.fallback, model_version=pred.model_version))
        s.commit()


def seed_demo_rows() -> None:
    """Optional: insert a few rows so you can test before loading PATRIC data."""
    init_db()
    with Session(engine) as s:
        if s.get(ASTRecord, "C000"):
            return
        s.add_all([
            ASTRecord(case_id="C000", institution_id="H1", organism="E. coli",
                      antibiotic="ciprofloxacin", mic=0.25, true_label="S"),
            ASTRecord(case_id="C001", institution_id="H2", organism="K. pneumoniae",
                      antibiotic="meropenem", mic=8.0, true_label="R"),
        ])
        s.commit()
