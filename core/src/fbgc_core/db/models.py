"""Database schema (spec section 6.8). Generic SQLAlchemy types only, so tests run on SQLite.

Rows are pseudonymous (P-IDs or synthetic S-IDs). Loading happens only through `fbgc load`
and, later, the ML publish step; the API reads with a read-only role.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from fbgc_core.db.base import Base


class Participant(Base):
    __tablename__ = "participants"
    pid: Mapped[str] = mapped_column(String(16), primary_key=True)
    wave: Mapped[int] = mapped_column(Integer)
    gender: Mapped[str] = mapped_column(String(1))
    age_band: Mapped[str] = mapped_column(String(16))
    relationship: Mapped[str] = mapped_column(String(32))
    has_messages: Mapped[bool] = mapped_column(Boolean)
    has_survey: Mapped[bool] = mapped_column(Boolean)
    split_2019: Mapped[str | None] = mapped_column(String(16))


class CatalogueEntry(Base):
    __tablename__ = "feature_catalogue"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    family: Mapped[str] = mapped_column(String(64))
    origin: Mapped[str] = mapped_column(String(16))
    unit: Mapped[str] = mapped_column(String(32))
    dtype: Mapped[str] = mapped_column(String(16))
    description_en: Mapped[str] = mapped_column(Text)
    description_it: Mapped[str] = mapped_column(Text)
    legacy_name: Mapped[str | None] = mapped_column(String(128))
    display_order: Mapped[int] = mapped_column(Integer)


class FeatureValue(Base):
    __tablename__ = "feature_values"
    __table_args__ = (Index("ix_feature_values_feature_key", "feature_key"),)
    pid: Mapped[str] = mapped_column(ForeignKey("participants.pid"), primary_key=True)
    feature_key: Mapped[str] = mapped_column(ForeignKey("feature_catalogue.key"), primary_key=True)
    value: Mapped[float] = mapped_column(Float)


class PipelineTrace(Base):
    __tablename__ = "pipeline_traces"
    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    profile_label: Mapped[str] = mapped_column(String(64))
    stages: Mapped[list[Any]] = mapped_column(JSON)


from fbgc_core.db.result_models import (  # noqa: E402  (re-exported; they share Base)
    GroupTest,
    ModelCoefficient,
    ModelMetric,
    ModelRun,
    ModelThreshold,
    Prediction,
    ScaleCorrelation,
    StepwiseStep,
)
from fbgc_core.db.result_models_2026 import (  # noqa: E402  (re-exported; they share Base)
    CalibrationBin,
    FeatureImportance,
    PermutationScore,
)

__all__ = [
    "Base",
    "CalibrationBin",
    "CatalogueEntry",
    "FeatureImportance",
    "FeatureValue",
    "GroupTest",
    "ModelCoefficient",
    "ModelMetric",
    "ModelRun",
    "ModelThreshold",
    "Participant",
    "PermutationScore",
    "PipelineTrace",
    "Prediction",
    "ScaleCorrelation",
    "StepwiseStep",
]
