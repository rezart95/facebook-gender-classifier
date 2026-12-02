"""Model and analysis results, written only by `fbgc ml publish` (one transaction per run).

Every row belongs to a run; the unique constraints make a repeated publish replace rows rather
than add them. A missing fold or repeat counts as one value (NULLS NOT DISTINCT on PostgreSQL
15+). The 2026 model's tables (calibration, importance, permutations) are in result_models_2026.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from fbgc_core.db.base import Base


def run_fk() -> Mapped[str]:
    return mapped_column(String(64), ForeignKey("model_runs.run_id"))


class ModelRun(Base):
    __tablename__ = "model_runs"
    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    era: Mapped[str] = mapped_column(String(16))
    model_type: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    cv_scheme: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(16), server_default="synthetic")  # as rev_0002
    kind: Mapped[str] = mapped_column(String(32))  # rev_0003, from run.json


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "metric",
            "repeat",
            "fold",
            name="uq_model_metrics",
            postgresql_nulls_not_distinct=True,
        ),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    metric: Mapped[str] = mapped_column(String(64))
    repeat: Mapped[int | None] = mapped_column(Integer)  # NULL on overall rows
    fold: Mapped[int | None] = mapped_column(Integer)
    value: Mapped[float] = mapped_column(Float)


class ModelCoefficient(Base):
    __tablename__ = "model_coefficients"
    __table_args__ = (UniqueConstraint("run_id", "feature_key", name="uq_model_coefficients"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    feature_key: Mapped[str] = mapped_column(String(64))
    estimate: Mapped[float | None] = mapped_column(Float)
    std_error: Mapped[float | None] = mapped_column(Float)
    stat: Mapped[float | None] = mapped_column(Float)
    p_value: Mapped[float | None] = mapped_column(Float)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "pid",
            "repeat",
            "fold",
            name="uq_predictions",
            postgresql_nulls_not_distinct=True,
        ),
        Index("ix_predictions_pid", "pid"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    pid: Mapped[str] = mapped_column(ForeignKey("participants.pid"))
    repeat: Mapped[int] = mapped_column(Integer, server_default="0")  # CV repetition (rev_0003)
    fold: Mapped[int | None] = mapped_column(Integer)
    probability: Mapped[float] = mapped_column(Float)


class StepwiseStep(Base):
    __tablename__ = "stepwise_trace"
    run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.run_id"), primary_key=True)
    step: Mapped[int] = mapped_column(Integer, primary_key=True)
    action: Mapped[str] = mapped_column(String(16))
    feature_key: Mapped[str | None] = mapped_column(String(64))
    aic: Mapped[float] = mapped_column(Float)


class ModelThreshold(Base):
    __tablename__ = "model_thresholds"
    __table_args__ = (UniqueConstraint("run_id", "threshold", name="uq_model_thresholds"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    threshold: Mapped[float] = mapped_column(Float)
    tp: Mapped[int] = mapped_column(Integer)
    fp: Mapped[int] = mapped_column(Integer)
    tn: Mapped[int] = mapped_column(Integer)
    fn: Mapped[int] = mapped_column(Integer)


class GroupTest(Base):
    __tablename__ = "group_tests"
    __table_args__ = (UniqueConstraint("run_id", "feature_key", name="uq_group_tests"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    feature_key: Mapped[str] = mapped_column(String(64))
    n_f: Mapped[int] = mapped_column(Integer)
    n_m: Mapped[int] = mapped_column(Integer)
    then_test: Mapped[str] = mapped_column(String(16))
    then_stat: Mapped[float | None] = mapped_column(Float)
    then_p: Mapped[float | None] = mapped_column(Float)
    g: Mapped[float | None] = mapped_column(Float)
    g_lo: Mapped[float | None] = mapped_column(Float)
    g_hi: Mapped[float | None] = mapped_column(Float)
    rb: Mapped[float | None] = mapped_column(Float)
    rb_lo: Mapped[float | None] = mapped_column(Float)
    rb_hi: Mapped[float | None] = mapped_column(Float)
    p_mw: Mapped[float | None] = mapped_column(Float)
    p_holm: Mapped[float | None] = mapped_column(Float)
    p_bh: Mapped[float | None] = mapped_column(Float)
    p_holm_family: Mapped[float | None] = mapped_column(Float)
    p_bh_family: Mapped[float | None] = mapped_column(Float)


class ScaleCorrelation(Base):
    __tablename__ = "scale_correlations"
    __table_args__ = (UniqueConstraint("run_id", "a", "b", name="uq_scale_correlations"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    a: Mapped[str] = mapped_column(String(64))
    b: Mapped[str] = mapped_column(String(64))
    rho: Mapped[float | None] = mapped_column(Float)
    n: Mapped[int] = mapped_column(Integer)
