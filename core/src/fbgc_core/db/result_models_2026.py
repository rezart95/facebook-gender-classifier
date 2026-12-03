"""Results of the 2026 model (part 2b, rev_0003): calibration bins, importances, permutations.

Written only by `fbgc ml publish`, one transaction per run. Importances are aggregates over
people (SHAP, coefficients, selection frequencies); no table here holds a per-person value.
"""

from __future__ import annotations

from sqlalchemy import Float, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from fbgc_core.db.base import Base
from fbgc_core.db.result_models import run_fk


class CalibrationBin(Base):
    __tablename__ = "calibration_bins"
    __table_args__ = (UniqueConstraint("run_id", "bin", name="uq_calibration_bins"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    bin: Mapped[int] = mapped_column(Integer)
    mean_predicted: Mapped[float] = mapped_column(Float)
    observed: Mapped[float] = mapped_column(Float)
    n: Mapped[int] = mapped_column(Integer)


class FeatureImportance(Base):
    __tablename__ = "feature_importance"
    __table_args__ = (
        UniqueConstraint("run_id", "feature_key", "measure", name="uq_feature_importance"),
        Index("ix_feature_importance_feature_key", "feature_key"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    feature_key: Mapped[str] = mapped_column(String(64))
    measure: Mapped[str] = mapped_column(String(32))
    value: Mapped[float | None] = mapped_column(Float)
    lo: Mapped[float | None] = mapped_column(Float)
    hi: Mapped[float | None] = mapped_column(Float)


class PermutationScore(Base):
    __tablename__ = "permutation_scores"
    __table_args__ = (
        UniqueConstraint("run_id", "permutation", "metric", name="uq_permutation_scores"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = run_fk()
    permutation: Mapped[int] = mapped_column(Integer)
    metric: Mapped[str] = mapped_column(String(64))
    value: Mapped[float | None] = mapped_column(Float)
