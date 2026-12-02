"""One `nested_cv` results record: a model on a feature set over the study population.

Tables: metrics (per fold, per repetition, overall), predictions (every repetition's
out-of-fold probability), thresholds (counts summed over repetitions), calibration,
importance, coefficients (final refit) and, on the `all` set, permutation.
"""

from __future__ import annotations

import lightgbm
import pandas as pd
import sklearn

from fbgc_ml.cv.nested import nested_cv
from fbgc_ml.cv.seeds import SEED_BASE
from fbgc_ml.evaluation.metrics import binary_metrics
from fbgc_ml.explain.importance import importance_table
from fbgc_ml.models.registry import model_spec
from fbgc_ml.models.spec import ModelSpec
from fbgc_ml.modern.feature_sets import FeatureSet
from fbgc_ml.modern.final_refit import final_refit
from fbgc_ml.modern.fold_tables import fold_metric_rows, metric_rows, out_of_fold, predictions_table
from fbgc_ml.modern.permutation_run import PERMUTED_MODELS, STATISTICS, permutation_test
from fbgc_ml.modern.population import RULE, Population
from fbgc_ml.modern.profiles import Profile
from fbgc_ml.modern.repeat_tables import summary_tables
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_ml.results.identity import fingerprint

KIND = "nested_cv"


def run_params(spec: ModelSpec, features: FeatureSet, profile: Profile) -> dict[str, object]:
    permuted = features.name == "all" and spec.name in PERMUTED_MODELS
    return {
        "model": spec.name,
        "feature_set": features.name,
        "families": features.families,
        "n_features": len(features.keys),
        "grid": [dict(point) for point in spec.grid],
        "profile": profile.name,
        "repetitions": profile.repetitions,
        "outer_folds": profile.outer_folds,
        "inner_folds": profile.inner_folds,
        "permutations": profile.permutations if permuted else 0,
        "threshold_objective": "balanced_accuracy",
        "class_weight": "balanced" if spec.balanced else "none",
        "population": RULE,
        "seed_base": SEED_BASE,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def nested_run(
    population: Population,
    features: FeatureSet,
    model: str,
    profile: Profile,
    jobs: int,
    commit: str,
) -> RunResults:
    spec = model_spec(model, profile.grid_points, profile.max_step_columns)
    x, y = population.features[features.keys], population.y
    folds = nested_cv(
        spec, x, y, range(profile.repetitions), profile.outer_folds, profile.inner_folds, jobs
    )
    oof = out_of_fold(folds, y, population.features.index)
    tables = summary_tables(oof)
    extra = {**population.metrics(), "features.n": float(len(features.keys))}
    params = run_params(spec, features, profile)
    if params["permutations"]:
        first = oof[oof["repeat"] == 0]
        values = binary_metrics(
            first["y"].to_numpy(), first["probability"].to_numpy(), first["predicted"].to_numpy()
        )
        observed = {name: values[name] for name in STATISTICS}
        shape = (profile.permutations, profile.outer_folds, profile.inner_folds)
        tables["permutation"], permuted = permutation_test(spec, x, y, observed, shape, jobs)
        extra.update(permuted)
    coefficients, final = final_refit(spec, x, y)
    extra.update(final)
    if coefficients is not None:
        tables["coefficients"] = coefficients
    tables["metrics"] = pd.concat(
        [fold_metric_rows(folds, oof), tables["metrics"], metric_rows(extra, None, None)],
        ignore_index=True,
    )
    tables["predictions"] = predictions_table(oof)
    explanations = [r.explanation for r in folds if r.explanation is not None]
    tables["importance"] = importance_table(explanations, features.keys)
    run = new_run(
        era="2026",
        kind=KIND,
        model_type=spec.name,
        source=population.source,
        params=params,
        data_hash=fingerprint(x.assign(y=y)),
        seed=SEED_BASE,
        commit=commit,
        cv_scheme=profile.scheme(),
    )
    return RunResults(run, tables)
