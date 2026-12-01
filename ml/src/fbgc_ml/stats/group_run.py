"""The group-tests run on an analysis frame: M vs F per feature, scale correlations, chapter 1.

One results record (era 2026, kind group_tests): `group_tests` (every feature), `correlations`
(the survey scales, pairwise complete), `metrics` (the chapter-1 statistics on the 2026 keys,
with the §1.1 reference range and the confidence interval for the mean).
"""

from __future__ import annotations

from fbgc_ml.data.analysis import AnalysisData
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_ml.results.identity import fingerprint
from fbgc_ml.stats.correlations import spearman_pairs
from fbgc_ml.stats.effects import BOOTSTRAP_SEED, RESAMPLES
from fbgc_ml.stats.group_tests import ALPHA, group_tests
from fbgc_ml.stats.hand_tests import HAND_VARIABLES, hand_metric_frame


def group_run(data: AnalysisData, commit: str, resamples: int = RESAMPLES) -> RunResults:
    label = data.label()
    labelled = label.notna()
    features = data.features[labelled.to_numpy()]
    y = label[labelled]
    families = {spec.key: spec.family for spec in data.catalogue.features}
    survey = [key for key in data.catalogue.keys(origin="survey") if key in features.columns]
    hand = {s: features[key] for s, (_, key, _) in HAND_VARIABLES.items() if key in features}
    params: dict[str, object] = {
        "alpha": ALPHA,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "interval": "percentile 95%",
        "correlation": "spearman, pairwise complete",
    }
    run = new_run(
        era="2026",
        kind="group_tests",
        model_type="group_tests",
        source=data.source,
        params=params,
        data_hash=fingerprint(features.assign(y=y)),
        seed=BOOTSTRAP_SEED,
        commit=commit,
    )
    tables = {
        "group_tests": group_tests(features, y, families, resamples),
        "correlations": spearman_pairs(features[survey]),
        "metrics": hand_metric_frame(hand, y),
    }
    return RunResults(run, tables)
