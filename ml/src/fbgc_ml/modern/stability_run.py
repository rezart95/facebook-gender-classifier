"""`stability` results records: bootstrap-stepwise selection frequencies.

- era 2026: the study population on the `all` set (synthetic and private);
- era 2019: the 2019 table's training rows under the thesis split (private only), with the
  2019 column names, the strongest form of "the thesis model was one draw".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.cv.seeds import SEED_BASE
from fbgc_ml.data.legacy_2019 import Legacy2019
from fbgc_ml.modern.feature_sets import feature_set
from fbgc_ml.modern.population import RULE, Population
from fbgc_ml.modern.profiles import Profile
from fbgc_ml.replication.design import numeric_columns, r_split
from fbgc_ml.replication.model_run import metric_frame
from fbgc_ml.replication.thesis import THESIS_TERMS
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_ml.results.identity import fingerprint
from fbgc_ml.rsample.sample import SampleKind
from fbgc_ml.stability.bootstrap import bootstrap_selections
from fbgc_ml.stability.frequencies import frequency_table, stability_metrics

KIND = "stability"
MODEL_TYPE = "bootstrap_stepwise"


@dataclass(frozen=True)
class StabilityContext:
    profile: Profile
    jobs: int
    commit: str
    population: str  # the population rule, as text


def stability_record(
    era: str,
    source: str,
    x: pd.DataFrame,
    y: np.ndarray,
    thesis: dict[str, str],
    run: StabilityContext,
) -> RunResults:
    profile = run.profile
    full, selections = bootstrap_selections(
        x, y, profile.bootstraps, profile.max_step_columns, run.jobs
    )
    params: dict[str, object] = {
        "bootstraps": profile.bootstraps,
        "profile": profile.name,
        "max_columns": profile.max_step_columns,
        "imputation": "median of each resample",
        "start": "null",
        "direction": "both",
        "k": 2,
        "max_steps": 1000,
        "population": run.population,
        "seed_base": SEED_BASE,
    }
    record = new_run(
        era=era,
        kind=KIND,
        model_type=MODEL_TYPE,
        source=source,
        params=params,
        data_hash=fingerprint(x.assign(y=y)),
        seed=SEED_BASE,
        commit=run.commit,
        cv_scheme=f"bootstrap x {profile.bootstraps}, step() from null",
    )
    metrics = metric_frame(stability_metrics(full, selections, thesis))
    importance = frequency_table(selections, [str(c) for c in x.columns])
    return RunResults(record, {"metrics": metrics, "importance": importance})


def stability_2026(population: Population, profile: Profile, jobs: int, commit: str) -> RunResults:
    keys = feature_set("all", population.catalogue, population.features.columns).keys
    mapping = population.catalogue.legacy_to_key()
    thesis = {term: mapping.get(term, "") for term in THESIS_TERMS}
    run = StabilityContext(profile, jobs, commit, RULE)
    x = population.features[keys]
    return stability_record("2026", population.source, x, population.y, thesis, run)


def population_2019(kind: SampleKind) -> str:
    """The 2019 run's population text; it names the split, so runs.yaml can pin the split."""
    return f"the 2019 table's training rows (set.seed(50), {kind})"


def stability_2019(
    legacy: Legacy2019, kind: SampleKind, profile: Profile, jobs: int, commit: str
) -> RunResults:
    split = r_split(len(legacy.table), kind)
    x = legacy.table.loc[split.train, numeric_columns(legacy.table)].reset_index(drop=True)
    y = legacy.label[split.train].to_numpy().astype(np.int64)
    run = StabilityContext(profile, jobs, commit, population_2019(kind))
    return stability_record("2019", "private", x, y, {t: t for t in THESIS_TERMS}, run)
