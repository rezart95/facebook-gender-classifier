"""A stability results record: metrics and selection frequencies, a valid run id."""

import numpy as np
import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.modern.population import Population
from fbgc_ml.modern.profiles import Profile
from fbgc_ml.modern.stability_run import (
    StabilityContext,
    stability_2019,
    stability_2026,
    stability_record,
)
from fbgc_ml.replication.thesis import THESIS_TERMS
from fbgc_ml.rsample.sample import SampleKind

TINY = Profile("smoke", 1, 3, 3, 2, 3, 4, None)


def test_a_stability_record_is_a_valid_results_record(planted) -> None:
    x, y = planted
    x = x.set_axis([f"S{i:03d}" for i in range(1, len(x) + 1)])
    population = Population(x, y, 0, "synthetic", default_catalogue())
    context = StabilityContext(TINY, 1, "c", "toy")
    results = stability_record("2026", population.source, x, y, {"t": "f_0"}, context)
    assert results.run_id.startswith("2026-stability-synthetic-")
    assert set(results.tables) == {"metrics", "importance"}
    assert results.run["params"]["bootstraps"] == 4
    metrics = results.tables["metrics"].set_index("metric")["value"]
    assert metrics["bootstrap.count"] == 4.0
    assert metrics["thesis_term.t"] == pytest.approx(1.0)
    assert len(results.tables["importance"]) == 2 * x.shape[1]
    assert np.isfinite(metrics["size.mean"])


def test_the_2019_record_keeps_the_2019_names(legacy_bundle) -> None:
    legacy = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    profile = Profile("smoke", 1, 3, 3, 2, 3, 2, 12)
    results = stability_2019(legacy, SampleKind.REJECTION, profile, 1, "c")
    assert results.run_id.startswith("2019-stability-private-")
    metrics = results.tables["metrics"].set_index("metric")["value"]
    assert metrics["full.candidates"] == 12.0 and metrics["bootstrap.count"] == 2.0
    assert all(f"thesis_term.{term}" in metrics.index for term in THESIS_TERMS)
    keys = set(results.tables["importance"]["feature_key"])
    assert "msg_MFprops.femmine" in keys and "training rows" in results.run["params"]["population"]


def test_the_2026_record_maps_thesis_terms_through_the_catalogue() -> None:
    catalogue = default_catalogue()
    mapping = catalogue.legacy_to_key()
    mapped = [t for t in THESIS_TERMS if t in mapping]
    keys = catalogue.keys()[:6]
    rng = np.random.default_rng(5)
    y = np.zeros(80, dtype=np.int64)
    y[:20] = 1
    x = pd.DataFrame(rng.normal(size=(80, len(keys))), columns=keys)
    x[keys[0]] += 2.0 * y
    x = x.set_axis([f"S{i:03d}" for i in range(1, 81)])
    population = Population(x, y, 0, "synthetic", catalogue)
    results = stability_2026(population, TINY, 1, "c")
    assert results.run_id.startswith("2026-stability-synthetic-")
    metrics = results.tables["metrics"].set_index("metric")["value"]
    assert all(f"thesis_term.{term}" in metrics.index for term in THESIS_TERMS)
    unmapped = [t for t in THESIS_TERMS if t not in mapped]
    assert all(metrics[f"thesis_term.{t}"] == 0.0 for t in unmapped)
    assert set(results.tables["importance"]["feature_key"]) == set(keys)
