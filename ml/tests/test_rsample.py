"""R's Mersenne-Twister and sample(), checked value for value against R 4.6.2."""

import json
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from fbgc_ml.rsample.mersenne import RRandom, fixup
from fbgc_ml.rsample.sample import SampleKind, r_sample, rbits, sample_without_replacement

R_FIXTURES = Path(__file__).parent / "data" / "r"


def read(name: str) -> dict:
    return json.loads((R_FIXTURES / name).read_text(encoding="utf-8"))


def test_runif_streams_match_r_exactly() -> None:
    fixture = read("runif.json")
    for stream in fixture["streams"]:
        assert RRandom(stream["seed"]).runif(20) == stream["values"], stream["seed"]


def test_a_long_stream_crosses_two_regenerations_of_the_state() -> None:
    assert RRandom(50).runif(1300) == read("runif.json")["seed50_long"]


def test_sample_matches_r_for_both_kinds() -> None:
    for case in read("sample.json")["cases"]:
        drawn = r_sample(case["n"], case["size"], case["seed"], SampleKind(case["kind"].lower()))
        assert drawn == case["values"], (case["kind"], case["seed"], case["n"], case["size"])


def test_fixup_keeps_values_inside_the_unit_interval() -> None:
    assert 0.0 < fixup(0.0) < 1e-9
    assert 1.0 - 1e-9 < fixup(1.0) < 1.0
    assert fixup(0.25) == 0.25


@given(st.integers(min_value=-(2**31), max_value=2**31 - 1))
def test_uniform_values_stay_strictly_inside_zero_and_one(seed: int) -> None:
    assert all(0.0 < value < 1.0 for value in RRandom(seed).runif(5))


@given(st.integers(min_value=1, max_value=60), st.integers(min_value=0, max_value=2**31 - 1))
def test_rbits_stays_below_two_to_the_bits(bits: int, seed: int) -> None:
    assert 0 <= rbits(RRandom(seed), bits) < 2**bits


@given(
    st.integers(min_value=1, max_value=5000),
    st.data(),
    st.sampled_from(list(SampleKind)),
)
def test_samples_are_distinct_positions_inside_the_population(
    n: int, data: st.DataObject, kind: SampleKind
) -> None:
    size = data.draw(st.integers(min_value=0, max_value=min(n, 80)))
    seed = data.draw(st.integers(min_value=0, max_value=2**31 - 1))
    drawn = sample_without_replacement(RRandom(seed), n, size, kind)
    assert len(drawn) == size == len(set(drawn))
    assert all(1 <= value <= n for value in drawn)
