"""Leak guard: committed results (data/results/) may hold data files, never a private P-ID."""

import importlib.util
import io
from pathlib import Path

import pandas as pd

GUARD_PATH = Path(__file__).resolve().parents[1] / "leak_guard.py"
_spec = importlib.util.spec_from_file_location("leak_guard_results_under_test", GUARD_PATH)
assert _spec is not None and _spec.loader is not None
leak_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leak_guard)

PID = "P" + "007"
RUN = "data/results/2026-replication-synthetic-0a1b2c3d"


def parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def check(rel: str, data: bytes) -> list[str]:
    return leak_guard.check_file(rel, data, set(), set(), True)


def test_synthetic_results_pass() -> None:
    data = parquet_bytes(pd.DataFrame({"pid": ["S001"], "probability": [0.4]}))
    assert check(f"{RUN}/predictions.parquet", data) == []
    assert check(f"{RUN}/run.json", b'{"source": "synthetic"}') == []


def test_a_pid_in_committed_results_is_refused() -> None:
    data = parquet_bytes(pd.DataFrame({"pid": [PID], "probability": [0.4]}))
    problems = check(f"{RUN}/predictions.parquet", data)
    assert problems == [f"{RUN}/predictions.parquet: contains a participant id (P-ID)"]
    assert check(f"{RUN}/split_2019.csv", f"pid\n{PID}\n".encode()) != []


def test_data_files_elsewhere_are_still_refused() -> None:
    data = parquet_bytes(pd.DataFrame({"x": [1.0]}))
    problems = check("ml/results/metrics.parquet", data)
    assert problems == [
        "ml/results/metrics.parquet: data files are only allowed in data/synthetic/ and "
        "data/results/"
    ]
