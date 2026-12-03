"""The part of the snapshot the compute workers receive (pickled once per worker start).

The frame holds exactly the catalogue's feature keys plus the label `y`: no ids, codes, names or
other columns ever reach a worker.
"""

from __future__ import annotations

from fbgc_api.compute.data import LABEL, ComputeData
from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.model import Snapshot
from fbgc_api.snapshot.predictions import SnapshotPredictions


def compute_data(snapshot: Snapshot) -> ComputeData:
    frame = snapshot.data.frame()
    expected = [*snapshot.data.catalogue.keys(), LABEL]
    if list(frame.columns) != expected:
        extra = len(set(frame.columns) - set(expected))
        raise SnapshotError(
            f"the compute frame is not the catalogue keys plus {LABEL} ({extra} other columns)"
        )
    source = SnapshotPredictions(snapshot.runs)
    runs = source.runs_with_predictions()
    people = snapshot.data.participants.set_index("pid")
    return ComputeData(
        frame=frame,
        split=people["split_2019"],
        predictions={run_id: source.predictions(run_id) for run_id in runs},
        evaluations={run_id: source.evaluation(run_id) for run_id in runs},
    )
