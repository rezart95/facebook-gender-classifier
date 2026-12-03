"""Run profiles: how much resampling a run does.

- full: private runs (10 x 5 x 5, 100 permutations, 100 bootstraps);
- light: the committed synthetic results (3 repetitions; step() limited to 100 candidates);
- smoke: tests and CI (1 repetition, 3 x 3 folds, 2 grid points, 40 step() candidates).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ProfileName(StrEnum):
    FULL = "full"
    LIGHT = "light"
    SMOKE = "smoke"


@dataclass(frozen=True)
class Profile:
    name: str
    repetitions: int
    outer_folds: int
    inner_folds: int
    grid_points: int | None  # None: the whole grid
    permutations: int
    bootstraps: int
    max_step_columns: int | None  # None: every candidate column

    def scheme(self) -> str:
        return (
            f"repeated stratified nested CV {self.repetitions}x{self.outer_folds}, "
            f"inner {self.inner_folds}; threshold max balanced accuracy on inner OOF"
        )


PROFILES = {
    ProfileName.FULL: Profile("full", 10, 5, 5, None, 100, 100, None),
    ProfileName.LIGHT: Profile("light", 3, 5, 5, None, 20, 20, 100),
    ProfileName.SMOKE: Profile("smoke", 1, 3, 3, 2, 5, 2, 40),
}
