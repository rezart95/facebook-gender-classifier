"""Compare freshly generated R fixtures with the committed ones (ml/tests/data/r/).

Same file set, same JSON structure and strings, numbers equal to 1e-8 relative or 1e-12 absolute
(another CPU's noise in an ill-conditioned fit passes; the tests' 1e-6 is far wider). Exits 1
naming every changed file and key, and asks for a regeneration commit.

    uv run python tools/r_fixture_drift.py <new fixture dir> [<committed dir>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from r_compare_rules import DRIFT, close

COMMITTED = Path(__file__).resolve().parents[1] / "ml" / "tests" / "data" / "r"
MAX_SHOWN = 5  # differences listed per file


def differences(new: object, old: object, where: str = "") -> list[str]:
    """Paths (like `states[2].aic`) where two parsed JSON values disagree."""
    label = where or "<root>"
    if isinstance(old, dict) and isinstance(new, dict):
        if set(old) != set(new):
            return [f"{label}: keys {sorted(set(old) ^ set(new))} added or removed"]
        return [d for k in old for d in differences(new[k], old[k], f"{where}.{k}".lstrip("."))]
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{label}: length {len(old)} -> {len(new)}"]
        return [
            d
            for i, (a, b) in enumerate(zip(new, old, strict=True))
            for d in differences(a, b, f"{where}[{i}]")
        ]
    numbers = (int, float)
    plain = not isinstance(old, bool) and not isinstance(new, bool)
    if plain and isinstance(old, numbers) and isinstance(new, numbers):
        return [] if close(float(old), float(new), DRIFT) else [f"{label}: {old!r} -> {new!r}"]
    same = old == new and isinstance(old, bool) == isinstance(new, bool)
    return [] if same else [f"{label}: {old!r} -> {new!r}"]


def fixture_files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*.json")}


def drift(new_root: Path, old_root: Path) -> list[str]:
    new_files, old_files = fixture_files(new_root), fixture_files(old_root)
    problems = [f"{name}: missing from the new run" for name in sorted(old_files - new_files)]
    problems += [f"{name}: not committed" for name in sorted(new_files - old_files)]
    for name in sorted(old_files & new_files):
        new = json.loads((new_root / name).read_text(encoding="utf-8"))
        old = json.loads((old_root / name).read_text(encoding="utf-8"))
        found = differences(new, old)
        problems += [f"{name}: {d}" for d in found[:MAX_SHOWN]]
        if len(found) > MAX_SHOWN:
            problems.append(f"{name}: and {len(found) - MAX_SHOWN} more differences")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print("usage: python tools/r_fixture_drift.py <new fixture dir> [<committed dir>]")
        return 2
    old_root = Path(argv[1]) if len(argv) == 2 else COMMITTED
    problems = drift(Path(argv[0]), old_root)
    for problem in problems:
        print(problem)
    if problems:
        print(
            "The R fixtures drifted: regenerate them with `bash tools/r_fixtures.sh` "
            "and commit ml/tests/data/r/."
        )
        return 1
    print(f"no drift: {len(fixture_files(old_root))} fixture files agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
