"""Seeds for every random step of the 2026 model, derived from one base (2026) and a tag.

`seed(tag, *ints)` = the first 32-bit word of `SeedSequence([2026, crc32(tag), *ints])`, which
extends 2a's `[2026, crc32(key)]`. Tags: outer split ("outer", r), inner split ("inner", r, k),
model ("model", r, k), permutation ("perm", b), bootstrap ("boot", b), final refit ("final",).
"""

from __future__ import annotations

import zlib

import numpy as np

SEED_BASE = 2026


def seed(tag: str, *ints: int) -> int:
    sequence = np.random.SeedSequence([SEED_BASE, zlib.crc32(tag.encode("utf-8")), *ints])
    return int(sequence.generate_state(1)[0])
