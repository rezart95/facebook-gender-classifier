"""R's `sample()` without replacement, for both `sample.kind` values.

- "Rounding" (the default before R 3.6.0): an index is `floor(n * unif_rand())`
  (RNG.c `R_unif_index_0`, the Mersenne-Twister cut is INT_MAX).
- "Rejection" (the default since R 3.6.0): draw `ceil(log2(n))` random bits in 16-bit chunks
  (`rbits`) and reject values >= n (RNG.c `R_unif_index`).

Without replacement, random.c `do_sample` keeps a pool 0..n-1, takes `x[j]`, then moves the
last pool entry into slot j. `set.seed(50); sample(1:324, 70)` is `r_sample(324, 70, 50, ...)`.
"""

from __future__ import annotations

import math
from enum import StrEnum

from fbgc_ml.rsample.mersenne import RRandom

INT_MAX = 2**31 - 1
UINT64 = 2**64 - 1


class SampleKind(StrEnum):
    ROUNDING = "rounding"
    REJECTION = "rejection"


def rbits(rng: RRandom, bits: int) -> int:
    """A random integer below 2^bits, built from 16-bit chunks as RNG.c does."""
    value = 0
    for _ in range(0, bits + 1, 16):
        chunk = int(math.floor(rng.unif_rand() * 65536))
        value = (65536 * value + chunk) & UINT64
    return value & ((1 << bits) - 1)


def unif_index(rng: RRandom, n: int, kind: SampleKind) -> int:
    """A uniform index in 0..n-1 (R_unif_index)."""
    if n > INT_MAX:
        raise ValueError("populations above INT_MAX are not supported")
    if kind is SampleKind.ROUNDING:
        return int(math.floor(n * rng.unif_rand()))
    if n <= 0:
        return 0
    bits = math.ceil(math.log2(n))
    while True:
        value = rbits(rng, bits)
        if value < n:
            return value


def sample_without_replacement(rng: RRandom, n: int, size: int, kind: SampleKind) -> list[int]:
    """`sample.int(n, size)`: 1-based positions, drawn from the current state of `rng`."""
    if not 0 <= size <= n:
        raise ValueError("cannot take a sample larger than the population")
    pool = list(range(n))
    remaining = n
    drawn = []
    for _ in range(size):
        j = unif_index(rng, remaining, kind)
        drawn.append(pool[j] + 1)
        remaining -= 1
        pool[j] = pool[remaining]
    return drawn


def r_sample(n: int, size: int, seed: int, kind: SampleKind) -> list[int]:
    """`set.seed(seed, sample.kind = kind); sample(1:n, size)`."""
    return sample_without_replacement(RRandom(seed), n, size, kind)
