"""R's default uniform generator: `set.seed()` and Mersenne-Twister `unif_rand()`.

A port of R's src/main/RNG.c (R 4.6.2): `RNG_Init` scrambles the seed with the congruential
generator 69069 * seed + 1 (50 warm-up draws, then one draw per seed word), `FixupSeeds` sets
`mti = 624`, `MT_genrand` is Matsumoto and Nishimura's generator with R's tempering, and
`fixup` keeps every value strictly inside (0, 1). Integers are 32-bit unsigned, as in C.
"""

from __future__ import annotations

N = 624
M = 397
MATRIX_A = 0x9908B0DF
UPPER_MASK = 0x80000000
LOWER_MASK = 0x7FFFFFFF
WORD = 0xFFFFFFFF
SCRAMBLE_ROUNDS = 50
I2_32M1 = 2.328306437080797e-10  # 1 / (2^32 - 1), RNG.c
TO_UNIT = 2.3283064365386963e-10  # 2^-32, MT_genrand


def congruential(seed: int) -> int:
    return (69069 * seed + 1) & WORD


def fixup(value: float) -> float:
    """RNG.c `fixup`: never return 0 or 1."""
    if value <= 0.0:
        return 0.5 * I2_32M1
    if 1.0 - value <= 0.0:
        return 1.0 - 0.5 * I2_32M1
    return value


class RRandom:
    """The state of R's Mersenne-Twister after `set.seed(seed)`."""

    def __init__(self, seed: int) -> None:
        scrambled = seed & WORD  # (Int32) seed in do_setseed: negative seeds wrap
        for _ in range(SCRAMBLE_ROUNDS):
            scrambled = congruential(scrambled)
        words = []
        for _ in range(N + 1):  # i_seed[0] is mti, then the 624 state words
            scrambled = congruential(scrambled)
            words.append(scrambled)
        self._mt = words[1:]
        self._mti = N  # FixupSeeds(kind, initial = 1)
        if not any(self._mt):
            raise ValueError("an all-zero Mersenne-Twister state cannot be seeded")

    def _twist(self) -> None:
        mt = self._mt
        for kk in range(N):
            y = (mt[kk] & UPPER_MASK) | (mt[(kk + 1) % N] & LOWER_MASK)
            mt[kk] = mt[(kk + M) % N] ^ (y >> 1) ^ (MATRIX_A if y & 1 else 0)
        self._mti = 0

    def genrand(self) -> float:
        """One MT_genrand() value in [0, 1)."""
        if self._mti >= N:
            self._twist()
        y = self._mt[self._mti]
        self._mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y * TO_UNIT

    def unif_rand(self) -> float:
        return fixup(self.genrand())

    def runif(self, n: int) -> list[float]:
        return [self.unif_rand() for _ in range(n)]
