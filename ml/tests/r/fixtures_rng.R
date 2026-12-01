# set.seed + runif streams and sample() under both sampling kinds (RNG.c, random.c).

RUNIF_SEEDS <- c(50L, 1L, 2026L, 0L, -7L, 123456789L)
SAMPLE_SEEDS <- c(50L, 1L, 42L, 2026L)
SAMPLE_CASES <- list(c(324, 70), c(10, 10), c(1000, 5), c(100000, 3), c(367, 70), c(2, 2))

runif_fixture <- function() {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  streams <- lapply(RUNIF_SEEDS, function(seed) {
    set.seed(seed)
    list(seed = seed, values = arr(runif(20)))
  })
  set.seed(50L)
  long <- runif(1300)
  list(streams = streams, seed50_long = arr(long))
}

sample_fixture <- function() {
  cases <- list()
  for (kind in c("Rejection", "Rounding")) {
    for (seed in SAMPLE_SEEDS) {
      for (case in SAMPLE_CASES) {
        suppressWarnings(set.seed(seed, kind = "Mersenne-Twister", sample.kind = kind))
        drawn <- sample(seq_len(case[1]), case[2])
        cases[[length(cases) + 1]] <- list(
          kind = kind, seed = seed, n = as.integer(case[1]), size = as.integer(case[2]),
          values = arr(as.integer(drawn))
        )
      }
    }
  }
  suppressWarnings(RNGkind("Mersenne-Twister", "Inversion", "Rejection"))
  list(cases = cases)
}

write_rng_fixtures <- function(out_dir) {
  write_json(runif_fixture(), file.path(out_dir, "runif.json"))
  write_json(sample_fixture(), file.path(out_dir, "sample.json"))
}
