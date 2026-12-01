# Writes the R reference fixtures of fbgc_ml (ml/tests/data/r/*.json).
# Run through tools/r_fixtures.sh, in a pinned rocker/r-ver container:
#   Rscript make_fixtures.R <input dir with the exported CSVs> <output dir>
# Inputs are public only: base-R datasets and slices of data/synthetic.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript make_fixtures.R <input dir> <output dir>")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
for (part in c("json.R", "fixtures_rng.R", "fixtures_glm.R", "fixtures_step.R",
               "fixtures_stats.R")) {
  source(file.path(here, part))
}

input_dir <- args[1]
out_dir <- args[2]
model_slice <- read.csv(file.path(input_dir, "model_slice.csv"))
stats_slice <- read.csv(file.path(input_dir, "stats_slice.csv"))

write_rng_fixtures(out_dir)
write_glm_fixtures(model_slice, out_dir)
write_step_fixtures(model_slice, out_dir)
write_stats_fixtures(stats_slice, out_dir)
write_json(list(r_version = R.version.string, rng = arr(RNGkind())),
           file.path(out_dir, "session.json"))
cat("fixtures written to", out_dir, "\n")
