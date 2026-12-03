# The 2019 thesis analysis (tesi.R chapter 1 and stepwise.R) in base R, on the synthetic data.
#   Rscript run_all.R <input dir> <output dir>
# Inputs: people.csv, features.csv, catalogue.csv and folds.csv, written by
# tools/r_tidy_inputs.py. Outputs: one JSON file per result, which tools/r_tidy_compare.py
# checks against the Python results in data/results/. Read the steps in R/ in number order.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript run_all.R <input dir> <output dir>")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
for (part in c("json.R", "01_read.R", "02_chapter1.R", "03_split_columns.R", "04_stepwise.R",
               "05_thesis_model.R", "06_flaws.R")) {
  source(file.path(here, "R", part))
}
input_dir <- args[1]
out_dir <- args[2]
out <- function(name) file.path(out_dir, name)

# 1. The data: labelled people in S-ID order, M = 1.
data <- read_inputs(input_dir)

# 2. Chapter 1: the three variables analysed by hand, then the "then" rule for every feature.
write_json(chapter1(data), out("chapter1.json"))
write_json(columns_of(then_tests(data)), out("group_tests.json"))

# 3. The 2019 split and the candidate columns.
split <- split_2019(length(data$y))
write_json(list(test_pids = arr(data$pid[split$idx]), positions = arr(split$idx)),
           out("split.json"))
frame <- data.frame(y = data$y, data$x, row.names = data$pid, check.names = FALSE)
columns <- candidate_columns(data$x, !split$test)
train <- frame[!split$test, c("y", columns$kept)]
test <- frame[split$test, c("y", columns$kept)]
metrics <- c(columns$counts, list("data.train_rows" = nrow(train), "data.test_rows" = nrow(test)))

# 4. step() from the null model and from the script's hand-built five-term model.
null_path <- step_path(train, character(), columns$kept)
script_start <- unname(data$legacy[SCRIPT_START])
script_path <- step_path(train, script_start, columns$kept, na_action = "na.exclude")
write_json(columns_of(rbind(cbind(path = "null", null_path$trace),
                            cbind(path = "script", script_path$trace))), out("stepwise.json"))
metrics <- c(metrics, path_metrics("step_null", null_path),
             path_metrics("step_script", script_path))

# 5. The thesis's eight-term model, refitted and scored on the test rows.
thesis_terms <- unname(data$legacy[THESIS_TERMS])
model <- thesis_model(train, test, thesis_terms)
write_json(columns_of(model$coefficients), out("coefficients.json"))
write_json(columns_of(model$thresholds), out("thresholds.json"))
metrics <- c(metrics, model$metrics)

# 6. What the 2019 model got wrong, measured.
metrics <- c(metrics, flaw_metrics(model, train, test, thesis_terms, data$folds))
write_json(metrics, out("metrics.json"))
cat("tidy R results written to", out_dir, "\n")
