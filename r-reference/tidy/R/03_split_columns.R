# Step 3: the 2019 split and the candidate columns.
# Split (stepwise.R l.84-97): set.seed(50); idx = sample(1:nrow, 70); the 70 drawn rows are the
# test set. R >= 3.6.0 samples with sample.kind = "Rejection" (the thesis ran an older R, which
# used "Rounding"; on the synthetic rows the Python port uses "Rejection" too).
# Columns (stepwise.R l.137-153): keep the numeric columns, then drop the columns that take a
# single value on the training rows; unique() counts NA as a value, so an all-NA column is
# constant and a column with one value plus NA is not.

split_2019 <- function(n, seed = 50, size = 70) {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(seed)
  idx <- sample(1:n, size)
  list(idx = idx, test = seq_len(n) %in% idx)
}

candidate_columns <- function(x, train) {
  numeric <- names(x)[vapply(x, is.numeric, TRUE)]
  constant <- numeric[vapply(numeric, function(key) length(unique(x[train, key])) <= 1, TRUE)]
  kept <- setdiff(numeric, constant)
  list(kept = kept,
       counts = list("data.columns" = ncol(x),
                     "data.non_numeric" = ncol(x) - length(numeric),
                     "data.constant_on_training_rows" = length(constant),
                     "data.candidates" = length(kept)))
}
