# Step 6: what the 2019 model got wrong, measured on the thesis model of step 5.
# - Near-separation: the largest |estimate| / SE, |estimate| and SE; the share of training rows
#   fitted below 1e-6 or above 1 - 1e-6; glm()'s own warnings.
# - The threshold leak: 0.42 was chosen on the test set. Here a threshold is chosen by 10-fold
#   cross-validation on the training rows (the eight terms refitted per fold) and scored once
#   on the test rows. The folds come from folds.csv: the Python port draws them with numpy's
#   generator (seed 2026), which this script does not reimplement.
# - The test set: how many rows, how many M, how many got a prediction.
# - Odds ratios exp(beta), and exp(0.01 beta) for one percentage point of a proportion. The
#   thesis printed them as "hazard ratios"; a logistic model has no hazards.

EXTREME <- 1e-6
ZERO_ONE <- "glm.fit: fitted probabilities numerically 0 or 1 occurred"

separation_metrics <- function(fit) {
  table <- summary(fit)$coefficients
  fitted_used <- fit$fitted.values  # the rows used in the fit, not padded by na.exclude
  list("separation.max_abs_z" = max(abs(table[, 1]) / table[, 2]),
       "separation.max_abs_estimate" = max(abs(table[, 1])),
       "separation.max_std_error" = max(table[, 2]),
       "separation.share_fitted_extreme" =
         mean(fitted_used < EXTREME | fitted_used > 1 - EXTREME),
       "glm.converged" = as.numeric(fit$converged),
       "glm.iterations" = fit$iter,
       "glm.warning_fitted_zero_one" = as.numeric(ZERO_ONE %in% fit$captured_warnings),
       "glm.aliased_terms" = sum(is.na(coef(fit))))
}

odds_ratios <- function(fit) {
  beta <- coef(fit)[-1]
  beta <- beta[!is.na(beta)]
  out <- list()
  for (name in names(beta)) {
    out[[paste0("or.", name)]] <- exp(beta[[name]])
    out[[paste0("or01.", name)]] <- exp(0.01 * beta[[name]])
  }
  out
}

# The accuracy-maximising threshold on 0.01-0.99; ties go to the one nearest 0.5, then to the
# smaller one (0.42 before 0.58).
choose_threshold <- function(y, p) {
  scores <- vapply(GRID, function(t) accuracy(confusion(y, p, t)), 0)
  best <- order(-scores, round(abs(GRID - 0.5), 6), GRID)[1]
  list(threshold = GRID[best], accuracy = scores[best])
}

cv_metrics <- function(train, test, terms, folds, test_probability) {
  oof <- rep(NA_real_, nrow(train))
  for (fold in sort(unique(folds))) {
    held <- folds == fold
    oof[held] <- predict_probability(fit_terms(train[!held, ], terms), train[held, ])
  }
  chosen <- choose_threshold(train$y, oof)
  list("cv.threshold" = chosen$threshold, "cv.oof_accuracy" = chosen$accuracy,
       "cv.test_accuracy" = accuracy(confusion(test$y, test_probability, chosen$threshold)))
}

balance_metrics <- function(y, p) {
  scored <- !is.na(p)
  list("test.n" = length(y), "test.n_m" = sum(y == 1), "test.n_scored" = sum(scored),
       "test.n_m_scored" = sum(y == 1 & scored), "test.n_f_scored" = sum(y == 0 & scored))
}

flaw_metrics <- function(model, train, test, terms, folds_by_pid) {
  folds <- unname(folds_by_pid[rownames(train)])
  if (anyNA(folds)) stop("folds.csv does not cover every training row")
  c(separation_metrics(model$fit), odds_ratios(model$fit),
    balance_metrics(test$y, model$probability),
    cv_metrics(train, test, terms, folds, model$probability))
}
