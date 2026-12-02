# Step 5: the thesis's eight-term model (Fig. 3.1; fit_step22 in stepwise.R l.247-257),
# refitted directly on the training rows, then scored on the test rows as stepwise.R did:
# plogis(predict(fit, newdata = X.test)) gives NA for a row with a missing value in a term, and
# table() leaves that row out. A row is called M when its probability is above the threshold.
# Thresholds: 0.5, the 0.42 the thesis chose, the grid 0.01-0.99, the 2019 search grid
# seq(0.4, 0.43, by = 0.001) (written as (400:430) / 1000, the same values without the float
# noise of seq()), and 0.001-0.999 to show how far tuning on the test set can go.

GRID <- (1:99) / 100
GRID_2019 <- (400:430) / 1000
FINE_GRID <- (1:999) / 1000
CUTS <- c(0.5, 0.42)

fit_terms <- function(frame, terms) {
  warnings <- character()
  fit <- withCallingHandlers(
    glm(reformulate(terms, response = "y"), family = binomial, data = frame,
        na.action = "na.exclude"),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  fit$captured_warnings <- warnings
  fit
}

predict_probability <- function(fit, frame) plogis(predict(fit, newdata = frame))

confusion <- function(y, p, threshold) {
  scored <- !is.na(p)
  truth <- y[scored] == 1
  guess <- p[scored] > threshold
  c(tp = sum(truth & guess), fp = sum(!truth & guess), tn = sum(!truth & !guess),
    fn = sum(truth & !guess))
}

accuracy <- function(cells) if (sum(cells)) (cells[["tp"]] + cells[["tn"]]) / sum(cells) else NA

# The lowest and highest threshold that reach the best accuracy on a grid, and that accuracy.
tuned <- function(y, p, grid) {
  scores <- vapply(grid, function(t) accuracy(confusion(y, p, t)), 0)
  best <- max(scores)
  winners <- grid[abs(scores - best) <= 1e-12]
  c(low = min(winners), high = max(winners), accuracy = best,
    has_042 = as.numeric(any(abs(winners - CUTS[2]) <= 1e-9)))
}

cut_metrics <- function(prefix, y, p) {
  out <- list()
  for (threshold in CUTS) {
    cells <- confusion(y, p, threshold)
    out[[sprintf("%s.accuracy_at_%s", prefix, threshold)]] <- accuracy(cells)
    for (cell in names(cells)) {
      out[[sprintf("%s.%s_at_%s", prefix, cell, threshold)]] <- cells[[cell]]
    }
  }
  range_2019 <- tuned(y, p, GRID_2019)
  out[[paste0(prefix, ".tuned_2019_low")]] <- range_2019[["low"]]
  out[[paste0(prefix, ".tuned_2019_high")]] <- range_2019[["high"]]
  out[[paste0(prefix, ".tuned_2019_accuracy")]] <- range_2019[["accuracy"]]
  out[[paste0(prefix, ".tuned_2019_has_042")]] <- range_2019[["has_042"]]
  out
}

coefficient_table <- function(fit) {
  estimate <- coef(fit)
  table <- summary(fit)$coefficients  # aliased terms have no row here: NA below
  data.frame(feature_key = names(estimate), estimate = unname(estimate),
             std_error = unname(table[names(estimate), 2]),
             stat = unname(table[names(estimate), 3]),
             p_value = unname(table[names(estimate), 4]))
}

threshold_table <- function(y, p) {
  cells <- t(vapply(GRID, function(t) confusion(y, p, t), c(tp = 0, fp = 0, tn = 0, fn = 0)))
  data.frame(threshold = GRID, cells)
}

thesis_model <- function(train, test, terms) {
  fit <- fit_terms(train, terms)
  p <- predict_probability(fit, test)
  y <- test$y
  scored <- !is.na(p)
  fine <- tuned(y, p, FINE_GRID)
  metrics <- c(
    list("model.aic" = fit$aic, "model.deviance" = fit$deviance, "model.n_used" = nobs(fit),
         "test.always_f_accuracy" = mean(y[scored] == 0)),
    cut_metrics("test", y, p),
    list("test.tuned_threshold_low" = fine[["low"]], "test.tuned_threshold_high" = fine[["high"]],
         "test.tuned_accuracy" = fine[["accuracy"]])
  )
  list(fit = fit, probability = p, metrics = metrics,
       coefficients = coefficient_table(fit), thresholds = threshold_table(y, p))
}
