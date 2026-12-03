# Step 4: step(direction = "both", k = 2) as stepwise.R ran it twice: from the null model
# (l.166-171) and from the five-term model built by hand (l.174-204, na.action = "na.exclude").
# With missing values, step() stops with "number of rows in use has changed: remove missing
# values?" as soon as a term with missing values would enter. The error is caught; the move R
# tried is recomputed with drop1()/add1() exactly as step() chooses it, and recorded as an
# "error" row. step()'s keep argument collects every accepted model on the way.

ROWS_CHANGED <- "number of rows in use has changed: remove missing values?"

terms_of <- function(fit) attr(terms(fit), "term.labels")

trace_row <- function(step, action, term, aic) {
  data.frame(step = as.integer(step), action = action, feature_key = term, aic = aic)
}

# The row step() would take next: drop1() rows (a zero-df drop is taken at once), then add1()
# rows, zero-df rows removed, ordered by AIC with order()'s stable ties; NULL for <none>.
next_move <- function(fit, scope_terms) {
  in_model <- terms_of(fit)
  aod <- NULL
  if (length(in_model)) {
    aod <- drop1(fit, k = 2)
    aod$action <- c("none", rep("-", length(in_model)))
    zero_df <- which(!is.na(aod$Df) & aod$Df == 0)
    if (length(zero_df)) {
      last <- zero_df[length(zero_df)]
      return(list(action = "-", term = rownames(aod)[last], aic = aod$AIC[last]))
    }
  }
  to_add <- setdiff(scope_terms, in_model)
  if (length(to_add)) {
    adds <- suppressWarnings(add1(fit, to_add, k = 2))
    adds$action <- c("none", rep("+", length(to_add)))
    aod <- if (is.null(aod)) adds else rbind(aod, adds[-1, , drop = FALSE])
  }
  aod <- aod[is.na(aod$Df) | aod$Df != 0, ]
  best <- order(aod$AIC)[1]
  if (aod$action[best] == "none") return(NULL)
  list(action = aod$action[best], term = rownames(aod)[best], aic = aod$AIC[best])
}

move_row <- function(step, before, after) {
  added <- setdiff(terms_of(after), terms_of(before))
  if (length(added)) return(trace_row(step, "+", added, after$aic))
  trace_row(step, "-", setdiff(terms_of(before), terms_of(after)), after$aic)
}

step_path <- function(train, start_terms, scope_terms, na_action = "na.omit") {
  assign("step_frame", train, envir = globalenv())  # update() inside step() finds it by name
  start <- reformulate(if (length(start_terms)) start_terms else "1", response = "y",
                       env = globalenv())
  scope <- reformulate(scope_terms, response = "y", env = globalenv())
  fit0 <- eval(bquote(glm(.(start), family = binomial, data = step_frame,
                          na.action = .(na_action))), globalenv())
  kept <- list()
  keep <- function(fit, aic) {
    kept[[length(kept) + 1]] <<- fit
    aic
  }
  result <- tryCatch(
    suppressWarnings(step(fit0, scope = scope, direction = "both", trace = 0, keep = keep)),
    error = function(e) e
  )
  trace <- trace_row(0, "start", NA_character_, kept[[1]]$aic)
  for (i in seq_along(kept)[-1]) trace <- rbind(trace, move_row(i - 1, kept[[i - 1]], kept[[i]]))
  last <- kept[[length(kept)]]
  if (inherits(result, "error")) {
    if (conditionMessage(result) != ROWS_CHANGED) stop(result)
    tried <- next_move(last, scope_terms)
    trace <- rbind(trace, trace_row(length(kept), "error", tried$term, tried$aic))
    return(list(trace = trace, model = last, stopped = "rows_changed"))
  }
  if (!setequal(terms_of(result), terms_of(last))) {
    # step() stops when the refitted model's AIC is not lower, and returns that model anyway
    trace <- rbind(trace, move_row(length(kept), last, result))
    return(list(trace = trace, model = result, stopped = "aic_not_improved"))
  }
  list(trace = trace, model = result, stopped = "best")
}

path_metrics <- function(prefix, path) {
  values <- list(path$trace$aic[1], path$model$aic, length(terms_of(path$model)),
                 sum(path$trace$action %in% c("+", "-")),
                 as.numeric(path$stopped == "rows_changed"),
                 as.numeric(path$stopped == "aic_not_improved"))
  names(values) <- paste0(prefix, ".", c("start_aic", "final_aic", "terms", "moves",
                                         "rows_changed_error", "aic_not_improved"))
  values
}
