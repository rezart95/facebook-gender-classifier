# step(direction = "both") on binomial fits (add.R): the accepted models with their AIC, and at
# every accepted state the full drop1 and add1 tables, so missing-value handling is pinned.

aod_table <- function(aod) {
  list(rows = arr(rownames(aod)), df = arr(aod$Df), deviance = arr(aod$Deviance),
       aic = arr(aod$AIC))
}

step_record <- function(start_terms, scope_terms, frame, na_action = "na.omit") {
  assign("fixture_frame", frame, envir = globalenv())
  start <- reformulate(if (length(start_terms)) start_terms else "1", response = "y",
                       env = globalenv())
  scope <- reformulate(scope_terms, response = "y", env = globalenv())
  fit0 <- eval(bquote(glm(.(start), family = binomial, data = fixture_frame,
                          na.action = .(na_action))), globalenv())
  states <- list()
  keep_state <- function(fit, aic) {
    in_model <- attr(terms(fit), "term.labels")
    to_add <- setdiff(scope_terms, in_model)
    drop_table <- if (length(in_model)) aod_table(drop1(fit, k = 2)) else NULL
    add_table <- if (length(to_add)) aod_table(suppressWarnings(add1(fit, to_add, k = 2)))
    states[[length(states) + 1]] <<- list(terms = arr(in_model), aic = aic,
                                          n = as.integer(nobs(fit)),
                                          drop = drop_table, add = add_table)
    aic  # step() collects what keep returns, so it must not be NULL
  }
  run <- capture(step(fit0, scope = scope, direction = "both", trace = 0, keep = keep_state))
  failed <- inherits(run$value, "error")
  used <- unique(c("y", start_terms, scope_terms))
  list(
    start_terms = arr(start_terms), scope = arr(scope_terms), na_action = na_action,
    data = columns_of(frame[, used, drop = FALSE]), states = states,
    error = if (failed) conditionMessage(run$value) else NULL,
    final_terms = if (failed) NULL else arr(attr(terms(run$value), "term.labels")),
    final_aic = if (failed) NULL else extractAIC(run$value)[2],
    anova_steps = if (failed) NULL else arr(as.character(run$value$anova$Step)),
    warnings = arr(run$warnings)
  )
}

step_cases <- function(slice) {
  pool <- setdiff(names(slice), c("y", "near_sep", "separated", "collinear_sum",
                                  "double_third", "constant", "noise", "noise_missing",
                                  "signal_missing"))
  infert_frame <- data.frame(y = infert$case, age = infert$age, parity = infert$parity,
                             induced = infert$induced, spontaneous = infert$spontaneous,
                             stratum = infert$stratum, pooled.stratum = infert$pooled.stratum)
  infert_scope <- c("age", "parity", "induced", "spontaneous", "stratum", "pooled.stratum")
  list(
    infert = step_record(character(), infert_scope, infert_frame),
    synthetic_forward = step_record(character(), pool[1:20], slice),
    synthetic_wide = step_record(character(), pool, slice[1:60, ]),
    synthetic_collinear = step_record(
      character(), c(pool[1:6], "collinear_sum", "double_third", "constant"), slice),
    synthetic_missing_unused = step_record(
      character(), c(pool[1:10], "noise_missing", "noise"), slice),
    synthetic_missing_error = step_record(character(), c(pool[1:10], "signal_missing"), slice),
    synthetic_start_exclude = step_record(
      c("signal_missing", pool[1]), c(pool[1:10], "signal_missing", "noise_missing"), slice,
      na_action = "na.exclude")
  )
}

write_step_fixtures <- function(slice, out_dir) {
  cases <- step_cases(slice)
  for (name in names(cases)) {
    write_json(cases[[name]], file.path(out_dir, "step", paste0(name, ".json")))
  }
}
