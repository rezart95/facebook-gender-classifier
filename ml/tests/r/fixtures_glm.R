# glm(family = binomial) fits: coefficients, standard errors, deviance, AIC, iterations,
# aliased terms and warnings, with the exact data each fit used (glm.R, dqrdc2.f).

named_or_null <- function(values) {
  if (length(values) == 0) return(structure(list(), names = character()))
  as.list(values)
}

glm_record <- function(formula, frame, na_action = "na.omit") {
  run <- capture(glm(formula, family = binomial, data = frame, na.action = na_action))
  fit <- run$value
  table <- summary(fit)$coefficients
  column <- function(i) setNames(table[, i], rownames(table))  # keeps names on one row too
  coefficients <- coef(fit)
  used <- all.vars(formula)
  list(
    response = used[1], terms = arr(attr(terms(fit), "term.labels")),
    na_action = na_action, data = columns_of(frame[, used, drop = FALSE]),
    coefficients = named_or_null(coefficients),
    std_errors = named_or_null(column(2)), z_values = named_or_null(column(3)),
    p_values = named_or_null(column(4)),
    aliased = arr(names(coefficients)[is.na(coefficients)]),
    deviance = fit$deviance, null_deviance = fit$null.deviance, aic = fit$aic,
    iterations = as.integer(fit$iter), converged = fit$converged, boundary = fit$boundary,
    rank = as.integer(fit$rank), n_used = as.integer(nobs(fit)),
    fitted = arr(unname(fitted(fit))), warnings = arr(run$warnings)
  )
}

glm_cases <- function(slice) {
  pool <- setdiff(names(slice), c("y", "near_sep", "separated", "collinear_sum",
                                  "double_third", "constant", "noise", "noise_missing",
                                  "signal_missing"))
  form <- function(terms) reformulate(terms, response = "y")
  infert_frame <- data.frame(y = infert$case, age = infert$age, parity = infert$parity,
                             induced = infert$induced, spontaneous = infert$spontaneous)
  cars <- data.frame(y = mtcars$am, wt = mtcars$wt, hp = mtcars$hp)
  list(
    infert = glm_record(form(c("age", "parity", "induced", "spontaneous")), infert_frame),
    mtcars_wt = glm_record(form("wt"), cars),
    mtcars_wt_hp = glm_record(form(c("wt", "hp")), cars),
    synthetic_10 = glm_record(form(pool[1:10]), slice),
    synthetic_wide = glm_record(form(pool), slice),
    synthetic_near_separated = glm_record(form(c("near_sep", pool[1:2])), slice),
    synthetic_separated = glm_record(form(c("separated", pool[1])), slice),
    synthetic_collinear = glm_record(
      form(c(pool[1:2], "collinear_sum", pool[3], "double_third")), slice),
    synthetic_constant = glm_record(form(c(pool[1], "constant")), slice),
    synthetic_missing = glm_record(form(c(pool[1], "noise_missing", pool[2])), slice),
    synthetic_missing_exclude = glm_record(
      form(c("signal_missing", pool[1])), slice, na_action = "na.exclude"),
    synthetic_null = glm_record(y ~ 1, slice)
  )
}

write_glm_fixtures <- function(slice, out_dir) {
  cases <- glm_cases(slice)
  for (name in names(cases)) {
    write_json(cases[[name]], file.path(out_dir, "glm", paste0(name, ".json")))
  }
}
