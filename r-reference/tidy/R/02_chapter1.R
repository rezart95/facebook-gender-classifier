# Step 2: thesis chapter 1 (tesi.R l.44-87 for §1.1, l.255-273 for §1.2, l.179-209 for §1.3).
# The three variables the thesis analysed by hand, with its transforms (none, none, log):
# summary(), sd(), shapiro.test() on everyone and per group, var.test(), t.test() with equal
# variances and Welch's, wilcox.test(). M is always the first sample, as in tesi.R.
# The thesis printed mean +- 1.96 SD and called it a confidence interval; that is a reference
# range. The 95% confidence interval for the mean is computed next to it.
# Then the "then" rule for every feature: Shapiro-Wilk in both groups; if both accept at 5%,
# var.test() picks Student's or Welch's t-test, otherwise wilcox.test() (Mann-Whitney).

HAND <- list(s1_1 = c("msg_contacts_female_share", "none"),
             s1_2 = c("msg_chars_mean", "none"),
             s1_3 = c("msg_per_contact", "log"))
ALPHA <- 0.05

test_values <- function(prefix, test, stat_name) {
  out <- list(unname(test$statistic), test$p.value)
  names(out) <- paste0(prefix, ".", c(stat_name, "p"))
  df <- unname(test$parameter)
  for (i in seq_along(df)) out[[paste0(prefix, ".df", i)]] <- df[i]
  out
}

describe <- function(prefix, x) {
  q <- quantile(x, c(0.25, 0.5, 0.75), names = FALSE)  # type 7, as summary() prints
  half_range <- qnorm(0.975) * sd(x)
  half_ci <- qt(0.975, length(x) - 1) * sd(x) / sqrt(length(x))
  values <- list(length(x), min(x), q[1], q[2], mean(x), sd(x), q[3], max(x),
                 mean(x) - half_range, mean(x) + half_range, mean(x) - half_ci,
                 mean(x) + half_ci)
  names(values) <- paste0(prefix, ".", c("n", "min", "q1", "median", "mean", "sd", "q3", "max",
                                         "reference_range_low", "reference_range_high",
                                         "mean_ci_low", "mean_ci_high"))
  values
}

hand_section <- function(section, values, y) {
  x <- if (HAND[[section]][2] == "log") log(ifelse(values > 0, values, NA)) else values
  ok <- !is.na(x)
  m <- x[ok & y == 1]
  f <- x[ok & y == 0]
  out <- describe(section, x[ok])
  out[[paste0(section, ".n_m")]] <- length(m)
  out[[paste0(section, ".n_f")]] <- length(f)
  out <- c(out, test_values(paste0(section, ".shapiro_all"), shapiro.test(x[ok]), "w"),
           test_values(paste0(section, ".shapiro_m"), shapiro.test(m), "w"),
           test_values(paste0(section, ".shapiro_f"), shapiro.test(f), "w"),
           test_values(paste0(section, ".var_test"), var.test(m, f), "f"),
           test_values(paste0(section, ".student"), t.test(m, f, var.equal = TRUE), "t"),
           test_values(paste0(section, ".welch"), t.test(m, f), "t"),
           test_values(paste0(section, ".wilcox"), suppressWarnings(wilcox.test(m, f)), "w"))
  out
}

chapter1 <- function(data) {
  out <- list()
  for (section in names(HAND)) {
    out <- c(out, hand_section(section, data$x[[HAND[[section]][1]]], data$y))
  }
  out
}

shapiro_p <- function(x) {
  # shapiro.test() refuses fewer than 3 values or identical values: not "normal" then.
  test <- tryCatch(shapiro.test(x), error = function(e) NULL)
  if (is.null(test)) NA else test$p.value
}

then_test <- function(m, f) {
  p <- c(shapiro_p(m), shapiro_p(f))
  if (!anyNA(p) && min(p) >= ALPHA) {
    equal <- var.test(m, f)$p.value >= ALPHA
    test <- t.test(m, f, var.equal = equal)
    return(list(name = if (equal) "student" else "welch", test = test))
  }
  # exact p when both groups have fewer than 50 values and no ties, as wilcox.test() chooses
  list(name = "mann_whitney", test = suppressWarnings(wilcox.test(m, f)))
}

then_tests <- function(data) {
  rows <- lapply(names(data$x), function(key) {
    values <- data$x[[key]]
    m <- values[!is.na(values) & data$y == 1]
    f <- values[!is.na(values) & data$y == 0]
    skipped <- min(length(m), length(f)) < 2 || length(unique(c(m, f))) == 1
    chosen <- if (skipped) NULL else then_test(m, f)
    data.frame(feature_key = key, n_f = length(f), n_m = length(m),
               then_test = if (skipped) "skipped" else chosen$name,
               then_stat = if (skipped) NA else unname(chosen$test$statistic),
               then_p = if (skipped) NA else chosen$test$p.value)
  })
  do.call(rbind, rows)
}
