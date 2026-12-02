# The 2019 tests (shapiro.test, var.test, t.test, wilcox.test), p.adjust and Spearman
# correlations, on the public synthetic data (M is the first sample, as in tesi.R).

htest <- function(test) {
  list(statistic = unname(test$statistic), p_value = test$p.value,
       parameter = arr(unname(test$parameter)))
}

group_record <- function(values, gender) {
  m <- values[gender == "M"]
  f <- values[gender == "F"]
  list(
    m = arr(m), f = arr(f),
    shapiro_m = htest(shapiro.test(m)), shapiro_f = htest(shapiro.test(f)),
    shapiro_all = htest(shapiro.test(values)),
    var_test = htest(var.test(m, f)),
    student = htest(t.test(m, f, var.equal = TRUE)), welch = htest(t.test(m, f)),
    wilcox = htest(suppressWarnings(wilcox.test(m, f)))
  )
}

stats_cases <- function(slice) {
  gender <- slice$gender
  small_m <- slice$msg_chars_mean[gender == "M"][1:10]
  small_f <- slice$msg_chars_mean[gender == "F"][1:12]
  p <- c(0.0004, 0.012, 0.03, 0.04, 0.2, 0.2, 0.5, 0.81, 0.049, 0.0101)
  survey <- slice[, grepl("^gpius_", names(slice))]
  survey[seq(1, nrow(survey), by = 7), 2] <- NA
  rho <- cor(survey, method = "spearman", use = "pairwise.complete.obs")
  list(
    share = group_record(slice$msg_contacts_female_share, gender),
    chars = group_record(slice$msg_chars_mean, gender),
    per_contact_log = group_record(log(slice$msg_per_contact), gender),
    wilcox_exact = c(list(m = arr(small_m), f = arr(small_f)),
                     htest(wilcox.test(small_m, small_f))),
    p_adjust = list(p = arr(p), holm = arr(p.adjust(p, "holm")), bh = arr(p.adjust(p, "BH"))),
    spearman = list(columns = arr(names(survey)), data = columns_of(survey),
                    rho = arr(as.vector(rho)),
                    n = arr(as.vector(crossprod(!is.na(as.matrix(survey))))))
  )
}

write_stats_fixtures <- function(slice, out_dir) {
  write_json(stats_cases(slice), file.path(out_dir, "stats.json"))
}
