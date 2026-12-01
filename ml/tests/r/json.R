# A small JSON writer in base R, so the fixture container needs no extra package.
# Doubles keep 17 significant digits; NA, NaN and infinities become null.
# arr() marks a vector that must stay a JSON array even when it has one element.

arr <- function(x) structure(as.list(x), json_array = TRUE)

json_scalar <- function(x) {
  if (is.null(x) || length(x) == 0) return("null")
  if (is.character(x)) {
    escaped <- gsub("\\\\", "\\\\\\\\", x)
    escaped <- gsub("\"", "\\\\\"", escaped)
    escaped <- gsub("\n", "\\\\n", escaped)
    return(paste0("\"", escaped, "\""))
  }
  if (is.na(x)) return("null")
  if (is.logical(x)) return(if (x) "true" else "false")
  if (is.integer(x)) return(sprintf("%d", x))
  if (!is.finite(x)) return("null")
  sprintf("%.17g", x)
}

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x) && isTRUE(attr(x, "json_array"))) {
    return(paste0("[", paste(vapply(x, to_json, ""), collapse = ","), "]"))
  }
  if (is.list(x)) {
    keys <- names(x)
    if (is.null(keys)) return(paste0("[", paste(vapply(x, to_json, ""), collapse = ","), "]"))
    parts <- vapply(seq_along(x), function(i) {
      paste0(json_scalar(keys[[i]]), ":", to_json(x[[i]]))
    }, "")
    return(paste0("{", paste(parts, collapse = ","), "}"))
  }
  if (!is.null(names(x)) && length(x) > 0) return(to_json(as.list(x)))
  if (length(x) != 1) return(to_json(arr(x)))
  json_scalar(x)
}

write_json <- function(value, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  con <- file(path, open = "wb")
  writeLines(to_json(value), con, sep = "\n")
  close(con)
}

columns_of <- function(frame) {
  lapply(as.list(frame), arr)
}

capture <- function(expr) {
  warnings <- character()
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) e),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = unique(warnings))
}
