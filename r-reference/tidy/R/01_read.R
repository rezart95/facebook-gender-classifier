# Step 1: read the CSVs that tools/r_tidy_inputs.py exported from data/synthetic.
# Mirrors stepwise.R l.40-56 (one merged row per person) and l.48-51 (sesso as the response):
# here the label is coded M = 1, F = 0, and people without an M/F label are left out.
# The rows are put in S-ID order, the order fbgc_ml's AnalysisData uses, so that
# sample() in step 3 draws the same people as the Python port.

# The 2019 names of the terms stepwise.R used; the catalogue maps them to the 2026 keys.
THESIS_TERMS <- c("msg_MFprops.femmine", "msg_freq_ore.04", "others_personal.oppresso",
                  "others_grp.conto", "wall_freq_ore.00", "wall_freq_giorni.domenic",
                  "wall_azioni.w_nuovaFoto", "others_grp.senti")
SCRIPT_START <- THESIS_TERMS[1:5]  # the hand-built model marked "#NO" (stepwise.R l.174)

read_features <- function(path) {
  header <- names(read.csv(path, nrows = 1, check.names = FALSE))
  classes <- c("character", rep("numeric", length(header) - 1))
  read.csv(path, check.names = FALSE, colClasses = classes)  # "NA" cells become NA
}

read_inputs <- function(input_dir) {
  people <- read.csv(file.path(input_dir, "people.csv"), colClasses = "character")
  features <- read_features(file.path(input_dir, "features.csv"))
  catalogue <- read.csv(file.path(input_dir, "catalogue.csv"), colClasses = "character",
                        na.strings = "")
  folds <- read.csv(file.path(input_dir, "folds.csv"), colClasses = c("character", "integer"))
  labelled <- people[people$gender %in% c("M", "F"), ]
  labelled <- labelled[order(labelled$pid, method = "radix"), ]
  x <- features[match(labelled$pid, features$pid), names(features) != "pid", drop = FALSE]
  rownames(x) <- NULL
  mapped <- catalogue[!is.na(catalogue$legacy_name), ]
  list(
    pid = labelled$pid,
    y = as.numeric(labelled$gender == "M"),
    x = x,
    legacy = setNames(mapped$key, mapped$legacy_name),
    folds = setNames(folds$fold, folds$pid)
  )
}
