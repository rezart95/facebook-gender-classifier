# The thesis analysis in plain R

A clean reproduction of the 2019 thesis analysis (`../original/stepwise.R` and the chapter-1
part of `../original/tesi.R`) on the public synthetic data. It needs base R only (`stats` and
`utils`), reads no private file, and is meant to be read top to bottom: `run_all.R` calls the
steps in `R/` in number order.

## Run it

```bash
bash tools/r_tidy.sh
```

The script exports the synthetic data to CSV in a temporary folder
(`tools/r_tidy_inputs.py`), runs `Rscript run_all.R <inputs> <outputs>` in the pinned
`rocker/r-ver:4.6.2` container with the network switched off, and compares every result with
the Python results in `data/results/` (`tools/r_tidy_compare.py`). It needs Docker and uv and
writes nothing into the repository. CI runs it in `.github/workflows/r-reference.yml`.

On the synthetic data the R analysis agrees with the Python results on every item compared:
605 of 605 at the time of writing, as the comparison's last line (`N of N items agree`) reports.
The `r-reference` CI job fails if any item disagrees.

With R 4.6.2 installed locally you can also run the R part by hand:

```bash
uv run python tools/r_tidy_inputs.py /tmp/tidy-inputs
Rscript r-reference/tidy/run_all.R /tmp/tidy-inputs /tmp/tidy-out
```

## What each step mirrors

| Step | File | Original lines |
|---|---|---|
| Read the data, code M = 1 | `R/01_read.R` | `stepwise.R` l.40-56 (merge), l.48-51 (`sesso`) |
| Chapter 1: three variables by hand | `R/02_chapter1.R` | `tesi.R` l.44-87 (§1.1), l.255-273 (§1.2), l.179-209 (§1.3) |
| Chapter 1: the "then" rule per feature | `R/02_chapter1.R` | the rule `tesi.R` applies by hand in l.83-87 and l.136-141 |
| The 2019 split and the candidate columns | `R/03_split_columns.R` | `stepwise.R` l.84-97, l.137-153 |
| `step()` from the null model and from the hand-built start | `R/04_stepwise.R` | `stepwise.R` l.166-171, l.174-204 |
| The thesis model, test scoring, thresholds | `R/05_thesis_model.R` | `stepwise.R` l.229-257 |
| The flaws, measured | `R/06_flaws.R` | (new: not in the thesis) |
| JSON output | `R/json.R` | a copy of `ml/tests/r/json.R` |

## Why the numbers differ from the thesis

- **Synthetic data.** The rows are sampled from aggregates of the real data (see
  `data/synthetic/README.md`); no row is a participant, and the labels carry only the signal the
  sampling model encodes. The numbers here check the code, not the study.
- **2026 keys.** The columns have the 2026 catalogue names; `catalogue.csv` maps the thesis's
  2019 names (such as `msg_MFprops.femmine`) to them.
- **The sampling kind.** R 3.6.0 changed `sample()`; this script uses today's default
  (`sample.kind = "Rejection"`), as the Python port does on the synthetic rows. The thesis ran an
  older R.
- **`step()` stops early.** The synthetic data has missing values (people without
  questionnaire scores), so `step()` from the null model stops at its first move with "number of
  rows in use has changed: remove missing values?". The script catches the error and records the
  move R tried. The stepwise port itself is checked on longer traces by the R fixtures in
  `ml/tests/data/r/step/`.
- **Thresholds.** The 2019 search grid `seq(0.4, 0.43, by = 0.001)` is written
  `(400:430) / 1000`: the same values without the floating-point noise of `seq()`.
- **Cross-validation folds.** The folds of the CV threshold come from `folds.csv`: Python draws
  them with numpy's generator, which this script does not reimplement.

## Outputs

`run_all.R` writes one JSON file per result into the output folder: `split.json` (the test
S-IDs), `chapter1.json`, `group_tests.json`, `stepwise.json`, `coefficients.json`,
`thresholds.json` and `metrics.json` (named as the Python metrics, for example
`test.accuracy_at_0.42`). `tools/r_tidy_compare.py` lists every item it compares and the
tolerance it allows.
