# Synthetic results

Results of `fbgc ml` on the synthetic data in `data/synthetic/`. Every row is synthetic: no
row belongs to a participant, and the ids are synthetic S-IDs. They exist so that the database,
the API and the website have the same tables before any real run. Do not read them as findings:
the synthetic labels carry only whatever signal the generator encodes.

One folder per run, named by its run id (`<era>-<kind>-<source>-<hash>`, deterministic):

- `run.json`: what was run (parameters, seeds, the data fingerprint, the git commit).
- `metrics.parquet`, `coefficients.parquet`, `stepwise.parquet`, `thresholds.parquet`,
  `predictions.parquet`, `split_2019.parquet`: the replication-style run (the 2019 procedure:
  `set.seed(50); sample(1:n, 70)`, R's `step()` from the null model, the thesis's eight-term
  model refitted, R-style test scoring, and the flaw measurements).
- `group_tests.parquet`, `correlations.parquet`, `metrics.parquet`: M vs F for every feature
  (the 2019 tests and the 2026 effect sizes with bootstrap intervals and Holm/BH adjustments),
  Spearman correlations of the survey scales, and the thesis's chapter-1 statistics.
- `2026-nested_cv-synthetic-*` (nine runs: `logit_enet`, `lightgbm`, `stepwise_aic` on the
  `facebook`, `survey` and `all` feature sets): repeated stratified nested cross-validation with
  the light profile (3 repetitions x 5 outer x 5 inner folds; `step()` limited to the first 100
  candidate columns). `metrics` (per fold, per repetition and overall; `repeat` and `fold` are
  empty on overall rows), `predictions` (every repetition's out-of-fold probability, one per
  person and repetition), `thresholds` (counts summed over repetitions), `calibration`,
  `importance` (SHAP, coefficients or selection frequencies; aggregates only), `coefficients`
  (the final refit, for interpretation) and, on the `all` set, `permutation`.
- `2026-stability-synthetic-*`: bootstrap-stepwise selection frequencies (20 resamples).

The light profile's 100-candidate cap (catalogue order) means `stepwise_aic` on `all` only ever
reaches the first 100 columns, all of them Facebook features: its result equals the `facebook`
run and must not be read as an ablation (adding the survey scales). The light stability run
likewise never offers the survey scales to `step()`. The full profile (private runs) has no cap.

Diagnostics: per-fold rows carry the inner loop's counts as `inner.<diagnostic>` (summed over
the winning grid point's inner fits, e.g. `inner.convergence_warnings`). An overall
`<metric>.n_finite` row appears only when some repetition was not finite (its absence means all
were); the summary statistics then use the finite repetitions. Stability runs report
`glm_errors`, the resamples whose fit failed (frequencies use the resamples that finished).

The `nlp` feature set has no features until part 1c lands, so it has no runs.

Regenerate (no MLflow, so `mlflow_run_id` stays empty; the light profile takes about 47 minutes
with 16 workers, and `--jobs` does not change the results):

```bash
uv run fbgc ml replicate --source synthetic --no-mlflow
uv run fbgc ml group-tests --source synthetic --no-mlflow
uv run fbgc ml model --source synthetic --no-mlflow --jobs 16
uv run fbgc ml stability --source synthetic --no-mlflow --jobs 16
```

Load them into a database after `fbgc load --synthetic` with
`uv run fbgc ml publish --from data/results` (publishing twice changes nothing).
