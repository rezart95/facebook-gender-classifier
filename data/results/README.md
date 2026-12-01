# Synthetic results

Results of `fbgc ml` on the synthetic data in `data/synthetic/`. Every row is synthetic: no
row belongs to a participant, and the ids are synthetic S-IDs. They exist so that the database,
the API and the website have the same tables before any real run. Do not read them as findings.

One folder per run, named by its run id (`<era>-<kind>-<source>-<hash>`, deterministic):

- `run.json`: what was run (parameters, seeds, the data fingerprint, the git commit).
- `metrics.parquet`, `coefficients.parquet`, `stepwise.parquet`, `thresholds.parquet`,
  `predictions.parquet`, `split_2019.parquet`: the replication-style run (the 2019 procedure:
  `set.seed(50); sample(1:n, 70)`, R's `step()` from the null model, the thesis's eight-term
  model refitted, R-style test scoring, and the flaw measurements).
- `group_tests.parquet`, `correlations.parquet`, `metrics.parquet`: M vs F for every feature
  (the 2019 tests and the 2026 effect sizes with bootstrap intervals and Holm/BH adjustments),
  Spearman correlations of the survey scales, and the thesis's chapter-1 statistics.

Regenerate (no MLflow, so `mlflow_run_id` stays empty):

```bash
uv run fbgc ml replicate --source synthetic --no-mlflow
uv run fbgc ml group-tests --source synthetic --no-mlflow
```

Load them into a database after `fbgc load --synthetic` with
`uv run fbgc ml publish --from data/results` (publishing twice changes nothing).
