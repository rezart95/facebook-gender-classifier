> **Synthetic placeholder.** The numbers below come from the synthetic dataset, the thesis and hand-entered facts, not from the participants' data. The repository owner renders this document again from the private results (`fbgc ml cards --source private`).

# Model card: predicting a Facebook gender field, 2019 and 2026

This card follows Mitchell et al. (2019), "Model Cards for Model Reporting". It describes two
models side by side: the stepwise logistic regression of the 2019 thesis, and the models of
the 2026 remake. Every number carries a note saying where it comes from. The data is described
in the [data card](data-card.md); what the models do not mean is in
[limitations and ethics](limitations-and-ethics.md).

## Model details

- **2019:** a logistic regression whose terms R's `step()` chose by AIC (both directions,
  `k = 2`), refitted with `glm(family = binomial)`. The thesis model has
  8[^1] terms; its null AIC was 248.25[^2] and its final AIC
  167.38[^3]. The remake ports `glm()`, `step()` and `sample()` to Python and checks
  them against R 4.6.2[^4]; the folder `r-reference/tidy/` repeats the analysis in R.
- **2026:** three models under one nested cross-validation (2b): an elastic-net logistic
  regression, LightGBM, and the 2019 stepwise procedure with its threshold chosen inside the
  folds. Hyperparameters and the threshold are chosen on inner folds only; the outer folds
  score each model once.

## Intended use

- Teaching and reproducibility: how a 2019 analysis looks when it is rerun with today's
  methods, and how far its conclusions hold.
- Out of scope: inferring anyone's gender, targeting, or any use outside this dataset. There
  is no endpoint that scores a new person, and no fitted model is published.

## Data

People with an M or F label in the 2015-2017 exports. The 2019 split held out
70[^5] people with `set.seed(50); sample(1:n, 70)`; the
thesis trained on 254[^6] rows. In this render the replication run trained on
297[^7] rows, and its test set scored
65[^8] people, 18[^9] of
them M. See the [data card](data-card.md).

## The 2019 model as reported

Test table of the thesis (§3.4); a person is called M when the model's probability is
above the threshold.

| Threshold | True F | False M | False F | True M | Accuracy |
|---|---:|---:|---:|---:|---:|
| 0.5[^10] | 44[^11] | 5[^12] | 10[^13] | 3[^14] | 75.8%[^15] |
| 0.42[^16] | 44[^17] | 5[^18] | 7[^19] | 6[^20] | 80.6%[^21] |

The headline 80.6%[^21] is 50[^22] correct out of
62[^23]. Calling everyone F gets 49[^24] of
62[^23] right (79.0%[^25]).

## The 2019 model reproduced

The same procedure on the 2019 feature table and on the 2026 faithful features of the same
people (same split, the same thesis terms mapped to the 2026 keys). The rerun's confusion
cells are not listed: a cell that counts a handful of people is never shown, so the card gives
accuracy and whether the rerun reproduced the thesis value.

| Item | Thesis | 2019 table | 2026 features |
|---|---:|---:|---:|
| Training rows | 254[^6] | n/a in the synthetic render[^26] | 297[^7] |
| Null AIC | 248.25[^2] | n/a in the synthetic render[^26] | 300.90[^27] |
| Thesis-model AIC | 167.38[^3] | n/a in the synthetic render[^26] | 246.23[^28] |
| Test rows scored | 62[^23] | n/a in the synthetic render[^26] | 65[^8] |
| Accuracy at the default threshold | 75.8%[^15] | n/a in the synthetic render[^26] | 70.8%[^29] |
| Accuracy at the tuned threshold | 80.6%[^21] | n/a in the synthetic render[^26] | 70.8%[^30] |
| Null AIC reproduced | - | n/a in the synthetic render[^26] | no[^31] |
| Thesis-model AIC reproduced | - | n/a in the synthetic render[^26] | no[^32] |
| Tuned-threshold accuracy reproduced | - | n/a in the synthetic render[^26] | no[^33] |

A value is reproduced when it rounds to what the thesis printed (the last printed place, for
accuracy one place of the percentage). `step()` from the null model stops at its first move on
data with missing values (R's "number of rows in use has changed" error); the thesis reached
its model by hand, through the hand-built start marked `#NO` in `stepwise.R`.

## What was wrong with the 2019 model

The table measures the first three flaws below; the last is a labelling fact and is not in it.
Whether any training row was fitted that close to zero or one is shown as yes or no, not as a
share: a share of the training rows would give away how many people that is.

| Measure | Thesis | 2019 table | 2026 features |
|---|---:|---:|---:|
| Largest \|estimate\| | 1633.6[^34] | n/a in the synthetic render[^26] | 140.5[^35] |
| Largest standard error | 481.7[^36] | n/a in the synthetic render[^26] | 948.5[^37] |
| Any training row fitted within one in a million of zero or one | - | n/a in the synthetic render[^26] | yes[^38] |
| Threshold chosen by cross-validation on training rows | - | n/a in the synthetic render[^26] | 0.71[^39] |
| Test accuracy at that threshold | - | n/a in the synthetic render[^26] | 72.3%[^40] |
| M in the scored test set | 13[^41] | n/a in the synthetic render[^26] | 18[^9] |

- **Quasi-separation.** `msg_freq_ore.04` has an estimate of
  -1633.6[^42] with a standard error of
  481.7[^43]: an estimate that large is a sign that the fit
  pushed some people to a probability of almost exactly zero or one. The ratio of the two is an
  ordinary z of -3.4[^44], because the standard error is just as
  huge, so the table lists the estimate and the standard error, not their ratio.
- **The threshold was tuned on the test set.** 0.42[^16] was picked by scanning
  the test accuracy, so the reported accuracy is optimistic by construction.
- **Few men in the test set.** The scored test set held 13[^41] men; one man moves
  the sensitivity by 7.7%[^45], and the tuned model beats always-F by
  1[^46] person.
- **Odds ratios, not hazard ratios (a labelling fact, not measured).** The thesis printed `exp(β)`
  as hazard ratios; a logistic model has odds. For a share such as `msg_MFprops.femmine` the
  readable unit is one percentage point, `exp(0.01 β)`.

## The 2026 model

Point values are means across the cross-validation repetitions (2b). A range runs from the
`p025` to the `p975` percentile point of the repetitions (two and a half percent in each tail): a
spread across repetitions, not a confidence interval. All values are out-of-fold.
A cell that reads "undefined in ... of ... repetitions" or "undefined in every repetition" is a
metric those repetitions could not compute (a calibration line, for one, when the predictions
saturate at zero or one): the card shows no mean over the rest, only how many repetitions were
undefined out of how many were run, both counts taken from the run.
2b runs the permutation test only for the elastic-net logit and LightGBM on all features. The
table gives each run's number of repetitions and, beside each permutation p, the number of
label permutations B. With B permutations the smallest p the test can give is one divided by
(B plus one), so a p at that floor says only that no permutation reached the observed ROC-AUC.

| Model | Repetitions | ROC-AUC (spread) | PR-AUC (baseline) | Balanced accuracy | Brier skill | Calibration slope | Permutation p (permutations) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elastic-net logit | 3[^47] | 0.601[^48] (0.599[^49]-0.602[^50]) | 0.293[^51] (0.212[^52]) | 0.556[^53] | -0.007[^54] | 0.44[^55] | 0.048[^56] (20[^57]) |
| LightGBM | 3[^58] | 0.629[^59] (0.620[^60]-0.640[^61]) | 0.365[^62] (0.212[^63]) | 0.606[^64] | 0.017[^65] | 0.58[^66] | 0.048[^67] (20[^68]) |
| Stepwise AIC | 3[^69] | 0.620[^70] (0.577[^71]-0.673[^72]) | 0.299[^73] (0.212[^74]) | 0.584[^75] | -0.346[^76] | 0.11[^77] | not run |

Which families carry the signal (ROC-AUC by feature set):

| Model | Facebook | Survey | All |
|---|---:|---:|---:|
| Elastic-net logit | 0.622[^78] | 0.488[^79] | 0.601[^48] |
| LightGBM | 0.629[^80] | 0.536[^81] | 0.629[^59] |
| Stepwise AIC | 0.620[^82] | 0.557[^83] | 0.620[^70] |

In the light profile (the synthetic placeholder) stepwise AIC searches a capped candidate pool, so
its "All" and "Facebook" cells are one result, not an ablation.

How stable the 2019 selection was (`step()` on bootstrap resamples):

| Data | Resamples | Median model size | Resamples reproducing the full-data selection | Resamples whose fit failed |
|---|---:|---:|---:|---:|
| 2026 features | 20[^84] | 41[^85] | 0[^86] | 0[^87] |
| 2019 table | n/a in the synthetic render[^88] | n/a in the synthetic render[^88] | n/a in the synthetic render[^88] | n/a in the synthetic render[^88] |

## Limitations and ethics

The label is a binary profile field from the 2015-2017 exports, the sample is a few hundred Padova students, and
the classes are unbalanced. Nothing here describes a person's gender, and nothing here should be
used to infer it. Read [limitations and ethics](limitations-and-ethics.md) before quoting any
number from this card.

## Sources

[^1]: derived: the terms of thesis THESIS_TERMS
[^2]: thesis constant `NULL_AIC` (fbgc_ml/replication/thesis.py)
[^3]: thesis constant `FINAL_AIC` (fbgc_ml/replication/thesis.py)
[^4]: facts.yaml `r_version`: the pinned rocker/r-ver image in tools/r_fixtures.sh
[^5]: constant `TEST_SIZE` in fbgc_ml/replication/design.py
[^6]: thesis constant `TRAIN_ROWS` (fbgc_ml/replication/thesis.py)
[^7]: run `2026-replication-synthetic-af70be22`, metric `data.train_rows`
[^8]: run `2026-replication-synthetic-af70be22`, metric `test.n_scored`
[^9]: run `2026-replication-synthetic-af70be22`, metric `test.n_m_scored`
[^10]: stepwise.R's first cut: M when P(M) is above 0.5
[^11]: thesis constant `CONFUSION.0.5.tn` (fbgc_ml/replication/thesis.py)
[^12]: thesis constant `CONFUSION.0.5.fp` (fbgc_ml/replication/thesis.py)
[^13]: thesis constant `CONFUSION.0.5.fn` (fbgc_ml/replication/thesis.py)
[^14]: thesis constant `CONFUSION.0.5.tp` (fbgc_ml/replication/thesis.py)
[^15]: derived: (tn + tp) / scored at 0.5 (thesis CONFUSION)
[^16]: thesis constant `TUNED_THRESHOLD` (fbgc_ml/replication/thesis.py)
[^17]: thesis constant `CONFUSION.0.42.tn` (fbgc_ml/replication/thesis.py)
[^18]: thesis constant `CONFUSION.0.42.fp` (fbgc_ml/replication/thesis.py)
[^19]: thesis constant `CONFUSION.0.42.fn` (fbgc_ml/replication/thesis.py)
[^20]: thesis constant `CONFUSION.0.42.tp` (fbgc_ml/replication/thesis.py)
[^21]: derived: (tn + tp) / scored at 0.42 (thesis CONFUSION)
[^22]: derived: tn + tp at 0.42 (thesis CONFUSION)
[^23]: derived: tn + fp + fn + tp at 0.42 (thesis CONFUSION)
[^24]: derived: the F rows of the 2019 test table, tn + fp (thesis CONFUSION)
[^25]: derived: (tn + fp) / scored, calling everyone F (thesis CONFUSION)
[^26]: runs.yaml: no replication_2019 run among the synthetic results
[^27]: run `2026-replication-synthetic-af70be22`, metric `step_null.start_aic`
[^28]: run `2026-replication-synthetic-af70be22`, metric `model.aic`
[^29]: run `2026-replication-synthetic-af70be22`, metric `test.accuracy_at_0.5`
[^30]: run `2026-replication-synthetic-af70be22`, metric `test.accuracy_at_0.42`
[^31]: run `2026-replication-synthetic-af70be22`, metric `step_null.start_aic`; thesis constant `NULL_AIC` (fbgc_ml/replication/thesis.py), compared at 4 decimals
[^32]: run `2026-replication-synthetic-af70be22`, metric `model.aic`; thesis constant `FINAL_AIC` (fbgc_ml/replication/thesis.py), compared at 4 decimals
[^33]: run `2026-replication-synthetic-af70be22`, metric `test.accuracy_at_0.42`; derived: (tn + tp) / scored at 0.42 (thesis CONFUSION), compared at 3 decimals
[^34]: derived: the largest |estimate| among the coefficients of thesis COEFFICIENTS (Fig. 3.1)
[^35]: run `2026-replication-synthetic-af70be22`, metric `separation.max_abs_estimate`
[^36]: derived: the largest standard error among the coefficients of thesis COEFFICIENTS
[^37]: run `2026-replication-synthetic-af70be22`, metric `separation.max_std_error`
[^38]: run `2026-replication-synthetic-af70be22`, metric `separation.share_fitted_extreme` (shown only as whether it is above zero)
[^39]: run `2026-replication-synthetic-af70be22`, metric `cv.threshold`
[^40]: run `2026-replication-synthetic-af70be22`, metric `cv.test_accuracy`
[^41]: derived: fn + tp (thesis CONFUSION)
[^42]: thesis constant `COEFFICIENTS.msg_freq_ore.04.0` (fbgc_ml/replication/thesis.py)
[^43]: thesis constant `COEFFICIENTS.msg_freq_ore.04.1` (fbgc_ml/replication/thesis.py)
[^44]: thesis constant `COEFFICIENTS.msg_freq_ore.04.2` (fbgc_ml/replication/thesis.py)
[^45]: derived: 1 / (fn + tp), the sensitivity one man moves (thesis CONFUSION)
[^46]: derived: (tn + tp) - (tn + fp) at 0.42, the model's lead over always-F (thesis CONFUSION)
[^47]: run `2026-nested_cv-synthetic-774c7789`, run.json `params.repetitions`
[^48]: run `2026-nested_cv-synthetic-774c7789`, metric `roc_auc.mean`
[^49]: run `2026-nested_cv-synthetic-774c7789`, metric `roc_auc.p025`
[^50]: run `2026-nested_cv-synthetic-774c7789`, metric `roc_auc.p975`
[^51]: run `2026-nested_cv-synthetic-774c7789`, metric `pr_auc.mean`
[^52]: run `2026-nested_cv-synthetic-774c7789`, metric `baseline.pr_auc`
[^53]: run `2026-nested_cv-synthetic-774c7789`, metric `balanced_accuracy.mean`
[^54]: run `2026-nested_cv-synthetic-774c7789`, metric `brier_skill.mean`
[^55]: run `2026-nested_cv-synthetic-774c7789`, metric `calibration.slope.mean`
[^56]: run `2026-nested_cv-synthetic-774c7789`, metric `permutation.roc_auc.p`
[^57]: run `2026-nested_cv-synthetic-774c7789`, metric `permutation.count`
[^58]: run `2026-nested_cv-synthetic-a886f369`, run.json `params.repetitions`
[^59]: run `2026-nested_cv-synthetic-a886f369`, metric `roc_auc.mean`
[^60]: run `2026-nested_cv-synthetic-a886f369`, metric `roc_auc.p025`
[^61]: run `2026-nested_cv-synthetic-a886f369`, metric `roc_auc.p975`
[^62]: run `2026-nested_cv-synthetic-a886f369`, metric `pr_auc.mean`
[^63]: run `2026-nested_cv-synthetic-a886f369`, metric `baseline.pr_auc`
[^64]: run `2026-nested_cv-synthetic-a886f369`, metric `balanced_accuracy.mean`
[^65]: run `2026-nested_cv-synthetic-a886f369`, metric `brier_skill.mean`
[^66]: run `2026-nested_cv-synthetic-a886f369`, metric `calibration.slope.mean`
[^67]: run `2026-nested_cv-synthetic-a886f369`, metric `permutation.roc_auc.p`
[^68]: run `2026-nested_cv-synthetic-a886f369`, metric `permutation.count`
[^69]: run `2026-nested_cv-synthetic-197c8e51`, run.json `params.repetitions`
[^70]: run `2026-nested_cv-synthetic-197c8e51`, metric `roc_auc.mean`
[^71]: run `2026-nested_cv-synthetic-197c8e51`, metric `roc_auc.p025`
[^72]: run `2026-nested_cv-synthetic-197c8e51`, metric `roc_auc.p975`
[^73]: run `2026-nested_cv-synthetic-197c8e51`, metric `pr_auc.mean`
[^74]: run `2026-nested_cv-synthetic-197c8e51`, metric `baseline.pr_auc`
[^75]: run `2026-nested_cv-synthetic-197c8e51`, metric `balanced_accuracy.mean`
[^76]: run `2026-nested_cv-synthetic-197c8e51`, metric `brier_skill.mean`
[^77]: run `2026-nested_cv-synthetic-197c8e51`, metric `calibration.slope.mean`
[^78]: run `2026-nested_cv-synthetic-cbcadb83`, metric `roc_auc.mean`
[^79]: run `2026-nested_cv-synthetic-2247fa14`, metric `roc_auc.mean`
[^80]: run `2026-nested_cv-synthetic-fc2af302`, metric `roc_auc.mean`
[^81]: run `2026-nested_cv-synthetic-4cc56477`, metric `roc_auc.mean`
[^82]: run `2026-nested_cv-synthetic-15e5324d`, metric `roc_auc.mean`
[^83]: run `2026-nested_cv-synthetic-4c8f2c03`, metric `roc_auc.mean`
[^84]: run `2026-stability-synthetic-f0da38ec`, metric `bootstrap.count`
[^85]: run `2026-stability-synthetic-f0da38ec`, metric `size.median`
[^86]: run `2026-stability-synthetic-f0da38ec`, metric `reproduces_full_selection`
[^87]: run `2026-stability-synthetic-f0da38ec`, metric `glm_errors`
[^88]: runs.yaml: no stability_2019 run among the synthetic results

Runs used:

| Alias | Run | Data fingerprint | Commit |
|---|---|---|---|
| cv_lightgbm_all | `2026-nested_cv-synthetic-a886f369` | `832578334295` | `93c08bd` |
| cv_lightgbm_facebook | `2026-nested_cv-synthetic-fc2af302` | `368bac31f7bc` | `93c08bd` |
| cv_lightgbm_survey | `2026-nested_cv-synthetic-4cc56477` | `aec2ddf8cd20` | `93c08bd` |
| cv_logit_enet_all | `2026-nested_cv-synthetic-774c7789` | `832578334295` | `93c08bd` |
| cv_logit_enet_facebook | `2026-nested_cv-synthetic-cbcadb83` | `368bac31f7bc` | `93c08bd` |
| cv_logit_enet_survey | `2026-nested_cv-synthetic-2247fa14` | `aec2ddf8cd20` | `93c08bd` |
| cv_stepwise_aic_all | `2026-nested_cv-synthetic-197c8e51` | `832578334295` | `93c08bd` |
| cv_stepwise_aic_facebook | `2026-nested_cv-synthetic-15e5324d` | `368bac31f7bc` | `93c08bd` |
| cv_stepwise_aic_survey | `2026-nested_cv-synthetic-4c8f2c03` | `aec2ddf8cd20` | `93c08bd` |
| replication_2026 | `2026-replication-synthetic-af70be22` | `7eb5a73de18f` | `df8e04a` |
| stability_2026 | `2026-stability-synthetic-f0da38ec` | `832578334295` | `93c08bd` |
