# Model card: predicting a Facebook gender field, 2019 and 2026

This card follows Mitchell et al. (2019), "Model Cards for Model Reporting". It describes two
models side by side: the stepwise logistic regression of the 2019 thesis, and the models of
the 2026 remake. Every number carries a note saying where it comes from. The data is described
in the [data card](data-card.md); what the models do not mean is in
[limitations and ethics](limitations-and-ethics.md).

## Model details

- **2019:** a logistic regression whose terms R's `step()` chose by AIC (both directions,
  `k = 2`), refitted with `glm(family = binomial)`. The thesis model has
  {{calc:thesis_terms|int}} terms; its null AIC was {{thesis:NULL_AIC|f2}} and its final AIC
  {{thesis:FINAL_AIC|f2}}. The remake ports `glm()`, `step()` and `sample()` to Python and checks
  them against R {{fact:r_version}}; the folder `r-reference/tidy/` repeats the analysis in R.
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
{{code:fbgc_ml.replication.design.TEST_SIZE}} people with `set.seed(50); sample(1:n, 70)`; the
thesis trained on {{thesis:TRAIN_ROWS}} rows. In this render the replication run trained on
{{metric:replication_2026:data.train_rows}} rows, and its test set scored
{{metric:replication_2026:test.n_scored}} people, {{metric:replication_2026:test.n_m_scored}} of
them M. See the [data card](data-card.md).

## The 2019 model as reported

Test table of the thesis (§3.4); a person is called M when the model's probability is
above the threshold.

| Threshold | True F | False M | False F | True M | Accuracy |
|---|---:|---:|---:|---:|---:|
| {{calc:default_threshold}} | {{thesis:CONFUSION.0.5.tn}} | {{thesis:CONFUSION.0.5.fp}} | {{thesis:CONFUSION.0.5.fn}} | {{thesis:CONFUSION.0.5.tp}} | {{calc:accuracy_05|pct1}} |
| {{thesis:TUNED_THRESHOLD}} | {{thesis:CONFUSION.0.42.tn}} | {{thesis:CONFUSION.0.42.fp}} | {{thesis:CONFUSION.0.42.fn}} | {{thesis:CONFUSION.0.42.tp}} | {{calc:accuracy_042|pct1}} |

The headline {{calc:accuracy_042|pct1}} is {{calc:correct_042|int}} correct out of
{{calc:scored_042|int}}. Calling everyone F gets {{calc:always_f_correct|int}} of
{{calc:scored_042|int}} right ({{calc:always_f_accuracy|pct1}}).

## The 2019 model reproduced

The same procedure on the 2019 feature table and on the 2026 faithful features of the same
people (same split, the same thesis terms mapped to the 2026 keys). The rerun's confusion
cells are not listed: a cell that counts a handful of people is never shown, so the card gives
accuracy and whether the rerun reproduced the thesis value.

| Item | Thesis | 2019 table | 2026 features |
|---|---:|---:|---:|
| Training rows | {{thesis:TRAIN_ROWS}} | {{metric:replication_2019:data.train_rows}} | {{metric:replication_2026:data.train_rows}} |
| Null AIC | {{thesis:NULL_AIC|f2}} | {{metric:replication_2019:step_null.start_aic|f2}} | {{metric:replication_2026:step_null.start_aic|f2}} |
| Thesis-model AIC | {{thesis:FINAL_AIC|f2}} | {{metric:replication_2019:model.aic|f2}} | {{metric:replication_2026:model.aic|f2}} |
| Test rows scored | {{calc:scored_042|int}} | {{metric:replication_2019:test.n_scored}} | {{metric:replication_2026:test.n_scored}} |
| Accuracy at the default threshold | {{calc:accuracy_05|pct1}} | {{metric:replication_2019:test.accuracy_at_0.5|pct1}} | {{metric:replication_2026:test.accuracy_at_0.5|pct1}} |
| Accuracy at the tuned threshold | {{calc:accuracy_042|pct1}} | {{metric:replication_2019:test.accuracy_at_0.42|pct1}} | {{metric:replication_2026:test.accuracy_at_0.42|pct1}} |
| Null AIC reproduced | - | {{agree:replication_2019:step_null.start_aic:thesis:NULL_AIC:4}} | {{agree:replication_2026:step_null.start_aic:thesis:NULL_AIC:4}} |
| Thesis-model AIC reproduced | - | {{agree:replication_2019:model.aic:thesis:FINAL_AIC:4}} | {{agree:replication_2026:model.aic:thesis:FINAL_AIC:4}} |
| Tuned-threshold accuracy reproduced | - | {{agree:replication_2019:test.accuracy_at_0.42:calc:accuracy_042:3}} | {{agree:replication_2026:test.accuracy_at_0.42:calc:accuracy_042:3}} |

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
| Largest \|estimate\| | {{calc:thesis_max_abs_estimate|f1}} | {{metric:replication_2019:separation.max_abs_estimate|f1}} | {{metric:replication_2026:separation.max_abs_estimate|f1}} |
| Largest standard error | {{calc:thesis_max_std_error|f1}} | {{metric:replication_2019:separation.max_std_error|f1}} | {{metric:replication_2026:separation.max_std_error|f1}} |
| Any training row fitted within one in a million of zero or one | - | {{metric:replication_2019:separation.share_fitted_extreme|yesno}} | {{metric:replication_2026:separation.share_fitted_extreme|yesno}} |
| Threshold chosen by cross-validation on training rows | - | {{metric:replication_2019:cv.threshold|f2}} | {{metric:replication_2026:cv.threshold|f2}} |
| Test accuracy at that threshold | - | {{metric:replication_2019:cv.test_accuracy|pct1}} | {{metric:replication_2026:cv.test_accuracy|pct1}} |
| M in the scored test set | {{calc:test_m|int}} | {{metric:replication_2019:test.n_m_scored}} | {{metric:replication_2026:test.n_m_scored}} |

- **Quasi-separation.** `msg_freq_ore.04` has an estimate of
  {{thesis:COEFFICIENTS.msg_freq_ore.04.0|f1}} with a standard error of
  {{thesis:COEFFICIENTS.msg_freq_ore.04.1|f1}}: an estimate that large is a sign that the fit
  pushed some people to a probability of almost exactly zero or one. The ratio of the two is an
  ordinary z of {{thesis:COEFFICIENTS.msg_freq_ore.04.2|f1}}, because the standard error is just as
  huge, so the table lists the estimate and the standard error, not their ratio.
- **The threshold was tuned on the test set.** {{thesis:TUNED_THRESHOLD}} was picked by scanning
  the test accuracy, so the reported accuracy is optimistic by construction.
- **Few men in the test set.** The scored test set held {{calc:test_m|int}} men; one man moves
  the sensitivity by {{calc:one_man_sensitivity|pct1}}, and the tuned model beats always-F by
  {{calc:correct_minus_always_f|int}} person.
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
| Elastic-net logit | {{param:cv_logit_enet_all:repetitions}} | {{m2026:cv_logit_enet_all:roc_auc|f3}} ({{m2026:cv_logit_enet_all:roc_auc_lo|f3}}-{{m2026:cv_logit_enet_all:roc_auc_hi|f3}}) | {{m2026:cv_logit_enet_all:pr_auc|f3}} ({{m2026:cv_logit_enet_all:pr_auc_baseline|f3}}) | {{m2026:cv_logit_enet_all:balanced_accuracy|f3}} | {{m2026:cv_logit_enet_all:brier_skill|f3}} | {{m2026:cv_logit_enet_all:calibration_slope|f2}} | {{m2026:cv_logit_enet_all:permutation_p|f3}} ({{m2026:cv_logit_enet_all:permutations}}) |
| LightGBM | {{param:cv_lightgbm_all:repetitions}} | {{m2026:cv_lightgbm_all:roc_auc|f3}} ({{m2026:cv_lightgbm_all:roc_auc_lo|f3}}-{{m2026:cv_lightgbm_all:roc_auc_hi|f3}}) | {{m2026:cv_lightgbm_all:pr_auc|f3}} ({{m2026:cv_lightgbm_all:pr_auc_baseline|f3}}) | {{m2026:cv_lightgbm_all:balanced_accuracy|f3}} | {{m2026:cv_lightgbm_all:brier_skill|f3}} | {{m2026:cv_lightgbm_all:calibration_slope|f2}} | {{m2026:cv_lightgbm_all:permutation_p|f3}} ({{m2026:cv_lightgbm_all:permutations}}) |
| Stepwise AIC | {{param:cv_stepwise_aic_all:repetitions}} | {{m2026:cv_stepwise_aic_all:roc_auc|f3}} ({{m2026:cv_stepwise_aic_all:roc_auc_lo|f3}}-{{m2026:cv_stepwise_aic_all:roc_auc_hi|f3}}) | {{m2026:cv_stepwise_aic_all:pr_auc|f3}} ({{m2026:cv_stepwise_aic_all:pr_auc_baseline|f3}}) | {{m2026:cv_stepwise_aic_all:balanced_accuracy|f3}} | {{m2026:cv_stepwise_aic_all:brier_skill|f3}} | {{m2026:cv_stepwise_aic_all:calibration_slope|f2}} | not run |

Which families carry the signal (ROC-AUC by feature set):

| Model | Facebook | Survey | All |
|---|---:|---:|---:|
| Elastic-net logit | {{m2026:cv_logit_enet_facebook:roc_auc|f3}} | {{m2026:cv_logit_enet_survey:roc_auc|f3}} | {{m2026:cv_logit_enet_all:roc_auc|f3}} |
| LightGBM | {{m2026:cv_lightgbm_facebook:roc_auc|f3}} | {{m2026:cv_lightgbm_survey:roc_auc|f3}} | {{m2026:cv_lightgbm_all:roc_auc|f3}} |
| Stepwise AIC | {{m2026:cv_stepwise_aic_facebook:roc_auc|f3}} | {{m2026:cv_stepwise_aic_survey:roc_auc|f3}} | {{m2026:cv_stepwise_aic_all:roc_auc|f3}} |

<!-- synthetic-only -->
In the light profile (the synthetic placeholder) stepwise AIC searches a capped candidate pool, so
its "All" and "Facebook" cells are one result, not an ablation.
<!-- /synthetic-only -->

How stable the 2019 selection was (`step()` on bootstrap resamples):

| Data | Resamples | Median model size | Resamples reproducing the full-data selection | Resamples whose fit failed |
|---|---:|---:|---:|---:|
| 2026 features | {{m2026:stability_2026:resamples}} | {{m2026:stability_2026:model_size_median}} | {{m2026:stability_2026:reproduced}} | {{m2026:stability_2026:glm_errors}} |
| 2019 table | {{m2026:stability_2019:resamples}} | {{m2026:stability_2019:model_size_median}} | {{m2026:stability_2019:reproduced}} | {{m2026:stability_2019:glm_errors}} |

## Limitations and ethics

The label is a binary profile field from the 2015-2017 exports, the sample is a few hundred Padova students, and
the classes are unbalanced. Nothing here describes a person's gender, and nothing here should be
used to infer it. Read [limitations and ethics](limitations-and-ethics.md) before quoting any
number from this card.
