# Limitations and ethics

What the models in this repository do not show, and why nothing here scores a new person. The
[model card](model-card.md) and the [data card](data-card.md) link here; every number below
carries the same source notes.

## The label is not gender

The label is the "Sesso"/"Gender" field of a Facebook profile in the 2015-2017 exports: a binary
choice that people filled in for a platform. It is not gender identity, and it leaves out everyone it did
not fit. A model that predicts it predicts a profile field.

## The sample is small and particular

About {{calc:sample|int}} people took part in the 2019 analysis, Padova students who chose to
hand over their Facebook data. No claim reaches other ages, places, platforms or years.

## The classes are unbalanced

The 2019 sample had {{thesis:HAND.s1_1.n_f.0|int}} F and {{thesis:HAND.s1_1.n_m.0|int}} M. On the
thesis test set, calling everyone F scores {{calc:always_f_accuracy|pct1}}, so accuracy alone
flatters any model: the thesis's headline {{calc:accuracy_042|pct1}} is
{{calc:correct_minus_always_f|int}} person better than that baseline.

## What a prediction means

A model here finds activity patterns that go with a profile field in this sample. That is
correlation, not cause, and not a trait of a person. Models like these can profile, target or
out people. That is why the repository publishes aggregates only, ships no fitted model, and has
no endpoint that scores someone new.

## The thesis's flaws

Three of the four are measured, in the model card; the fourth, the name of the ratios, is a fact
about a label and has nothing to measure.

- **Quasi-separation (measured):** `msg_freq_ore.04` has an estimate of
  {{thesis:COEFFICIENTS.msg_freq_ore.04.0|f1}} with a standard error of
  {{thesis:COEFFICIENTS.msg_freq_ore.04.1|f1}}; the model card measures the separation of the
  refitted model.
- **A threshold tuned on the test set (measured):** {{thesis:TUNED_THRESHOLD}} was chosen by scanning test
  accuracy; the model card shows the threshold that cross-validation on the training rows picks.
- **A test set with {{calc:test_m|int}} men (measured):** the tuned model beats always-F by
  {{calc:correct_minus_always_f|int}} person ({{calc:correct_042|int}} against
  {{calc:always_f_correct|int}} of {{calc:scored_042|int}}), and one man moves the sensitivity by
  {{calc:one_man_sensitivity|pct1}}.
- **Odds ratios printed as hazard ratios (a labelling fact, not measured):** a logistic model
  estimates odds; the remake reports `exp(β)` and, for shares, `exp(0.01 β)`, under their right
  name.

## What the remake fixes, and what it cannot

Nested cross-validation, thresholds chosen inside the folds, calibration and a permutation test
(2b) fix the method. No method fixes the label or the sample: the remake measures how much
signal there is in this dataset, and nothing beyond it.
