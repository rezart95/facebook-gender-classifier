> **Synthetic placeholder.** The numbers below come from the synthetic dataset, the thesis and hand-entered facts, not from the participants' data. The repository owner renders this document again from the private results (`fbgc ml cards --source private`).

# Limitations and ethics

What the models in this repository do not show, and why nothing here scores a new person. The
[model card](model-card.md) and the [data card](data-card.md) link here; every number below
carries the same source notes.

## The label is not gender

The label is the "Sesso"/"Gender" field of a Facebook profile in the 2015-2017 exports: a binary
choice that people filled in for a platform. It is not gender identity, and it leaves out everyone it did
not fit. A model that predicts it predicts a profile field.

## The sample is small and particular

About 324[^1] people took part in the 2019 analysis, Padova students who chose to
hand over their Facebook data. No claim reaches other ages, places, platforms or years.

## The classes are unbalanced

The 2019 sample had 261[^2] F and 63[^3] M. On the
thesis test set, calling everyone F scores 79.0%[^4], so accuracy alone
flatters any model: the thesis's headline 80.6%[^5] is
1[^6] person better than that baseline.

## What a prediction means

A model here finds activity patterns that go with a profile field in this sample. That is
correlation, not cause, and not a trait of a person. Models like these can profile, target or
out people. That is why the repository publishes aggregates only, ships no fitted model, and has
no endpoint that scores someone new.

## The thesis's flaws

Three of the four are measured, in the model card; the fourth, the name of the ratios, is a fact
about a label and has nothing to measure.

- **Quasi-separation (measured):** `msg_freq_ore.04` has an estimate of
  -1633.6[^7] with a standard error of
  481.7[^8]; the model card measures the separation of the
  refitted model.
- **A threshold tuned on the test set (measured):** 0.42[^9] was chosen by scanning test
  accuracy; the model card shows the threshold that cross-validation on the training rows picks.
- **A test set with 13[^10] men (measured):** the tuned model beats always-F by
  1[^6] person (50[^11] against
  49[^12] of 62[^13]), and one man moves the sensitivity by
  7.7%[^14].
- **Odds ratios printed as hazard ratios (a labelling fact, not measured):** a logistic model
  estimates odds; the remake reports `exp(β)` and, for shares, `exp(0.01 β)`, under their right
  name.

## What the remake fixes, and what it cannot

Nested cross-validation, thresholds chosen inside the folds, calibration and a permutation test
(2b) fix the method. No method fixes the label or the sample: the remake measures how much
signal there is in this dataset, and nothing beyond it.

## Sources

[^1]: derived: n_m + n_f of thesis HAND s1_1 (§1.1)
[^2]: thesis constant `HAND.s1_1.n_f.0` (fbgc_ml/replication/thesis.py)
[^3]: thesis constant `HAND.s1_1.n_m.0` (fbgc_ml/replication/thesis.py)
[^4]: derived: (tn + fp) / scored, calling everyone F (thesis CONFUSION)
[^5]: derived: (tn + tp) / scored at 0.42 (thesis CONFUSION)
[^6]: derived: (tn + tp) - (tn + fp) at 0.42, the model's lead over always-F (thesis CONFUSION)
[^7]: thesis constant `COEFFICIENTS.msg_freq_ore.04.0` (fbgc_ml/replication/thesis.py)
[^8]: thesis constant `COEFFICIENTS.msg_freq_ore.04.1` (fbgc_ml/replication/thesis.py)
[^9]: thesis constant `TUNED_THRESHOLD` (fbgc_ml/replication/thesis.py)
[^10]: derived: fn + tp (thesis CONFUSION)
[^11]: derived: tn + tp at 0.42 (thesis CONFUSION)
[^12]: derived: the F rows of the 2019 test table, tn + fp (thesis CONFUSION)
[^13]: derived: tn + fp + fn + tp at 0.42 (thesis CONFUSION)
[^14]: derived: 1 / (fn + tp), the sensitivity one man moves (thesis CONFUSION)
