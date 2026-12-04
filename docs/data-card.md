> **Synthetic placeholder.** The numbers below come from the synthetic dataset, the thesis and hand-entered facts, not from the participants' data. The repository owner renders this document again from the private results (`fbgc ml cards --source private`).

# Data card: the DPSS Facebook exports and questionnaires

What the data is, where it came from, how it is protected, and what it cannot tell. The models
built on it are described in the [model card](model-card.md); the limits of both are in
[limitations and ethics](limitations-and-ethics.md).

## Provenance

- **Study:** the DPSS study at the University of Padova. Participants, mostly students, handed
  in the HTML export of their own Facebook account (downloaded between 2015 and 2017) and filled
  in personality and social-media questionnaires.
- **Waves:** two collection waves; the wave of each person is kept.
- **2019 inputs:** the thesis read three R tables: profile information (code and gender),
  the Facebook activity features computed from the exports, and the questionnaire scales. The
  remake recomputes the activity features from the HTML exports themselves.

## Consent

Participants handed in their exports and questionnaires for the DPSS study. The people they
wrote to did not consent to anything, so no message text, name or contact ever leaves the
owner's machine, and contacts appear only as counts.

- Consent wording: participants gave informed consent to the research use of their Facebook exports and questionnaire answers under the DPSS study protocol; the signed forms are held by the department[^1]
- Publication status (launch gate): not yet passed: the real results stay on the owner's machine and are not published until the written approval required by parent spec rule ten is on file[^2]

The cards claim nothing about consent beyond these two entries.

## Privacy layers

- **Two zones.** Raw exports and every per-person table stay in a private folder outside the
  repository. Only aggregates and synthetic data are public.
- **Pseudonyms.** Participants are known by P-IDs that an HMAC ranks; no mapping file exists.
- **Generalisation.** Age bands instead of birth dates; no dates at all; friend counts rounded to
  10[^3]; relationship categories with rare ones merged.
- **k-anonymity.** Every combination of age band, gender, wave and relationship holds at least
  5[^4] people.
- **Checks.** A scrub check refuses identifying text in the anonymized tables, and a leak guard
  refuses participant codes and P-IDs in every committed file.
- **Synthetic data.** The public dataset is sampled from aggregates (quantiles, missing rates,
  rank correlations shrunk by 0.25[^5]); a distance-to-closest-record check at
  the 5[^6]th percentile must pass before it
  is written.

## Fields

The [feature catalogue](../catalogue/features.yaml) lists 577[^7] features in
14[^8] families: 539[^9] faithful Facebook features (the 2019
definitions, 440[^10] of them dictionary word counts) and
38[^11] questionnaire scales.

- The 2019 observation window was 12[^12] months, not the
  6[^13] the theses state: the remake matches the 2019 table best with the
  longer window.
- Extraction agreement with the 2019 table, over 323[^14] profiles:
  70.4%[^15] of values match exactly, and the median correlation per family
  runs from 0.954[^16] to 0.997[^17]
  ([golden report](extraction-golden-report.md)).

## The label

The label is the profile's "Sesso"/"Gender" field in the 2015-2017 exports, a binary self-report
made for a platform. It agrees with the 2019 label for 100.0%[^18] of
342[^19] profiles. People with another value or none are left out of every model.

## Counts

From the participants table of this render (marginal counts only). No count is shown when it, or
the number of people left out of it, is below 5[^20], so a small
group cannot be found by subtraction:

| Group | People |
|---|---:|
| Everyone | 367[^21] |
| Wave one | 102[^22] |
| Wave two | 265[^23] |
| Label F | 288[^24] |
| Label M | 79[^25] |
| With questionnaire scores | 359[^26] |

## Known biases

- **Who:** Padova students, mostly young, who chose to hand over their Facebook data.
- **Balance:** 80.6%[^27] of the 2019 sample were F.
- **Language and time:** Italian-language accounts on the Facebook of 2015-2017.
- **Contacts:** the gender of a contact is guessed from the first name with binary
  dictionaries, with an `unknown` class for names they do not cover.
- **Extraction:** some 2019 features cannot be recomputed exactly (see the golden report).
- **Synthetic data:** rows are new, not copied; identities that hold for real people (hour
  shares summing to one) do not hold, and the synthetic labels carry only the signal the copula
  encodes. Synthetic numbers are not findings.

## Sources

[^1]: facts.yaml `consent_wording`: the repository owner, from the DPSS consent form
[^2]: facts.yaml `launch_gate`: the repository owner, the launch-gate decision (parent spec rule 10)
[^3]: facts.yaml `friend_rounding`: fbgc_pipeline/anonymize/tables.py, ROUNDED_TO_TEN
[^4]: constant `K_MIN` in fbgc_pipeline/anonymize/k_anonymity.py
[^5]: facts.yaml `synthetic_shrinkage`: data/synthetic/README.md (fbgc synth-data --shrinkage 0.25)
[^6]: constant `PERCENTILE` in fbgc_pipeline/synthetic/privacy_check.py
[^7]: catalogue/features.yaml: total
[^8]: catalogue/features.yaml: families
[^9]: catalogue/features.yaml: origin 2019
[^10]: catalogue/features.yaml: family dictionary
[^11]: catalogue/features.yaml: origin survey
[^12]: facts.yaml `window_months_2019`: docs/extraction-golden-report.md (options faithful_12m_correct, the best match)
[^13]: facts.yaml `window_months_theses`: the 2019 theses, which describe a six-month observation window
[^14]: facts.yaml `golden_profiles`: docs/extraction-golden-report.md, profiles compared
[^15]: facts.yaml `golden_exact_rate`: docs/extraction-golden-report.md, overall exact-match rate
[^16]: facts.yaml `golden_median_r_low`: docs/extraction-golden-report.md, lowest family median correlation (messages)
[^17]: facts.yaml `golden_median_r_high`: docs/extraction-golden-report.md, highest family median correlation (wall)
[^18]: facts.yaml `label_agreement`: docs/extraction-golden-report.md, gender label agreement with 2019
[^19]: facts.yaml `label_profiles`: docs/extraction-golden-report.md, profiles with a 2019 gender label
[^20]: constant `MIN_CELL` in fbgc_ml/cards/safety.py
[^21]: data/synthetic/participants.csv: total
[^22]: data/synthetic/participants.csv: wave = 1
[^23]: data/synthetic/participants.csv: wave = 2
[^24]: data/synthetic/participants.csv: gender = F
[^25]: data/synthetic/participants.csv: gender = M
[^26]: data/synthetic/participants.csv: has_survey
[^27]: derived: n_f / (n_m + n_f) of thesis HAND s1_1
