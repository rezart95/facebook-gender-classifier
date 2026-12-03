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

- Consent wording: {{fact:consent_wording}}
- Publication status (launch gate): {{fact:launch_gate}}

The cards claim nothing about consent beyond these two entries.

## Privacy layers

- **Two zones.** Raw exports and every per-person table stay in a private folder outside the
  repository. Only aggregates and synthetic data are public.
- **Pseudonyms.** Participants are known by P-IDs that an HMAC ranks; no mapping file exists.
- **Generalisation.** Age bands instead of birth dates; no dates at all; friend counts rounded to
  {{fact:friend_rounding}}; relationship categories with rare ones merged.
- **k-anonymity.** Every combination of age band, gender, wave and relationship holds at least
  {{code:fbgc_pipeline.anonymize.k_anonymity.K_MIN}} people.
- **Checks.** A scrub check refuses identifying text in the anonymized tables, and a leak guard
  refuses participant codes and P-IDs in every committed file.
- **Synthetic data.** The public dataset is sampled from aggregates (quantiles, missing rates,
  rank correlations shrunk by {{fact:synthetic_shrinkage}}); a distance-to-closest-record check at
  the {{code:fbgc_pipeline.synthetic.privacy_check.PERCENTILE}}th percentile must pass before it
  is written.

## Fields

The [feature catalogue](../catalogue/features.yaml) lists {{catalogue:total}} features in
{{catalogue:families}} families: {{catalogue:origin.2019}} faithful Facebook features (the 2019
definitions, {{catalogue:family.dictionary}} of them dictionary word counts) and
{{catalogue:origin.survey}} questionnaire scales.

- The 2019 observation window was {{fact:window_months_2019}} months, not the
  {{fact:window_months_theses}} the theses state: the remake matches the 2019 table best with the
  longer window.
- Extraction agreement with the 2019 table, over {{fact:golden_profiles}} profiles:
  {{fact:golden_exact_rate|pct1}} of values match exactly, and the median correlation per family
  runs from {{fact:golden_median_r_low|f3}} to {{fact:golden_median_r_high|f3}}
  ([golden report](extraction-golden-report.md)).

## The label

The label is the profile's "Sesso"/"Gender" field in the 2015-2017 exports, a binary self-report
made for a platform. It agrees with the 2019 label for {{fact:label_agreement|pct1}} of
{{fact:label_profiles}} profiles. People with another value or none are left out of every model.

## Counts

From the participants table of this render (marginal counts only). No count is shown when it, or
the number of people left out of it, is below {{code:fbgc_ml.cards.safety.MIN_CELL}}, so a small
group cannot be found by subtraction:

| Group | People |
|---|---:|
| Everyone | {{people:total}} |
| Wave one | {{people:wave.1}} |
| Wave two | {{people:wave.2}} |
| Label F | {{people:gender.F}} |
| Label M | {{people:gender.M}} |
| With questionnaire scores | {{people:has_survey}} |

## Known biases

- **Who:** Padova students, mostly young, who chose to hand over their Facebook data.
- **Balance:** {{calc:share_f|pct1}} of the 2019 sample were F.
- **Language and time:** Italian-language accounts on the Facebook of 2015-2017.
- **Contacts:** the gender of a contact is guessed from the first name with binary
  dictionaries, with an `unknown` class for names they do not cover.
- **Extraction:** some 2019 features cannot be recomputed exactly (see the golden report).
- **Synthetic data:** rows are new, not copied; identities that hold for real people (hour
  shares summing to one) do not hold, and the synthetic labels carry only the signal the copula
  encodes. Synthetic numbers are not findings.
