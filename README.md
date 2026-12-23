# Teaching Robots by Showing, Telling, or Grading — open data and code

De-identified data and the complete analysis pipeline for a within-subjects study of how
the abstraction level of a teaching method shapes non-experts' trust in robot policies.

**17 participants · 306 trials · 3 teaching methods ×
3 tasks × 2 difficulty levels, fully within-subjects.**

## Layout

```
data/
  trials.csv         one row per participant × trial (306 rows) — the analysis table
  participants.csv   one row per participant
  survey_items.csv   one row per questionnaire item response
  demographics.csv   pre-study questionnaire, de-identified (14 of 17 participants)
  codebook.csv       every column in trials.csv explained, with units and provenance
figures/             the paper's figures, with LaTeX captions
code/                the pipeline that produced all of the above
```

Start with `data/codebook.csv`. Every column is defined there.

## Reproducing the analysis

```bash
cd code
pip install -r requirements.txt
python run_pipeline.py all
```

The pipeline runs in six stages (`ingest`, `tidy`, `analyse`, `figures`, `plates`,
`report`), each of which also runs on its own. `src/hci_pipeline/analyse.py` documents
the statistical plan; `src/hci_pipeline/config.py` holds every study-specific constant.

Note that `ingest` expects the raw Kite platform export, which is **not** part of this
release — it carries account identifiers. The tables in `data/` are its output, so the
analysis stages reproduce from them directly.

## Design as run

3 teaching methods (demonstration, language, reward) × 3 tasks (place, sort, stack) ×
2 difficulties (medium, hard) = 18 trials per participant, Williams-square
counterbalanced and interleaved.

Primary inference is a within-participant randomisation test: condition labels are
permuted inside each participant, which is exact under this design and does not rely on
large-sample theory. A subject-level repeated-measures ANOVA is reported alongside as
the conservative, population-generalising test, and any disagreement between the two is
stated rather than resolved silently.

## Participant identifiers

Participants are `P01`–`P17`, assigned sequentially over the
analysed sample. These are **not** enrolment identifiers: the study went out to more
people than completed it, and enrolment ids would disclose that through their gaps. The
mapping back to enrolment ids is not published.

## De-identification

No direct identifier is present in any file. Removed before release: account and
participant UUIDs, email addresses, IP addresses, geolocation, Qualtrics response ids,
and all absolute timestamps (times are seconds relative to each participant's own first
event). Free-text responses are scrubbed of emails, URLs, IPs and phone numbers.

From the demographics specifically: exact ages are banded, and free-text job titles are
removed entirely — at this sample size a specific job title plus age and gender is
identifying on its own. `data/demographics.csv` retains the categorical measures the
analysis uses.

`PII_SCAN.txt` records an automated re-scan of every file in this bundle.

**Demographics coverage.** 14 of 17 participants completed the pre-study questionnaire; P05, P11, P15 did not. Those values are missing, never imputed.

## Known limitations

These are documented at length in the paper; the ones that bear on reuse:

- **Policy outcomes are single Bernoulli draws.** `policy_success` is the one rollout the
  participant watched, not a measured success rate over repeated rollouts. Calibration
  measures computed from it carry substantial irreducible sampling variance.
- **Policy provenance in the demonstration condition.** On some trials the participant's
  recorded trajectory failed to persist and the trainer substituted a ground-truth plan.
  `policy_source` distinguishes these (`demo` and `demo_replay` are participant-authored;
  `demo_fallback` and `error_fallback` are not). Analyses of outcome measures in the
  demonstration condition should account for this.
- **Reward-condition policies always receive the ground-truth pick-and-place plan**, with
  the participant's specification tuning execution parameters only. Success rates are
  therefore not directly comparable across teaching methods as a measure of teaching
  quality.
- **Attention checks** were administered twice per participant. The instructed-response
  check has a low pass rate attributable to its presentation; see the paper.

## Licence

Code (`code/`) is MIT — see `LICENSE-CODE.txt`.
Data (`data/`) and figures are CC BY 4.0 — see `LICENSE-DATA.txt`, which adds a
condition prohibiting re-identification attempts.

*Licence choices are the authors' defaults and should be confirmed against institutional
policy before publication.*

## Citation

See `CITATION.cff`.

Published by [Kite](https://kiteml.com).
