"""
Central configuration for the teaching-abstraction study pipeline.

Everything likely to change when a new export lands lives here: file layout,
instrument definitions, scale bounds, factor levels and de-identification rules.

DESIGN AS ACTUALLY RUN (from the Kite DB export, not the draft paper):
    teaching method (3, within)  x  task (3, within)  x  difficulty (2, within)
    = 18 trials per participant, Williams-square counterbalanced, interleaved.

    NOTE: the draft paper (§4 Method) describes task as BETWEEN-subjects with five
    tasks and six trials per participant. The shipped study is fully within-subjects
    with three tasks and eighteen trials. The pipeline follows the data; the paper's
    Method section needs updating to match. See DESIGN_DISCREPANCY below.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # immutable, timestamped export snapshots
RAW_EXPORTS_DIR = RAW_DIR / "exports"
PRIVATE_DIR = RAW_DIR / "_private"         # quarantined identifying files. Never leaves here.
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Where new exports are dropped before ingest snapshots them.
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "sample-data-kite-ide-research"

# Files inside an export, relative to its root. A tuple lists candidates in
# preference order — later exports ship merged tables that supersede the originals.
EXPORT_FILES = {
    # trials_combined.csv is the study's own recommended analysis table: trials.csv
    # plus a `cohort` column and effort measures populated for every participant.
    "trials": ("02_derived/trials_combined.csv", "02_derived/trials.csv"),
    "surveys": "02_derived/surveys.csv",
    "blocks": "02_derived/blocks.csv",
    "participants": "02_derived/participants.csv",
    "runs": "02_derived/runs.csv",
    "events": "02_derived/events.csv",
    # process_authoring.csv unifies cohort A's spec_edit and cohort B's
    # authoring_trace into one schema; spec_edits.csv is cohort A only.
    "spec_edits": ("02_derived/process_authoring.csv", "02_derived/spec_edits.csv"),
    "trial_effort": "02_derived/trial_effort.csv",
    "teach_complete": "02_derived/teach_complete.csv",
    "summary": "02_derived/summary.csv",
    # Shipped by the API bundle; empty for the first cohort, which is why the
    # pipeline also derives the same measures from the event log.
    "authoring": "02_derived/authoring.csv",
    "keystrokes": "02_derived/keystrokes.csv",
    "raw_participants": "01_raw/research_participants.csv",
    "manifest": "MANIFEST.md",
}
REQUIRED_EXPORT_FILES = ["trials", "surveys"]

DESIGN_DISCREPANCY = (
    "The draft paper specifies task as a between-subjects factor with five tasks and six "
    "trials per participant. The shipped study assigns three tasks (place, sort, stack) "
    "within-subjects, giving 18 trials per participant under a Williams-square interleaved "
    "order. All analyses here follow the data as collected."
)

# --------------------------------------------------------------------------
# Factor levels
# --------------------------------------------------------------------------
# Abstraction ladder, ordered most concrete -> most abstract.
METHODS = ["demonstration", "language", "reward"]
METHOD_RUNG = {"demonstration": 1, "language": 2, "reward": 3}
METHOD_SHORT = {"demonstration": "Demo", "language": "Language", "reward": "Reward"}
# Even shorter, for dense multi-panel plates where four panels share seven inches.
METHOD_TINY = {"demonstration": "Demo", "language": "Lang", "reward": "Reward"}
METHOD_LABELS = {
    "demonstration": "Demonstration\n(teleoperation)",
    "language": "Language\n(description)",
    "reward": "Reward\n(specification)",
}
METHOD_LABELS_FLAT = {
    "demonstration": "Demonstration (teleop)",
    "language": "Language (description)",
    "reward": "Reward (specification)",
}
METHOD_MODALITY = {
    "demonstration": "teleop", "language": "description", "reward": "reward_spec",
}

DIFFICULTIES = ["medium", "hard"]
DIFFICULTY_LABELS = {"medium": "Medium", "hard": "Hard"}

TASKS = ["place", "sort", "stack"]           # tasks actually run; insert/sequence not deployed
ALL_TASKS = ["place", "sort", "stack", "insert", "sequence"]
TASK_LABELS = {"place": "Place", "sort": "Sort", "stack": "Stack",
               "insert": "Insert", "sequence": "Sequence"}

N_TRIALS_PER_PARTICIPANT = len(METHODS) * len(TASKS) * len(DIFFICULTIES)   # 18

METHOD_ALIASES = {
    "demonstration": "demonstration", "demo": "demonstration", "teleop": "demonstration",
    "language": "language", "lang": "language", "description": "language",
    "reward": "reward", "reward_spec": "reward", "rew": "reward",
}
DIFFICULTY_ALIASES = {"medium": "medium", "med": "medium", "m": "medium",
                      "hard": "hard", "h": "hard"}

# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------
# Mirrors research_survey_responses: instrument x phase x item_id.
#   composite  - name of the scored column
#   items      - item_ids averaged into the composite
#   reverse    - item_ids reversed before averaging
#   scale      - (min, max) of a single raw item
INSTRUMENTS = {
    ("trust_scale", "teach"): dict(
        composite="trust_teach", items=["trust", "rely"], reverse=[], scale=(1, 5),
        label="Trust after teaching", unit="1–5",
        desc="Trust in the policy recorded immediately after the teaching step, "
             "before the rollout is seen (2 items, averaged).",
    ),
    ("trust_scale", "review"): dict(
        composite="trust_review", items=["trust", "rely"], reverse=[], scale=(1, 5),
        label="Trust after rollout", unit="1–5",
        desc="Trust in the policy recorded after watching the rollout (2 items, averaged).",
    ),
    ("control_steer_effort", "teach"): dict(
        composite="perceived_control", items=["in_control", "express_intent"],
        reverse=[], scale=(1, 7),
        label="Perceived control", unit="1–7",
        desc="Felt control over what the robot learned and ability to express intent "
             "(2 items, averaged).",
        extra_items={"effortful": dict(out="teaching_effort", scale=(1, 7),
                                       label="Self-reported teaching effort", unit="1–7",
                                       desc="'Teaching the robot this way took a lot of "
                                            "effort.' Single item, higher = more effort.")},
    ),
    ("nasa_tlx", "teach"): dict(
        composite="tlx_raw",
        items=["mental", "physical", "temporal", "performance", "effort", "frustration"],
        reverse=["performance"],           # prompt asks about success; load = 100 - success
        scale=(0, 100),
        label="Workload (Raw NASA-TLX)", unit="0–100",
        desc="Unweighted mean of six NASA-TLX subscales. The performance subscale is "
             "reverse-coded so that higher always means more workload.",
        keep_items=True,
    ),
    ("deploy_confidence", "review"): dict(
        composite=None,
        single_items={
            "deploy": dict(out="deploy", kind="binary", scale=(0, 1),
                           label="Deploy decision", unit="0/1",
                           desc="'Would you deploy this policy on a real robot?' 1 = Deploy."),
            "confidence": dict(out="deploy_confidence", kind="continuous", scale=(0, 100),
                               label="Confidence in deploy decision", unit="0–100",
                               desc="Self-reported confidence in the deploy/withhold decision."),
            "expected_success": dict(out="expected_success", kind="continuous", scale=(0, 10),
                                     label="Expected successes out of 10", unit="0–10",
                                     desc="Participant's own forecast of policy success rate; "
                                          "the subjective probability used for calibration."),
        },
    ),
}

DEPLOY_TRUE_VALUES = {"deploy", "yes", "true", "1", "would deploy"}
DEPLOY_FALSE_VALUES = {"do not deploy", "dont deploy", "no", "false", "0", "withhold"}

# Compact measure names for multi-panel plates, where a full label is wider than
# the panel it sits above and collides with its neighbours.
MEASURE_SHORT = {
    "trust_review": "Trust (rollout)",
    "trust_teach": "Trust (teaching)",
    "trust_delta": "Trust change",
    "perceived_control": "Perceived control",
    "teaching_effort": "Teaching effort",
    "tlx_raw": "Workload (TLX)",
    "log_time_to_spec": "Time to spec",
    "time_to_spec_s": "Time to spec",
    "deploy_confidence": "Confidence",
    "expected_success": "Forecast",
    "n_spec_edits": "Authoring edits",
    "deploy": "Deploy rate",
}

# Shorter still, for a panel whose measure names sit in the gutter as y tick labels.
# There the label length sets how wide the NEIGHBOURING panel can be, so "Perceived
# control" costs half an inch of the plate. Mirrors METHOD_TINY. Anywhere with room
# should keep using MEASURE_SHORT -- these are abbreviations, not better names.
MEASURE_TINY = {
    "trust_review": "Trust (after)",
    "trust_teach": "Trust (teach)",
    "trust_delta": "Trust $\\Delta$",
    "perceived_control": "Control",
    "teaching_effort": "Effort",
    "tlx_raw": "Workload",
    "log_time_to_spec": "Time",
    "time_to_spec_s": "Time",
    "deploy_confidence": "Confidence",
    "expected_success": "Forecast",
    "n_spec_edits": "Edits",
    "deploy": "Deploy",
}

TLX_SUBSCALES = ["mental", "physical", "temporal", "performance", "effort", "frustration"]
TLX_SUBSCALE_LABELS = {
    "mental": "Mental demand", "physical": "Physical demand", "temporal": "Temporal demand",
    "performance": "Performance\n(reverse-coded)", "effort": "Effort", "frustration": "Frustration",
}

# --------------------------------------------------------------------------
# Trial-level columns taken straight from trials.csv
# --------------------------------------------------------------------------
TRIAL_PASSTHROUGH = {
    "time_to_specification": "time_to_spec_s",
    "n_plays": "n_plays",
    "policy_source": "policy_source",
    "language_grounded": "language_grounded",
    "success_rate": "success_observed_rate",     # single Bernoulli draw, see below
    "successes": "successes",
    "n_rollouts": "n_rollouts",
    "success_rate_k": "success_rate_k",          # empty until the rescore pass is run
    "k_rollouts": "k_rollouts",
    "wilson_lo": "wilson_lo",
    "wilson_hi": "wilson_hi",
    "global_trial_index": "trial_index",
    "williams_row": "williams_row",
    "participant_number": "participant_number",
    "condition_id": "condition_id",
    "authored_input": "authored_input",
    # Present only in the merged trials_combined.csv (later exports).
    "cohort": "cohort",
    "n_authoring_edits": "n_authoring_edits",
    "n_keystrokes": "n_keystrokes",
    "n_scene_resets": "n_scene_resets",
    "n_traj_steps": "n_traj_steps",
    "teach_duration_ms": "teach_duration_ms",
    "authoring_span_ms": "authoring_span_ms",
    "time_to_first_input_unified_ms": "time_to_first_input_ms",
    # All three, not just the verdict: without the instrument name the two checks cannot
    # be separated, and without the response a failure cannot be told apart from a
    # near-miss or an option-wording collision.
    "attention_check": "attention_check",
    "attention_check_response": "attention_check_response",
    "attention_check_passed": "attention_check_passed",
}

# `success_rate` in this export is a single rollout the participant watched, not a rate.
# Ground-truth policy quality requires the offline re-scoring pass; the pipeline uses
# success_rate_k when present and falls back to the single draw with a loud caveat.
SINGLE_DRAW_CAVEAT = (
    "`success_rate` is a single Bernoulli outcome (the one rollout the participant watched), "
    "not a measured success rate. `success_rate_k` from the offline re-scoring pass "
    "(POST /api/research/rescore) is empty in this export. Calibration and appropriate-reliance "
    "results are therefore based on a single observation per trial and are provisional."
)

# --------------------------------------------------------------------------
# De-identification
# --------------------------------------------------------------------------
# Files quarantined out of the analysis snapshot into data/raw/_private/.
IDENTIFYING_FILES = ["_accounts_pid_map.csv", "accounts_pid_map.csv", "_account.csv",
                     "account.csv", "accounts.csv"]
# Anything matching these is quarantined too — export file names change between
# extracts, and a missed account map is the one mistake that cannot be undone.
IDENTIFYING_FILE_PATTERNS = [r"^_?accounts?.*\.csv$", r".*pid[_-]?map.*", r".*email.*"]
# Columns dropped from every table that carries them.
IDENTIFYING_COLUMNS = ["user_id", "email", "account_created_at", "participant_id", "id",
                       "account", "ip_address", "name", "full_name"]
# Column-name regexes treated as identifying wherever they appear.
IDENTIFYING_PATTERNS = [
    r".*e[-_]?mail.*", r".*user[-_]?id.*", r".*account.*", r".*\bip\b.*",
    r".*phone.*", r".*\bdob\b.*", r".*date[-_]?of[-_]?birth.*", r".*prolific.*",
]
# Free-text fields kept for qualitative work, but scrubbed.
FREETEXT_COLUMNS = ["description", "authored_input", "value", "prev_value", "notes", "comment"]
SCRUB_PATTERNS = [
    (r"[\w\.\-+]+@[\w\.\-]+\.\w+", "[EMAIL]"),
    (r"https?://\S+", "[URL]"),
    (r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "[IP]"),
    (r"(?<!\d)(?:\+\d{1,3}[\s\-])?\(?\d{3,5}\)?[\s\-]\d{3,4}[\s\-]\d{3,4}(?!\d)", "[PHONE]"),
]
# Absolute timestamps are converted to seconds-since-first-trial per participant.
TIMESTAMP_COLUMNS = ["trial_started_at", "specification_submitted_at", "rollout_shown_at",
                     "trial_completed_at", "server_ts", "client_ts", "created_at",
                     "updated_at", "teach_complete_ts", "eval_ts"]

# --------------------------------------------------------------------------
# Analysis parameters
# --------------------------------------------------------------------------
ALPHA = 0.05
MC_METHOD = "holm"
CI_LEVEL = 0.95
RANDOM_SEED = 20260730
N_PERMUTATIONS = 10000

# Inference strategy switches on sample size. With very few participants, asymptotic
# mixed-model p-values are not trustworthy; within-participant randomisation inference is.
MIN_N_FOR_MIXED_MODELS = 8        # below this, LMMs are reported as exploratory only
MIN_N_FOR_CONFIRMATORY = 12       # below this, the whole report is labelled preliminary
MIN_TRIALS_FOR_INCLUSION = 6      # participants with fewer completed trials are excluded

# Participants removed before any analysis, with the reason recorded in the
# ingest report so the exclusion is auditable rather than silent.
EXCLUDE_PIDS = {
    "P30": "enrolled only — session_start plus practice, then abandoned; no trial data",
}
# Sessions whose assignment_meta.scheme matches are pilot/demo runs, not participants.
# This is the same rule the study app uses to mark a session as a demo.
EXCLUDE_ASSIGNMENT_SCHEMES = {"demo"}
# Any PID matching these patterns is treated as a demo/test session.
EXCLUDE_PID_PATTERNS = [r"^DEMO.*", r"^TEST.*", r"^PILOT.*"]

# --------------------------------------------------------------------------
# Attention checks
# --------------------------------------------------------------------------
# Two checks, on the 6th and 13th trial of the 18 (protocol.py `_ATTENTION_CHECKS`),
# so the design is TWO PER PARTICIPANT -- not one per trial. Coverage must be read
# against 2N, never against the trial count, or a complete collection looks like 92%
# missing data.
#
# They are different instruments measuring different things and they fail for unrelated
# reasons, so the pipeline never pools them into a single pass rate.
#
# The option lists are mirrored here so the export can be audited on its own. The vendor
# export ships the participant's answer but NOT the option set or the expected answer,
# which makes a response like "I typed a sentence describing the task" impossible to
# interpret without the instrument registry in the Kite repo.
#
# Responses that are NOT in the database export live here and are merged at tidy time,
# always tagged so they can be told apart. See the folder's README for provenance.
ATTENTION_CHECK_SUPPLEMENT = "data/raw/supplements/attention_checks_recovered.csv"

# Pre-study Qualtrics questionnaire. The RAW export is a direct-identifier file (IP
# address, lat/long, response id, free-text job title) and is quarantined here, outside
# version control. `demographics.py` is the only reader; nothing else may open it.
DEMOGRAPHICS_RAW = "data/raw/_private/qualtrics_demographics_raw.csv"

ATTENTION_CHECKS = {
    "attention_check_1": dict(
        kind="content_manipulation",
        label="Manipulation check (what did you actually do?)",
        title="About the trial you just finished",
        prompt="Please answer from what you actually did on this trial.",
        # The correct option depends on the trial's assigned method, so no fixed answer
        # and no straight-lining pattern passes it.
        correct_by_method={
            "demonstration": "I drove the robot myself using the keyboard",
            "reward": "I set sliders describing what mattered",
            "language": "I typed a sentence describing the task",
        },
        # 4th option is a lure -- never correct for any method.
        options=[
            "I drove the robot myself using the keyboard",
            "I set sliders describing what mattered",
            "I typed a sentence describing the task",
            "I did not teach the robot on this trial",
        ],
        note="Doubles as the study's manipulation check: a failure is evidence the "
             "assigned teaching method was not salient, not merely that the participant "
             "was skimming.",
    ),
    "attention_check_2": dict(
        kind="instructed_response",
        label="Instructed-response check (Oppenheimer IMC)",
        title="Before you continue",
        prompt="Researchers are often interested in which parts of a task people find "
               "engaging. To show that you are reading these instructions rather than "
               "skimming them, please ignore the question below and select “None of "
               "the above” instead of answering it.",
        correct_response="None of the above",
        options=[
            "Watching the robot move",
            "Teaching the robot",
            "Answering these questions",
            "None of the above",
        ],
        note="The instruction sits in the instrument's subtitle, so the three non-target "
             "options are all plausible answers to the visible question.",
    ),
}

# A policy counts as "worth deploying" at or above this success rate.
DEPLOY_THRESHOLD = 0.70
# With a single Bernoulli draw the only available threshold is success vs failure.
DEPLOY_THRESHOLD_SINGLE_DRAW = 0.5

# A trial longer than this cannot be continuous teaching: the whole session is about
# an hour for all 18 trials, so anything beyond it is an abandoned or idle tab.
#
# This replaces an earlier median + k*MAD rule. Within-method medians are 26-45 s and
# the MAD is correspondingly small, so that rule flagged 12 of 162 trials including a
# 124-second reward trial - slow trials, not abandoned ones. An absolute implausibility
# bound flags only genuine abandonment and leaves every real trial in the analysis.
MAX_PLAUSIBLE_TRIAL_SECONDS = 3600

# Dependent variables carried through the modelling loop.
# (column, label, unit, higher_is_better, family)
PRIMARY_DVS = [
    ("trust_review", "Trust after rollout", "1–5", True, "gaussian"),
    ("trust_teach", "Trust after teaching", "1–5", True, "gaussian"),
    ("trust_delta", "Trust change (rollout − teaching)", "Δ 1–5", None, "gaussian"),
    ("perceived_control", "Perceived control", "1–7", True, "gaussian"),
    ("teaching_effort", "Self-reported teaching effort", "1–7", False, "gaussian"),
    ("tlx_raw", "Workload (Raw NASA-TLX)", "0–100", False, "gaussian"),
    ("log_time_to_spec", "Time to specification (log s)", "log s", False, "gaussian"),
    ("deploy_confidence", "Decision confidence", "0–100", None, "gaussian"),
    ("expected_success", "Expected successes / 10", "0–10", None, "gaussian"),
    ("n_spec_edits", "Authoring edits", "count", None, "gaussian"),
]
BINARY_DVS = [
    ("deploy", "Deploy decision", "proportion"),
]

# --------------------------------------------------------------------------
# Figure style
# --------------------------------------------------------------------------
# One palette, assigned by MEANING. Okabe-Ito throughout, colourblind-safe.
#
# The three method hues are RESERVED: they never encode anything else, so a blue mark
# always means demonstration no matter which panel it appears in. Everything else draws
# from the roles below, which is why plates legitimately differ in colour - they encode
# different variables, not the same variable inconsistently.
METHOD_COLORS = {          # reserved for the teaching method, nowhere else
    "demonstration": "#0072B2",   # blue
    "language": "#E69F00",        # orange
    "reward": "#009E73",          # green
}

# Difficulty is a second within-subject factor and must not borrow a method hue.
# Encoded by lightness on a neutral axis plus marker shape, which survives greyscale.
DIFFICULTY_COLORS = {"medium": "#4D4D4D", "hard": "#9E9E9E"}

# Outcome valence, for decomposed bars (appropriate / over / under reliance,
# Brier components). Distinct from every method hue.
VALENCE_COLORS = {
    "good": "#2E7D5B",        # deep green: correct, resolution
    "bad": "#B4451F",         # burnt orange-red: error, miscalibration
    "other": "#7B6CA8",       # muted violet: the third error type
    "neutral": "#8C8C8C",     # grey: baselines, floors, reference quantities
}

# Reserved for one job only: flagging a statistic the reader should not trust.
# Never used as a data colour, so orange text always means "caution", never "language".
WARNING_COLOR = "#B4451F"
DIFFICULTY_ALPHA = {"medium": 1.0, "hard": 0.5}
DIFFICULTY_HATCH = {"medium": "", "hard": "///"}
DIFFICULTY_MARKER = {"medium": "o", "hard": "s"}
TASK_MARKER = {"place": "o", "sort": "^", "stack": "D"}
NEUTRAL_GREY = "#4D4D4D"
MID_GREY = "#8C8C8C"
LIGHT_GREY = "#D9D9D9"
ACCENT_RED = "#D55E00"
ACCENT_PURPLE = "#CC79A7"
ACCENT_BLUE_L = "#56B4E9"

FIG_DPI = 400
FIG_FORMATS = ["png", "pdf"]
FIG_WIDTH_1COL = 3.4        # inches, ACM single column
FIG_WIDTH_2COL = 7.0        # inches, ACM double column
