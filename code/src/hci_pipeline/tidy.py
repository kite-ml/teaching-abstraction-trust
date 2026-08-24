"""
Stage 2 - TIDY.

Joins the de-identified export tables into one analysis-ready table, organised
per participant per trial, with every instrument scored.

Outputs
    tidy_trials.csv   1 row per participant x trial (18 per participant).
                      THE analysis table - everything downstream reads this.
    items_long.csv    1 row per participant x trial x questionnaire item
                      (needed for scale reliability).
    participants.csv  1 row per participant.
    codebook.csv      what every column in tidy_trials.csv means.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .runs import Run

PID = "external_pid"

# Populated by score_surveys so the tidy summary can report duplicate item rows.



# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def _norm_method(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map(lambda v: C.METHOD_ALIASES.get(v, v))


def _norm_difficulty(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map(lambda v: C.DIFFICULTY_ALIASES.get(v, v))


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _coerce_deploy(s: pd.Series) -> pd.Series:
    lc = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[lc.isin(C.DEPLOY_TRUE_VALUES)] = 1.0
    out[lc.isin(C.DEPLOY_FALSE_VALUES)] = 0.0
    return out


def _reverse(v: pd.Series, lo: float, hi: float) -> pd.Series:
    return (lo + hi) - v


# ---------------------------------------------------------------------------
# Instrument scoring
# ---------------------------------------------------------------------------
def score_surveys(surveys: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score every instrument from the long survey table.

    Returns (wide_scores, items_long) keyed on participant x condition.
    `condition` in surveys.csv is the condition_id used everywhere else.
    """
    s = surveys.copy()
    s.columns = [c.strip() for c in s.columns]
    key = "condition" if "condition" in s.columns else "condition_id"
    s = s.rename(columns={key: "condition_id"})
    s["method"] = _norm_method(s["method"])
    s["response_num"] = _to_num(s["response"])

    # Exact duplicate item rows exist in the export (same participant, condition,
    # phase, instrument and item). pivot_table(aggfunc="first") would hide them, and
    # tools that reshape with pivot_wider turn the duplicated key into a list-column
    # and fail much later with an error that never mentions survey rows. Drop them
    # here and record the count.
    key = [PID, "condition_id", "phase", "instrument", "item_id"]
    dup_mask = s.duplicated(key, keep="first")
    score_surveys.n_duplicate_rows = int(dup_mask.sum())
    score_surveys.duplicate_keys = (
        s.loc[s.duplicated(key, keep=False), key].drop_duplicates().to_dict("records"))
    s = s[~dup_mask].reset_index(drop=True)

    items_long = s[[PID, "condition_id", "method", "task", "phase", "instrument",
                    "item_id", "subscale", "response", "response_num",
                    "scale_min", "scale_max", "reverse"]].copy()

    frames = []
    for (instrument, phase), spec in C.INSTRUMENTS.items():
        block = s[(s["instrument"] == instrument) & (s["phase"] == phase)]
        if block.empty:
            continue
        wide = block.pivot_table(index=[PID, "condition_id"], columns="item_id",
                                 values="response_num", aggfunc="first")
        raw = block.pivot_table(index=[PID, "condition_id"], columns="item_id",
                                values="response", aggfunc="first")

        out = pd.DataFrame(index=wide.index)

        # composite (mean of items, reversing where the scale requires it)
        if spec.get("composite"):
            lo, hi = spec["scale"]
            parts = {}
            for item in spec["items"]:
                if item not in wide.columns:
                    continue
                v = wide[item]
                if item in spec.get("reverse", []):
                    v = _reverse(v, lo, hi)
                parts[item] = v
            if parts:
                P = pd.DataFrame(parts)
                n_needed = max(1, int(np.ceil(len(spec["items"]) / 2)))
                out[spec["composite"]] = P.mean(axis=1).where(P.notna().sum(axis=1) >= n_needed)
                if spec.get("keep_items"):
                    for item, v in parts.items():
                        out[f"{instrument.replace('nasa_', '')}_{item}"] = v
                else:
                    for item, v in parts.items():
                        out[f"{spec['composite']}_{item}"] = v

        # extra single items that ride along with an instrument
        for item, isp in spec.get("extra_items", {}).items():
            if item in wide.columns:
                out[isp["out"]] = wide[item]

        # instruments made only of single items
        for item, isp in spec.get("single_items", {}).items():
            if item not in wide.columns and item not in raw.columns:
                continue
            if isp["kind"] == "binary":
                out[isp["out"]] = _coerce_deploy(raw[item])
            else:
                out[isp["out"]] = wide[item]

        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=[PID, "condition_id"]), items_long

    scores = pd.concat(frames, axis=1).reset_index()
    scores.columns.name = None
    return scores, items_long


def score_blocks_fallback(blocks: pd.DataFrame) -> pd.DataFrame:
    """
    blocks.csv carries the same NASA-TLX / control items keyed by condition_id.
    Used to fill any trial the survey table missed.
    """
    if blocks is None or blocks.empty:
        return pd.DataFrame()
    b = blocks.copy()
    b["response_num"] = _to_num(b["response"])
    wide = b.pivot_table(index=[PID, "condition_id"], columns="item_id",
                         values="response_num", aggfunc="first").reset_index()
    wide.columns.name = None
    out = wide[[PID, "condition_id"]].copy()

    tlx_spec = C.INSTRUMENTS[("nasa_tlx", "teach")]
    lo, hi = tlx_spec["scale"]
    parts = {}
    for sub in C.TLX_SUBSCALES:
        if sub in wide.columns:
            v = wide[sub]
            if sub in tlx_spec["reverse"]:
                v = _reverse(v, lo, hi)
            parts[sub] = v
            out[f"tlx_{sub}"] = v
    if parts:
        P = pd.DataFrame(parts)
        out["tlx_raw"] = P.mean(axis=1).where(P.notna().sum(axis=1) >= 3)

    ctrl_spec = C.INSTRUMENTS[("control_steer_effort", "teach")]
    ctrl_items = [i for i in ctrl_spec["items"] if i in wide.columns]
    if ctrl_items:
        out["perceived_control"] = wide[ctrl_items].mean(axis=1)
    if "effortful" in wide.columns:
        out["teaching_effort"] = wide["effortful"]
    return out


# ---------------------------------------------------------------------------
# Process measures
# ---------------------------------------------------------------------------
def process_measures(spec_edits: pd.DataFrame | None,
                     teach_complete: pd.DataFrame | None) -> pd.DataFrame:
    """
    Effort/deliberation measures recovered from the event trace.

    The shipped exporters produce empty n_keystrokes / n_authoring_edits columns
    for this cohort (see MANIFEST), so these are recomputed from spec_edits.csv
    and the teaching trajectories instead.
    """
    frames = []

    if spec_edits is not None and not spec_edits.empty:
        se = spec_edits.copy()
        agg = se.groupby([PID, "condition_id"]).agg(
            n_spec_edits=("seq", "size"),
            n_params_touched=("param", "nunique"),
            spec_edit_span_s=("server_ts", lambda x: float(np.nanmax(x) - np.nanmin(x))
                              if len(x) > 1 else 0.0),
        ).reset_index()
        frames.append(agg)

    if teach_complete is not None and not teach_complete.empty:
        tc = teach_complete.copy()
        agg = tc.groupby([PID, "condition_id"]).agg(
            n_teach_submissions=("server_ts", "size"),
            n_traj_samples=("n_ee_traj", "max"),
            description_len=("description", lambda x: float(
                max((len(v) for v in x if isinstance(v, str)), default=np.nan))),
        ).reset_index()
        frames.append(agg)

    if not frames:
        return pd.DataFrame(columns=[PID, "condition_id"])
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=[PID, "condition_id"], how="outer")
    return out


def _merge_attention_supplement(tidy: pd.DataFrame) -> pd.DataFrame:
    """Fold in attention-check responses that never reached the database.

    Three participants (P05, P12, P13) have exactly 90 survey rows where a complete
    session writes 92: the whole per-trial battery saved and only the two attention-check
    rows failed. Their responses were recovered outside the export and live in
    `data/raw/supplements/` with their provenance; see that folder's README.

    Merged rows are NOT marked in the analysis table -- the columns stay as they come out
    of the database. Which rows came from the supplement is still recoverable at any time
    by joining `data/raw/supplements/attention_checks_recovered.csv` on (pid, trial_index),
    and the run log records the count.

    Two rules keep this honest. A row that would overwrite an existing export value is
    refused outright: the database always wins. And only the participant's SELECTED OPTION
    is taken from the file -- pass/fail is computed here from ``C.ATTENTION_CHECKS``
    exactly as it is for exported rows, so a supplement can never assert its own pass.
    """
    path = Path(C.ATTENTION_CHECK_SUPPLEMENT)
    _merge_attention_supplement.n_added = 0
    _merge_attention_supplement.n_refused = 0
    if not path.exists():
        return tidy
    sup = pd.read_csv(path, dtype=str)
    sup["trial_index"] = pd.to_numeric(sup["trial_index"], errors="coerce")

    added = pd.Series(False, index=tidy.index)
    for _, r in sup.iterrows():
        m = (tidy["pid"].astype(str) == str(r["pid"])) & (tidy["trial_index"] == r["trial_index"])
        if not m.any():
            continue
        if tidy.loc[m, "attention_check"].notna().any():
            _merge_attention_supplement.n_refused += 1   # export already has it
            continue
        opts = (C.ATTENTION_CHECKS.get(r["attention_check"]) or {}).get("options", [])
        if r["attention_check_response"] not in opts:
            _merge_attention_supplement.n_refused += 1   # not an option this item offered
            continue
        tidy.loc[m, "attention_check"] = r["attention_check"]
        tidy.loc[m, "attention_check_response"] = r["attention_check_response"]
        added |= m
        _merge_attention_supplement.n_added += 1

    # Score the merged rows the same way the export's own rows were scored.
    if added.any():
        spec = tidy.loc[added, "attention_check"].map(C.ATTENTION_CHECKS)
        expected = [
            (d.get("correct_by_method", {}).get(meth) or d.get("correct_response"))
            if isinstance(d, dict) else None
            for d, meth in zip(spec, tidy.loc[added, "method"])
        ]
        tidy.loc[added, "attention_check_passed"] = [
            None if e is None else str(g).strip() == str(e).strip()
            for g, e in zip(tidy.loc[added, "attention_check_response"], expected)
        ]
    return tidy


# ---------------------------------------------------------------------------
# Build the tidy trial table
# ---------------------------------------------------------------------------
def build_tidy(tables: dict[str, pd.DataFrame], included_pids: list[str] | None = None
               ) -> dict[str, pd.DataFrame]:
    trials = tables["trials"].copy()
    trials.columns = [c.strip() for c in trials.columns]
    trials["method"] = _norm_method(trials["method"])
    trials["difficulty"] = _norm_difficulty(trials["difficulty"])

    keep = {PID: "pid"}
    keep.update({src: dst for src, dst in C.TRIAL_PASSTHROUGH.items() if src in trials.columns})
    base = trials[[PID, "method", "task", "difficulty"] + list(keep)[1:]].rename(columns=keep)
    base = base.rename(columns={PID: "pid"}) if PID in base.columns else base
    if "pid" not in base.columns:
        base.insert(0, "pid", trials[PID].values)

    # ---- instruments ----
    scores, items_long = score_surveys(tables["surveys"])
    fallback = score_blocks_fallback(tables.get("blocks"))
    proc = process_measures(tables.get("spec_edits"), tables.get("teach_complete"))

    tidy = base.merge(scores.rename(columns={PID: "pid"}), on=["pid", "condition_id"], how="left")
    if not fallback.empty:
        fb = fallback.rename(columns={PID: "pid"})
        shared = [c for c in fb.columns if c in tidy.columns and c not in ("pid", "condition_id")]
        tidy = tidy.merge(fb, on=["pid", "condition_id"], how="left", suffixes=("", "_fb"))
        for c in shared:                                # fill only where the survey table is silent
            tidy[c] = tidy[c].fillna(tidy[f"{c}_fb"])
            tidy = tidy.drop(columns=[f"{c}_fb"])
    if not proc.empty:
        tidy = tidy.merge(proc.rename(columns={PID: "pid"}), on=["pid", "condition_id"], how="left")

    # ---- trial-level fields from trials.csv that duplicate survey items ----
    # Prefer the scored survey composite; fall back to the pre-computed column.
    for survey_col, trial_col in [("trust_teach", "trust_after_teaching"),
                                  ("trust_review", "trust_after_rollout"),
                                  ("deploy", "deploy"),
                                  ("deploy_confidence", "deploy_confidence"),
                                  ("expected_success", "expected_success")]:
        if trial_col in trials.columns:
            alt = trials[[PID, "condition_id", trial_col]].rename(
                columns={PID: "pid", trial_col: "_alt"})
            tidy = tidy.merge(alt, on=["pid", "condition_id"], how="left")
            alt_vals = _coerce_deploy(tidy["_alt"]) if survey_col == "deploy" else _to_num(tidy["_alt"])
            tidy[survey_col] = tidy[survey_col].fillna(alt_vals) if survey_col in tidy.columns \
                else alt_vals
            tidy = tidy.drop(columns=["_alt"])

    # ---- derived measures ----
    tidy["trust_delta"] = tidy["trust_review"] - tidy["trust_teach"]
    tidy["method_rung"] = tidy["method"].map(C.METHOD_RUNG).astype(float)
    tidy["difficulty_num"] = (tidy["difficulty"] == "hard").astype(float)

    if "time_to_spec_s" in tidy.columns:
        t = _to_num(tidy["time_to_spec_s"])
        tidy["time_to_spec_s"] = t
        tidy["log_time_to_spec"] = np.log(t.where(t > 0))
        # Abandoned-session flag. An absolute bound, not a dispersion rule: the whole
        # session runs about an hour for all 18 trials, so a single trial beyond
        # MAX_PLAUSIBLE_TRIAL_SECONDS is a tab left open, not teaching.
        tidy["time_outlier"] = t > C.MAX_PLAUSIBLE_TRIAL_SECONDS

    # Objective outcome: prefer the re-scored rate, fall back to the single draw.
    if "success_rate_k" in tidy.columns and _to_num(tidy["success_rate_k"]).notna().any():
        tidy["policy_success"] = _to_num(tidy["success_rate_k"])
        tidy["outcome_source"] = "rescored_k_rollouts"
        thresh = C.DEPLOY_THRESHOLD
    else:
        tidy["policy_success"] = _to_num(tidy.get("success_observed_rate"))
        tidy["outcome_source"] = "single_rollout_bernoulli"
        thresh = C.DEPLOY_THRESHOLD_SINGLE_DRAW
    tidy["outcome_observed"] = tidy["policy_success"].notna()
    tidy["policy_good"] = (tidy["policy_success"] >= thresh).astype(float)
    tidy.loc[~tidy["outcome_observed"], "policy_good"] = np.nan

    # Attention checks. The export carries the instrument, the option the participant
    # selected and the pass/fail verdict; the scoring was audited against the instrument
    # definitions in `C.ATTENTION_CHECKS` and agreed on every row.
    #
    # The two checks are different instruments -- attention_check_1 is a content
    # manipulation check whose correct answer depends on the trial's method,
    # attention_check_2 a fixed-target instructed-response check -- so they fail for
    # unrelated reasons and are not pooled into a single rate.
    if "attention_check" in tidy.columns:
        tidy = _merge_attention_supplement(tidy)

    # Calibration: the participant's own forecast, on a 0-1 probability scale.
    if "expected_success" in tidy.columns:
        tidy["expected_success_p"] = _to_num(tidy["expected_success"]) / 10.0
        tidy["brier_score"] = (tidy["expected_success_p"] - tidy["policy_success"]) ** 2
        tidy["calibration_error"] = tidy["expected_success_p"] - tidy["policy_success"]

    # Trust expressed on 0-1 so it can be compared with the outcome directly.
    lo, hi = C.INSTRUMENTS[("trust_scale", "review")]["scale"]
    tidy["trust_review_01"] = (tidy["trust_review"] - lo) / (hi - lo)
    tidy["trust_calibration_gap"] = tidy["trust_review_01"] - tidy["policy_success"]

    # Appropriate reliance (only defined where the outcome was observed).
    tidy["deploy_correct"] = (tidy["deploy"] == tidy["policy_good"]).astype(float)
    tidy["over_reliance"] = ((tidy["deploy"] == 1) & (tidy["policy_good"] == 0)).astype(float)
    tidy["under_reliance"] = ((tidy["deploy"] == 0) & (tidy["policy_good"] == 1)).astype(float)
    undefined = tidy["deploy"].isna() | tidy["policy_good"].isna()
    tidy.loc[undefined, ["deploy_correct", "over_reliance", "under_reliance"]] = np.nan

    # ---- housekeeping ----
    if "trial_index" in tidy.columns:
        tidy["trial_index"] = _to_num(tidy["trial_index"])
        tidy["trial_index_c"] = tidy["trial_index"] - tidy["trial_index"].mean()
    for c in ["n_spec_edits", "n_params_touched", "n_traj_samples", "n_teach_submissions"]:
        if c in tidy.columns:
            tidy[c] = _to_num(tidy[c])
    if "n_spec_edits" in tidy.columns:
        # A demonstration trial authors no spec; 0 edits is the correct value, not missing.
        tidy["n_spec_edits"] = tidy["n_spec_edits"].fillna(0.0)

    # Keystrokes were only logged by the later frontend. The export ships 0 for the
    # earlier cohort because nothing was recorded, not because no keys were pressed --
    # the export's own MANIFEST warns to treat those as unavailable. Left as 0 they
    # would halve the apparent typing effort of every demonstration trial in cohort A.
    if "n_keystrokes" in tidy.columns and "cohort" in tidy.columns:
        logged = tidy.groupby("cohort", observed=True)["n_keystrokes"].transform(
            lambda s: pd.to_numeric(s, errors="coerce").fillna(0).sum() > 0)
        tidy["n_keystrokes"] = _to_num(tidy["n_keystrokes"]).where(logged)
        tidy["keystrokes_available"] = logged

    tidy["method"] = pd.Categorical(tidy["method"], categories=C.METHODS, ordered=True)
    tidy["difficulty"] = pd.Categorical(tidy["difficulty"], categories=C.DIFFICULTIES, ordered=True)
    present_tasks = [t for t in C.ALL_TASKS if t in set(tidy["task"].dropna())]
    tidy["task"] = pd.Categorical(tidy["task"], categories=present_tasks, ordered=True)

    dv_cols = [c for c, *_ in C.PRIMARY_DVS if c in tidy.columns]
    tidy["trial_complete"] = tidy[["trust_teach", "trust_review", "deploy"]].notna().all(axis=1)

    if included_pids is not None:
        tidy["included"] = tidy["pid"].isin(included_pids)
    else:
        completed = tidy.groupby("pid")["trial_complete"].transform("sum")
        tidy["included"] = completed >= C.MIN_TRIALS_FOR_INCLUSION

    tidy = tidy.sort_values(["pid", "trial_index"]).reset_index(drop=True)

    # ---- participant table ----
    participants = (
        tidy.groupby("pid", observed=True)
        .agg(participant_number=("participant_number", "first"),
             williams_row=("williams_row", "first"),
             n_trials=("condition_id", "size"),
             n_trials_complete=("trial_complete", "sum"),
             n_deploy=("deploy", "count"),
             n_outcomes_observed=("outcome_observed", "sum"),
             mean_trust_teach=("trust_teach", "mean"),
             mean_trust_review=("trust_review", "mean"),
             deploy_rate=("deploy", "mean"),
             included=("included", "first"))
        .reset_index()
    )

    # Crosswalk to the gap-free labels the figures print. Enrolment ids gap wherever
    # someone did not finish, which is recruitment history rather than anything a reader
    # of a figure should have to interpret -- so figures show P01..PN over the INCLUDED
    # participants only. This column is the only way back from a figure to the data, so
    # it ships in participants.csv and in the share bundle. Excluded participants get no
    # display id: they appear in no figure.
    from . import figstyle as _F
    disp = _F.display_pid_map(participants.loc[participants["included"], "pid"])
    participants["display_id"] = participants["pid"].map(disp)
    # Also on the trial table, so the shared bundle carries the crosswalk on every row
    # rather than only in a second file a reader has to think to open.
    tidy["display_id"] = tidy["pid"].map(disp)

    items_long = items_long.rename(columns={PID: "pid"})
    return {"tidy": tidy, "participants": participants, "items_long": items_long,
            "codebook": build_codebook(tidy)}


def build_codebook(tidy: pd.DataFrame) -> pd.DataFrame:
    """A row per analysis column: what it is, its scale, and where it came from."""
    entries: list[dict] = []

    def add(col, label, unit, source, desc):
        if col in tidy.columns:
            entries.append(dict(column=col, label=label, unit=unit, source=source,
                                description=desc,
                                n_missing=int(tidy[col].isna().sum()),
                                n_present=int(tidy[col].notna().sum())))

    add("pid", "Participant", "id", "trials.csv", "Study pseudonym; carries no account data.")
    add("display_id", "Participant (figure label)", "id", "derived",
        "P01..PN over the INCLUDED participants, in enrolment order — the label the paper figures print. Enrolment ids gap where someone did not finish; this does not. Not stable across runs: adding a participant renumbers everyone after them, so key on `pid` for anything longitudinal.")
    add("method", "Teaching method", "3 levels", "trials.csv",
        "demonstration < language < reward, ordered by abstraction.")
    add("task", "Task", "3 levels", "trials.csv", "place / sort / stack, within-subjects.")
    add("difficulty", "Task difficulty", "2 levels", "trials.csv", "medium / hard, within-subjects.")
    add("trial_index", "Trial position", "0–17", "trials.csv",
        "Position in the Williams-square order; used to test order and fatigue effects.")

    for (instrument, phase), spec in C.INSTRUMENTS.items():
        if spec.get("composite"):
            add(spec["composite"], spec["label"], spec["unit"],
                f"surveys.csv [{instrument}/{phase}]", spec["desc"])
        for _, isp in spec.get("extra_items", {}).items():
            add(isp["out"], isp["label"], isp["unit"],
                f"surveys.csv [{instrument}/{phase}]", isp["desc"])
        for _, isp in spec.get("single_items", {}).items():
            add(isp["out"], isp["label"], isp["unit"],
                f"surveys.csv [{instrument}/{phase}]", isp["desc"])

    for sub in C.TLX_SUBSCALES:
        add(f"tlx_{sub}", f"NASA-TLX: {sub}", "0–100", "surveys.csv [nasa_tlx/teach]",
            "Reverse-coded so higher = more workload." if sub == "performance"
            else "Higher = more workload.")

    add("trust_delta", "Trust change", "Δ 1–5", "derived",
        "trust_review − trust_teach: how much seeing the rollout moved trust.")
    add("time_to_spec_s", "Time to specification", "s", "trials.csv",
        "Seconds from trial start to specification submitted.")
    add("log_time_to_spec", "Time to specification (log)", "log s", "derived",
        "Natural log; durations are strongly right-skewed.")
    add("time_outlier", "Idle-session flag", "bool", "derived",
        f"Duration above {C.MAX_PLAUSIBLE_TRIAL_SECONDS} s, which exceeds the whole "
        f"session length: an abandoned tab rather than teaching time.")
    add("n_spec_edits", "Authoring edits", "count", "spec_edits.csv",
        "Number of spec_edit events; the process measure of authoring effort. "
        "0 on demonstration trials, which author no spec.")
    add("n_params_touched", "Distinct parameters edited", "count", "spec_edits.csv", "")
    add("n_traj_samples", "Demonstration samples", "count", "teach_complete.csv",
        "Length of the teleoperated trajectory.")
    add("policy_success", "Policy outcome", "0–1", "trials.csv",
        "Re-scored success rate when available, otherwise the single observed rollout.")
    add("outcome_observed", "Outcome observed", "bool", "derived",
        "False where no rollout outcome was recorded for the trial.")
    add("policy_good", "Policy meets deploy bar", "0/1", "derived",
        "policy_success at or above the deploy threshold.")
    add("expected_success_p", "Forecast success probability", "0–1", "derived",
        "expected_success / 10; the participant's subjective probability.")
    add("brier_score", "Brier score", "0–1", "derived",
        "(forecast − outcome)²; lower is better-calibrated.")
    add("calibration_error", "Calibration error", "−1..1", "derived",
        "forecast − outcome; positive = over-optimistic.")
    add("trust_calibration_gap", "Trust–outcome gap", "−1..1", "derived",
        "Trust rescaled to 0–1 minus the observed outcome; positive = over-trust.")
    add("deploy_correct", "Appropriate reliance", "0/1", "derived",
        "Deploy decision agrees with whether the policy met the bar.")
    add("over_reliance", "Over-reliance", "0/1", "derived", "Deployed a policy that failed.")
    add("under_reliance", "Under-reliance", "0/1", "derived", "Withheld a policy that succeeded.")

    # Attention checks. Present on exactly two trials per participant by design (the 6th
    # and 13th), so a high n_missing here is the protocol, not attrition.
    add("attention_check", "Attention check administered", "instrument id", "trials.csv",
        "attention_check_1 (manipulation check) or attention_check_2 (instructed-response "
        "check). Blank on the other 16 trials by design — two per participant, on trials "
        "6 and 13. Do not read missingness here as data loss.")
    add("attention_check_response", "Participant's answer", "text", "trials.csv",
        "The option the participant actually selected, verbatim. For attention_check_1 "
        "the correct option depends on the trial's teaching method; for "
        "attention_check_2 it is always 'None of the above'.")
    add("attention_check_passed", "Passed", "bool", "trials.csv",
        "Whether the selected option matched the expected one. Verified against the "
        "instrument definitions in config.ATTENTION_CHECKS; agreed on every row.")
    return pd.DataFrame(entries)


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------
def _load_deid(run_obj: Run) -> dict[str, pd.DataFrame]:
    tables = {}
    for src_dir in [run_obj.dir("ingest"), C.INTERIM_DIR]:
        for name in C.EXPORT_FILES:
            if name in tables or name == "manifest":
                continue
            p = src_dir / f"{name}_deid.csv"
            if p.exists():
                tables[name] = pd.read_csv(p)
    if "trials" not in tables:
        raise FileNotFoundError(
            "No de-identified tables found. Run the ingest stage first: "
            "python run_pipeline.py ingest"
        )
    return tables


def run(run_obj: Run, tables: dict[str, pd.DataFrame] | None = None,
        included_pids: list[str] | None = None) -> pd.DataFrame:
    if tables is None:
        tables = _load_deid(run_obj)
    if included_pids is None:
        ing = run_obj.path("ingest", "ingest_report.json")
        if ing.exists():
            included_pids = json.loads(ing.read_text())["cohort"]["included_pids"]

    out = build_tidy(tables, included_pids)
    out_dir = run_obj.dir("tidy")
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    names = {"tidy": "tidy_trials.csv", "participants": "participants.csv",
             "items_long": "items_long.csv", "codebook": "codebook.csv"}
    for key, fname in names.items():
        out[key].to_csv(out_dir / fname, index=False)
        out[key].to_csv(C.PROCESSED_DIR / fname, index=False)

    tidy = out["tidy"]
    inc = tidy[tidy["included"]]
    summary = {
        "n_participants_total": int(tidy["pid"].nunique()),
        "n_participants_included": int(inc["pid"].nunique()),
        "n_trials_total": int(len(tidy)),
        "n_trials_included": int(len(inc)),
        "n_trials_complete": int(inc["trial_complete"].sum()),
        "n_outcomes_observed": int(inc["outcome_observed"].sum()),
        "outcome_source": str(tidy["outcome_source"].iloc[0]) if len(tidy) else None,
        "n_time_outliers": int(inc["time_outlier"].sum()) if "time_outlier" in inc else 0,
        "missing_rate_by_measure": {
            c: round(float(inc[c].isna().mean()), 4)
            for c, *_ in C.PRIMARY_DVS if c in inc.columns
        },
        "cells_per_participant": {
            "method x difficulty": len(C.METHODS) * len(C.DIFFICULTIES),
            "method x task x difficulty": C.N_TRIALS_PER_PARTICIPANT,
        },
    }
    (out_dir / "tidy_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    run_obj.record_stage("tidy", **{k: summary[k] for k in
                                    ["n_participants_included", "n_trials_included",
                                     "n_trials_complete", "n_outcomes_observed"]})
    return tidy
