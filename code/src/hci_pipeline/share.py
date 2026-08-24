"""
Stage 6 - SHARE.

Builds a self-contained bundle for a supervisor, collaborator or reviewer.

None of the pipeline's working folders is right to hand over as-is:

  * data/raw/exports/  is the verbatim extract. It still carries `user_id` and
    `participant_id` UUIDs, and its MANIFEST names a personal email. Never share it.
  * results/<run>/01_ingest/  is de-identified but is an audit trail, not a dataset:
    a dozen `*_deid.csv` files with no orientation.
  * results/<run>/02_tidy/  has the right table but no README, no per-participant
    view, and sits inside a folder of analysis internals.

So this stage assembles a clean bundle from the de-identified outputs, organises
it by participant, writes a README and codebook, and then RE-SCANS every file it
produced for personal data. The scan is the point: it is evidence the bundle is
safe, not an assumption that it is.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .runs import Run

# What counts as personal data leaking into a bundle meant to be shared.
SCAN_PATTERNS = {
    "email address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "UUID (account or DB row id)": r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                                   r"[0-9a-f]{4}-[0-9a-f]{12}\b",
    "URL": r"https?://[^\s,\"']+",
    "IP address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "phone number": r"(?<!\d)(?:\+\d{1,3}[\s-])?\(?\d{3,5}\)?[\s-]\d{3,4}[\s-]\d{3,4}(?!\d)",
}
IDENTIFYING_COLUMN_RX = re.compile(
    r"^(user_id|participant_id|email|account.*|.*_email|ip_address|name|full_name)$",
    re.IGNORECASE)

# Columns carried into the shared per-trial table, in reading order.
SHARE_COLUMNS = [
    # `display_id` is the P01..PN label the paper figures print; `pid` is the enrolment
    # id everything else is keyed on. Both travel together, or a figure cannot be
    # reconciled against the table underneath it.
    "pid", "display_id", "participant_number", "cohort", "williams_row", "trial_index",
    "condition_id", "method", "task", "difficulty",
    "trust_teach", "trust_review", "trust_delta",
    "perceived_control", "teaching_effort",
    "tlx_raw", "tlx_mental", "tlx_physical", "tlx_temporal",
    "tlx_performance", "tlx_effort", "tlx_frustration",
    "deploy", "deploy_confidence", "expected_success", "expected_success_p",
    "time_to_spec_s", "log_time_to_spec", "time_outlier",
    "n_spec_edits", "n_params_touched", "n_traj_samples",
    "n_keystrokes", "keystrokes_available",
    "attention_check", "attention_check_response", "attention_check_passed",
    "policy_success", "outcome_observed", "policy_good",
    "brier_score", "calibration_error", "trust_calibration_gap",
    "deploy_correct", "over_reliance", "under_reliance",
    "policy_source", "n_plays",
]


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------
# Compressed binaries. Running text regexes over their raw bytes matches constantly and
# means nothing -- a deflate stream produces "phone numbers" by the hundred, which buries
# a real finding in noise until nobody reads the report. What CAN carry an identifier in
# these formats is the metadata (a PDF /Author, a PNG tEXt chunk), so that is extracted
# and scanned instead of the content.
BINARY_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".zip", ".npz", ".xlsx"}

# Readable metadata fields, uncompressed even inside a compressed container.
_BINARY_META_RX = [
    rb"/(?:Creator|Producer|Author|Title|Subject|Keywords)\s*\(([^)]{0,200})\)",  # PDF
    rb"(?:tEXt|iTXt)([\x20-\x7e]{0,200})",                                          # PNG
]


def _binary_metadata(path: Path) -> str:
    """Readable metadata strings from a binary, as one blob to scan."""
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    out = []
    for rx in _BINARY_META_RX:
        for m in re.finditer(rx, raw):
            out.append(m.group(1).decode("latin-1", errors="ignore"))
    return "\n".join(out)


def scan_file(path: Path) -> list[dict]:
    """Look for personal data in one file. Returns a list of findings."""
    findings = []
    if path.suffix.lower() in BINARY_SUFFIXES:
        text = _binary_metadata(path)
    else:
        try:
            text = path.read_text(errors="ignore")
        except (OSError, UnicodeDecodeError):
            return findings

    for label, pattern in SCAN_PATTERNS.items():
        for m in re.finditer(pattern, text):
            hit = m.group(0)
            # A relative timestamp or a policy id is not an IP; require 4 real octets.
            if label == "IP address" and not all(
                    0 <= int(p) <= 255 for p in hit.split(".")):
                continue
            # `excerpt` is truncated for display; `full` is kept so a caller can decide
            # about the actual value: an allowlist cannot judge a 12-character prefix.
            findings.append({"file": path.name, "kind": label, "full": hit,
                             "excerpt": hit[:12] + "…" if len(hit) > 12 else hit})
            if len(findings) > 40:
                break          # cap the noise, but never skip the column check below

    if path.suffix.lower() == ".csv":
        try:
            header = pd.read_csv(path, nrows=0).columns
        except Exception:
            header = []
        for col in header:
            if IDENTIFYING_COLUMN_RX.fullmatch(str(col).strip()):
                findings.append({"file": path.name, "kind": "identifying column",
                                 "excerpt": str(col)})
    return findings


def scan_bundle(root: Path) -> dict:
    findings = []
    n_files = 0
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "PII_SCAN.txt":
            n_files += 1
            findings.extend(scan_file(p))
    return {"n_files_scanned": n_files, "n_findings": len(findings),
            "clean": len(findings) == 0, "findings": findings}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build(run_obj: Run, out_root: Path | None = None, zip_it: bool = True) -> dict:
    tidy_path = run_obj.path("tidy", "tidy_trials.csv")
    if not tidy_path.exists():
        raise FileNotFoundError("No tidy table in this run. Run the pipeline first.")
    tidy = pd.read_csv(tidy_path)
    tidy = tidy[tidy["included"]].copy()

    results = {}
    rp = run_obj.path("analyse", "analysis_results.json")
    if rp.exists():
        results = json.loads(rp.read_text())

    n_sub = int(tidy["pid"].nunique())
    stamp = datetime.now().strftime("%Y-%m-%d")
    out_root = Path(out_root or C.PROJECT_ROOT / "share")
    bundle = out_root / f"{stamp}_teaching-abstraction_n{n_sub}"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "per_participant").mkdir(parents=True)

    # ---- 1. the one table ----
    cols = [c for c in SHARE_COLUMNS if c in tidy.columns]
    share = tidy[cols].sort_values(["pid", "trial_index"]).reset_index(drop=True)
    share.to_csv(bundle / "trials.csv", index=False)

    # ---- 2. per participant ----
    items_path = run_obj.path("tidy", "items_long.csv")
    items = pd.read_csv(items_path) if items_path.exists() else pd.DataFrame()
    if not items.empty:
        # Export BOTH the raw response and its numeric coercion. Exporting only the
        # numeric one silently blanked every text item -- the attention checks are
        # multiple-choice strings, so all 20 landed in the bundle as NA and their
        # pass/fail flag could not be audited.
        keep = [c for c in ["pid", "condition_id", "method", "task", "phase", "instrument",
                            "item_id", "subscale", "response", "response_num",
                            "scale_min", "scale_max", "reverse"] if c in items.columns]
        items = items[keep]
        items = items[items["pid"].isin(share["pid"].unique())]
        items.to_csv(bundle / "survey_items.csv", index=False)

    for pid, g in share.groupby("pid"):
        d = bundle / "per_participant" / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        g.to_csv(d / "trials.csv", index=False)
        if not items.empty:
            items[items["pid"] == pid].to_csv(d / "survey_items.csv", index=False)

    # ---- 3. participant-level summary ----
    agg = (share.groupby("pid")
           .agg(participant_number=("participant_number", "first"),
                cohort=("cohort", "first") if "cohort" in share.columns else ("pid", "size"),
                williams_row=("williams_row", "first"),
                n_trials=("condition_id", "size"),
                mean_trust_teach=("trust_teach", "mean"),
                mean_trust_review=("trust_review", "mean"),
                deploy_rate=("deploy", "mean"),
                n_outcomes_observed=("outcome_observed", "sum"))
           .round(3).reset_index())
    agg.to_csv(bundle / "participants.csv", index=False)

    # ---- 4. codebook ----
    cb_path = run_obj.path("tidy", "codebook.csv")
    if cb_path.exists():
        cb = pd.read_csv(cb_path)
        cb = cb[cb["column"].isin(cols)]
        cb.to_csv(bundle / "codebook.csv", index=False)

    # ---- 5. documentation ----
    (bundle / "README.md").write_text(_readme(share, agg, results, run_obj, n_sub))
    deid = run_obj.path("ingest", "deidentification_report.txt")
    if deid.exists():
        shutil.copy2(deid, bundle / "DEIDENTIFICATION.txt")

    # ---- 6. scan what we just wrote ----
    scan = scan_bundle(bundle)
    (bundle / "PII_SCAN.txt").write_text(_render_scan(scan))

    archive = None
    if zip_it and scan["clean"]:
        archive = shutil.make_archive(str(bundle), "zip", root_dir=bundle.parent,
                                      base_dir=bundle.name)

    return {"bundle": bundle, "zip": archive, "scan": scan,
            "n_participants": n_sub, "n_trials": int(len(share)),
            "files": sum(1 for _ in bundle.rglob("*") if _.is_file())}


def _readme(share: pd.DataFrame, agg: pd.DataFrame, results: dict,
            run_obj: Run, n_sub: int) -> str:
    s = results.get("sample", {})
    cal = results.get("calibration", {})
    pids = ", ".join(sorted(share["pid"].astype(str).unique()))
    L = [
        "# Teaching Robots by Showing, Telling, or Grading — participant data",
        "",
        f"De-identified dataset, {n_sub} participants, {len(share)} trials. "
        f"Generated {datetime.now().strftime('%Y-%m-%d')} from run `{run_obj.run_id}`.",
        "",
        "## Start here",
        "",
        "**`trials.csv`** is the analysis table: one row per participant per trial, "
        f"{len(share)} rows. Everything else is a different view of the same data.",
        "",
        "| File | What it is |",
        "|---|---|",
        "| `trials.csv` | One row per participant × trial. The main table. |",
        "| `survey_items.csv` | One row per answered questionnaire item, for re-scoring "
        "or reliability analysis. |",
        "| `participants.csv` | One row per participant: counterbalancing and summary. |",
        "| `codebook.csv` | Every column in `trials.csv` explained, with units and source. |",
        "| `per_participant/<ID>/` | The same rows split by participant. |",
        "| `DEIDENTIFICATION.txt` | What was removed and how. |",
        "| `PII_SCAN.txt` | Automated check that no personal data remains. |",
        "",
        "## Design",
        "",
        "3 teaching methods × 3 tasks × 2 difficulties, **fully within-subjects**, "
        "Williams-square counterbalanced and interleaved — **18 trials per participant**.",
        "",
        "- **Method** (the manipulation, ordered by abstraction): "
        + ", ".join(C.METHOD_LABELS_FLAT[m] for m in C.METHODS),
        "- **Task**: " + ", ".join(sorted(share["task"].dropna().astype(str).unique())),
        "- **Difficulty**: medium, hard",
        f"- **Participants**: {pids}",
        "",
        "Each participant taught the robot under every method × task × difficulty "
        "combination, rated trust immediately after teaching, watched the resulting "
        "policy run, then rated trust again and decided whether to deploy it.",
        "",
        "## Key measures",
        "",
        "| Column | Meaning | Scale |",
        "|---|---|---|",
        "| `trust_teach` | Trust after teaching, before seeing the result | 1–5 |",
        "| `trust_review` | Trust after watching the rollout | 1–5 |",
        "| `trust_delta` | `trust_review − trust_teach` | Δ 1–5 |",
        "| `perceived_control` | Felt control over what the robot learned | 1–7 |",
        "| `tlx_raw` | Unweighted NASA-TLX (performance reverse-coded) | 0–100 |",
        "| `deploy` | Would you deploy this policy? | 1 = yes |",
        "| `expected_success` | Forecast successes out of 10 | 0–10 |",
        "| `time_to_spec_s` | Seconds from trial start to specification submitted | s |",
        "| `policy_success` | Observed rollout outcome | 0/1 |",
        "",
        "## Three things to know before analysing",
        "",
        "1. **`policy_success` is a single Bernoulli draw**, not a measured success rate — "
        "it is the one rollout the participant happened to watch. The offline re-scoring "
        "pass that would turn it into a rate over *k* rollouts has not been run. "
        + (f"Only {s.get('n_outcomes_observed', '?')} of {len(share)} trials have any "
           f"outcome recorded at all. " if s else "")
        + "Anything about calibration or decision accuracy inherits this limit.",
        "2. **Two logging cohorts.** The frontend changed mid-study, so process/effort "
        "traces were recorded under different event names. The `cohort` column marks which. "
        "Trials, surveys, trust and deploy data were unaffected; only effort measures were, "
        "and those have been merged onto one schema.",
        "3. **The design differs from the draft paper's Method section**, which describes "
        "task as between-subjects with five tasks and six trials per participant. The study "
        "as run is fully within-subjects with three tasks and eighteen trials. The data is "
        "correct; the paper needs updating.",
        "",
        "## Participants",
        "",
        "| ID | # | Cohort | Williams row | Trials | Outcomes observed | Deploy rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in agg.iterrows():
        L.append(f"| {r['pid']} | {r.get('participant_number', '—')} | "
                 f"{r.get('cohort', '—')} | {r.get('williams_row', '—')} | "
                 f"{int(r['n_trials'])} | {int(r.get('n_outcomes_observed', 0))} | "
                 f"{r.get('deploy_rate', float('nan')):.2f} |")
    L += [
        "",
        "## Privacy",
        "",
        "Participants are identified only by the study pseudonym used during the sessions. "
        "No account identifiers, email addresses, database row ids or IP addresses appear "
        "anywhere in this bundle. Absolute timestamps were converted to seconds since each "
        "participant's own first event, so session dates and times of day cannot be "
        "recovered. Free-text fields were scrubbed. `DEIDENTIFICATION.txt` records exactly "
        "what was removed; `PII_SCAN.txt` records an automated re-check of every file in "
        "this bundle after it was assembled.",
        "",
    ]
    return "\n".join(L)


def _render_scan(scan: dict) -> str:
    L = ["PERSONAL DATA SCAN", "=" * 60, "",
         f"Run at: {datetime.now().isoformat(timespec='seconds')}",
         f"Files scanned: {scan['n_files_scanned']}",
         f"Findings: {scan['n_findings']}", ""]
    L.append("Checked every file in this bundle for:")
    for label in SCAN_PATTERNS:
        L.append(f"  - {label}")
    L.append("  - identifying column names (user_id, participant_id, email, account, ...)")
    L.append("")
    if scan["clean"]:
        L += ["RESULT: CLEAN — no personal data found.", ""]
    else:
        L += ["RESULT: FINDINGS PRESENT — do not share until resolved.", ""]
        for f in scan["findings"]:
            L.append(f"  {f['file']}: {f['kind']} -> {f['excerpt']}")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def run(run_obj: Run, out_root: Path | None = None, zip_it: bool = True) -> dict:
    out = build(run_obj, out_root=out_root, zip_it=zip_it)
    run_obj.record_stage("share", bundle=str(out["bundle"]),
                         n_participants=out["n_participants"],
                         scan_clean=out["scan"]["clean"],
                         scan_findings=out["scan"]["n_findings"])
    return out
