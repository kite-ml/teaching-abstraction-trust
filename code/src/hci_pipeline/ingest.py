"""
Stage 1 - INGEST.

Takes a Kite research export folder, snapshots it into data/raw/exports/ so the
raw evidence is preserved verbatim, quarantines identifying files, strips
identifying columns from every table, and writes a de-identified working copy.

Nothing downstream of this stage sees personal data. The account map that links
a PID to a login email is moved to data/raw/_private/, which is git-ignored and
never copied into results/.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .runs import Run

_ID_RX = [re.compile(p, re.IGNORECASE) for p in C.IDENTIFYING_PATTERNS]
_ID_FILE_RX = [re.compile(p, re.IGNORECASE) for p in C.IDENTIFYING_FILE_PATTERNS]


_SCRUB_RX = [(re.compile(p), r) for p, r in C.SCRUB_PATTERNS]


def is_identifying_file(name: str) -> bool:
    """A file whose name suggests it links a pseudonym back to a real account."""
    return name in C.IDENTIFYING_FILES or any(rx.fullmatch(name) for rx in _ID_FILE_RX)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------
def snapshot_export(export_dir: Path, raw_dir: Path | None = None,
                    force: bool = False) -> tuple[Path, dict]:
    """
    Copy an export into data/raw/exports/<date>_<name>/, holding identifying
    files back into data/raw/_private/.

    The snapshot is content-addressed by date + folder name, so re-running with
    the same export does not duplicate it, while a genuinely new export
    (new participants) lands beside the old one and nothing is lost.
    """
    export_dir = Path(export_dir).resolve()
    if export_dir.is_file() and export_dir.suffix.lower() == ".zip":
        # The API bundle arrives as a ZIP; unpack it once into a sibling folder so
        # the snapshot stores plain CSVs that anyone can open without tooling.
        unpacked = export_dir.with_suffix("")
        if unpacked.exists():
            shutil.rmtree(unpacked)
        unpacked.mkdir(parents=True)
        shutil.unpack_archive(str(export_dir), str(unpacked))
        inner = [p for p in unpacked.iterdir() if p.is_dir()]
        # A single top-level folder inside the zip is the real export root.
        export_dir = inner[0] if len(inner) == 1 and not any(
            p.suffix == ".csv" for p in unpacked.iterdir()) else unpacked
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Export folder not found: {export_dir}")

    raw_dir = Path(raw_dir or C.RAW_DIR)
    exports_dir = raw_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    C.PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y-%m-%d")
    dest = exports_dir / f"{stamp}_{export_dir.name}"
    report = {"source": str(export_dir), "snapshot": str(dest),
              "quarantined": [], "copied_files": 0, "reused_existing": False}

    if dest.exists() and not force:
        report["reused_existing"] = True
        report["copied_files"] = sum(1 for _ in dest.rglob("*") if _.is_file())
        return dest, report

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    for src in sorted(export_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(export_dir)
        if is_identifying_file(src.name):
            target = C.PRIVATE_DIR / f"{stamp}_{src.name}"
            shutil.copy2(src, target)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
            report["quarantined"].append({"file": str(rel), "moved_to": str(target)})
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        report["copied_files"] += 1

    (dest / "_SNAPSHOT.json").write_text(json.dumps(
        {"snapshotted_at": datetime.now().isoformat(timespec="seconds"),
         "source": str(export_dir), **{k: v for k, v in report.items() if k != "snapshot"}},
        indent=2))
    return dest, report


def latest_snapshot(raw_dir: Path | None = None) -> Path | None:
    exports_dir = Path(raw_dir or C.RAW_DIR) / "exports"
    if not exports_dir.is_dir():
        return None
    # By modification time, not name. Sorting by name put "sample-data-..." after
    # "kite-ide-research-final-..." within the same date prefix, so "latest" resolved
    # to the bundled demo export rather than the real one.
    dirs = sorted((d for d in exports_dir.iterdir() if d.is_dir()),
                  key=lambda d: d.stat().st_mtime)
    return dirs[-1] if dirs else None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_export(snapshot_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Read every known table from a snapshot. Missing optional tables are skipped.

    Tables are also searched for at the snapshot root, because the shipped
    `GET /api/research/export?format=all` bundle is flat while the hand-built
    extract nests tables under 01_raw/ and 02_derived/.
    """
    tables: dict[str, pd.DataFrame] = {}
    missing = []
    for name, rel in C.EXPORT_FILES.items():
        if name == "manifest":
            continue
        rels = rel if isinstance(rel, (list, tuple)) else [rel]
        candidates = [snapshot_dir / r for r in rels]
        candidates += [snapshot_dir / Path(r).name for r in rels]
        candidates += [snapshot_dir / f"research_{Path(r).name}" for r in rels]
        path = next((p for p in candidates if p.exists()), None)
        if path is not None:
            tables[name] = pd.read_csv(path)
        else:
            missing.append(name)

    # The process-trace tables are hand-extracted in the sample and absent from the
    # API bundle; both are recoverable from the event log, so derive rather than fail.
    # The shipped authoring.csv is the intended source for authoring effort, but it
    # was empty for the first cohort. Use it when populated, derive when not.
    if "spec_edits" not in tables:
        auth = tables.get("authoring")
        if isinstance(auth, pd.DataFrame) and not auth.dropna(how="all").empty:
            tables["spec_edits"] = _spec_edits_from_authoring(auth)

    if "events" in tables:
        for name, derive in [("spec_edits", _spec_edits_from_events),
                             ("teach_complete", _teach_complete_from_events)]:
            if name not in tables:
                derived = derive(tables["events"])
                if derived is not None and not derived.empty:
                    tables[name] = derived
                    if name in missing:
                        missing.remove(name)

    if "spec_edits" in tables:
        tables["spec_edits"] = _normalise_spec_edits(tables["spec_edits"])

    for req in C.REQUIRED_EXPORT_FILES:
        if req not in tables:
            raise FileNotFoundError(
                f"Required table '{req}' ({C.EXPORT_FILES[req]}) not found in {snapshot_dir}"
            )
    tables["_missing"] = missing            # recorded, not fatal
    return tables


def _normalise_spec_edits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Put any authoring-trace table on one schema: param / seq / server_ts.

    The column names differ by export vintage — `spec_edits.csv` uses param and
    server_ts, the merged `process_authoring.csv` uses field and wall_ts/t_ms_raw.
    Normalising here means the rest of the pipeline never has to care which it got.
    """
    out = df.copy()
    if "param" not in out.columns:
        out["param"] = _col(out, "field", "param", default=pd.NA)
    if "server_ts" not in out.columns:
        ts = _col(out, "wall_ts", "t_ms_raw", "t_ms_rel_first_edit", "client_ts",
                  default=np.nan)
        ts = pd.to_numeric(ts, errors="coerce")
        # wall_ts / t_ms_* are milliseconds; the rest of the pipeline works in seconds.
        if ts.notna().any() and float(ts.abs().max()) > 1e11:
            ts = ts / 1000.0
        out["server_ts"] = ts
    if "seq" not in out.columns and {"external_pid", "condition_id"} <= set(out.columns):
        out = out.sort_values(["external_pid", "condition_id", "server_ts"])
        out["seq"] = out.groupby(["external_pid", "condition_id"]).cumcount()
    return out


def _event_payloads(events: pd.DataFrame, event_type: str) -> pd.DataFrame | None:
    if "event_type" not in events.columns:
        return None
    block = events[events["event_type"] == event_type].copy()
    if block.empty:
        return None
    col = "payload" if "payload" in block.columns else None
    if col is None:
        return block
    def _parse(v):
        if isinstance(v, dict):
            return v
        try:
            return json.loads(v) if isinstance(v, str) and v.strip() else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    payloads = pd.json_normalize(block[col].map(_parse))
    payloads.index = block.index
    base = block.drop(columns=[col])
    # events.csv already carries `run`, and the payload repeats it. Concatenating
    # both would leave a duplicated column name, and df["run"] would then return a
    # DataFrame rather than a Series. Keep the top-level column.
    payloads = payloads.drop(columns=[c for c in payloads.columns if c in base.columns])
    return pd.concat([base, payloads], axis=1)


def _col(df: pd.DataFrame, *names, default=None):
    """First present column as a Series, else a column of `default`."""
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(default, index=df.index)


def _spec_edits_from_authoring(auth: pd.DataFrame) -> pd.DataFrame:
    """Normalise the shipped authoring.csv onto the spec_edits column names."""
    out = pd.DataFrame({
        "external_pid": _col(auth, "external_pid"),
        "condition_id": _col(auth, "condition_id", "run", "condition"),
        "method": _col(auth, "method", "condition"),
        "task": _col(auth, "task"),
        "difficulty": _col(auth, "difficulty", "variant"),
        "phase": _col(auth, "phase"),
        "param": _col(auth, "field", "param"),
        "value": _col(auth, "value"),
        "prev_value": _col(auth, "prev_value"),
        "server_ts": _col(auth, "server_ts", "t_ms"),
        "client_ts": _col(auth, "client_ts"),
    })
    out = out.sort_values(["external_pid", "condition_id", "server_ts"])
    out["seq"] = out.groupby(["external_pid", "condition_id"]).cumcount()
    return out.reset_index(drop=True)


def _spec_edits_from_events(events: pd.DataFrame) -> pd.DataFrame | None:
    block = _event_payloads(events, "spec_edit")
    if block is None:
        return None
    out = pd.DataFrame({
        "external_pid": _col(block, "external_pid"),
        "condition_id": _col(block, "run", "condition_id", "condition"),
        "method": _col(block, "condition"),
        "task": _col(block, "task"),
        "difficulty": _col(block, "variant", "difficulty"),
        "phase": _col(block, "phase"),
        "param": _col(block, "param"),
        "value": _col(block, "value"),
        "server_ts": _col(block, "server_ts"),
        "client_ts": _col(block, "client_ts"),
    })
    out = out.sort_values(["external_pid", "condition_id", "server_ts"])
    out["seq"] = out.groupby(["external_pid", "condition_id"]).cumcount()
    return out.reset_index(drop=True)


def _teach_complete_from_events(events: pd.DataFrame) -> pd.DataFrame | None:
    block = _event_payloads(events, "teach_complete")
    if block is None:
        return None

    def _n(col):
        if col not in block.columns:
            return np.nan
        return block[col].map(lambda v: len(v) if isinstance(v, (list, tuple)) else np.nan)

    return pd.DataFrame({
        "external_pid": _col(block, "external_pid"),
        "condition_id": _col(block, "run", "condition_id", "condition"),
        "method": _col(block, "condition"),
        "task": _col(block, "task"),
        "difficulty": _col(block, "variant", "difficulty"),
        "modality": _col(block, "modality"),
        "server_ts": _col(block, "server_ts"),
        "description": _col(block, "description"),
        "n_ee_traj": _n("ee_traj"),
        "n_grip_traj": _n("grip_traj"),
        "n_ctrl_traj": _n("ctrl_traj"),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# De-identification
# ---------------------------------------------------------------------------
def _is_identifying(col: str) -> bool:
    lc = col.strip().lower()
    if lc in {c.lower() for c in C.IDENTIFYING_COLUMNS}:
        return True
    return any(rx.fullmatch(lc) for rx in _ID_RX)


def scrub_text(value):
    if not isinstance(value, str):
        return value
    out = value
    for rx, repl in _SCRUB_RX:
        out = rx.sub(repl, out)
    return out


def deidentify_tables(tables: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    """
    Drop identifying columns, convert absolute timestamps to per-participant
    relative seconds, and scrub free-text fields.
    """
    report = {"dropped_columns": {}, "relative_timestamps": {}, "scrubbed_cells": {}}
    out: dict[str, pd.DataFrame] = {}

    for name, df in tables.items():
        if name.startswith("_") or not isinstance(df, pd.DataFrame):
            out[name] = df
            continue
        d = df.copy()

        drop = [c for c in d.columns if _is_identifying(c)]
        # `external_pid` is the study pseudonym and must survive.
        drop = [c for c in drop if c.lower() != "external_pid"]
        if drop:
            d = d.drop(columns=drop)
            report["dropped_columns"][name] = drop

        ts_cols = [c for c in d.columns if c in C.TIMESTAMP_COLUMNS]
        if ts_cols and "external_pid" in d.columns:
            converted = []
            for c in ts_cols:
                num = pd.to_numeric(d[c], errors="coerce")
                if num.notna().sum() == 0:                     # ISO strings
                    num = pd.to_datetime(d[c], errors="coerce", utc=True)
                    num = num.astype("int64").where(num.notna()) / 1e9
                if num.notna().sum() == 0:
                    continue
                base = num.groupby(d["external_pid"]).transform("min")
                d[c] = (num - base).round(3)
                converted.append(c)
            if converted:
                report["relative_timestamps"][name] = converted

        ft = [c for c in d.columns if c.lower() in C.FREETEXT_COLUMNS]
        n_scrub = 0
        for c in ft:
            before = d[c].copy()
            d[c] = d[c].map(scrub_text)
            n_scrub += int((d[c].fillna("") != before.fillna("")).sum())
        if n_scrub:
            report["scrubbed_cells"][name] = n_scrub

        out[name] = d

    return out, report


# ---------------------------------------------------------------------------
# Cohort accounting
# ---------------------------------------------------------------------------
_EXCLUDE_PID_RX = [re.compile(p, re.IGNORECASE) for p in C.EXCLUDE_PID_PATTERNS]


def protocol_exclusions(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """
    Participants removed by protocol before any analysis: demo/pilot sessions and
    any PID on the explicit exclusion list. Returns {pid: reason}.
    """
    reasons: dict[str, str] = {}
    pids: set[str] = set()
    for name in ("trials", "participants", "raw_participants", "surveys", "events"):
        df = tables.get(name)
        if isinstance(df, pd.DataFrame) and "external_pid" in df.columns:
            pids |= set(df["external_pid"].dropna().astype(str))

    for pid, why in C.EXCLUDE_PIDS.items():
        if pid in pids:
            reasons[pid] = f"explicit exclusion: {why}"
    for pid in pids:
        if any(rx.fullmatch(pid) for rx in _EXCLUDE_PID_RX):
            reasons.setdefault(pid, "demo/test PID pattern")

    # The app marks demo sessions with assignment_meta.scheme = 'demo'.
    for name in ("participants", "raw_participants"):
        df = tables.get(name)
        if not isinstance(df, pd.DataFrame) or "assignment_meta" not in df.columns:
            continue
        for _, row in df.iterrows():
            meta = row["assignment_meta"]
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except (json.JSONDecodeError, TypeError):
                    meta = {}
            scheme = str((meta or {}).get("scheme", "")).lower()
            if scheme in C.EXCLUDE_ASSIGNMENT_SCHEMES:
                reasons.setdefault(str(row["external_pid"]),
                                   f"assignment_meta.scheme = '{scheme}'")
    return reasons


def apply_exclusions(tables: dict[str, pd.DataFrame], reasons: dict[str, str]
                     ) -> tuple[dict[str, pd.DataFrame], dict]:
    """Drop excluded participants from every table that keys on external_pid."""
    if not reasons:
        return tables, {"excluded_pids": {}, "rows_dropped": {}}
    dropped: dict[str, int] = {}
    out = {}
    for name, df in tables.items():
        if isinstance(df, pd.DataFrame) and "external_pid" in df.columns:
            mask = df["external_pid"].astype(str).isin(reasons)
            if mask.any():
                dropped[name] = int(mask.sum())
            out[name] = df[~mask].reset_index(drop=True)
        else:
            out[name] = df
    return out, {"excluded_pids": reasons, "rows_dropped": dropped}


def cohort_audit(tables: dict[str, pd.DataFrame]) -> dict:
    """Who is in the export, who has usable data, and why anyone was excluded."""
    trials = tables["trials"]
    per_pid = []
    for pid, g in trials.groupby("external_pid"):
        completed = int(g["trust_after_rollout"].notna().sum()) if "trust_after_rollout" in g else 0
        deploys = int(g["deploy"].notna().sum()) if "deploy" in g else 0
        per_pid.append({
            "pid": pid,
            "participant_number": int(g["participant_number"].dropna().iloc[0])
            if "participant_number" in g and g["participant_number"].notna().any() else None,
            "williams_row": int(g["williams_row"].dropna().iloc[0])
            if "williams_row" in g and g["williams_row"].notna().any() else None,
            "n_trials_assigned": int(len(g)),
            "n_trials_completed": completed,
            "n_deploy_decisions": deploys,
            "tasks": sorted(g["task"].dropna().unique().tolist()),
            "included": completed >= C.MIN_TRIALS_FOR_INCLUSION,
            "exclusion_reason": None if completed >= C.MIN_TRIALS_FOR_INCLUSION
            else f"only {completed}/{C.N_TRIALS_PER_PARTICIPANT} trials completed",
        })
    per_pid.sort(key=lambda r: (r["participant_number"] is None, r["participant_number"]))
    included = [p for p in per_pid if p["included"]]
    return {
        "n_enrolled": len(per_pid),
        "n_included": len(included),
        "n_excluded": len(per_pid) - len(included),
        "included_pids": [p["pid"] for p in included],
        "excluded_pids": [p["pid"] for p in per_pid if not p["included"]],
        "participants": per_pid,
        "trials_expected_per_participant": C.N_TRIALS_PER_PARTICIPANT,
    }


def integrity_checks(tables: dict[str, pd.DataFrame], cohort: dict) -> list[dict]:
    """Design-level sanity checks worth surfacing before anyone models anything."""
    checks = []
    trials = tables["trials"]

    def add(name, ok, detail):
        checks.append({"check": name, "status": "ok" if ok else "attention", "detail": detail})

    counts = trials.groupby("external_pid").size()
    add("18 trials assigned per participant",
        bool((counts == C.N_TRIALS_PER_PARTICIPANT).all()),
        f"trial counts: {counts.to_dict()}")

    for pid in cohort["included_pids"]:
        g = trials[trials["external_pid"] == pid]
        cells = g.groupby(["method", "task", "difficulty"], observed=True).size()
        add(f"design fully crossed for {pid}",
            bool((cells == 1).all()) and len(cells) == C.N_TRIALS_PER_PARTICIPANT,
            f"{len(cells)} unique method x task x difficulty cells, "
            f"max repeats {int(cells.max()) if len(cells) else 0}")

    if "williams_row" in trials.columns:
        rows = trials.groupby("external_pid")["williams_row"].first()
        add("Williams rows distinct across participants",
            rows.loc[cohort["included_pids"]].nunique() == len(cohort["included_pids"])
            if cohort["included_pids"] else True,
            f"rows used: {rows.to_dict()}")

    if "success_rate_k" in trials.columns:
        add("offline re-scoring pass has been run",
            bool(trials["success_rate_k"].notna().any()),
            C.SINGLE_DRAW_CAVEAT if trials["success_rate_k"].isna().all()
            else "success_rate_k present")

    if "attention_check_passed" in trials.columns:
        add("attention checks administered",
            bool(trials["attention_check_passed"].notna().any()),
            "no attention-check data in this export; the checks were not administered")

    if "teach_complete" in tables:
        tc = tables["teach_complete"]
        dupes = tc.groupby(["external_pid", "condition_id"]).size()
        bad = dupes[dupes > 1]
        add("one teaching submission per trial", bad.empty,
            "duplicates: " + (", ".join(f"{p}/{c} x{n}" for (p, c), n in bad.items())
                              if not bad.empty else "none"))

    # Policy provenance. In the demonstration condition the deploy is supposed to be
    # derived from the participant's OWN teaching. `demo_fallback` means it was not:
    # the trainer could not derive a plan and substituted the ground-truth task plan.
    if "policy_source" in trials.columns:
        demo = trials[(trials["method"] == "demonstration") & trials["policy_source"].notna()]
        if len(demo):
            n_fb = int(demo["policy_source"].isin(["demo_fallback", "error_fallback"]).sum())
            add("demonstration policies come from the participant's own teaching",
                n_fb == 0,
                f"{n_fb} of {len(demo)} trained demonstration trials "
                f"({100 * n_fb / len(demo):.0f}%) used a ground-truth plan instead of the "
                f"participant's demonstration (policy_source = demo_fallback/error_fallback). "
                f"On those trials the participant judged a policy that was not theirs, so "
                f"trust, deploy and calibration measures do not reflect their own teaching.")

    if "attention_check_passed" in trials.columns:
        ac = trials[trials["attention_check_passed"].notna()]
        if len(ac):
            n_fail = int((~ac["attention_check_passed"].astype(bool)).sum())
            add("attention checks pass at a plausible rate",
                n_fail / len(ac) < 0.30,
                f"{n_fail} of {len(ac)} administered checks failed "
                f"({100 * n_fail / len(ac):.0f}%). A rate this high across nearly every "
                f"participant points at the item or its scoring key rather than at "
                f"inattention. `attention_check_expected` is not in the export, so the "
                f"flag cannot be audited from these files alone.")

    surveys = tables.get("surveys")
    if isinstance(surveys, pd.DataFrame) and not surveys.empty:
        cond = "condition" if "condition" in surveys.columns else "condition_id"
        key = [c for c in ["external_pid", cond, "phase", "instrument", "item_id"]
               if c in surveys.columns]
        n_dup = int(surveys.duplicated(key, keep="first").sum())
        add("no duplicate questionnaire item rows", n_dup == 0,
            f"{n_dup} duplicate row(s) on (participant, condition, phase, instrument, item). "
            f"These are silently absorbed by aggfunc='first' here, but a reshape to wide in "
            f"another tool turns the duplicated key into a list-column and fails later with "
            f"an error that never mentions survey rows.")

    add("participants meet the confirmatory-analysis minimum",
        cohort["n_included"] >= C.MIN_N_FOR_CONFIRMATORY,
        f"{cohort['n_included']} included; {C.MIN_N_FOR_CONFIRMATORY} is the threshold "
        f"below which this pipeline labels all inference preliminary")

    return checks


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------
def _resolve_snapshot(export_dir: Path | None, raw_dir: Path | None,
                      use_snapshot: Path | None,
                      force_snapshot: bool) -> tuple[Path, dict]:
    """
    Decide which snapshot this run reads, in priority order:

      1. an explicit snapshot (use_snapshot)
      2. an explicit export folder or zip (--export), which is snapshotted first
      3. the most recent existing snapshot  <- what "no --export" means
      4. the bundled sample export, only when nothing has ever been ingested

    Order matters. When 3 sat below the sample export, a plain `run_pipeline.py all`
    quietly re-ran the 4-participant demo data over the top of a real cohort.
    """
    if use_snapshot is not None:
        snap = Path(use_snapshot)
        return snap, {"source": "explicit snapshot", "snapshot": str(snap),
                      "quarantined": [], "reused_existing": True}

    if export_dir is not None:
        src = Path(export_dir)
        if not src.exists():
            raise FileNotFoundError(f"No export at {src}")
        return snapshot_export(src, raw_dir, force=force_snapshot)

    existing = latest_snapshot(raw_dir)
    if existing is not None:
        return existing, {"source": "latest snapshot (no --export given)",
                          "snapshot": str(existing), "quarantined": [],
                          "reused_existing": True}

    if C.DEFAULT_EXPORT_DIR.is_dir():
        return snapshot_export(C.DEFAULT_EXPORT_DIR, raw_dir, force=force_snapshot)

    raise FileNotFoundError(
        f"Nothing to ingest: no snapshot in {C.RAW_EXPORTS_DIR} and no export at "
        f"{C.DEFAULT_EXPORT_DIR}.\n"
        f"  python run_pipeline.py all --export /path/to/export"
    )


def run(run_obj: Run, export_dir: Path | None = None, raw_dir: Path | None = None,
        use_snapshot: Path | None = None, force_snapshot: bool = False) -> dict:
    out_dir = run_obj.dir("ingest")

    snap, snap_report = _resolve_snapshot(export_dir, raw_dir, use_snapshot,
                                          force_snapshot)

    tables = load_export(snap)
    missing = tables.pop("_missing", [])
    # Protocol exclusions happen before de-identification and before any counting,
    # so demo sessions never reach the analysis or the participant tally.
    excl_reasons = protocol_exclusions(tables)
    tables, excl_report = apply_exclusions(tables, excl_reasons)
    tables, deid_report = deidentify_tables(tables)
    cohort = cohort_audit(tables)
    checks = integrity_checks(tables, cohort)

    # De-identified working copies
    C.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            continue
        fname = f"{name}_deid.csv"
        df.to_csv(C.INTERIM_DIR / fname, index=False)
        df.to_csv(out_dir / fname, index=False)
        written.append(fname)

    pd.DataFrame(cohort["participants"]).to_csv(out_dir / "cohort_audit.csv", index=False)

    report = {
        "snapshot": snap_report,
        "snapshot_dir": str(snap),
        "tables_loaded": sorted(k for k in tables if isinstance(tables[k], pd.DataFrame)),
        "tables_missing": missing,
        "deidentification": deid_report,
        "protocol_exclusions": excl_report,
        "cohort": cohort,
        "integrity_checks": checks,
        "caveats": [C.SINGLE_DRAW_CAVEAT, C.DESIGN_DISCREPANCY],
    }
    (out_dir / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "deidentification_report.txt").write_text(_render_deid_text(report))

    inputs = [snap / r
              for rel in C.EXPORT_FILES.values()
              for r in (rel if isinstance(rel, (list, tuple)) else [rel])
              if (snap / r).exists()]
    run_obj.record_inputs(inputs)
    run_obj.write_meta({"n_participants": cohort["n_included"],
                        "n_enrolled": cohort["n_enrolled"],
                        "snapshot": str(snap)})
    run_obj.record_stage("ingest", n_enrolled=cohort["n_enrolled"],
                         n_included=cohort["n_included"],
                         n_protocol_excluded=len(excl_reasons),
                         tables=len(written),
                         quarantined_files=len(snap_report.get("quarantined", [])))
    return {"tables": tables, "report": report, "snapshot": snap}


def _render_deid_text(report: dict) -> str:
    d = report["deidentification"]
    c = report["cohort"]
    L = ["DE-IDENTIFICATION AND COHORT REPORT", "=" * 70, "",
         f"Snapshot: {report['snapshot_dir']}",
         f"Source:   {report['snapshot'].get('source')}", ""]

    L += ["Files quarantined (identifying, held outside the analysis snapshot)", "-" * 70]
    q = report["snapshot"].get("quarantined", [])
    L += [f"  {x['file']}  ->  {x['moved_to']}" for x in q] or ["  (none)"]

    L += ["", "Identifying columns dropped", "-" * 70]
    if d["dropped_columns"]:
        L += [f"  {t}: {', '.join(cols)}" for t, cols in sorted(d["dropped_columns"].items())]
    else:
        L += ["  (none matched)"]

    L += ["", "Timestamps converted to seconds since each participant's first event", "-" * 70]
    if d["relative_timestamps"]:
        L += [f"  {t}: {', '.join(cols)}" for t, cols in sorted(d["relative_timestamps"].items())]
    else:
        L += ["  (none)"]

    L += ["", "Free-text cells scrubbed (emails / URLs / IPs / phone numbers)", "-" * 70]
    L += [f"  {t}: {n} cells" for t, n in sorted(d["scrubbed_cells"].items())] or ["  (none)"]

    pe = report.get("protocol_exclusions", {}).get("excluded_pids", {})
    L += ["", "Protocol exclusions (removed before analysis)", "-" * 70]
    L += [f"  {pid}: {why}" for pid, why in sorted(pe.items())] or ["  (none)"]
    rd = report.get("protocol_exclusions", {}).get("rows_dropped", {})
    if rd:
        L += ["  rows dropped: " + ", ".join(f"{k} {v}" for k, v in sorted(rd.items()))]

    L += ["", "Cohort", "-" * 70,
          f"  enrolled: {c['n_enrolled']}   included: {c['n_included']}   "
          f"excluded: {c['n_excluded']}"]
    for p in c["participants"]:
        flag = "INCLUDED" if p["included"] else "EXCLUDED"
        L.append(f"  {p['pid']:>5}  #{p['participant_number']}  williams_row={p['williams_row']}  "
                 f"{p['n_trials_completed']}/{p['n_trials_assigned']} trials  {flag}"
                 + (f"  ({p['exclusion_reason']})" if p["exclusion_reason"] else ""))

    L += ["", "Integrity checks", "-" * 70]
    for chk in report["integrity_checks"]:
        L.append(f"  [{chk['status'].upper():>9}] {chk['check']}")
        L.append(f"              {chk['detail']}")

    L += ["", "Caveats carried into the analysis", "-" * 70]
    for cav in report["caveats"]:
        L.append("  - " + cav)
    return "\n".join(L) + "\n"
