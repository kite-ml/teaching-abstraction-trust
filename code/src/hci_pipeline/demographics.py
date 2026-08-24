"""
Demographics from the Qualtrics pre-study questionnaire.

The Qualtrics export is a DIRECT-IDENTIFIER FILE and never enters the analysis path
intact. As downloaded it carries, for every respondent: IP address, location latitude
and longitude, a response id, recipient name/email columns, and exact submission
timestamps -- plus a free-text job title specific enough ("Senior Software Engineer",
"Sustainable finance analyst") that with age, gender and an inferred country it
identifies a person in a 17-participant sample on its own.

So the raw file is quarantined to `data/raw/_private/` (git-ignored, chmod 600) and this
module is the only way its contents reach anything else. What comes out carries no
direct identifier and no free text.

WHAT IS DROPPED, AND WHY

    IPAddress                     direct identifier; also resolves to a household
    Location{Latitude,Longitude}  geolocation, precise to a few hundred metres
    ResponseId                    links back to the Qualtrics account
    Recipient*, ExternalReference identity columns; empty in this export, dropped anyway
                                  because an empty column invites being filled later
    Start/End/RecordedDate        exact timestamps re-identify via session order
    job_title                     free text, and the highest re-identification risk here

WHAT IS COARSENED

    age -> age_band               a single year plus gender is close to unique at this
                                  sample size. The band keeps the analytical content
                                  (is this a younger or older sample) and drops the
                                  precision that identifies. Exact ages stay in the
                                  quarantined file for anyone with ethics approval.

WHAT IS KEPT

    Everything categorical and non-identifying: gender, field of study, employment
    status, whether the job is technical, and the five self-rated experience measures
    (programming, teleoperation, robots, AI use, gaming hours and years). These are
    the covariates the paper actually needs -- a technical-background measure and a
    prior-robot-exposure measure -- with none of the specificity that identifies.

RESPONDENTS WHO ARE NOT PARTICIPANTS are dropped: a blank participant id, a pilot id
(`MD1`), and anyone excluded from the analysis. The questionnaire went out more widely
than the study finished, and a demographics table longer than the participant table
invites exactly the question the exclusions already answer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import figstyle as F

# Qualtrics ships three header rows: machine names, then question text, then an
# ImportId JSON blob. Rows 2 and 3 are documentation, not data.
_SKIP_ROWS = [1, 2]

DROP_COLUMNS = [
    "IPAddress", "LocationLatitude", "LocationLongitude", "ResponseId",
    "RecipientLastName", "RecipientFirstName", "RecipientEmail", "ExternalReference",
    "StartDate", "EndDate", "RecordedDate", "DistributionChannel", "UserLanguage",
    "Status", "Progress", "Finished", "job_title",
]

# Kept as-is: closed-response items with a fixed option set.
KEEP_COLUMNS = [
    "gender", "edu_field", "employment", "job_technical",
    "prog_exp", "teleop_exp", "robot_exp", "ai_use", "games_hours", "games_years",
]

AGE_BANDS = [(0, 24, "18-24"), (25, 34, "25-34"), (35, 44, "35-44"), (45, 200, "45+")]


def _age_band(v) -> str | float:
    try:
        a = int(float(str(v).strip()))
    except (TypeError, ValueError):
        return np.nan
    for lo, hi, lab in AGE_BANDS:
        if lo <= a <= hi:
            return lab
    return np.nan


def load_demographics(path: Path | str, included_pids, display_map: dict) -> pd.DataFrame:
    """De-identified demographics for the ANALYSED participants, keyed by display id.

    `included_pids` and `display_map` come from the run being built, so this table can
    never describe someone the analysis excluded, and never uses an id the figures do
    not print.
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    raw = pd.read_csv(path, skiprows=_SKIP_ROWS)
    raw.columns = [c.strip() for c in raw.columns]

    id_col = next((c for c in raw.columns if c.strip().lower() in
                   ("participant id", "participant_id", "pid")), None)
    if id_col is None:
        raise KeyError(f"No participant id column in {path.name}: {list(raw.columns)[:20]}")

    # Normalise both sides through the same function the figures use, so `22`, `P22`
    # and ` P22 ` are one participant rather than three.
    raw["_norm"] = raw[id_col].map(F.pid_label)
    included_norm = {F.pid_label(p): p for p in included_pids}
    keep = raw[raw["_norm"].isin(included_norm)].copy()

    load_demographics.n_rows_in = int(len(raw))
    load_demographics.n_dropped_not_participants = int(len(raw) - len(keep))
    # A participant answering twice would silently double a row and break the join.
    dup = keep["_norm"].duplicated(keep="first")
    load_demographics.n_duplicate_respondents = int(dup.sum())
    keep = keep[~dup]

    out = pd.DataFrame({
        "pid": keep["_norm"].map(included_norm),
        "display_id": keep["_norm"].map(
            lambda n: display_map.get(included_norm.get(n))),
        "age_band": keep["age"].map(_age_band) if "age" in keep.columns else np.nan,
    })
    for col in KEEP_COLUMNS:
        if col in keep.columns:
            out[col] = keep[col].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})

    # Response duration is not identifying and says something about care taken, so it
    # survives -- rounded, because a to-the-second value is a fingerprint across files.
    if "Duration (in seconds)" in keep.columns:
        out["survey_duration_s"] = (
            pd.to_numeric(keep["Duration (in seconds)"], errors="coerce")
            .round(-1).astype("Int64"))

    return out.sort_values("display_id").reset_index(drop=True)


def coverage(demo: pd.DataFrame, included_pids) -> dict:
    """Who has demographics and who does not -- reported, never silently imputed."""
    have = set(demo["pid"]) if not demo.empty else set()
    missing = sorted(set(included_pids) - have)
    return {
        "n_participants": len(set(included_pids)),
        "n_with_demographics": len(have),
        "pids_without_demographics": missing,
        "note": ("Participants without a row did not complete the Qualtrics "
                 "questionnaire. Values are left missing, never imputed."),
    }
