"""
Stage 7 - RELEASE.

Assembles the public open-source bundle: the de-identified dataset, the code that
produced it, the figures, and the documentation needed to reproduce a run from a cold
checkout.

HOW THIS DIFFERS FROM `share`
    `share` produces a bundle for a named collaborator who already has study context.
    It keys on `pid`, the enrolment id, so it can be reconciled against internal notes.

    `release` produces a bundle for strangers, permanently, on the public internet.
    It therefore:
      * keys ONLY on `display_id` (P01..PN) and drops `pid` entirely -- enrolment ids
        gap, and the gaps disclose how many people started and did not finish;
      * adds demographics, which `share` omits;
      * ships the source, a licence and a citation file, because data without the code
        that produced it is not reproducible and code without a licence is not usable;
      * scans harder. Everything `share` looks for, plus latitude/longitude pairs and
        free-text columns, which is where the Qualtrics export hides its identifiers.

    Irreversibility is the reason for the difference. A collaborator can be asked to
    delete a file. A public repository is mirrored, forked and archived within hours.

WHAT IS DELIBERATELY NOT INCLUDED
    data/raw/           the verbatim export; carries account UUIDs and a vendor
                        manifest naming a personal email.
    data/raw/_private/  the pid <-> account map and the raw Qualtrics download.
    results/            run directories embed absolute paths and snapshot hashes.
    Exact ages, free-text job titles, IP addresses, geolocation, timestamps.

CONSENT IS A PRECONDITION THIS CODE CANNOT CHECK. Open publication of human-subjects
data requires that participants consented to open publication specifically -- consent
to "the research team" or "the university" does not cover a public repository. The
builder prints this and refuses to zip unless `consent_confirmed=True` is passed.
"""
from __future__ import annotations

import re
import shutil
from datetime import date
from pathlib import Path

import pandas as pd

from . import config as C
from . import demographics as D
from . import figstyle as F
from . import share
from .runs import Run

# Everything `share` scans for, plus the two classes the Qualtrics export introduces.
EXTRA_SCAN_PATTERNS = {
    # Qualtrics response ids are a distinctive literal, so a text match is precise.
    "Qualtrics response id": r"\bR_[A-Za-z0-9]{10,}\b",
}
# Geolocation is caught by COLUMN NAME below, not by a text pattern. A regex for
# "two decimals separated by a comma" matches every pair of floats in a results table --
# it produced 684 hits on legitimate data and buried everything real. The Qualtrics
# export puts coordinates in named columns, which is what FORBIDDEN_COLUMNS matches.

# Public documentation URLs. A URL in a free-text ANSWER can identify someone; a link to
# a licence or a plotting library in a README or a PDF producer string cannot. Allowlisted
# for non-CSV files only -- inside a data file every URL is still reported.
URL_ALLOWLIST = re.compile(
    r"^https?://(creativecommons\.org|matplotlib\.org|www\.gnu\.org|opensource\.org|"
    r"doi\.org|github\.com/kite-ml|orcid\.org|schema\.org)(/|$)", re.IGNORECASE)

# Columns that must never appear in a public file, by name, whatever they contain.
# `participant_number` is here for the same reason `pid` is: it is an enrolment index
# running 1..21 with gaps, so it discloses how many people started and did not finish --
# the exact fact display ids exist to withhold -- and it joins straight back to the
# enrolment record. It has no analytical use; `williams_row` carries the design and stays.
FORBIDDEN_COLUMNS = re.compile(
    r"^(pid|participant_number|user_id|participant_id|email|.*_email|ip.?address|"
    r"name|full_name|job_title|age|latitude|longitude|location.*|responseid|response_id|"
    r"start.?date|end.?date|recorded.?date)$", re.IGNORECASE)


def _scan_extra(root: Path) -> list[dict]:
    """The release-only patterns, run over every file `share.scan_bundle` also reads."""
    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "PII_SCAN.txt":
            continue                       # never scan a previous run's own report
        if p.suffix.lower() not in (".csv", ".md", ".txt", ".json", ".cff", ".py"):
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        for label, rx in EXTRA_SCAN_PATTERNS.items():
            for m in re.finditer(rx, text):
                findings.append({"file": str(p.relative_to(root)), "kind": label,
                                 "full": m.group(0), "excerpt": m.group(0)[:40]})
        if p.suffix.lower() == ".csv":
            try:
                cols = pd.read_csv(p, nrows=0).columns
            except Exception:
                continue
            for c in cols:
                if FORBIDDEN_COLUMNS.match(str(c).strip()):
                    findings.append({"file": str(p.relative_to(root)),
                                     "kind": "forbidden column", "excerpt": str(c)})
    return findings


def _public_table(df: pd.DataFrame) -> pd.DataFrame:
    """Swap the enrolment id for the display id and drop the original.

    `pid` is what every internal file joins on, which is exactly why it cannot ship:
    its gaps (P02, P05, P06, 07...) tell a reader how many people enrolled and did not
    finish, and it is the join key back to the account map.
    """
    out = df.copy()
    drop = [c for c in out.columns if FORBIDDEN_COLUMNS.match(str(c).strip())]
    if "display_id" in out.columns:
        out = out[out["display_id"].notna()]
        cols = ["display_id"] + [c for c in out.columns
                                 if c != "display_id" and c not in drop]
        out = out[cols]
    return out.reset_index(drop=True)


def build(run_obj: Run, out_root: Path | None = None,
          consent_confirmed: bool = False, zip_it: bool = True) -> dict:
    """Assemble the public bundle. Returns a report; writes nothing outside `out_root`."""
    out_root = Path(out_root or C.PROJECT_ROOT / "release")
    bundle = out_root / f"{date.today():%Y-%m-%d}_teaching-abstraction_open-data"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "data").mkdir(parents=True)
    (bundle / "figures").mkdir(parents=True)

    tidy = pd.read_csv(run_obj.path("tidy", "tidy_trials.csv"), low_memory=False)
    inc = tidy[tidy["included"]].copy()
    included_pids = sorted(inc["pid"].unique())
    dmap = F.display_pid_map(included_pids)

    # ---- 1. per-trial table -------------------------------------------------
    cols = [c for c in share.SHARE_COLUMNS if c in inc.columns]
    trials = _public_table(inc[cols])
    trials.to_csv(bundle / "data" / "trials.csv", index=False)

    # ---- 2. per-participant summary ----------------------------------------
    parts = pd.read_csv(run_obj.path("tidy", "participants.csv"))
    parts = _public_table(parts[parts["included"]].drop(columns=["included"]))
    parts.to_csv(bundle / "data" / "participants.csv", index=False)

    # ---- 3. questionnaire items --------------------------------------------
    items_path = run_obj.path("tidy", "items_long.csv")
    n_items = 0
    if items_path.exists():
        items = pd.read_csv(items_path, low_memory=False)
        items["display_id"] = items["pid"].map(dmap)
        items = _public_table(items)
        items.to_csv(bundle / "data" / "survey_items.csv", index=False)
        n_items = len(items)

    # ---- 4. demographics ----------------------------------------------------
    demo = D.load_demographics(C.DEMOGRAPHICS_RAW, included_pids, dmap)
    demo_cov = D.coverage(demo, included_pids)
    if not demo.empty:
        _public_table(demo).to_csv(bundle / "data" / "demographics.csv", index=False)

    # ---- 5. codebook --------------------------------------------------------
    cb_path = run_obj.path("tidy", "codebook.csv")
    if cb_path.exists():
        cb = pd.read_csv(cb_path)
        cb = cb[~cb["column"].astype(str).str.match(FORBIDDEN_COLUMNS)]
        cb.to_csv(bundle / "data" / "codebook.csv", index=False)

    # ---- 6. figures ---------------------------------------------------------
    plates = run_obj.dir("plates")
    n_figs = 0
    for p in sorted(plates.glob("plate*.p*")):
        shutil.copy2(p, bundle / "figures" / p.name)
        n_figs += 1
    for extra in ("captions.tex", "captions.md"):
        src = plates / extra
        if src.exists():
            shutil.copy2(src, bundle / "figures" / extra)

    # ---- 7. the code that produced all of it --------------------------------
    # Without this the dataset is not reproducible, and a reviewer cannot check a
    # single number. Source only -- no caches, no run directories.
    code_dst = bundle / "code"
    shutil.copytree(C.PROJECT_ROOT / "src", code_dst / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("run_pipeline.py", "requirements.txt", "Makefile", "pyproject.toml"):
        src = C.PROJECT_ROOT / f
        if src.exists():
            shutil.copy2(src, code_dst / f)
    # scripts/ is DELIBERATELY EXCLUDED. Those are production data-collection tools, not
    # analysis: extract_from_db.py embeds a real account UUID and the GCP project id, and
    # fetch_and_update.sh embeds internal API endpoints. Neither is needed to reproduce
    # anything from the published tables, and both would publish live infrastructure.

    return {"bundle": bundle, "n_trials": len(trials), "n_participants": len(parts),
            "n_items": n_items, "n_figures": n_figs, "demographics": demo_cov,
            "consent_confirmed": consent_confirmed, "display_map": dmap}


def _docs(bundle: Path, rep: dict, run_obj: Run) -> None:
    """README, licences and citation metadata.

    Licences are DEFAULTS, not decisions: MIT for code and CC BY 4.0 for data are the
    common choice for an academic release, but the choice belongs to the author and
    their institution. The README says so where a reader will see it.
    """
    demo = rep["demographics"]
    (bundle / "LICENSE-CODE.txt").write_text(
        "MIT License\n\n"
        f"Copyright (c) {date.today():%Y} the authors\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy "
        "of this software and associated documentation files (the \"Software\"), to deal "
        "in the Software without restriction, including without limitation the rights "
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell "
        "copies of the Software, and to permit persons to whom the Software is "
        "furnished to do so, subject to the following conditions:\n\n"
        "The above copyright notice and this permission notice shall be included in all "
        "copies or substantial portions of the Software.\n\n"
        "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR "
        "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, "
        "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE "
        "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER "
        "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, "
        "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE "
        "SOFTWARE.\n")

    (bundle / "LICENSE-DATA.txt").write_text(
        "Creative Commons Attribution 4.0 International (CC BY 4.0)\n\n"
        "The contents of data/ are licensed CC BY 4.0. You may share and adapt them for "
        "any purpose, including commercially, provided you give appropriate credit.\n\n"
        "Full text: https://creativecommons.org/licenses/by/4.0/legalcode\n\n"
        "ADDITIONAL CONDITION, binding on any use of this dataset:\n"
        "Do not attempt to re-identify participants, and do not combine this dataset "
        "with other sources for that purpose.\n")

    (bundle / "CITATION.cff").write_text(
        "cff-version: 1.2.0\n"
        "message: If you use this dataset or code, please cite the paper below.\n"
        "title: \"Teaching Robots by Showing, Telling, or Grading: How Abstraction "
        "Shapes Non-Experts' Trust in Robot Policies\"\n"
        "abstract: >-\n"
        "  Within-subjects study of how the abstraction level of a teaching method\n"
        "  (demonstration, natural language, reward specification) shapes non-experts'\n"
        "  trust in, and willingness to deploy, the resulting robot policies.\n"
        "authors:\n"
        "  - family-names: TODO\n"
        "    given-names: TODO\n"
        "    affiliation: University College London\n"
        f"date-released: {date.today():%Y-%m-%d}\n"
        "license: CC-BY-4.0\n"
        "keywords:\n"
        "  - human-robot interaction\n"
        "  - trust\n"
        "  - robot learning\n"
        "  - end-user programming\n")

    missing = demo["pids_without_demographics"]
    (bundle / "README.md").write_text(f"""# Teaching Robots by Showing, Telling, or Grading — open data and code

De-identified data and the complete analysis pipeline for a within-subjects study of how
the abstraction level of a teaching method shapes non-experts' trust in robot policies.

**{rep['n_participants']} participants · {rep['n_trials']} trials · 3 teaching methods ×
3 tasks × 2 difficulty levels, fully within-subjects.**

## Layout

```
data/
  trials.csv         one row per participant × trial ({rep['n_trials']} rows) — the analysis table
  participants.csv   one row per participant
  survey_items.csv   one row per questionnaire item response
  demographics.csv   pre-study questionnaire, de-identified ({demo['n_with_demographics']} of {demo['n_participants']} participants)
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

Participants are `P01`–`P{rep['n_participants']:02d}`, assigned sequentially over the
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

{"**Demographics coverage.** " + str(demo["n_with_demographics"]) + " of " + str(demo["n_participants"]) + " participants completed the pre-study questionnaire; " + ", ".join(sorted(dict.fromkeys(rep["display_map"].get(p, p) for p in missing))) + " did not. Those values are missing, never imputed." if missing else ""}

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
""")


def run(run_obj: Run, out_root: Path | None = None,
        consent_confirmed: bool = False, zip_it: bool = True) -> dict:
    """Build, document, scan, and only then package."""
    rep = build(run_obj, out_root=out_root, consent_confirmed=consent_confirmed)
    bundle = rep["bundle"]
    _docs(bundle, rep, run_obj)

    # Scan LAST, over the finished bundle including the documentation -- a README can
    # leak an identifier as easily as a CSV, and the code copied in could carry a
    # hard-coded path or token.
    scan = share.scan_bundle(bundle)
    extra = _scan_extra(bundle)
    # Drop allowlisted documentation URLs from non-data files before judging the bundle.
    def _keep(f):
        if f["kind"] != "URL" or str(f["file"]).endswith(".csv"):
            return True
        return not URL_ALLOWLIST.match(f.get("full", f["excerpt"]))
    scan["findings"] = [f for f in list(scan["findings"]) + extra if _keep(f)]
    scan["n_findings"] = len(scan["findings"])
    scan["clean"] = scan["n_findings"] == 0
    (bundle / "PII_SCAN.txt").write_text(share._render_scan(scan))
    rep["scan"] = scan

    # Two independent gates. The scan is mechanical; consent is a human judgement the
    # code cannot make, so an unconfirmed bundle is built and left on disk for review
    # but never packaged for upload.
    rep["zipped"] = False
    if scan["clean"] and consent_confirmed and zip_it:
        shutil.make_archive(str(bundle), "zip", root_dir=bundle.parent,
                            base_dir=bundle.name)
        rep["zipped"] = True
    return rep
