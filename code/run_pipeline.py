#!/usr/bin/env python
"""
Teaching-abstraction study pipeline.

One command runs everything:

    python run_pipeline.py all

Each stage also runs on its own, against the most recent run directory:

    python run_pipeline.py ingest      # snapshot + de-identify the export
    python run_pipeline.py tidy        # score instruments, build tidy_trials.csv
    python run_pipeline.py analyse     # statistics -> tables + analysis_results.json
    python run_pipeline.py figures     # exploration gallery + captions
    python run_pipeline.py plates      # paper-ready composite plates + LaTeX captions
    python run_pipeline.py report      # report.md + summary.md

Build a de-identified bundle to hand to a supervisor or collaborator:

    python run_pipeline.py share       # -> share/<date>_teaching-abstraction_n<N>/

Every run writes to its own timestamped directory under results/ and nothing is
ever overwritten. `results/latest` points at the most recent one.

    python run_pipeline.py runs        # list previous runs
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hci_pipeline import config as C          # noqa: E402
from hci_pipeline.runs import Run, list_runs  # noqa: E402

STAGES = ["ingest", "tidy", "analyse", "figures", "plates", "report"]


class Reporter:
    """Terminal progress that stays readable when stages are run individually."""

    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.t0 = time.time()

    def say(self, msg: str = "") -> None:
        if not self.quiet:
            print(msg, flush=True)

    def stage(self, name: str, n: int, total: int) -> None:
        self.say(f"\n\033[1m[{n}/{total}] {name}\033[0m")
        self._t = time.time()

    def done(self, detail: str = "") -> None:
        self.say(f"      done in {time.time() - self._t:.1f}s" + (f" — {detail}" if detail else ""))

    def finish(self, run_obj: Run) -> None:
        self.say(f"\n\033[1mComplete in {time.time() - self.t0:.1f}s\033[0m")
        self.say(f"  results:  {run_obj.root}")
        self.say(f"  report:   {run_obj.root / 'report.md'}")
        self.say(f"  summary:  {run_obj.root / 'summary.md'}")
        self.say(f"  plates:   {run_obj.root / '05_plates'}  (captions.tex, figures.tex)")
        self.say(f"  latest ->  {run_obj.root.parent / 'latest'}")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Analysis pipeline for the teaching-abstraction robot-trust study.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("stage", nargs="?", default="all",
                   choices=["all", *STAGES, "runs", "share", "release"],
                   help="pipeline stage to run (default: all)")
    p.add_argument("--export", type=Path, default=None,
                   help="path to a Kite research export folder "
                        f"(default: {C.DEFAULT_EXPORT_DIR.name}/)")
    p.add_argument("--run-id", default=None,
                   help="operate on a specific run directory instead of the most recent")
    p.add_argument("--new-run", action="store_true",
                   help="force a new run directory even for a single stage")
    p.add_argument("--tag", default=None,
                   help="suffix appended to the run directory name, e.g. --tag pilot")
    p.add_argument("--permutations", type=int, default=C.N_PERMUTATIONS,
                   help=f"permutation resamples for the randomisation tests "
                        f"(default {C.N_PERMUTATIONS})")
    p.add_argument("--force-snapshot", action="store_true",
                   help="re-copy the export even if today's snapshot already exists")
    p.add_argument("--no-zip", action="store_true",
                   help="share/release: leave the bundle as a folder instead of zipping it")
    p.add_argument("--consent-confirmed", action="store_true",
                   help="release: confirm participant consent covers OPEN publication. "
                        "Without this the bundle is built and scanned but never zipped.")
    p.add_argument("--quiet", "-q", action="store_true")
    args = p.parse_args()

    rep = Reporter(args.quiet)

    if args.stage == "runs":
        runs = list_runs()
        if not runs:
            print("No runs yet. Start with:  python run_pipeline.py all")
            return 0
        print(f"{'run':<34} {'created':<20} {'n':>3}  stages")
        for r in runs:
            print(f"{r['run_id']:<34} {str(r['created'])[:19]:<20} "
                  f"{str(r['n_participants']):>3}  {', '.join(r['stages'])}")
        print(f"\n{len(runs)} run(s) preserved in {C.RESULTS_DIR}")
        return 0

    if args.stage == "share":
        from hci_pipeline import share as share_mod
        run_obj = Run.open(run_id=args.run_id)
        out = share_mod.run(run_obj, zip_it=not args.no_zip)
        sc = out["scan"]
        print(f"\nBundle: {out['bundle']}")
        print(f"  {out['n_participants']} participants · {out['n_trials']} trials · "
              f"{out['files']} files")
        if sc["clean"]:
            print(f"  \033[32mPII scan: CLEAN\033[0m ({sc['n_files_scanned']} files checked)")
        else:
            print(f"  \033[31mPII scan: {sc['n_findings']} FINDING(S) — do not share\033[0m")
            for f in sc["findings"][:10]:
                print(f"    {f['file']}: {f['kind']} -> {f['excerpt']}")
        if out["zip"]:
            print(f"  Zip: {out['zip']}")
        return 0 if sc["clean"] else 1

    if args.stage == "release":
        from hci_pipeline import release as release_mod
        run_obj = Run.open(run_id=args.run_id)
        out = release_mod.run(run_obj, consent_confirmed=args.consent_confirmed,
                              zip_it=not args.no_zip)
        sc = out["scan"]
        d = out["demographics"]
        print(f"\nRelease bundle: {out['bundle']}")
        print(f"  {out['n_participants']} participants · {out['n_trials']} trials · "
              f"{out['n_items']} item responses · {out['n_figures']} figures")
        print(f"  demographics: {d['n_with_demographics']}/{d['n_participants']} participants")
        if sc["clean"]:
            print(f"  \033[32mPII scan: CLEAN\033[0m ({sc['n_files_scanned']} files checked)")
        else:
            print(f"  \033[31mPII scan: {sc['n_findings']} FINDING(S) — DO NOT PUBLISH\033[0m")
            for f in sc["findings"][:10]:
                print(f"    {f['file']}: {f['kind']} -> {f['excerpt']}")
        if not args.consent_confirmed:
            print("  \033[33mNot packaged: --consent-confirmed was not passed.\033[0m")
            print("  Open publication needs consent to OPEN publication specifically;")
            print("  consent to the research team or the university does not cover it.")
        elif out["zipped"]:
            print(f"  Zip: {out['bundle']}.zip")
        return 0 if sc["clean"] else 1

    stages = STAGES if args.stage == "all" else [args.stage]
    fresh = args.stage == "all" or args.new_run

    if fresh:
        run_obj = Run.create(tag=args.tag)
        rep.say(f"\033[1mNew run:\033[0m {run_obj.run_id}")
    else:
        run_obj = Run.open(run_id=args.run_id)
        run_obj.mark_latest()
        rep.say(f"\033[1mUsing run:\033[0m {run_obj.run_id}")

    from hci_pipeline import (ingest, tidy as tidy_mod, analyse, figures,
                               plates as plates_mod, report)

    state: dict = {}
    total = len(stages)
    try:
        for i, stage in enumerate(stages, 1):
            rep.stage(stage, i, total)

            if stage == "ingest":
                out = ingest.run(run_obj, export_dir=args.export,
                                 force_snapshot=args.force_snapshot)
                state["tables"] = out["tables"]
                state["included_pids"] = out["report"]["cohort"]["included_pids"]
                c = out["report"]["cohort"]
                snap = out["report"]["snapshot"]
                snap_note = ("snapshot reused" if snap.get("reused_existing")
                             else f"{len(snap.get('quarantined', []))} identifying file(s) "
                                  f"quarantined")
                rep.done(f"{c['n_included']}/{c['n_enrolled']} participants included, "
                         f"{snap_note}")

            elif stage == "tidy":
                t = tidy_mod.run(run_obj, tables=state.get("tables"),
                                 included_pids=state.get("included_pids"))
                state["tidy"] = t
                rep.done(f"{len(t)} trials x {len(t.columns)} columns")

            elif stage == "analyse":
                res = analyse.run(run_obj, tidy=state.get("tidy"),
                                  n_perm=args.permutations)
                state["results"] = res
                rep.done(f"{len(res['measures'])} measures, "
                         f"{args.permutations:,} permutations, "
                         f"mode: {res['sample']['inference_mode']}")

            elif stage == "figures":
                man = figures.run(run_obj, tidy=state.get("tidy"),
                                  results=state.get("results"))
                state["manifest"] = man
                ok = sum(1 for m in man if m["status"] == "ok")
                bad = [m["id"] for m in man if m["status"] == "failed"]
                lay = sum(len(m.get("layout_problems", [])) for m in man)
                rep.done(f"{ok}/{len(man)} figures"
                         + (f"; failed: {', '.join(bad)}" if bad else "")
                         + (f"; \033[33m{lay} layout collision(s)\033[0m" if lay else ""))

            elif stage == "plates":
                pl = plates_mod.run(run_obj, tidy=state.get("tidy"),
                                    results=state.get("results"))
                state["plates"] = pl
                ok = sum(1 for m in pl if m["status"] == "ok")
                bad = [m["id"] for m in pl if m["status"] == "failed"]
                lay = sum(len(m.get("layout_problems", [])) for m in pl)
                rep.done(f"{ok}/{len(pl)} paper plates"
                         + (f"; failed: {', '.join(bad)}" if bad else "")
                         + (f"; \033[33m{lay} layout collision(s)\033[0m" if lay else ""))
                for m in pl:
                    for prob in m.get("layout_problems", []):
                        rep.say(f"        \033[33m{m['id']}: {prob}\033[0m")

            elif stage == "report":
                path = report.run(run_obj, results=state.get("results"),
                                  manifest=state.get("manifest"),
                                  tidy=state.get("tidy"),
                                  plates=state.get("plates"))
                rep.done(f"{path.name} ({path.stat().st_size // 1024} KB)")

    except Exception:
        rep.say("\n\033[31mPipeline failed:\033[0m")
        traceback.print_exc()
        run_obj.write_meta({"status": "failed"})
        return 1

    run_obj.write_meta({"status": "complete"})
    rep.finish(run_obj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
