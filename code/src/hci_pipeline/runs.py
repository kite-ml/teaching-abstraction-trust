"""
Run management: every execution writes into its own timestamped directory under
results/, so no previous run is ever overwritten.

    results/
      run_2026-07-30_143012/
        01_ingest/      de-identified participant-level data + de-id report
        02_tidy/        tidy long-format analysis table
        03_analysis/    stats tables (CSV) + analysis_results.json
        04_figures/     figures (png + pdf) + captions
        report.md       the written report
        run_meta.json   provenance: inputs, hashes, package versions, timings
      latest -> run_2026-07-30_143012
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from . import config as C

STAGE_DIRS = {
    "ingest": "01_ingest",
    "tidy": "02_tidy",
    "analyse": "03_analysis",
    "figures": "04_figures",
    "plates": "05_plates",
    "report": ".",
}


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def file_sha256(path: Path, nbytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(nbytes):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Run:
    """Handle to one pipeline run directory."""

    root: Path
    run_id: str
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # ---------------- construction ----------------
    @classmethod
    def create(cls, results_dir: Path | None = None, tag: str | None = None) -> "Run":
        results_dir = Path(results_dir or C.RESULTS_DIR)
        run_id = f"run_{_now_stamp()}" + (f"_{tag}" if tag else "")
        root = results_dir / run_id
        n = 1
        while root.exists():                      # collision guard for sub-second reruns
            n += 1
            root = results_dir / f"{run_id}-{n}"
        root.mkdir(parents=True)
        run = cls(root=root, run_id=root.name)
        for sub in STAGE_DIRS.values():
            (root / sub).mkdir(parents=True, exist_ok=True)
        run.write_meta({"status": "created"})
        run.mark_latest()
        return run

    @classmethod
    def open(cls, results_dir: Path | None = None, run_id: str | None = None) -> "Run":
        """Open an existing run; `run_id=None` opens the most recent one."""
        results_dir = Path(results_dir or C.RESULTS_DIR)
        if run_id:
            root = results_dir / run_id
            if not root.exists():
                raise FileNotFoundError(f"No such run: {root}")
        else:
            candidates = sorted(
                (p for p in results_dir.glob("run_*") if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No runs found in {results_dir}. Run the full pipeline first "
                    f"(python run_pipeline.py all)."
                )
            root = candidates[-1]
        return cls(root=root, run_id=root.name)

    # ---------------- paths ----------------
    def dir(self, stage: str) -> Path:
        d = self.root / STAGE_DIRS[stage]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, stage: str, name: str) -> Path:
        return self.dir(stage) / name

    @property
    def meta_path(self) -> Path:
        return self.root / "run_meta.json"

    # ---------------- metadata ----------------
    def read_meta(self) -> dict:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text())
        return {}

    def write_meta(self, update: dict) -> dict:
        meta = self.read_meta()
        meta.setdefault("run_id", self.run_id)
        meta.setdefault("created", self.created)
        meta.setdefault("stages", {})
        meta.setdefault("environment", environment_info())
        meta.update({k: v for k, v in update.items() if k != "stages"})
        if "stages" in update:
            meta["stages"].update(update["stages"])
        self.meta_path.write_text(json.dumps(meta, indent=2, default=str))
        return meta

    def record_stage(self, stage: str, **info) -> None:
        self.write_meta({
            "stages": {
                stage: {"completed": datetime.now().isoformat(timespec="seconds"), **info}
            }
        })

    def record_inputs(self, paths: list[Path]) -> None:
        self.write_meta({
            "inputs": [
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                    "sha256": file_sha256(p),
                }
                for p in paths if p.exists()
            ]
        })

    # ---------------- latest symlink ----------------
    def mark_latest(self) -> None:
        link = self.root.parent / "latest"
        try:
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(self.root.name)
        except OSError:
            # Filesystems without symlink support: leave a pointer file instead.
            (self.root.parent / "LATEST.txt").write_text(self.root.name + "\n")

    def __str__(self) -> str:
        return f"<Run {self.run_id} at {self.root}>"


def environment_info() -> dict:
    def ver(mod: str) -> str:
        try:
            return __import__(mod).__version__
        except Exception:
            return "not installed"

    try:
        git = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=C.PROJECT_ROOT, capture_output=True, text=True, timeout=5,
        )
        commit = git.stdout.strip() if git.returncode == 0 else None
    except Exception:
        commit = None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {m: ver(m) for m in
                     ["pandas", "numpy", "scipy", "statsmodels", "pingouin", "matplotlib"]},
        "git_commit": commit,
        "seed": C.RANDOM_SEED,
        "pid_salt_source": "env:HCI_PID_SALT" if os.environ.get("HCI_PID_SALT") else "default",
    }


def list_runs(results_dir: Path | None = None) -> list[dict]:
    results_dir = Path(results_dir or C.RESULTS_DIR)
    out = []
    if not results_dir.exists():
        return out
    for p in sorted(results_dir.glob("run_*")):
        if not p.is_dir():
            continue
        meta = {}
        mp = p / "run_meta.json"
        if mp.exists():
            try:
                meta = json.loads(mp.read_text())
            except json.JSONDecodeError:
                pass
        out.append({
            "run_id": p.name,
            "created": meta.get("created", "?"),
            "n_participants": meta.get("n_participants", "?"),
            "stages": sorted(meta.get("stages", {})),
        })
    return out
