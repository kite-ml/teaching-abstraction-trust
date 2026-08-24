"""
Stage 3 - ANALYSE.

Runs the statistical plan against the tidy trial table and writes every result
as a CSV table plus one machine-readable bundle (analysis_results.json) that the
figure and report stages consume.

The plan maps onto the paper's research questions:

  RQ1  Does teaching-method abstraction change trust, perceived control, effort,
       and the resulting policy's performance?
         -> per-DV omnibus test across methods, monotone trend across the
            abstraction ladder, pairwise contrasts with Holm correction.

  RQ2  Does task difficulty change that - do method differences only appear as
       tasks get harder?
         -> difficulty main effect, method x difficulty interaction, and simple
            effects of method within each difficulty.

  RQ3  Is trust calibrated to real performance, and does abstraction affect the
       calibration?
         -> Brier score and its Murphy decomposition, calibration error, AUROC of
            forecast and of trust against the observed outcome, all split by method.

  RQ4  How do abstraction and difficulty affect the decision to deploy?
         -> deploy rates with Wilson intervals, permutation tests, signal-detection
            measures of appropriate reliance, and confidence-resolution.

INFERENCE STRATEGY. Primary tests are within-participant randomisation tests:
condition labels are permuted inside each participant, which is exact under the
counterbalanced within-subject design and does not rely on large-sample theory.
Linear mixed models are fitted as a secondary, asymptotic check and are labelled
exploratory when the participant count is below config.MIN_N_FOR_MIXED_MODELS.


HOW THIS FILE IS STRUCTURED
---------------------------
Read it bottom-up. `run()` at the end is the whole plan in thirty lines; every
function above it computes one entry of the dict `run()` assembles. Nothing here
calls anything below it except through `run()`, so the sections can be read, and
changed, in isolation.

    Helpers        `_dv_list` decides WHICH measures get analysed -- it reads
                   config.INSTRUMENTS, so adding an instrument there is enough to
                   pull it through every test, table and figure downstream.
                   `_safe` swallows a failure in one optional model so a single bad
                   fit cannot take down a whole run; it returns None and the report
                   renders the section as unavailable.

    Section 0      Who is in the sample, what is missing, and whether the scales
                   hold together. Computed FIRST because `sample_description` sets
                   `inference_mode`, which decides whether the report is allowed to
                   call anything confirmatory.

    Section 1      Mixed models. Secondary and asymptotic; see the note above.

    Section 2      RQ1/RQ2, and the heart of the file. `method_effects(dv)` runs the
                   full battery for ONE measure and returns one dict; `run()` calls
                   it once per measure. Everything the paper says about a measure
                   comes out of this one function.

    Section 3      RQ3 calibration -- forecast vs outcome, not forecast vs feeling.

    Section 4      RQ4 the deploy decision, including whether reliance was warranted.

    Section 5      Order effects, the counterbalancing audit, and correlations.
                   `confounding_checks` is the one that can invalidate the rest: it
                   re-runs the method effects with trial position partialled out and
                   reports which of them survive.

    Entry point    `run()`: load, compute, write, return.


WHAT COMES OUT
--------------
Two views of the same numbers, written to `03_analysis/`:

    analysis_results.json   the whole nested `results` dict. The figure, plate and
                            report stages read ONLY this -- never the CSVs -- so a
                            number quoted in a caption cannot drift from the test
                            that produced it.
    *.csv                   flat tables for reading and for pasting into a paper.
                            Derived from the same dict by `_write_tables`.

A test that could not run returns a dict with `p=None` rather than raising or
omitting the key, so downstream code can always index it and the report can say
"not estimable" instead of crashing or silently skipping a row.


CONVENTIONS WORTH KNOWING BEFORE EDITING
----------------------------------------
* `tidy[tidy["included"]]` -- every test filters to included participants itself.
  The excluded rows stay in the frame so data-quality reporting can still see them.
* p-value adjustment is Holm WITHIN a family (the three pairwise method contrasts,
  say), not across the file. Corrections across measures are the report's job.
* Effect sizes accompany every test. A p-value is never returned on its own.
* Anything that fails to converge goes through `_safe`, never a bare try/except.

To add a measure: add it to config.INSTRUMENTS. To add a TEST, add it inside
`method_effects` so it runs for every measure, and add a column for it in
`_write_tables`.
"""

from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import stats_utils as S
from .runs import Run

warnings.filterwarnings("ignore", category=RuntimeWarning)
try:                                    # boundary/singular fits are expected at small n
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", message=".*convergence.*")
warnings.filterwarnings("ignore", message=".*Random effects covariance is singular.*")
warnings.filterwarnings("ignore", message=".*boundary of the parameter space.*")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dv_list(tidy: pd.DataFrame) -> list[tuple]:
    return [d for d in C.PRIMARY_DVS if d[0] in tidy.columns and tidy[d[0]].notna().any()]


def _label(dv: str) -> str:
    for c, lab, *_ in C.PRIMARY_DVS:
        if c == dv:
            return lab
    return dv


def _unit(dv: str) -> str:
    for c, _, unit, *_ in C.PRIMARY_DVS:
        if c == dv:
            return unit
    return ""


def _safe(fn, default=None, **ctx):
    try:
        return fn()
    except Exception as exc:                       # a failed model must not kill the run
        return {"error": f"{type(exc).__name__}: {exc}", **ctx} if default is None else default


# ---------------------------------------------------------------------------
# 0. Sample, data quality, reliability
#
# Runs before any test. `sample_description` sets `inference_mode`, which gates how
# strongly the report is allowed to phrase anything; `data_quality` reports what is
# missing so partial coverage is never mistaken for a result.
# ---------------------------------------------------------------------------
def sample_description(tidy: pd.DataFrame, participants: pd.DataFrame) -> dict:
    inc = tidy[tidy["included"]]
    n_sub = int(inc["pid"].nunique())
    return {
        "n_participants_enrolled": int(participants["pid"].nunique()),
        "n_participants_included": n_sub,
        "included_pids": sorted(inc["pid"].unique().tolist()),
        "excluded_pids": sorted(set(tidy["pid"]) - set(inc["pid"])),
        "n_trials": int(len(inc)),
        "n_trials_complete": int(inc["trial_complete"].sum()),
        "trials_per_participant": C.N_TRIALS_PER_PARTICIPANT,
        "design": "3 methods x 3 tasks x 2 difficulties, fully within-subjects, "
                  "Williams-square counterbalanced",
        "methods": C.METHODS,
        "tasks": sorted(inc["task"].dropna().astype(str).unique().tolist()),
        "difficulties": C.DIFFICULTIES,
        "n_outcomes_observed": int(inc["outcome_observed"].sum()),
        "outcome_source": str(inc["outcome_source"].iloc[0]) if len(inc) else None,
        "inference_mode": ("confirmatory" if n_sub >= C.MIN_N_FOR_CONFIRMATORY
                           else "preliminary / exploratory"),
        "mixed_models_trustworthy": bool(n_sub >= C.MIN_N_FOR_MIXED_MODELS),
        "sensitivity": {
            "rm_anova_note": "Power for the 3-level method main effect uses G*Power's "
                             "repeated-measures model with m = 3 (the levels of the tested "
                             "factor). Entering the total 18 measurements powers the omnibus "
                             "across all cells and overstates power roughly threefold.",
            "n_for_f0.20_power80": S.rm_n_for_power(0.20, len(C.METHODS), 0.80),
            "n_for_f0.20_power95": S.rm_n_for_power(0.20, len(C.METHODS), 0.95),
            "n_for_f0.25_power80": S.rm_n_for_power(0.25, len(C.METHODS), 0.80),
            "power_at_current_n_for_f0.20": S.rm_power(0.20, n_sub, len(C.METHODS)),
            "min_detectable_dz_subject_level": S.minimum_detectable_dz(n_sub),
            "n_needed_for_dz_0.5": S.n_for_dz(0.5),
            "n_needed_for_dz_0.8": S.n_for_dz(0.8),
            "note": "Subject-level sensitivity at 80% power, alpha = .05, two-tailed. "
                    "Trial-level permutation tests have more resolution than this because "
                    "each participant contributes 18 counterbalanced trials, but they "
                    "generalise to the population only through the participants sampled.",
        },
    }


def data_quality(tidy: pd.DataFrame) -> dict:
    inc = tidy[tidy["included"]]
    out = {
        "missing_by_measure": {
            dv: {"n_missing": int(inc[dv].isna().sum()),
                 "pct_missing": round(float(inc[dv].isna().mean() * 100), 1)}
            for dv, *_ in _dv_list(inc)
        },
        "outcome_coverage": {
            "n_trials": int(len(inc)),
            "n_with_outcome": int(inc["outcome_observed"].sum()),
            "pct_with_outcome": round(float(inc["outcome_observed"].mean() * 100), 1),
            "caveat": C.SINGLE_DRAW_CAVEAT,
        },
    }
    # Measures that exist for only part of the sample because instrumentation
    # changed mid-study. Reported so nobody mistakes partial coverage for a result.
    partial = {}
    for col, label in [("n_keystrokes", "Keystrokes (teleop input)"),
                       ("attention_check_passed", "Attention check")]:
        if col not in inc.columns:
            continue
        n_ok = int(inc[col].notna().sum())
        if n_ok == len(inc):
            continue
        by_pid = inc.groupby("pid", observed=True)[col].apply(lambda s: int(s.notna().sum()))
        partial[col] = {
            "label": label,
            "n_trials_with_data": n_ok,
            "n_trials_total": int(len(inc)),
            "pct": round(100 * n_ok / max(len(inc), 1), 1),
            "participants_with_data": sorted(by_pid[by_pid > 0].index.astype(str)),
            "participants_without_data": sorted(by_pid[by_pid == 0].index.astype(str)),
            "note": "Recorded only by the later frontend build. Absent values are "
                    "unavailable, not zero; they are left missing rather than imputed, "
                    "so any analysis using this measure runs on the covered subset only.",
        }
    if partial:
        out["partially_collected_measures"] = partial

    # The observed failure rate on the checks that WERE administered. Reported because a
    # rate this high is a property of the item or its scoring key, not of the sample --
    # and because the expected answer is absent from the export, so it cannot be audited.
    if "attention_check_passed" in inc.columns:
        ac = inc["attention_check_passed"].dropna()
        if len(ac):
            out["attention_check_fail_rate"] = round(float((~ac.astype(bool)).mean()), 3)
            out["attention_check_n_administered"] = int(len(ac))

    if "time_outlier" in inc.columns:
        o = inc[inc["time_outlier"]]
        out["duration_outliers"] = {
            "n_flagged": int(len(o)),
            "rule": f"time_to_spec > {C.MAX_PLAUSIBLE_TRIAL_SECONDS} s "
                    f"(longer than the entire session)",
            "flagged": o[["pid", "method", "task", "difficulty", "time_to_spec_s"]]
            .assign(hours=lambda d: (d["time_to_spec_s"] / 3600).round(2))
            .to_dict("records"),
            "interpretation": "Almost certainly abandoned or idle sessions rather than "
                              "teaching time. Duration analyses are reported with these "
                              "trials excluded and the sensitivity of the result stated.",
        }
    return out


def reliability(items_long: pd.DataFrame, tidy: pd.DataFrame) -> dict:
    out = {}
    if items_long is None or items_long.empty:
        return out
    il = items_long[items_long["pid"].isin(tidy.loc[tidy["included"], "pid"].unique())]
    for (instrument, phase), spec in C.INSTRUMENTS.items():
        if not spec.get("composite"):
            continue
        block = il[(il["instrument"] == instrument) & (il["phase"] == phase)]
        if block.empty:
            continue
        wide = block.pivot_table(index=["pid", "condition_id"], columns="item_id",
                                 values="response_num", aggfunc="first")
        items = [i for i in spec["items"] if i in wide.columns]
        if len(items) < 2:
            continue
        sub = wide[items].copy()
        lo, hi = spec["scale"]
        for it in spec.get("reverse", []):
            if it in sub.columns:
                sub[it] = (lo + hi) - sub[it]
        res = S.cronbach_alpha(sub)
        res.update(instrument=instrument, phase=phase, composite=spec["composite"],
                   label=spec["label"], items=items)
        if instrument == "nasa_tlx":
            res["note"] = ("NASA-TLX subscales are not intended to be unidimensional; "
                           "alpha is reported for completeness, not as a validity claim.")
        out[spec["composite"]] = res
    return out


def descriptives(tidy: pd.DataFrame) -> pd.DataFrame:
    inc = tidy[tidy["included"]]
    rows = []
    for dv, label, unit, *_ in _dv_list(inc):
        for grouping, keys in [("method", ["method"]),
                               ("difficulty", ["difficulty"]),
                               ("method x difficulty", ["method", "difficulty"]),
                               ("method x task", ["method", "task"]),
                               ("overall", [])]:
            if keys:
                for vals, g in inc.groupby(keys, observed=True):
                    vals = vals if isinstance(vals, tuple) else (vals,)
                    rows.append(dict(measure=dv, label=label, unit=unit, grouping=grouping,
                                     **{k: str(v) for k, v in zip(keys, vals)},
                                     **S.mean_ci(g[dv])))
            else:
                rows.append(dict(measure=dv, label=label, unit=unit, grouping=grouping,
                                 **S.mean_ci(inc[dv])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Mixed models (secondary / exploratory)
#
# dv ~ method * difficulty + task + trial position, random intercept per participant.
# Asymptotic, so it is a CROSS-CHECK on the permutation tests, never the headline --
# below config.MIN_N_FOR_MIXED_MODELS participants the report labels it exploratory.
# Wrapped in `_safe` at the call site: a non-converging fit must not kill the run.
# ---------------------------------------------------------------------------
def fit_lmm(tidy: pd.DataFrame, dv: str) -> dict:
    """
    dv ~ method * difficulty + task + trial position, random intercept per participant.

    Trial position is included because the design is interleaved: without it, any
    drift in engagement across the 18 trials is absorbed by whichever condition
    happened to fall late in a participant's order.
    """
    import statsmodels.formula.api as smf

    d = tidy[tidy["included"]].dropna(subset=[dv, "method", "difficulty"]).copy()
    if len(d) < 12 or d["pid"].nunique() < 2:
        return {"error": "too few observations for a mixed model", "n": int(len(d))}

    d["method"] = d["method"].astype(str)
    d["difficulty"] = d["difficulty"].astype(str)
    d["task"] = d["task"].astype(str)

    terms = ["C(method, Treatment('demonstration'))", "C(difficulty, Treatment('medium'))"]
    formula = f"{dv} ~ {terms[0]} * {terms[1]}"
    if d["task"].nunique() > 1:
        formula += " + C(task)"
    if "trial_index_c" in d.columns and d["trial_index_c"].notna().any():
        formula += " + trial_index_c"

    md = smf.mixedlm(formula, d, groups=d["pid"])
    res = md.fit(reml=True, method="lbfgs")

    def wald(sub: str) -> dict:
        names = [p for p in res.params.index if sub in p and "Group" not in p]
        if not names:
            return {}
        R = np.zeros((len(names), len(res.params)))
        for i, nm in enumerate(names):
            R[i, list(res.params.index).index(nm)] = 1
        w = res.wald_test(R, scalar=True)
        return {"chi2": float(np.asarray(w.statistic).ravel()[0]),
                "df": int(len(names)), "p": float(np.asarray(w.pvalue).ravel()[0])}

    fitted_fixed = np.asarray(res.fittedvalues)
    var_f = float(np.var(fitted_fixed, ddof=1))
    var_re = float(np.asarray(res.cov_re).ravel()[0]) if res.cov_re.size else 0.0
    var_e = float(res.scale)
    denom = var_f + var_re + var_e

    return {
        "formula": formula + "  + (1 | pid)",
        "n_obs": int(len(d)), "n_groups": int(d["pid"].nunique()),
        "converged": bool(res.converged),
        "effects": {
            "method": wald("C(method"),
            "difficulty": wald("C(difficulty"),
            "task": wald("C(task"),
            "trial_index": ({"chi2": float(res.tvalues.get("trial_index_c", np.nan) ** 2),
                             "df": 1,
                             "p": float(res.pvalues.get("trial_index_c", np.nan))}
                            if "trial_index_c" in res.params.index else {}),
        },
        "coefficients": [
            {"term": k, "estimate": float(v),
             "se": float(res.bse.get(k, np.nan)), "z": float(res.tvalues.get(k, np.nan)),
             "p": float(res.pvalues.get(k, np.nan)),
             "ci_low": float(res.conf_int().loc[k, 0]) if k in res.conf_int().index else np.nan,
             "ci_high": float(res.conf_int().loc[k, 1]) if k in res.conf_int().index else np.nan}
            for k, v in res.params.items() if "Group" not in k
        ],
        "variance": {"fixed": var_f, "participant_intercept": var_re, "residual": var_e,
                     "R2_marginal": var_f / denom if denom > 0 else np.nan,
                     "R2_conditional": (var_f + var_re) / denom if denom > 0 else np.nan,
                     "ICC_participant": var_re / (var_re + var_e)
                     if (var_re + var_e) > 0 else np.nan},
        "assumptions": S.assumption_checks(res.resid),
    }


def _interaction_wald(tidy: pd.DataFrame, dv: str) -> dict:
    """Interaction term isolated cleanly (the substring match above is fragile)."""
    import statsmodels.formula.api as smf
    d = tidy[tidy["included"]].dropna(subset=[dv]).copy()
    if len(d) < 12 or d["pid"].nunique() < 2:
        return {}
    d["method"] = d["method"].astype(str)
    d["difficulty"] = d["difficulty"].astype(str)
    try:
        full = smf.mixedlm(f"{dv} ~ C(method) * C(difficulty)", d, groups=d["pid"]) \
            .fit(reml=False, method="lbfgs")
        red = smf.mixedlm(f"{dv} ~ C(method) + C(difficulty)", d, groups=d["pid"]) \
            .fit(reml=False, method="lbfgs")
        lr = 2 * (full.llf - red.llf)
        df = len(full.params) - len(red.params)
        return {"test": "likelihood-ratio (ML)", "chi2": float(lr), "df": int(df),
                "p": float(stats.chi2.sf(lr, df)) if df > 0 else np.nan}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 2. RQ1 / RQ2 - method, difficulty, interaction
#
# The core of the file. `method_effects` is called once per measure and returns that
# measure's complete result: omnibus across methods, monotone trend up the abstraction
# ladder, difficulty and task omnibus, Holm-corrected pairwise contrasts, simple effects
# within each difficulty, a subject-level RM-ANOVA, and the LMM cross-check.
#
# Two units of analysis, deliberately. The permutation tests treat the TRIAL as the
# unit; the subject-level RM-ANOVA collapses each participant to one mean per method
# and treats the PARTICIPANT as the unit. Trial-level p-values are anticonservative
# when trials within a person are correlated, so the report shows both and flags any
# measure where they disagree.
# ---------------------------------------------------------------------------
def method_effects(tidy: pd.DataFrame, dv: str, n_perm: int = C.N_PERMUTATIONS) -> dict:
    inc = tidy[tidy["included"]]
    res: dict = {"measure": dv, "label": _label(dv), "unit": _unit(dv)}

    # Omnibus first: "does this factor matter at all", before asking which levels differ.
    # Labels are shuffled WITHIN each participant, so each person acts as their own
    # control and between-person variance never enters the null distribution.
    res["omnibus_method"] = S.permutation_omnibus(inc, dv, "method", n_perm=n_perm)
    # Separate question from the omnibus: not "do the three differ" but "do they line up
    # in abstraction order". An omnibus fires on any pattern; the trend only on monotone.
    res["trend_abstraction"] = S.permutation_trend(inc, dv, "method_rung", n_perm=n_perm)
    res["omnibus_difficulty"] = S.permutation_omnibus(inc, dv, "difficulty", n_perm=n_perm)
    res["omnibus_task"] = S.permutation_omnibus(inc, dv, "task", n_perm=n_perm)

    # Pairwise contrasts across the abstraction ladder. Holm is applied over THESE THREE
    # as one family -- correcting across measures as well is the report's job, not this
    # function's, because which measures form a family is an argument about the paper.
    pw = []
    for a, b in combinations(C.METHODS, 2):
        pw.append(S.permutation_contrast(inc, dv, "method", a, b, n_perm=n_perm))
    padj = S.adjust_p([r["p"] for r in pw])
    for r, pa in zip(pw, padj):
        r["p_adj"] = float(pa)
        r["significant"] = bool(np.isfinite(pa) and pa < C.ALPHA)
        r["magnitude"] = S.interpret_d(r.get("d_within"))
    res["pairwise_method"] = pw

    # simple effects: method within each difficulty (the RQ2 question)
    simple = {}
    for diff in C.DIFFICULTIES:
        sub = inc[inc["difficulty"] == diff]
        if sub[dv].notna().sum() < 6:
            continue
        s = S.permutation_omnibus(sub, dv, "method", n_perm=n_perm)
        s["pairwise"] = []
        for a, b in combinations(C.METHODS, 2):
            s["pairwise"].append(S.permutation_contrast(sub, dv, "method", a, b, n_perm=n_perm))
        padj = S.adjust_p([r["p"] for r in s["pairwise"]])
        for r, pa in zip(s["pairwise"], padj):
            r["p_adj"] = float(pa)
            r["significant"] = bool(np.isfinite(pa) and pa < C.ALPHA)
        simple[diff] = s
    res["simple_effects_by_difficulty"] = simple

    # Interaction, tested two ways. The permutation route is Freedman-Lane: it permutes
    # the RESIDUALS after both main effects are fitted, holding those effects fixed, so
    # what is tested is genuinely the interaction. Permuting raw labels instead just
    # reproduces the main-effect statistic under a different name -- an earlier version
    # of this file did exactly that and returned an identical F.
    res["interaction_permutation"] = S.permutation_interaction(
        inc, dv, "method", "difficulty", n_perm=n_perm)
    res["interaction_lrt"] = _interaction_wald(tidy, dv)

    # Cousineau-Morey within-subject CIs: a between-subject CI on a within-subject design
    # is dominated by how much people differ from each other, which is the one source of
    # variance the design already removes, and looks far wider than the test it accompanies.
    res["cell_means"] = S.within_subject_ci(
        inc.assign(method=inc["method"].astype(str)), "pid", "method", dv
    ).to_dict("records")

    # The conservative, population-generalising test. Reported beside the
    # permutation result so a disagreement between them is visible rather than
    # resolved silently in favour of whichever is more flattering.
    sub = S.rm_anova_oneway(inc.assign(method=inc["method"].astype(str)),
                            "pid", "method", dv)
    res["subject_level_anova"] = sub
    if sub.get("p") is not None:
        trial_sig = (res["omnibus_method"].get("p") or 1) < C.ALPHA
        subj_sig = sub["p"] < C.ALPHA
        res["convergence"] = {
            "trial_level_significant": bool(trial_sig),
            "subject_level_significant": bool(subj_sig),
            "agree": bool(trial_sig == subj_sig),
            "note": (None if trial_sig == subj_sig else
                     ("Significant across trials but not across participants: "
                      "between-participant variance swamps the effect, so it does not "
                      "yet generalise beyond this sample."
                      if trial_sig else
                      "Significant across participants but not across trials: the effect "
                      "is consistent in direction per person but noisy within person.")),
        }
        f = sub.get("cohens_f")
        res["subject_level_power"] = {
            "cohens_f_observed": f,
            "power_at_current_n": S.rm_power(f, sub["n_subjects"], sub["k_levels"]),
            "n_for_80": S.rm_n_for_power(f, sub["k_levels"], 0.80),
            "n_for_95": S.rm_n_for_power(f, sub["k_levels"], 0.95),
            "caveat": "Observed effect sizes at this sample size are upward-biased by "
                      "selection; treat these as optimistic and power on a "
                      "smallest-effect-of-interest instead.",
        }
    res["lmm"] = _safe(lambda: fit_lmm(tidy, dv))
    return res


# ---------------------------------------------------------------------------
# 3. RQ3 - trust calibration
#
# Whether a forecast tracked the OUTCOME, not whether it felt confident. Brier score
# with its Murphy decomposition (reliability / resolution / uncertainty), calibration
# error, and AUROC for forecast and for trust against the observed result.
# Read every number here against C.SINGLE_DRAW_CAVEAT: while the offline re-scoring
# pass has not run, the outcome is ONE Bernoulli draw per trial, so a large share of
# the Brier score is irreducible sampling noise rather than miscalibration.
# ---------------------------------------------------------------------------
def calibration(tidy: pd.DataFrame, n_perm: int = C.N_PERMUTATIONS) -> dict:
    inc = tidy[tidy["included"] & tidy["outcome_observed"]].copy()
    out: dict = {
        "n_trials_with_outcome": int(len(inc)),
        "outcome_source": str(tidy["outcome_source"].iloc[0]) if len(tidy) else None,
        "caveat": C.SINGLE_DRAW_CAVEAT,
    }
    if len(inc) < 5:
        out["error"] = "too few observed outcomes to assess calibration"
        return out

    # Overall calibration of the participant's own forecast.
    out["forecast"] = {
        "brier": S.brier_decomposition(inc["expected_success_p"], inc["policy_success"]),
        "mean_calibration_error": S.mean_ci(inc["calibration_error"]),
        "discrimination_auc": S.auroc(inc["expected_success_p"], inc["policy_good"]),
        "interpretation": "Calibration error is forecast minus outcome: positive means "
                          "the participant over-estimated how well the policy would do.",
    }
    # Does trust itself track the outcome?
    out["trust"] = {
        "mean_trust_gap": S.mean_ci(inc["trust_calibration_gap"]),
        "discrimination_auc": S.auroc(inc["trust_review"], inc["policy_good"]),
        "trust_by_outcome": {
            str(k): S.mean_ci(g["trust_review"])
            for k, g in inc.groupby("policy_good", observed=True)
        },
    }
    # One-sample tests of miscalibration, by method.
    by_method = []
    for m in C.METHODS:
        g = inc[inc["method"] == m]
        if g["calibration_error"].notna().sum() < 3:
            by_method.append({"method": m, "n": int(g["calibration_error"].notna().sum())})
            continue
        ce = g["calibration_error"].dropna()
        t, p = stats.ttest_1samp(ce, 0.0)
        w = stats.wilcoxon(ce, zero_method="wilcox") if (ce != 0).any() else None
        by_method.append({
            "method": m, "n": int(len(ce)),
            "mean_calibration_error": float(ce.mean()),
            **{f"ce_{k}": v for k, v in S.mean_ci(ce).items() if k in ("ci_low", "ci_high", "sd")},
            "t": float(t), "p": float(p),
            "wilcoxon_p": float(w.pvalue) if w is not None else np.nan,
            "dz": S.cohen_dz(ce)["dz"],
            "brier": S.brier_decomposition(g["expected_success_p"], g["policy_success"])["brier"],
            "trust_gap": float(g["trust_calibration_gap"].mean()),
            "auc_forecast": S.auroc(g["expected_success_p"], g["policy_good"])["auc"],
        })
    padj = S.adjust_p([r.get("p", np.nan) for r in by_method])
    for r, pa in zip(by_method, padj):
        r["p_adj"] = float(pa) if np.isfinite(pa) else np.nan
        r["over_optimistic"] = bool(np.isfinite(pa) and pa < C.ALPHA
                                    and r.get("mean_calibration_error", 0) > 0)
    out["by_method"] = by_method

    # Does abstraction change calibration quality?
    out["abstraction_effect_on_brier"] = S.permutation_omnibus(
        inc, "brier_score", "method", n_perm=n_perm)
    out["abstraction_effect_on_calibration_error"] = S.permutation_omnibus(
        inc, "calibration_error", "method", n_perm=n_perm)

    # Does trust track the outcome differently by method? (calibration slope)
    out["trust_outcome_slope"] = _safe(lambda: _calibration_slopes(inc))
    return out


def _calibration_slopes(inc: pd.DataFrame) -> dict:
    """trust_review ~ outcome * method with a participant random intercept."""
    import statsmodels.formula.api as smf
    d = inc.dropna(subset=["trust_review", "policy_success"]).copy()
    d["method"] = d["method"].astype(str)
    if len(d) < 10 or d["pid"].nunique() < 2:
        return {"error": "too few observations", "n": int(len(d))}
    res = smf.mixedlm("trust_review ~ policy_success * C(method, Treatment('demonstration'))",
                      d, groups=d["pid"]).fit(reml=False, method="lbfgs")
    red = smf.mixedlm("trust_review ~ policy_success + C(method, Treatment('demonstration'))",
                      d, groups=d["pid"]).fit(reml=False, method="lbfgs")
    lr = 2 * (res.llf - red.llf)
    df = len(res.params) - len(red.params)
    slopes = {}
    base = res.params.get("policy_success", np.nan)
    for m in C.METHODS:
        if m == "demonstration":
            slopes[m] = float(base)
        else:
            key = [k for k in res.params.index
                   if k.startswith("policy_success:") and f"T.{m}" in k]
            slopes[m] = float(base + res.params[key[0]]) if key else np.nan
    return {
        "model": "trust_review ~ outcome * method + (1 | pid)",
        "n_obs": int(len(d)),
        "slope_per_method": slopes,
        "slope_demonstration_se": float(res.bse.get("policy_success", np.nan)),
        "interaction_lrt": {"chi2": float(lr), "df": int(df),
                            "p": float(stats.chi2.sf(lr, df)) if df > 0 else np.nan},
        "interpretation": "The slope is how much trust (1-5) moves per unit of observed "
                          "policy success. A steeper slope means trust tracks reality more "
                          "closely; a slope near zero means trust is insensitive to what "
                          "the policy actually did.",
    }


# ---------------------------------------------------------------------------
# 4. RQ4 - the deploy decision
#
# Deploy rates with Wilson intervals (not normal-approximation: at these cell sizes it
# produces intervals that run past 0 and 1), permutation tests on the rates, and
# signal-detection measures separating sensitivity from bias -- someone who deploys
# everything scores well on raw agreement while discriminating nothing.
# ---------------------------------------------------------------------------
def deploy_analysis(tidy: pd.DataFrame, n_perm: int = C.N_PERMUTATIONS) -> dict:
    inc = tidy[tidy["included"]].dropna(subset=["deploy"]).copy()
    out: dict = {"n_decisions": int(len(inc))}
    if inc.empty:
        out["error"] = "no deploy decisions recorded"
        return out

    rates = []
    for keys, name in [(["method"], "method"), (["difficulty"], "difficulty"),
                       (["method", "difficulty"], "method x difficulty"),
                       (["task"], "task")]:
        for vals, g in inc.groupby(keys, observed=True):
            vals = vals if isinstance(vals, tuple) else (vals,)
            k, n = int(g["deploy"].sum()), int(len(g))
            lo, hi = S.binom_ci(k, n)
            rates.append(dict(grouping=name, **{kk: str(v) for kk, v in zip(keys, vals)},
                              n=n, n_deploy=k, rate=k / n if n else np.nan,
                              ci_low=lo, ci_high=hi))
    k, n = int(inc["deploy"].sum()), int(len(inc))
    lo, hi = S.binom_ci(k, n)
    rates.append(dict(grouping="overall", n=n, n_deploy=k, rate=k / n, ci_low=lo, ci_high=hi))
    out["rates"] = rates

    out["omnibus_method"] = S.permutation_omnibus(inc, "deploy", "method", n_perm=n_perm)
    out["trend_abstraction"] = S.permutation_trend(inc, "deploy", "method_rung", n_perm=n_perm)
    out["omnibus_difficulty"] = S.permutation_omnibus(inc, "deploy", "difficulty", n_perm=n_perm)
    pw = [S.permutation_contrast(inc, "deploy", "method", a, b, n_perm=n_perm)
          for a, b in combinations(C.METHODS, 2)]
    padj = S.adjust_p([r["p"] for r in pw])
    for r, pa in zip(pw, padj):
        r["p_adj"] = float(pa)
        r["significant"] = bool(np.isfinite(pa) and pa < C.ALPHA)
    out["pairwise_method"] = pw

    # What predicts the decision?
    out["predictors"] = _safe(lambda: _deploy_model(inc))

    # Appropriate reliance, where a ground-truth outcome exists.
    obs = inc[inc["outcome_observed"]]
    out["appropriate_reliance"] = {"n_with_outcome": int(len(obs))}
    if len(obs) >= 5:
        out["appropriate_reliance"].update({
            "overall": S.sdt_measures(obs["deploy"], obs["policy_good"]),
            "rate_appropriate": S.mean_ci(obs["deploy_correct"]),
            "rate_over_reliance": S.mean_ci(obs["over_reliance"]),
            "rate_under_reliance": S.mean_ci(obs["under_reliance"]),
            "by_method": {
                m: {**S.sdt_measures(g["deploy"], g["policy_good"]),
                    "rate_appropriate": float(g["deploy_correct"].mean()),
                    "rate_over_reliance": float(g["over_reliance"].mean()),
                    "rate_under_reliance": float(g["under_reliance"].mean())}
                for m, g in obs.groupby("method", observed=True)
            },
            "method_effect_on_appropriateness": S.permutation_omnibus(
                obs, "deploy_correct", "method", n_perm=n_perm),
            "interpretation": "d' is how well the deploy decision discriminates policies that "
                              "met the bar from those that did not; criterion c is the bias "
                              "(positive = conservative, withholds more often).",
        })
        out["appropriate_reliance"]["confidence_resolution"] = {
            **S.auroc(obs["deploy_confidence"], obs["deploy_correct"]),
            "interpretation": "AUC of stated confidence against whether the decision was "
                              "actually right. 0.5 means confidence carries no information "
                              "about correctness.",
        }
    else:
        out["appropriate_reliance"]["note"] = (
            "Fewer than five trials have a recorded outcome; appropriate-reliance measures "
            "are not computed. " + C.SINGLE_DRAW_CAVEAT
        )

    # Is confidence itself affected by abstraction?
    out["confidence_by_method"] = S.permutation_omnibus(
        tidy[tidy["included"]], "deploy_confidence", "method", n_perm=n_perm)
    return out


def _deploy_model(inc: pd.DataFrame) -> dict:
    """
    Which measured variable actually drives the deploy decision?

    GEE with an exchangeable working correlation clustered on participant: with
    very few clusters a random-effects logit is unstable, and GEE with robust
    standard errors degrades more gracefully.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = inc.dropna(subset=["deploy", "trust_review"]).copy()
    d["method"] = d["method"].astype(str)
    d["difficulty"] = d["difficulty"].astype(str)
    if len(d) < 15:
        return {"error": "too few decisions", "n": int(len(d))}

    formula = "deploy ~ trust_review + C(method) + C(difficulty)"

    def coeffs(res, label):
        ci = res.conf_int()
        return {
            "model": f"{formula}  ({label})",
            "n_obs": int(len(d)), "n_clusters": int(d["pid"].nunique()),
            "coefficients": [
                {"term": k, "log_odds": float(v), "odds_ratio": float(np.exp(v)),
                 "se": float(res.bse[k]), "z": float(res.tvalues[k]), "p": float(res.pvalues[k]),
                 "or_ci_low": float(np.exp(ci.loc[k, 0])), "or_ci_high": float(np.exp(ci.loc[k, 1]))}
                for k, v in res.params.items()
            ],
        }

    out = None
    # GEE is preferred, but its robust sandwich estimator needs a workable number
    # of clusters; with a handful of participants it returns undefined standard
    # errors, so fall back to a pooled logit and say so.
    try:
        gee = smf.gee(formula, groups="pid", data=d, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        if np.isfinite(gee.bse.to_numpy()).all():
            out = coeffs(gee, "GEE, binomial, exchangeable, clustered on participant")
            out["se_type"] = "cluster-robust"
    except Exception:
        pass

    if out is None:
        logit = smf.logit(formula, data=d).fit(disp=0, maxiter=200)
        out = coeffs(logit, "pooled logistic regression")
        out["se_type"] = "model-based"
        out["warning"] = (
            f"GEE returned undefined cluster-robust standard errors with "
            f"{d['pid'].nunique()} clusters, so a pooled logit is reported instead. Its "
            f"standard errors ignore clustering within participant and are therefore "
            f"anti-conservative; treat the p-values as descriptive."
        )

    # A permutation test of trust's contribution that does not rely on asymptotics.
    obs_ll = None
    try:
        full = smf.logit(formula, data=d).fit(disp=0, maxiter=200)
        red = smf.logit("deploy ~ C(method) + C(difficulty)", data=d).fit(disp=0, maxiter=200)
        obs_ll = 2 * (full.llf - red.llf)
        rng = np.random.default_rng(C.RANDOM_SEED)
        exceed = 0
        n_perm = 2000
        for _ in range(n_perm):
            dd = d.copy()
            dd["trust_review"] = (dd.groupby("pid", observed=True)["trust_review"]
                                  .transform(lambda s: rng.permutation(s.to_numpy())))
            try:
                f2 = smf.logit(formula, data=dd).fit(disp=0, maxiter=200)
                r2 = smf.logit("deploy ~ C(method) + C(difficulty)", data=dd).fit(disp=0, maxiter=200)
                if 2 * (f2.llf - r2.llf) >= obs_ll - 1e-12:
                    exceed += 1
            except Exception:
                continue
        out["trust_contribution_permutation"] = {
            "test": "likelihood-ratio, trust values permuted within participant",
            "lr_chi2": float(obs_ll), "p": float((exceed + 1) / (n_perm + 1)),
            "n_perm": n_perm,
        }
    except Exception:
        pass

    out["interpretation"] = (
        "Odds ratios for deploying. Trust after the rollout is the variable of interest: "
        "if it dominates the method terms, the decision is driven by what participants saw "
        "rather than by how they taught."
    )
    return out


# ---------------------------------------------------------------------------
# 5. Order effects and correlations
#
# The audit that can invalidate section 2. Trials are interleaved by a Williams square,
# so if method happens to correlate with trial position then a method effect and a
# fatigue effect are the same thing. `confounding_checks` measures that correlation and
# re-runs each method effect with position partialled out, reporting which survive.
# The report narrates a confound ONLY when one was actually detected.
# ---------------------------------------------------------------------------
def order_effects(tidy: pd.DataFrame) -> dict:
    inc = tidy[tidy["included"]]
    if "trial_index" not in inc.columns:
        return {}
    out = {"note": "Trials are interleaved under a Williams square; a drift across trial "
                   "position would confound any condition that systematically falls late."}
    rows = []
    for dv, label, *_ in _dv_list(inc):
        d = inc.dropna(subset=[dv, "trial_index"])
        if len(d) < 8:
            continue
        centred = d[dv] - d.groupby("pid", observed=True)[dv].transform("mean")
        r = stats.spearmanr(d["trial_index"], centred)
        rows.append({"measure": dv, "label": label, "rho": float(r.statistic),
                     "p": float(r.pvalue), "n": int(len(d))})
    padj = S.adjust_p([r["p"] for r in rows])
    for r, pa in zip(rows, padj):
        r["p_adj"] = float(pa)
        r["significant"] = bool(np.isfinite(pa) and pa < C.ALPHA)
    out["trial_position_correlations"] = rows
    return out


def confounding_checks(tidy: pd.DataFrame, n_perm: int = C.N_PERMUTATIONS) -> dict:
    """
    Is the condition confounded with when it was presented?

    The Williams square counterbalances method order *across the full set of rows*.
    With only a few participants the rows actually used may not span it, leaving
    one method systematically early and another systematically late. If so, every
    method effect has practice/fatigue as a rival explanation, and the pipeline
    should say so loudly rather than let the reader assume counterbalancing worked.
    """
    inc = tidy[tidy["included"]]
    if "trial_index" not in inc.columns or inc["trial_index"].isna().all():
        return {}

    pos = inc.groupby("method", observed=True)["trial_index"].agg(
        ["mean", "min", "max", "count"]).round(2)
    per_pid = inc.pivot_table(index="pid", columns="method", values="trial_index",
                              aggfunc="mean", observed=True).round(2)
    rho = stats.spearmanr(inc["method_rung"], inc["trial_index"])

    spread = float(pos["mean"].max() - pos["mean"].min())
    # If every participant orders the methods identically, the confound is not
    # averaged out by the sample and cannot be separated from the method effect.
    orders = per_pid.rank(axis=1).drop_duplicates()
    identical_ordering = len(orders) == 1

    out = {
        "mean_position_by_method": pos.to_dict("index"),
        "mean_position_by_participant": per_pid.to_dict("index"),
        "spearman_rung_vs_position": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
        "position_spread_trials": spread,
        "all_participants_share_one_method_order": bool(identical_ordering),
        "confounded": bool(abs(rho.statistic) > 0.3 or spread > 4),
    }
    if out["confounded"]:
        out["warning"] = (
            f"Teaching method is confounded with trial position. Mean position ranges from "
            f"{pos['mean'].min():.1f} to {pos['mean'].max():.1f} across methods "
            f"(Spearman rho = {rho.statistic:.2f}, p = {rho.pvalue:.4f})"
            + (", and every included participant presents the methods in the same rank order, "
               "so the imbalance does not average out across the sample."
               if identical_ordering else ".")
            + " Any method effect therefore has practice, fatigue or task familiarity as a "
              "rival explanation. The position-adjusted results below are the ones to trust."
        )

    # Sensitivity: rerun the method test on DVs residualised against trial position
    # within participant, which removes any smooth drift across the session.
    adjusted = {}
    for dv, *_ in _dv_list(inc):
        d = inc.dropna(subset=[dv, "trial_index"]).copy()
        if len(d) < 12:
            continue
        resid = []
        for _, g in d.groupby("pid", observed=True):
            x = g["trial_index"].to_numpy(float)
            y = g[dv].to_numpy(float)
            if len(g) < 4 or np.allclose(x, x[0]):
                resid.append(pd.Series(y - y.mean(), index=g.index))
                continue
            b = np.polyfit(x, y, 1)
            resid.append(pd.Series(y - np.polyval(b, x), index=g.index))
        d[f"{dv}_adj"] = pd.concat(resid)
        raw = S.permutation_omnibus(d, dv, "method", n_perm=n_perm)
        adj = S.permutation_omnibus(d, f"{dv}_adj", "method", n_perm=n_perm)
        adjusted[dv] = {
            "label": _label(dv),
            "raw": {"F": raw.get("statistic"), "p": raw.get("p"),
                    "partial_eta_sq": raw.get("partial_eta_sq")},
            "position_adjusted": {"F": adj.get("statistic"), "p": adj.get("p"),
                                  "partial_eta_sq": adj.get("partial_eta_sq")},
            "survives_adjustment": bool((adj.get("p") or 1) < C.ALPHA),
            "was_significant_raw": bool((raw.get("p") or 1) < C.ALPHA),
        }
    out["position_adjusted_method_effects"] = adjusted
    out["method"] = ("Each measure was regressed on trial position within participant and the "
                     "method test rerun on the residuals. An effect that disappears under "
                     "adjustment cannot be distinguished from a session-order effect.")
    return out


def correlations(tidy: pd.DataFrame) -> dict:
    inc = tidy[tidy["included"]]
    cols = [c for c, *_ in _dv_list(inc)] + \
           [c for c in ["deploy", "policy_success", "expected_success_p"] if c in inc.columns]
    cols = [c for c in dict.fromkeys(cols) if inc[c].notna().sum() > 5]
    if len(cols) < 2:
        return {}
    # Participant-centred: the within-subject association, not a between-person one.
    centred = inc[cols].copy()
    for c in cols:
        centred[c] = inc[c] - inc.groupby("pid", observed=True)[c].transform("mean")
    r = centred.corr(method="spearman")
    n = centred.notna().T.dot(centred.notna())
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / (1 - r**2))
    p = pd.DataFrame(2 * stats.t.sf(np.abs(t), n - 2), index=r.index, columns=r.columns)
    return {"columns": cols,
            "spearman_within_participant": r.round(3).to_dict(),
            "p_values": p.round(4).to_dict(),
            "n_pairs": n.to_dict(),
            "note": "Spearman correlations on participant-centred values, so these are "
                    "within-participant associations across trials."}


# ---------------------------------------------------------------------------
# Stage entry point
#
# The statistical plan, in order. Read this first: every function above exists to fill
# one key of `results`.
# ---------------------------------------------------------------------------
def run(run_obj: Run, tidy: pd.DataFrame | None = None,
        n_perm: int = C.N_PERMUTATIONS) -> dict:
    out_dir = run_obj.dir("analyse")
    if tidy is None:
        src = run_obj.path("tidy", "tidy_trials.csv")
        if not src.exists():
            src = C.PROCESSED_DIR / "tidy_trials.csv"
        if not src.exists():
            raise FileNotFoundError("No tidy table found. Run: python run_pipeline.py tidy")
        tidy = pd.read_csv(src)
        tidy["method"] = pd.Categorical(tidy["method"], categories=C.METHODS, ordered=True)
        tidy["difficulty"] = pd.Categorical(tidy["difficulty"], categories=C.DIFFICULTIES,
                                            ordered=True)

    participants_path = run_obj.path("tidy", "participants.csv")
    participants = pd.read_csv(participants_path) if participants_path.exists() \
        else tidy[["pid"]].drop_duplicates()
    items_path = run_obj.path("tidy", "items_long.csv")
    items_long = pd.read_csv(items_path) if items_path.exists() else pd.DataFrame()

    # Context first. `sample` carries `inference_mode`, which the report reads to decide
    # whether it may use confirmatory language at all, and `parameters` records the knobs
    # this run used so a result is reproducible from the JSON alone.
    results: dict = {
        "sample": sample_description(tidy, participants),
        "data_quality": data_quality(tidy),
        "reliability": reliability(items_long, tidy),
        "caveats": [C.SINGLE_DRAW_CAVEAT, C.DESIGN_DISCREPANCY],
        "parameters": {"alpha": C.ALPHA, "mc_method": C.MC_METHOD, "n_permutations": n_perm,
                       "ci_level": C.CI_LEVEL, "seed": C.RANDOM_SEED,
                       "deploy_threshold": C.DEPLOY_THRESHOLD},
    }

    desc = descriptives(tidy)
    desc.to_csv(out_dir / "descriptives.csv", index=False)

    # RQ1/RQ2: the same battery per measure. The measure list comes from config, so this
    # loop needs no edit when an instrument is added.
    results["measures"] = {}
    for dv, *_ in _dv_list(tidy[tidy["included"]]):
        results["measures"][dv] = method_effects(tidy, dv, n_perm=n_perm)

    results["calibration"] = calibration(tidy, n_perm=n_perm)      # RQ3
    results["deploy"] = deploy_analysis(tidy, n_perm=n_perm)       # RQ4
    results["order_effects"] = order_effects(tidy)
    # Last, because it re-tests what the loop above just produced -- with trial position
    # partialled out. If this reports a confound, the effects above are not safe to read
    # as method effects, and the report says so instead of narrating them.
    results["confounding"] = confounding_checks(tidy, n_perm=n_perm)
    results["correlations"] = correlations(tidy)

    _write_tables(out_dir, results, desc)
    (out_dir / "analysis_results.json").write_text(
        json.dumps(results, indent=2, default=_json_default))
    run_obj.record_stage("analyse", measures=len(results["measures"]),
                         n_permutations=n_perm,
                         inference_mode=results["sample"]["inference_mode"])
    return results


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


def _write_tables(out_dir: Path, results: dict, desc: pd.DataFrame) -> None:
    """Flat CSVs so results can be pasted into a paper without touching JSON."""
    # Omnibus + trend per measure
    rows = []
    for dv, r in results["measures"].items():
        for key, name in [("omnibus_method", "method (omnibus)"),
                          ("omnibus_difficulty", "difficulty (omnibus)"),
                          ("omnibus_task", "task (omnibus)"),
                          ("interaction_permutation", "method x difficulty")]:
            e = r.get(key, {})
            if not e or "p" not in e:
                continue
            rows.append(dict(measure=dv, label=r["label"], unit=r["unit"], effect=name,
                             F=e.get("statistic"), df_effect=e.get("df_effect"),
                             df_error=e.get("df_error"),
                             partial_eta_sq=e.get("partial_eta_sq"),
                             p=e.get("p"), n_obs=e.get("n_obs"),
                             n_subjects=e.get("n_subjects"),
                             sig=S.p_stars(e.get("p", np.nan))))
        t = r.get("trend_abstraction", {})
        if t.get("p") is not None:
            rows.append(dict(measure=dv, label=r["label"], unit=r["unit"],
                             effect="abstraction trend (linear)",
                             F=np.nan, slope=t.get("slope_per_rung"),
                             rho=t.get("spearman_rho"), p=t.get("p"),
                             n_obs=t.get("n_obs"), n_subjects=t.get("n_subjects"),
                             sig=S.p_stars(t.get("p", np.nan))))
        lrt = r.get("interaction_lrt", {})
        if lrt.get("p") is not None:
            rows.append(dict(measure=dv, label=r["label"], unit=r["unit"],
                             effect="method x difficulty (LRT, mixed model)",
                             chi2=lrt.get("chi2"), df_effect=lrt.get("df"),
                             p=lrt.get("p"), sig=S.p_stars(lrt.get("p", np.nan))))
    pd.DataFrame(rows).to_csv(out_dir / "omnibus_tests.csv", index=False)

    # Pairwise contrasts
    rows = []
    for dv, r in results["measures"].items():
        for c in r.get("pairwise_method", []):
            rows.append(dict(measure=dv, label=r["label"], unit=r["unit"], scope="overall",
                             **{k: c.get(k) for k in
                                ["contrast", "mean_a", "mean_b", "diff", "d_within",
                                 "dz_subject_level", "p", "p_adj", "significant",
                                 "magnitude", "n_obs", "n_subjects"]}))
        for diff, s in r.get("simple_effects_by_difficulty", {}).items():
            for c in s.get("pairwise", []):
                rows.append(dict(measure=dv, label=r["label"], unit=r["unit"],
                                 scope=f"difficulty = {diff}",
                                 **{k: c.get(k) for k in
                                    ["contrast", "mean_a", "mean_b", "diff", "d_within",
                                     "dz_subject_level", "p", "p_adj", "significant",
                                     "n_obs", "n_subjects"]}))
    pd.DataFrame(rows).to_csv(out_dir / "pairwise_contrasts.csv", index=False)

    # Deploy rates
    if "rates" in results.get("deploy", {}):
        pd.DataFrame(results["deploy"]["rates"]).to_csv(out_dir / "deploy_rates.csv", index=False)

    # Calibration by method
    if "by_method" in results.get("calibration", {}):
        pd.DataFrame(results["calibration"]["by_method"]).to_csv(
            out_dir / "calibration_by_method.csv", index=False)

    # Reliability
    if results.get("reliability"):
        pd.DataFrame(results["reliability"].values()).to_csv(
            out_dir / "scale_reliability.csv", index=False)

    # Mixed-model coefficients
    rows = []
    for dv, r in results["measures"].items():
        lmm = r.get("lmm") or {}
        for co in lmm.get("coefficients", []):
            rows.append(dict(measure=dv, label=r["label"], **co))
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "mixed_model_coefficients.csv", index=False)

    # Order effects
    if results.get("order_effects", {}).get("trial_position_correlations"):
        pd.DataFrame(results["order_effects"]["trial_position_correlations"]).to_csv(
            out_dir / "order_effects.csv", index=False)

    # Subject-level ANOVA beside the trial-level permutation
    rows = []
    for dv, r in results["measures"].items():
        sub = r.get("subject_level_anova") or {}
        if sub.get("p") is None:
            continue
        o = r.get("omnibus_method", {})
        pw = r.get("subject_level_power", {})
        rows.append({
            "measure": dv, "label": r["label"],
            "trial_F": o.get("statistic"), "trial_p": o.get("p"),
            "trial_eta2p": o.get("partial_eta_sq"),
            "subject_F": sub["F"], "subject_df1": sub["df1"], "subject_df2": sub["df2"],
            "subject_p": sub["p"], "subject_eta2p": sub["partial_eta_sq"],
            "cohens_f": sub["cohens_f"], "n_subjects": sub["n_subjects"],
            "power_now": pw.get("power_at_current_n"),
            "n_for_80": pw.get("n_for_80"), "n_for_95": pw.get("n_for_95"),
            "agree": (r.get("convergence") or {}).get("agree"),
        })
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "subject_level_anova.csv", index=False)

    # Position-adjusted sensitivity analysis
    adj = results.get("confounding", {}).get("position_adjusted_method_effects", {})
    if adj:
        pd.DataFrame([
            {"measure": dv, "label": v["label"],
             "F_raw": v["raw"]["F"], "p_raw": v["raw"]["p"],
             "eta2_raw": v["raw"]["partial_eta_sq"],
             "F_adjusted": v["position_adjusted"]["F"],
             "p_adjusted": v["position_adjusted"]["p"],
             "eta2_adjusted": v["position_adjusted"]["partial_eta_sq"],
             "was_significant_raw": v["was_significant_raw"],
             "survives_adjustment": v["survives_adjustment"]}
            for dv, v in adj.items()
        ]).to_csv(out_dir / "position_adjusted_effects.csv", index=False)
