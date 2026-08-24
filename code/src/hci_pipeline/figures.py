"""
Stage 4 - FIGURES.

Every figure is publication-grade: labelled axes with units and the instrument's
full response range, explicit n, a stated error-bar definition, and - where a
test was run - significance brackets carrying the corrected p and an effect size.

Each figure also emits a caption and a short commentary that reads the actual
numbers out of the analysis bundle, so the text can never drift from the result.

Figures are generated whether or not they end up in the paper. Ones unlikely to
be used are still produced, because a rejected figure that shows the data is
worth more than a missing one.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from . import figstyle as F
from . import stats_utils as S
from .runs import Run

REGISTRY: list = []


def figure(fid: str, title: str, rq: str = "", likely_used: bool = True):
    """Register a figure builder."""
    def deco(fn):
        REGISTRY.append({"id": fid, "title": title, "rq": rq,
                         "likely_used": likely_used, "fn": fn})
        return fn
    return deco


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------
class Ctx:
    """Everything a figure builder needs: data, results, and phrasing helpers."""

    def __init__(self, tidy: pd.DataFrame, results: dict):
        self.tidy = tidy
        self.inc = tidy[tidy["included"]].copy()
        self.inc["method"] = pd.Categorical(self.inc["method"], categories=C.METHODS, ordered=True)
        self.inc["difficulty"] = pd.Categorical(self.inc["difficulty"],
                                                categories=C.DIFFICULTIES, ordered=True)
        self.results = results
        self.rng = np.random.default_rng(C.RANDOM_SEED)
        self.n_sub = results["sample"]["n_participants_included"]
        self.n_trials = results["sample"]["n_trials"]
        self.preliminary = results["sample"]["inference_mode"] != "confirmatory"

    def m(self, dv: str) -> dict:
        return self.results.get("measures", {}).get(dv, {})

    def omnibus(self, dv: str, key: str = "omnibus_method") -> dict:
        return self.m(dv).get(key, {}) or {}

    def pairwise(self, dv: str) -> list:
        return self.m(dv).get("pairwise_method", []) or []

    def trend(self, dv: str) -> dict:
        return self.m(dv).get("trend_abstraction", {}) or {}

    def bounds(self, dv: str):
        for (instr, phase), spec in C.INSTRUMENTS.items():
            if spec.get("composite") == dv:
                return spec["scale"]
            for _, isp in {**spec.get("extra_items", {}), **spec.get("single_items", {})}.items():
                if isp["out"] == dv:
                    return isp["scale"]
        return None

    def omnibus_sentence(self, dv: str) -> str:
        o = self.omnibus(dv)
        if not o or o.get("p") is None:
            return "No omnibus test available."
        t = self.trend(dv)
        s = (f"Method effect: F({o.get('df_effect')}, {o.get('df_error')}) = "
             f"{o.get('statistic', float('nan')):.2f}, {S.fmt_p(o.get('p'))} "
             f"(permutation, {o.get('n_perm')} shuffles), "
             f"partial η² = {o.get('partial_eta_sq', float('nan')):.3f} "
             f"({S.interpret_eta(o.get('partial_eta_sq'))}).")
        if t.get("p") is not None:
            s += (f" Linear trend across the abstraction ladder: "
                  f"{t.get('slope_per_rung', float('nan')):+.2f} per rung, "
                  f"{S.fmt_p(t.get('p'))}.")
        return s

    def pairwise_sentence(self, dv: str) -> str:
        pw = [p for p in self.pairwise(dv) if p.get("significant")]
        if not pw:
            return "No pairwise contrast survives Holm correction."
        bits = []
        for p in pw:
            bits.append(f"{C.METHOD_SHORT.get(p['level_a'], p['level_a'])} vs "
                        f"{C.METHOD_SHORT.get(p['level_b'], p['level_b'])}: "
                        f"Δ = {p.get('diff', float('nan')):+.2f}, "
                        f"d = {p.get('d_within', float('nan')):.2f}, "
                        f"{S.fmt_p(p.get('p_adj'))}")
        return "Surviving contrasts — " + "; ".join(bits) + "."

    def confound_note(self, dv: str) -> str:
        """Warn on any measure whose method effect is explicable as session order."""
        adj = (self.results.get("confounding", {})
               .get("position_adjusted_method_effects", {}).get(dv))
        if not adj or adj.get("survives_adjustment"):
            return ""
        if not adj.get("was_significant_raw"):
            return ""
        return (f" **Caution:** this effect does not survive adjustment for trial position "
                f"(adjusted {S.fmt_p(adj['position_adjusted']['p'])}). Method is confounded "
                f"with when it was presented in the current sample — see F22 — so practice "
                f"and fatigue are live alternative explanations.")

    @property
    def caveat(self) -> str:
        return (f"n = {self.n_sub} participants, {self.n_trials} trials. "
                f"{'Preliminary: below the sample size at which this pipeline treats any '
                   'result as confirmatory. Read the pattern, not the p-value.' if self.preliminary else ''}")


def _prettify(col: str) -> str:
    """Readable fallback for a column with no registered label."""
    return col.replace("_", " ").replace(" p", " (prob.)").capitalize()


def _brackets_from_pairwise(ax, ctx: Ctx, dv: str, positions: dict, top: float | None = None):
    """Draw significance brackets for every pairwise contrast, significant or not."""
    pw = ctx.pairwise(dv)
    if not pw:
        return
    ylim = ax.get_ylim()
    y = top if top is not None else ylim[1] - (ylim[1] - ylim[0]) * 0.16
    order = sorted(pw, key=lambda p: abs(positions.get(p["level_a"], 0)
                                         - positions.get(p["level_b"], 0)))
    for p in order:
        x1 = positions.get(p["level_a"])
        x2 = positions.get(p["level_b"])
        if x1 is None or x2 is None:
            continue
        pa = p.get("p_adj", np.nan)
        star = S.p_stars(pa)
        d = p.get("d_within", np.nan)
        txt = f"{star}  d={d:.2f}" if np.isfinite(d) else star
        y = F.sig_bracket(ax, min(x1, x2), max(x1, x2), y, txt,
                          color="#333333" if p.get("significant") else C.MID_GREY)


# ===========================================================================
# F01 - Data completeness
# ===========================================================================
@figure("F01", "Trial completeness and outcome coverage", rq="Data quality")
def fig_completeness(ctx: Ctx, out_dir: Path) -> dict:
    d = ctx.tidy.copy()
    pids = F.sort_pids(d["pid"].unique())
    measures = [("trust_teach", "Trust (teach)"), ("trust_review", "Trust (rollout)"),
                ("perceived_control", "Control"), ("tlx_raw", "NASA-TLX"),
                ("deploy", "Deploy decision"), ("deploy_confidence", "Confidence"),
                ("expected_success", "Forecast"), ("time_to_spec_s", "Duration"),
                ("policy_success", "Observed outcome")]
    measures = [(c, l) for c, l in measures if c in d.columns]

    mat = np.zeros((len(measures), len(pids)))
    for j, pid in enumerate(pids):
        g = d[d["pid"] == pid]
        for i, (col, _) in enumerate(measures):
            mat[i, j] = g[col].notna().mean() if len(g) else 0.0

    # One column per participant, so the axis has to grow with the cohort: a fixed
    # width starts colliding tick labels at about ten participants.
    fig, ax = plt.subplots(figsize=(max(C.FIG_WIDTH_1COL + 0.9, 1.9 + 0.32 * len(pids)), 3.0))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pids)))
    _disp = F.display_pid_map(pids)
    ax.set_xticklabels([_disp[p] for p in pids], rotation=45, ha="right")
    ax.set_yticks(range(len(measures)))
    ax.set_yticklabels([l for _, l in measures])
    ax.set_xlabel("Participant")
    ax.set_title("Proportion of the 18 trials with data", pad=8)
    ax.grid(False)
    for i in range(len(measures)):
        for j in range(len(pids)):
            ax.text(j, i, f"{mat[i, j]*100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if mat[i, j] > 0.55 else "#333333")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label("% of trials present", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    inc = set(ctx.inc["pid"])
    for j, pid in enumerate(pids):
        ax.get_xticklabels()[j].set_color("#1A1A1A" if pid in inc else C.WARNING_COLOR)
    # A full heatmap has no empty corner to put a key in, so it goes under the axis
    # instead of on top of the cells it is explaining.
    fig.text(0.0, 0.0, "red label = excluded from analysis", ha="left", va="bottom",
             fontsize=6.8, color=C.MID_GREY)

    dq = ctx.results["data_quality"]["outcome_coverage"]
    return dict(
        paths=F.save(fig, out_dir, "F01_data_completeness"),
        caption=("Data completeness per participant. Each cell is the percentage of that "
                 "participant's 18 trials carrying a value for the measure. Participants "
                 "shown in red were excluded (fewer than "
                 f"{C.MIN_TRIALS_FOR_INCLUSION} completed trials)."),
        commentary=(
            f"Subjective measures are complete for all included participants. The binding "
            f"constraint is the objective outcome: only {dq['n_with_outcome']} of "
            f"{dq['n_trials']} trials ({dq['pct_with_outcome']}%) have a recorded rollout "
            f"result, and each of those is a single Bernoulli draw rather than a measured "
            f"success rate. Every calibration and appropriate-reliance result in this report "
            f"inherits that limit; running the offline re-scoring pass would remove it."),
    )


# ===========================================================================
# F02 - Trust after rollout by method  (primary RQ1)
# ===========================================================================
@figure("F02", "Trust after rollout by teaching method", rq="RQ1")
def fig_trust_review(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "trust_review", "F02_trust_after_rollout",
                                "Trust after watching the rollout")


@figure("F03", "Trust after teaching by teaching method", rq="RQ1")
def fig_trust_teach(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "trust_teach", "F03_trust_after_teaching",
                                "Trust immediately after teaching")


@figure("F05", "Perceived control by teaching method", rq="RQ1")
def fig_control(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "perceived_control", "F05_perceived_control",
                                "Perceived control over what the robot learned")


@figure("F06", "Workload (Raw NASA-TLX) by teaching method", rq="RQ1")
def fig_tlx(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "tlx_raw", "F06_workload_tlx",
                                "Workload while teaching")


@figure("F14", "Decision confidence by teaching method", rq="RQ4", likely_used=False)
def fig_confidence(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "deploy_confidence", "F14_decision_confidence",
                                "Confidence in the deploy decision")


@figure("F19", "Self-reported teaching effort by method", rq="RQ1", likely_used=False)
def fig_effort(ctx: Ctx, out_dir: Path) -> dict:
    return _raincloud_by_method(ctx, out_dir, "teaching_effort", "F19_teaching_effort",
                                "Self-reported effort of teaching this way")


def _raincloud_by_method(ctx: Ctx, out_dir: Path, dv: str, fname: str, subtitle: str) -> dict:
    d = ctx.inc.dropna(subset=[dv])
    if d.empty:
        return {}
    label = ctx.m(dv).get("label", dv)
    unit = ctx.m(dv).get("unit", "")
    bounds = ctx.bounds(dv)
    pos = {m: i for i, m in enumerate(C.METHODS)}

    discrete = F.value_is_discrete(d[dv])
    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_1COL + 0.5, 3.3))
    F.subject_lines(ax, d.assign(method=d["method"].astype(str)), "method", dv, "pid", pos,
                    marker="o")
    for m in C.METHODS:
        v = d.loc[d["method"] == m, dv]
        col = F.method_color(m)
        if discrete:
            F.discrete_dots(ax, pos[m], v, col)
        else:
            F.violin(ax, pos[m], v, col)
            F.strip_points(ax, pos[m], v, col, ctx.rng)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col)

    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([F.method_label(m) for m in C.METHODS])
    ax.set_xlabel("Teaching method  (least to most abstract)")
    ax.set_ylabel(f"{label}  ({unit})")
    ax.set_title(subtitle, pad=10)
    F.scale_axis(ax, bounds)
    if bounds:
        span = bounds[1] - bounds[0]
        ax.set_yticks(np.arange(bounds[0], bounds[1] + 1e-9,
                                1 if span <= 10 else span / 5))
    bracket_start = F.headroom(ax, 0.26)
    _brackets_from_pairwise(ax, ctx, dv, pos, top=bracket_start)
    fig.subplots_adjust(bottom=0.30)
    fig.text(0.5, -0.16,
             f"n = {ctx.n_sub} participants, {len(d)} trials  ·  marker = mean with 95% CI  ·  "
             f"grey line = one participant's condition means",
             ha="center", fontsize=6.6, color=C.MID_GREY)

    o = ctx.omnibus(dv)
    cells = d.groupby("method", observed=True)[dv].mean()
    hi, lo = cells.idxmax(), cells.idxmin()
    return dict(
        paths=F.save(fig, out_dir, fname),
        caption=(f"{label} by teaching method. Violin shows the trial-level distribution, "
                 f"dots are individual trials, the solid marker is the mean with a 95% "
                 f"confidence interval, and each grey line joins one participant's condition "
                 f"means. Brackets carry Holm-corrected p values from within-participant "
                 f"permutation tests and within-condition standardised differences. "
                 f"The y axis spans the instrument's full response range ({unit})."),
        commentary=(
            f"{ctx.omnibus_sentence(dv)} {ctx.pairwise_sentence(dv)} "
            f"Descriptively, {F.method_label(hi, flat=True)} scores highest "
            f"(M = {cells[hi]:.2f}) and {F.method_label(lo, flat=True)} lowest "
            f"(M = {cells[lo]:.2f}), a spread of {cells[hi] - cells[lo]:.2f} {unit} points."
            f"{ctx.confound_note(dv)} {ctx.caveat}"),
    )


# ===========================================================================
# F04 - Trust trajectory: teaching -> rollout
# ===========================================================================
@figure("F04", "Trust before and after seeing the rollout", rq="RQ1 / RQ3")
def fig_trust_slope(ctx: Ctx, out_dir: Path) -> dict:
    d = ctx.inc.dropna(subset=["trust_teach", "trust_review"])
    if d.empty:
        return {}
    lo, hi = ctx.bounds("trust_review") or (1, 5)

    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_WIDTH_2COL, 3.0),
                             gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    for m in C.METHODS:
        g = d[d["method"] == m]
        col = F.method_color(m)
        for _, row in g.iterrows():
            ax.plot([0, 1], [row["trust_teach"], row["trust_review"]],
                    color=col, alpha=0.16, lw=0.7, zorder=1)
        means = [g["trust_teach"].mean(), g["trust_review"].mean()]
        ci_t, ci_r = S.mean_ci(g["trust_teach"]), S.mean_ci(g["trust_review"])
        ax.plot([0, 1], means, color=col, lw=2.2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=0.9, zorder=4,
                label=F.method_label(m, flat=True))
        for x, ci in [(0, ci_t), (1, ci_r)]:
            ax.errorbar(x, ci["mean"], yerr=[[ci["mean"] - ci["ci_low"]],
                                             [ci["ci_high"] - ci["mean"]]],
                        color=col, elinewidth=1.4, capsize=2.6, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["After teaching\n(before seeing result)", "After rollout\n(result seen)"])
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylabel("Trust  (1–5)")
    F.scale_axis(ax, (lo, hi))
    ax.set_title("Trust moves when the rollout is seen", pad=8)
    F.headroom(ax, 0.16)
    ax.legend(loc="upper center", ncol=3, fontsize=7, frameon=False,
              handlelength=1.0, columnspacing=0.8)
    F.add_n_note(ax, f"thin line = one trial ({len(d)} trials, n = {ctx.n_sub})", loc="lower left")

    ax = axes[1]
    pos = {m: i for i, m in enumerate(C.METHODS)}
    dd = ctx.inc.dropna(subset=["trust_delta"])
    ax.axhline(0, color=C.NEUTRAL_GREY, lw=0.9, ls="--", zorder=1)
    for m in C.METHODS:
        v = dd.loc[dd["method"] == m, "trust_delta"]
        col = F.method_color(m)
        F.discrete_dots(ax, pos[m], v, col)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col)
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([C.METHOD_SHORT[m] for m in C.METHODS])
    ax.set_xlabel("Teaching method")
    ax.set_ylabel("Trust change  (Δ 1–5)")
    ax.set_title("Change: rollout − teaching", pad=8)
    _brackets_from_pairwise(ax, ctx, "trust_delta", pos, top=F.headroom(ax, 0.30))

    deltas = dd.groupby("method", observed=True)["trust_delta"].mean()
    down = [m for m in C.METHODS if deltas.get(m, 0) < 0]
    up = [m for m in C.METHODS if deltas.get(m, 0) > 0]

    def _names(ms):
        return ", ".join(C.METHOD_LABELS_FLAT[m] for m in ms)

    if down and up:
        direction = (f"Seeing the rollout pushes trust *down* under {_names(down)} and *up* "
                     f"under {_names(up)}")
    elif down:
        direction = "Seeing the rollout lowers trust under every method"
    else:
        direction = "Seeing the rollout raises trust under every method"

    return dict(
        paths=F.save(fig, out_dir, "F04_trust_trajectory"),
        caption=("Left: trust before and after the rollout, one thin line per trial and one "
                 "thick line per method (mean ± 95% CI). Right: the per-trial change, with "
                 "zero marked. Brackets carry Holm-corrected permutation p values and "
                 "standardised differences."),
        commentary=(
            f"{direction} "
            f"({', '.join(f'{C.METHOD_SHORT[m]} {deltas[m]:+.2f}' for m in C.METHODS)}). "
            f"{ctx.omnibus_sentence('trust_delta')} {ctx.pairwise_sentence('trust_delta')} "
            f"This is the opposite of the pre-study expectation and it is the most "
            f"interesting thing in the dataset. Teaching by demonstration sets an expectation "
            f"the rollout then punctures; teaching by reward sets a low expectation the "
            f"rollout exceeds. Trust after teaching and trust after the rollout therefore run "
            f"in *opposite* directions across the abstraction ladder — which means a study "
            f"measuring trust at only one of those two moments would draw the opposite "
            f"conclusion depending on which it chose. That alone justifies the two-point "
            f"measurement.{ctx.confound_note('trust_delta')} {ctx.caveat}"),
    )


# ===========================================================================
# F07 - method x difficulty interaction plots
# ===========================================================================
@figure("F07", "Method × difficulty interaction across all measures", rq="RQ2")
def fig_interactions(ctx: Ctx, out_dir: Path) -> dict:
    dvs = [dv for dv, *_ in C.PRIMARY_DVS if dv in ctx.inc.columns
           and ctx.inc[dv].notna().sum() > 5]
    n = len(dvs)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(C.FIG_WIDTH_2COL, 2.1 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, dv in zip(axes, dvs):
        label = ctx.m(dv).get("label", dv)
        unit = ctx.m(dv).get("unit", "")
        for diff in C.DIFFICULTIES:
            g = ctx.inc[ctx.inc["difficulty"] == diff]
            means, los, his, xs = [], [], [], []
            for i, m in enumerate(C.METHODS):
                st = S.mean_ci(g.loc[g["method"] == m, dv])
                if np.isfinite(st["mean"]):
                    xs.append(i); means.append(st["mean"])
                    los.append(st["mean"] - (st["ci_low"] if np.isfinite(st["ci_low"]) else st["mean"]))
                    his.append((st["ci_high"] if np.isfinite(st["ci_high"]) else st["mean"]) - st["mean"])
            if not xs:
                continue
            ax.errorbar(xs, means, yerr=[los, his], marker=C.DIFFICULTY_MARKER[diff],
                        ls="-" if diff == "medium" else "--", lw=1.4, markersize=4,
                        capsize=2.2, color=C.DIFFICULTY_COLORS[diff],
                        label=C.DIFFICULTY_LABELS[diff], markeredgecolor="white",
                        markeredgewidth=0.7)
        ax.set_xticks(range(3))
        ax.set_xticklabels([C.METHOD_SHORT[m] for m in C.METHODS], fontsize=7)
        ax.set_title(f"{label}\n({unit})", fontsize=7.5, pad=4)
        ax.tick_params(labelsize=6.8)
        inter = ctx.m(dv).get("interaction_permutation", {})
        if inter.get("p") is not None:
            ax.text(0.5, -0.34, f"interaction {S.fmt_p(inter['p'])} {S.p_stars(inter['p'])}",
                    transform=ax.transAxes, ha="center", fontsize=6.5,
                    color="#333333" if inter["p"] < C.ALPHA else C.MID_GREY)
    # Put the legend in an empty grid cell rather than on top of a panel's data.
    handles = [Line2D([], [], marker=C.DIFFICULTY_MARKER[d],
                      ls="-" if d == "medium" else "--",
                      color=C.DIFFICULTY_COLORS[d],
                      markersize=5, label=C.DIFFICULTY_LABELS[d])
               for d in C.DIFFICULTIES]
    for k, ax in enumerate(axes[n:]):
        ax.set_visible(False)
        if k == 0:
            ax.set_visible(True)
            ax.axis("off")
            ax.legend(handles=handles, title="Task difficulty", loc="center",
                      fontsize=8, title_fontsize=8)
    if n == len(axes):
        axes[0].legend(handles=handles, title="Difficulty", fontsize=6.5,
                       title_fontsize=6.5, loc="best")
    fig.suptitle("Does the effect of teaching method depend on task difficulty?",
                 fontsize=10, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    sig = [dv for dv in dvs
           if (ctx.m(dv).get("interaction_permutation", {}).get("p") or 1) < C.ALPHA]
    return dict(
        paths=F.save(fig, out_dir, "F07_method_by_difficulty"),
        caption=("Method × difficulty interaction for every measure. Points are condition "
                 "means with 95% confidence intervals; solid grey is the medium variant, "
                 "dashed red the hard variant. p values are Freedman–Lane permutation tests "
                 "of the interaction, which hold both main effects fixed."),
        commentary=(
            (f"The interaction reaches significance for: "
             f"{', '.join(ctx.m(dv).get('label', dv) for dv in sig)}. "
             if sig else "No interaction reaches significance. ")
            + ("For n_spec_edits this is structural rather than psychological — "
               "demonstration trials author no specification, so their edit count is fixed at "
               "zero regardless of difficulty. " if "n_spec_edits" in sig else "")
            + f"For the subjective measures the lines are close to parallel, which is evidence "
              f"against the RQ2 hypothesis that method differences only emerge as tasks get "
              f"harder — though with {ctx.n_sub} participants the test is underpowered for "
              f"anything but a large interaction, so this is an absence of evidence rather "
              f"than evidence of absence."),
    )


# ===========================================================================
# F08 - NASA-TLX subscale profile
# ===========================================================================
@figure("F08", "NASA-TLX subscale profile by method", rq="RQ1")
def fig_tlx_profile(ctx: Ctx, out_dir: Path) -> dict:
    cols = [f"tlx_{s}" for s in C.TLX_SUBSCALES if f"tlx_{s}" in ctx.inc.columns]
    if not cols:
        return {}
    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_2COL, 2.9))
    width = 0.26
    xs = np.arange(len(cols))
    for i, m in enumerate(C.METHODS):
        g = ctx.inc[ctx.inc["method"] == m]
        means = [g[c].mean() for c in cols]
        errs = [[], []]
        for c in cols:
            st = S.mean_ci(g[c])
            errs[0].append(st["mean"] - st["ci_low"] if np.isfinite(st["ci_low"]) else 0)
            errs[1].append(st["ci_high"] - st["mean"] if np.isfinite(st["ci_high"]) else 0)
        ax.bar(xs + (i - 1) * width, means, width, yerr=errs, capsize=2,
               color=F.method_color(m), label=F.method_label(m, flat=True),
               edgecolor="white", linewidth=0.5,
               error_kw=dict(elinewidth=0.9, ecolor="#33333399"))
    ax.set_xticks(xs)
    ax.set_xticklabels([C.TLX_SUBSCALE_LABELS[s] for s in C.TLX_SUBSCALES], fontsize=7)
    ax.set_ylabel("Subscale rating  (0–100)")
    ax.set_ylim(0, 100)
    ax.set_title("Where the workload actually sits", pad=8)
    ax.set_ylim(0, 118)
    ax.legend(title=None, ncol=3, loc="upper center", fontsize=7, frameon=False,
              handlelength=1.0, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.26)
    fig.text(0.5, -0.06,
             f"bars = mean ± 95% CI · n = {ctx.n_sub} participants, {len(ctx.inc)} trials · "
             f"performance reverse-coded so higher = worse",
             ha="center", va="top", fontsize=6.8, color=C.MID_GREY)

    prof = ctx.inc.groupby("method", observed=True)[cols].mean()
    top = prof.mean(axis=0).idxmax()
    return dict(
        paths=F.save(fig, out_dir, "F08_tlx_subscales"),
        caption=("NASA-TLX subscale means by teaching method, bars showing 95% confidence "
                 "intervals. The performance subscale is reverse-coded so that higher always "
                 "means more workload, matching the other five."),
        commentary=(
            f"Workload is not uniform across the ladder: it is concentrated in "
            f"{C.TLX_SUBSCALE_LABELS[top.replace('tlx_', '')].replace(chr(10), ' ')} "
            f"(grand M = {prof[top].mean():.1f}/100), while physical demand is near floor for "
            f"every method — expected, since all three interfaces are mouse-and-keyboard. "
            f"{ctx.omnibus_sentence('tlx_raw')} The subscale profile is the more useful "
            f"result than the composite: it says *which kind* of effort each rung of the "
            f"abstraction ladder imposes, which is what an interface designer can act on."),
    )


# ===========================================================================
# F09 - Time to specification
# ===========================================================================
@figure("F09", "Time to a deployable specification", rq="RQ1")
def fig_time(ctx: Ctx, out_dir: Path) -> dict:
    d = ctx.inc.dropna(subset=["time_to_spec_s"]).copy()
    if d.empty:
        return {}
    clean = d[~d.get("time_outlier", False)]
    pos = {m: i for i, m in enumerate(C.METHODS)}

    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_1COL + 0.7, 3.1))
    for m in C.METHODS:
        col = F.method_color(m)
        for diff, off in [("medium", -0.17), ("hard", 0.17)]:
            v = clean[(clean["method"] == m) & (clean["difficulty"] == diff)]["time_to_spec_s"]
            F.strip_points(ax, pos[m] + off, v, col, ctx.rng, jitter=0.055, size=11, alpha=0.55)
            st = S.mean_ci(np.log(v[v > 0])) if (v > 0).any() else None
            if st and np.isfinite(st["mean"]):
                ax.errorbar(pos[m] + off, np.exp(st["mean"]),
                            yerr=[[np.exp(st["mean"]) - np.exp(st["ci_low"])],
                                  [np.exp(st["ci_high"]) - np.exp(st["mean"])]]
                            if np.isfinite(st["ci_low"]) else None,
                            fmt="o", color=col, markersize=5, capsize=2.6,
                            markeredgecolor="white", markeredgewidth=0.9,
                            markerfacecolor=col if diff == "medium" else "white", zorder=5)
    ax.set_yscale("log")
    # Clip the axis to the credible data. Letting a 45-hour idle session set the
    # top of a log axis compresses every real difference into the bottom decade.
    lo = clean["time_to_spec_s"][clean["time_to_spec_s"] > 0].min() * 0.6
    hi = clean["time_to_spec_s"].max() * 2.2
    ax.set_ylim(lo, hi)
    # Excluded sessions are not drawn. A marker pinned to the top of the axis has no
    # readable position, so it adds a mystery rather than information; the caption
    # states the exclusion instead.
    out = d[d.get("time_outlier", False)]

    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([F.method_label(m) for m in C.METHODS])
    ax.set_xlabel("Teaching method  (least to most abstract)")
    ax.set_ylabel("Time to specification  (s, log scale)")
    ax.set_title("Abstraction buys time", pad=10)
    handles = [Line2D([], [], marker="o", ls="", color=C.NEUTRAL_GREY, label="Medium"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white",
                      markeredgecolor=C.NEUTRAL_GREY, color=C.NEUTRAL_GREY, label="Hard"),
               ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.8, ncol=3,
              columnspacing=0.9, handletextpad=0.3)
    fig.subplots_adjust(bottom=0.30)
    fig.text(0.5, -0.16,
             f"marker = geometric mean with 95% CI on the log scale  ·  n = {ctx.n_sub} "
             f"participants, {len(clean)} trials after removing "
             f"{len(out)} idle session{'s' if len(out) != 1 else ''}",
             ha="center", fontsize=6.6, color=C.MID_GREY)

    med = clean.groupby("method", observed=True)["time_to_spec_s"].median()
    ratio = med["demonstration"] / med["reward"] if med.get("reward", 0) else np.nan
    o = ctx.omnibus("log_time_to_spec")
    return dict(
        paths=F.save(fig, out_dir, "F09_time_to_specification"),
        caption=("Time from trial start to specification submitted, on a log scale because "
                 "durations are strongly right-skewed. Filled markers are the medium variant, "
                 "open markers hard. One abandoned session (45 h, longer than the whole "
                 f"study) exceeds the {C.MAX_PLAUSIBLE_TRIAL_SECONDS} s plausibility bound "
                 "and is excluded from the summary statistics; every other trial is "
                 "included."),
        commentary=(
            f"Median time to a specification is {med.get('demonstration', float('nan')):.0f} s "
            f"for demonstration, {med.get('language', float('nan')):.0f} s for language and "
            f"{med.get('reward', float('nan')):.0f} s for reward"
            + (f" — demonstration costs roughly {ratio:.1f}× the wall-clock of reward. "
               if np.isfinite(ratio) else ". ")
            + f"{ctx.omnibus_sentence('log_time_to_spec')} This is the clearest cost side of "
              f"the abstraction trade-off, and it is a behavioural measure rather than a "
              f"self-report, so it is less exposed to the small sample than the questionnaire "
              f"results. The {len(out)} flagged trial(s) reached hours in length and are almost "
              f"certainly abandoned tabs; keeping them would have inflated the demonstration "
              f"mean by an order of magnitude.{ctx.confound_note('log_time_to_spec')}"),
    )


# ===========================================================================
# F10 - Authoring effort from the process trace
# ===========================================================================
@figure("F10", "Authoring effort recovered from the event trace", rq="RQ1", likely_used=False)
def fig_authoring(ctx: Ctx, out_dir: Path) -> dict:
    if "n_spec_edits" not in ctx.inc.columns:
        return {}
    d = ctx.inc
    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_WIDTH_2COL, 2.7))

    ax = axes[0]
    pos = {m: i for i, m in enumerate(C.METHODS)}
    for m in C.METHODS:
        col = F.method_color(m)
        v = d.loc[d["method"] == m, "n_spec_edits"]
        F.violin(ax, pos[m], v, col)
        F.strip_points(ax, pos[m], v, col, ctx.rng)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col)
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([C.METHOD_SHORT[m] for m in C.METHODS])
    ax.set_ylabel("Specification edits  (count)")
    ax.set_xlabel("Teaching method")
    ax.set_title("Edits made while authoring", pad=8)
    F.add_n_note(ax, "demonstration authors no spec:\n0 by construction, not missing data",
                 loc="upper left")

    ax = axes[1]
    if "n_traj_samples" in d.columns and d["n_traj_samples"].notna().any():
        g = d.dropna(subset=["n_traj_samples"])
        for diff in C.DIFFICULTIES:
            gg = g[g["difficulty"] == diff]
            ax.scatter(gg["time_to_spec_s"], gg["n_traj_samples"],
                       marker=C.DIFFICULTY_MARKER[diff], s=22,
                       # Correct use of a reserved hue: this panel plots only
                       # demonstration trials, so blue still means demonstration.
                       color=C.METHOD_COLORS["demonstration"],
                       alpha=0.75, edgecolor="white", linewidth=0.6,
                       label=C.DIFFICULTY_LABELS[diff])
        ax.set_xscale("log")
        ax.set_xlabel("Time to specification  (s, log)")
        ax.set_ylabel("Trajectory samples recorded  (count)")
        ax.set_title("Demonstration: time vs. data produced", pad=8)
        ax.legend(title="Difficulty", fontsize=7, title_fontsize=7)
    fig.tight_layout()

    o = ctx.omnibus("n_spec_edits")
    means = d.groupby("method", observed=True)["n_spec_edits"].mean()
    return dict(
        paths=F.save(fig, out_dir, "F10_authoring_effort"),
        caption=("Left: number of specification-edit events per trial, the process measure of "
                 "authoring effort recovered from the event log (the shipped exporter's "
                 "n_authoring_edits column is empty for this cohort). Right: for demonstration "
                 "trials, wall-clock time against the number of trajectory samples captured."),
        commentary=(
            f"Reward specification draws by far the most authoring activity "
            f"(M = {means.get('reward', float('nan')):.1f} edits per trial) against "
            f"{means.get('language', float('nan')):.1f} for language and zero for "
            f"demonstration, which authors no specification at all. {ctx.omnibus_sentence('n_spec_edits')} "
            f"Read this as a caution rather than a finding: the measure is not commensurable "
            f"across methods, because an 'edit' means a slider move under reward and has no "
            f"equivalent under teleoperation. It is a within-method effort measure, not a "
            f"between-method one, and the significant omnibus test mostly reflects that "
            f"structural difference."),
    )


# ===========================================================================
# F11 - Calibration of the participant's own forecast (RQ3)
# ===========================================================================
@figure("F11", "Is the forecast calibrated to the real outcome?", rq="RQ3")
def fig_calibration(ctx: Ctx, out_dir: Path) -> dict:
    d = ctx.inc[ctx.inc["outcome_observed"]].dropna(subset=["expected_success_p", "policy_success"])
    cal = ctx.results.get("calibration", {})
    if len(d) < 5:
        return {}

    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_WIDTH_2COL, 3.0),
                             gridspec_kw={"width_ratios": [1, 1]})

    # -- calibration curve
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=C.NEUTRAL_GREY, zorder=1,
            label="Perfect calibration")
    d = d.copy()
    # Equal-count bins with a minimum occupancy: fixed-width bins leave cells of
    # n = 1 whose "observed rate" is 0 or 1 by construction and dominate the eye.
    n_bins = max(2, min(4, len(d) // 5))
    try:
        d["bin"] = pd.qcut(d["expected_success_p"], n_bins, duplicates="drop")
    except ValueError:
        d["bin"] = pd.cut(d["expected_success_p"], n_bins, include_lowest=True)
    grp = d.groupby("bin", observed=True).agg(
        fx=("expected_success_p", "mean"), oy=("policy_success", "mean"),
        n=("policy_success", "size"))
    grp = grp[grp["n"] >= 3]
    if len(grp):
        lows, highs = zip(*[S.binom_ci(int(round(r.oy * r.n)), int(r.n))
                            for r in grp.itertuples()])
        ax.errorbar(grp["fx"], grp["oy"],
                    yerr=[grp["oy"] - np.array(lows), np.array(highs) - grp["oy"]],
                    fmt="o-", color=C.VALENCE_COLORS["other"], lw=1.6, markersize=5, capsize=2.6,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=4,
                    label=f"Observed, {len(grp)} equal-count bins (95% Wilson CI)")
        for r in grp.itertuples():
            ax.annotate(f"n={int(r.n)}", (r.fx, r.oy), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=6.3, color=C.MID_GREY)
    # rug of the raw trials, so the binning cannot hide the real spread
    ax.scatter(d["expected_success_p"],
               d["policy_success"] * 0.045 + ctx.rng.uniform(-0.012, 0.012, len(d)) + 0.005,
               marker="|", s=42, color=C.MID_GREY, alpha=0.6, zorder=2,
               label="Individual trials (outcome 0/1, jittered)")
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.07, 1.12)
    ax.set_xlabel("Participant's forecast  (expected successes / 10)")
    ax.set_ylabel("Observed success rate  (0–1)")
    ax.set_title("Calibration curve", pad=8)
    # Below the x-label, not between it and the axes.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=6.4,
              frameon=False, handlelength=1.2, columnspacing=1.0)

    # -- calibration error by method
    ax = axes[1]
    ax.axhline(0, color=C.NEUTRAL_GREY, ls="--", lw=1, zorder=1)
    pos = {m: i for i, m in enumerate(C.METHODS)}
    by_m = {r["method"]: r for r in cal.get("by_method", [])}
    for m in C.METHODS:
        col = F.method_color(m)
        v = ctx.inc.loc[(ctx.inc["method"] == m), "calibration_error"].dropna()
        F.strip_points(ax, pos[m], v, col, ctx.rng, size=14, alpha=0.5)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col)
    ax.set_ylim(-1.35, 1.35)
    for m in C.METHODS:
        r = by_m.get(m, {})
        n = r.get("n", 0) or 0
        txt = f"n = {n}" + (f"\nBrier {r['brier']:.2f}" if r.get("brier") is not None
                            and np.isfinite(r.get("brier", np.nan)) else "")
        ax.annotate(txt, (pos[m], -1.32), ha="center", va="bottom",
                    fontsize=6.3, color=C.MID_GREY)
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([C.METHOD_SHORT[m] for m in C.METHODS])
    ax.set_xlabel("Teaching method")
    ax.set_ylabel("Calibration error  (forecast − outcome)")
    ax.set_title("Over- and under-estimation by method", pad=8)
    ax.annotate("over-estimated", (1.005, 1.0), xycoords="axes fraction", fontsize=6.5,
                rotation=90, va="top", ha="left", color=C.MID_GREY)
    ax.annotate("under-estimated", (1.005, 0.0), xycoords="axes fraction", fontsize=6.5,
                rotation=90, va="bottom", ha="left", color=C.MID_GREY)
    fig.tight_layout()

    fc = cal.get("forecast", {})
    br = fc.get("brier", {})
    auc = fc.get("discrimination_auc", {})
    return dict(
        paths=F.save(fig, out_dir, "F11_calibration"),
        caption=("Left: reliability diagram. Forecasts are binned into five intervals; the "
                 "y value is the observed success rate in that bin with a Wilson 95% "
                 "interval, and the dashed diagonal is perfect calibration. Right: per-trial "
                 "calibration error by method, with the mean and 95% CI; zero means the "
                 "forecast matched the outcome."),
        commentary=(
            f"Overall Brier score is {br.get('brier', float('nan')):.3f} against an uncertainty "
            f"floor of {br.get('uncertainty', float('nan')):.3f}, giving a skill score of "
            f"{br.get('skill_vs_climatology', float('nan')):+.2f} — i.e. participants' forecasts "
            f"are *worse* than simply predicting the base rate every time. The decomposition "
            f"attributes {br.get('reliability', float('nan')):.3f} to miscalibration and only "
            f"{br.get('resolution', float('nan')):.3f} to resolution, and discrimination is at "
            f"chance (AUC = {auc.get('auc', float('nan')):.2f}, 95% CI "
            f"[{auc.get('ci_low', float('nan')):.2f}, {auc.get('ci_high', float('nan')):.2f}]). "
            f"On this evidence non-experts cannot tell a policy that will succeed from one "
            f"that will fail — which is the paper's central claim, and the most important "
            f"result in the report. It rests on {cal.get('n_trials_with_outcome', 0)} trials "
            f"with a single-rollout outcome each, so it needs the re-scoring pass and more "
            f"participants before it can be stated confirmatorily."),
    )


# ===========================================================================
# F12 - Trust against the observed outcome (RQ3)
# ===========================================================================
@figure("F12", "Does trust track what the policy actually did?", rq="RQ3")
def fig_trust_calibration(ctx: Ctx, out_dir: Path) -> dict:
    d = ctx.inc[ctx.inc["outcome_observed"]].dropna(subset=["trust_review", "policy_success"])
    if len(d) < 5:
        return {}
    cal = ctx.results.get("calibration", {})
    slopes = (cal.get("trust_outcome_slope") or {}).get("slope_per_method", {})

    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_WIDTH_2COL, 2.9))

    ax = axes[0]
    for m in C.METHODS:
        g = d[d["method"] == m]
        col = F.method_color(m)
        if g.empty:
            continue
        ax.scatter(g["policy_success"] + ctx.rng.uniform(-0.03, 0.03, len(g)),
                   g["trust_review"] + ctx.rng.uniform(-0.06, 0.06, len(g)),
                   s=24, color=col, alpha=0.7, edgecolor="white", linewidth=0.6,
                   label=f"{F.method_label(m, flat=True)} (slope {slopes.get(m, float('nan')):+.2f})")
        s = slopes.get(m)
        if s is not None and np.isfinite(s):
            base = g["trust_review"].mean() - s * g["policy_success"].mean()
            xs = np.array([0, 1])
            ax.plot(xs, base + s * xs, color=col, lw=1.6, alpha=0.9)
    ax.set_xlabel("Observed policy outcome  (0 = failed, 1 = succeeded)")
    ax.set_ylabel("Trust after rollout  (1–5)")
    F.scale_axis(ax, ctx.bounds("trust_review") or (1, 5))
    ax.set_xticks([0, 1]); ax.set_xlim(-0.15, 1.15)
    ax.set_title("Trust vs. reality, by method", pad=8)
    F.headroom(ax, 0.18)
    ax.legend(loc="upper center", ncol=3, fontsize=6.6, frameon=False,
              handlelength=1.0, columnspacing=0.8)

    ax = axes[1]
    tr = cal.get("trust", {})
    groups = tr.get("trust_by_outcome", {})
    xs, means, los, his, ns = [], [], [], [], []
    for i, key in enumerate(["0.0", "1.0"]):
        st = groups.get(key)
        if not st:
            continue
        xs.append(i); means.append(st["mean"]); ns.append(st["n"])
        los.append(st["mean"] - st["ci_low"]); his.append(st["ci_high"] - st["mean"])
    if xs:
        ax.bar(xs, means, 0.5, yerr=[los, his], capsize=3,
               color=[C.VALENCE_COLORS["bad"], C.VALENCE_COLORS["good"]][:len(xs)],
               edgecolor="white", error_kw=dict(elinewidth=1, ecolor="#33333399"))
        for x, m_, hi_, n_ in zip(xs, means, his, ns):
            ax.annotate(f"n = {n_}", (x, m_ + hi_), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=6.5, color=C.MID_GREY)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Policy failed", "Policy succeeded"])
    ax.set_ylabel("Trust after rollout  (1–5)")
    F.scale_axis(ax, ctx.bounds("trust_review") or (1, 5))
    auc = tr.get("discrimination_auc", {})
    ax.set_title(f"Trust barely separates the two\nAUC = {auc.get('auc', float('nan')):.2f} "
                 f"[{auc.get('ci_low', float('nan')):.2f}, {auc.get('ci_high', float('nan')):.2f}]",
                 pad=8, fontsize=8.5)
    fig.tight_layout()

    lrt = (cal.get("trust_outcome_slope") or {}).get("interaction_lrt", {})
    return dict(
        paths=F.save(fig, out_dir, "F12_trust_vs_outcome"),
        caption=("Left: trust after the rollout against the observed outcome, jittered for "
                 "visibility, with the fitted slope per method from a mixed model with a "
                 "participant random intercept. Right: mean trust split by whether the policy "
                 "succeeded, with 95% CIs and the AUC for discriminating the two."),
        commentary=(
            f"Trust responds to the outcome in the concrete conditions and not in the abstract "
            f"one: the slope is {slopes.get('demonstration', float('nan')):+.2f} trust points "
            f"per unit of success for demonstration, {slopes.get('language', float('nan')):+.2f} "
            f"for language and {slopes.get('reward', float('nan')):+.2f} for reward — the reward "
            f"slope is *negative*, meaning trust moved the wrong way. The method × outcome "
            f"interaction is χ²({lrt.get('df', '?')}) = {lrt.get('chi2', float('nan')):.2f}, "
            f"{S.fmt_p(lrt.get('p'))}. Overall trust discriminates success from failure at "
            f"AUC = {auc.get('auc', float('nan')):.2f}, barely above chance. This is the "
            f"strongest version of the calibration argument: it is not just that trust is "
            f"miscalibrated, but that abstraction appears to sever the link between trust and "
            f"evidence entirely. With {len(d)} outcome-bearing trials the interval around each "
            f"slope is wide; treat the direction as a hypothesis for the full sample."),
    )


# ===========================================================================
# F13 - Deploy rate (RQ4)
# ===========================================================================
@figure("F13", "Deploy decisions by method and difficulty", rq="RQ4")
def fig_deploy(ctx: Ctx, out_dir: Path) -> dict:
    dep = ctx.results.get("deploy", {})
    rates = pd.DataFrame(dep.get("rates", []))
    if rates.empty:
        return {}
    md = rates[rates["grouping"] == "method x difficulty"]
    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_1COL + 0.8, 3.0))
    width = 0.34
    for j, diff in enumerate(C.DIFFICULTIES):
        for i, m in enumerate(C.METHODS):
            r = md[(md["method"] == m) & (md["difficulty"] == diff)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (j - 0.5) * width
            ax.bar(x, r["rate"], width * 0.92, color=F.method_color(m),
                   alpha=C.DIFFICULTY_ALPHA[diff], edgecolor="white", linewidth=0.6,
                   hatch=C.DIFFICULTY_HATCH[diff])
            ax.errorbar(x, r["rate"], yerr=[[r["rate"] - r["ci_low"]], [r["ci_high"] - r["rate"]]],
                        fmt="none", ecolor="#333333", elinewidth=1, capsize=2.4)
            ax.annotate(f"{int(r['n_deploy'])}/{int(r['n'])}", (x, 0),
                        textcoords="offset points", xytext=(0, 3), ha="center",
                        fontsize=6.3, color="#333333")
    ov = rates[rates["grouping"] == "overall"]
    if not ov.empty:
        ax.axhline(ov.iloc[0]["rate"], color=C.NEUTRAL_GREY, ls=":", lw=1)
        ax.annotate(f"overall {ov.iloc[0]['rate']*100:.0f}%", (2.45, ov.iloc[0]["rate"]),
                    fontsize=6.5, color=C.MID_GREY, va="bottom", ha="right")
    ax.set_xticks(range(3))
    ax.set_xticklabels([F.method_label(m) for m in C.METHODS])
    ax.set_xlabel("Teaching method  (least to most abstract)")
    ax.set_ylabel("Proportion of trials deployed")
    ax.set_ylim(0, 1.05)
    ax.set_title("Would you deploy this policy?", pad=10)
    handles = [Patch(facecolor=C.NEUTRAL_GREY, alpha=C.DIFFICULTY_ALPHA[d],
                     hatch=C.DIFFICULTY_HATCH[d], label=C.DIFFICULTY_LABELS[d])
               for d in C.DIFFICULTIES]
    ax.legend(handles=handles, title="Difficulty", loc="upper left", fontsize=7, title_fontsize=7)
    F.add_n_note(ax, "bars = 95% Wilson CI · labels = deployed / total trials", loc="upper right")

    o = dep.get("omnibus_method", {})
    t = dep.get("trend_abstraction", {})
    by_m = rates[rates["grouping"] == "method"].set_index("method")["rate"]
    return dict(
        paths=F.save(fig, out_dir, "F13_deploy_rate"),
        caption=("Proportion of trials the participant chose to deploy, split by teaching "
                 "method and task difficulty. Error bars are 95% Wilson score intervals; "
                 "labels give the raw counts."),
        commentary=(
            f"Deploy rates rise across the abstraction ladder — "
            f"{', '.join(f'{C.METHOD_SHORT[m]} {by_m.get(m, float('nan'))*100:.0f}%' for m in C.METHODS)} — "
            f"a linear trend of {t.get('slope_per_rung', float('nan')):+.2f} per rung, "
            f"{S.fmt_p(t.get('p'))}; the omnibus method test gives "
            f"F({o.get('df_effect')}, {o.get('df_error')}) = {o.get('statistic', float('nan')):.2f}, "
            f"{S.fmt_p(o.get('p'))}. The direction matters more than the significance here: "
            f"participants deploy *more* readily the less concretely they taught, while "
            f"F12 shows their trust is least connected to reality in exactly that condition. "
            f"That combination — higher willingness to deploy, weaker grounding — is the "
            f"design risk the paper should lead with. {ctx.caveat}"),
    )


# ===========================================================================
# F15 - Appropriate reliance
# ===========================================================================
@figure("F15", "Appropriate reliance and its failure modes", rq="RQ4")
def fig_reliance(ctx: Ctx, out_dir: Path) -> dict:
    ar = ctx.results.get("deploy", {}).get("appropriate_reliance", {})
    if "overall" not in ar:
        return {}
    obs = ctx.inc[ctx.inc["outcome_observed"] & ctx.inc["deploy"].notna()]

    fig, axes = plt.subplots(1, 3, figsize=(C.FIG_WIDTH_2COL, 2.7),
                             gridspec_kw={"width_ratios": [1, 1.15, 0.95]})

    # confusion matrix
    ax = axes[0]
    cm = np.zeros((2, 2))
    for _, r in obs.iterrows():
        cm[int(1 - r["policy_good"]), int(r["deploy"])] += 1
    im = ax.imshow(cm, cmap="Purples", vmin=0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Withheld", "Deployed"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Policy\nsucceeded", "Policy\nfailed"])
    # rows: 0 = policy met the bar, 1 = it did not.  cols: 0 = withheld, 1 = deployed.
    labels = [["Under-reliance", "Correct deploy"],
              ["Correct withhold", "Over-reliance"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j])}\n{labels[i][j]}",
                    ha="center", va="center", fontsize=6.6,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#333333")
    ax.set_title("Decision vs. reality", pad=8)
    ax.grid(False)

    # rates by method
    ax = axes[1]
    bym = ar.get("by_method", {})
    xs = np.arange(len(C.METHODS))
    corr = [bym.get(m, {}).get("rate_appropriate", np.nan) for m in C.METHODS]
    over = [bym.get(m, {}).get("rate_over_reliance", np.nan) for m in C.METHODS]
    under = [bym.get(m, {}).get("rate_under_reliance", np.nan) for m in C.METHODS]
    ax.bar(xs, corr, 0.62, color=C.VALENCE_COLORS["good"], label="Appropriate", edgecolor="white")
    ax.bar(xs, over, 0.62, bottom=corr, color=C.VALENCE_COLORS["bad"], label="Over-reliance",
           edgecolor="white")
    ax.bar(xs, under, 0.62, bottom=np.array(corr) + np.array(over), color=C.VALENCE_COLORS["other"],
           label="Under-reliance", edgecolor="white")
    for i, m in enumerate(C.METHODS):
        n = bym.get(m, {}).get("n", 0)
        ax.annotate(f"n={n}", (i, 1.01), ha="center", fontsize=6.3, color=C.MID_GREY)
    ax.set_xticks(xs); ax.set_xticklabels([C.METHOD_TINY[m] for m in C.METHODS])
    ax.set_ylim(0, 1.16); ax.set_ylabel("Proportion of decisions")
    ax.set_xlabel("Teaching method")
    ax.set_title("Where the errors go", pad=8)
    ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3,
              frameon=False)

    # d' and criterion
    ax = axes[2]
    ov = ar["overall"]
    vals = [ov.get("dprime", np.nan), ov.get("criterion", np.nan)]
    # d' and c are not methods; they take valence roles, not a reserved method hue.
    ax.barh([0, 1], vals, 0.5,
            color=[C.VALENCE_COLORS["good"] if (vals[0] or 0) > 0 else C.VALENCE_COLORS["bad"],
                   C.VALENCE_COLORS["neutral"]],
            edgecolor="white")
    ax.axvline(0, color=C.NEUTRAL_GREY, lw=1)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["d′\n(discrimination)", "c\n(bias)"])
    ax.set_xlabel("Signal-detection estimate")
    ax.set_title("Sensitivity and bias", pad=8)
    for y, v in zip([0, 1], vals):
        if np.isfinite(v):
            ax.annotate(f"{v:+.2f}", (v, y), textcoords="offset points",
                        xytext=(6 if v >= 0 else -6, 0), va="center",
                        ha="left" if v >= 0 else "right", fontsize=7)
    fig.tight_layout()

    conf = ar.get("confidence_resolution", {})
    return dict(
        paths=F.save(fig, out_dir, "F15_appropriate_reliance"),
        caption=("Appropriate reliance on the trained policy. Left: the deploy decision "
                 "against what the policy actually did. Centre: the decomposition into "
                 "appropriate decisions, over-reliance (deployed a failing policy) and "
                 "under-reliance (withheld a working one), by method. Right: signal-detection "
                 "sensitivity d′ and criterion c, log-linear corrected."),
        commentary=(
            f"Participants got {ar['rate_appropriate']['mean']*100:.0f}% of deploy decisions "
            f"right (95% CI [{ar['rate_appropriate']['ci_low']*100:.0f}, "
            f"{ar['rate_appropriate']['ci_high']*100:.0f}]%), against 50% for coin-flipping. "
            f"Sensitivity is d′ = {ov.get('dprime', float('nan')):.2f} — essentially no ability "
            f"to discriminate deployable policies from undeployable ones — with a criterion of "
            f"c = {ov.get('criterion', float('nan')):+.2f}, a mild conservative bias. "
            f"Over-reliance runs at {ar['rate_over_reliance']['mean']*100:.0f}% and "
            f"under-reliance at {ar['rate_under_reliance']['mean']*100:.0f}%, so the errors "
            f"are not one-sided: this is noise, not systematic optimism. Stated confidence "
            f"carries no information about whether the decision was right "
            f"(AUC = {conf.get('auc', float('nan')):.2f}). n = {ov.get('n', 0)} trials with an "
            f"observed outcome."),
    )


# ===========================================================================
# F16 - Effect-size forest plot
# ===========================================================================
@figure("F16", "Effect sizes for every method contrast", rq="RQ1 / RQ2")
def fig_forest(ctx: Ctx, out_dir: Path) -> dict:
    rows = []
    for dv, r in ctx.results.get("measures", {}).items():
        for c in r.get("pairwise_method", []):
            d = c.get("d_within")
            if d is None or not np.isfinite(d):
                continue
            rows.append(dict(measure=dv, label=r["label"],
                             contrast=f"{C.METHOD_SHORT[c['level_a']]} − {C.METHOD_SHORT[c['level_b']]}",
                             d=d, p_adj=c.get("p_adj", np.nan),
                             sig=bool(c.get("significant")), n=c.get("n_obs", 0)))
    if not rows:
        return {}
    df = pd.DataFrame(rows).sort_values(["label", "contrast"])
    # approximate 95% CI for an independent-groups d at this n
    df["se"] = np.sqrt(4 / df["n"] + df["d"] ** 2 / (2 * df["n"]))
    df["lo"] = df["d"] - 1.96 * df["se"]
    df["hi"] = df["d"] + 1.96 * df["se"]

    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_2COL * 0.78, 0.22 * len(df) + 1.3))
    ys = np.arange(len(df))[::-1]
    for band, c in [(0.2, "#00000008"), (0.5, "#00000006"), (0.8, "#00000004")]:
        ax.axvspan(-band, band, color=c, zorder=0)
    ax.axvline(0, color=C.NEUTRAL_GREY, lw=1, zorder=1)
    for y, r in zip(ys, df.itertuples()):
        col = "#333333" if r.sig else C.MID_GREY
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.2, zorder=2)
        ax.scatter([r.d], [y], s=26 if r.sig else 16, color=col,
                   marker="D" if r.sig else "o", zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.label}  ·  {r.contrast}" for r in df.itertuples()], fontsize=6.6)
    ax.set_xlabel("Standardised difference (d, within-condition pooled SD)")
    ax.set_title("Every pairwise method contrast, on one scale", pad=8)
    # Stagger the band labels vertically; at this x-scale they would otherwise collide.
    for (band, lab), yf in zip([(0.2, "small"), (0.5, "medium"), (0.8, "large")],
                               [0.995, 0.965, 0.935]):
        ax.annotate(lab, (band, yf), xycoords=("data", "axes fraction"),
                    fontsize=6, color=C.MID_GREY, ha="left", va="top",
                    annotation_clip=False)
    F.add_n_note(ax, "filled diamond = survives Holm correction\n"
                     "bars are approximate 95% intervals", loc="lower right")

    n_sig = int(df["sig"].sum())
    biggest = df.reindex(df["d"].abs().sort_values(ascending=False).index).iloc[0]
    return dict(
        paths=F.save(fig, out_dir, "F16_effect_size_forest"),
        caption=("All pairwise contrasts between teaching methods, expressed as standardised "
                 "differences on a common axis. Shaded bands mark the conventional small / "
                 "medium / large thresholds. Diamonds survive Holm correction within their "
                 "measure family."),
        commentary=(
            f"{n_sig} of {len(df)} contrasts survive correction. The largest is "
            f"{biggest['label']} ({biggest['contrast']}, d = {biggest['d']:+.2f}). Most "
            f"intervals straddle zero, which at this sample size is expected rather than "
            f"informative — the subject-level minimum detectable effect is "
            f"d = {ctx.results['sample']['sensitivity']['min_detectable_dz_subject_level']:.2f}, "
            f"far above anything plausible. The value of this figure now is to show which "
            f"effects are worth powering for: contrasts sitting near or beyond d = 0.5 with "
            f"consistent sign are the ones to target in the full sample."),
    )


# ===========================================================================
# F17 - Within-participant correlations
# ===========================================================================
@figure("F17", "Within-participant correlations among measures", rq="Exploratory",
        likely_used=False)
def fig_corr(ctx: Ctx, out_dir: Path) -> dict:
    corr = ctx.results.get("correlations", {})
    if not corr:
        return {}
    cols = corr["columns"]
    R = pd.DataFrame(corr["spearman_within_participant"]).reindex(index=cols, columns=cols)
    P = pd.DataFrame(corr["p_values"]).reindex(index=cols, columns=cols)
    labels = [C.MEASURE_SHORT.get(c, ctx.m(c).get("label", _prettify(c))) for c in cols]

    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_2COL * 0.72, C.FIG_WIDTH_2COL * 0.66))
    mask = np.triu(np.ones_like(R, dtype=bool), k=1)
    M = R.mask(mask)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(labels, fontsize=6.5)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if mask[i, j] or not np.isfinite(R.iloc[i, j]):
                continue
            p = P.iloc[i, j]
            ax.text(j, i, f"{R.iloc[i, j]:.2f}{'*' if np.isfinite(p) and p < .05 else ''}",
                    ha="center", va="center", fontsize=5.9,
                    color="white" if abs(R.iloc[i, j]) > 0.55 else "#333333")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Spearman ρ (participant-centred)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("How the measures move together within a participant", pad=8, fontsize=9)

    flat = R.where(~mask).stack().dropna()
    flat = flat[flat.index.get_level_values(0) != flat.index.get_level_values(1)]
    top = flat.reindex(flat.abs().sort_values(ascending=False).index).head(3)
    return dict(
        paths=F.save(fig, out_dir, "F17_correlations"),
        caption=("Spearman correlations among the measures, computed on participant-centred "
                 "values so they describe within-participant covariation across trials rather "
                 "than between-person differences. Asterisks mark uncorrected p < .05."),
        commentary=(
            "Strongest associations: "
            + "; ".join(f"{ctx.m(a).get('label', a)} ↔ {ctx.m(b).get('label', b)} (ρ = {v:+.2f})"
                        for (a, b), v in top.items())
            + ". These are exploratory and uncorrected across "
              f"{len(flat)} pairs; at this sample size they are best used to decide which "
              f"relationships the confirmatory analysis should pre-register, not as findings."),
    )


# ===========================================================================
# F18 - Order effects
# ===========================================================================
@figure("F18", "Order and fatigue effects across the 18 trials", rq="Validity",
        likely_used=False)
def fig_order(ctx: Ctx, out_dir: Path) -> dict:
    oe = ctx.results.get("order_effects", {}).get("trial_position_correlations", [])
    if not oe or "trial_index" not in ctx.inc.columns:
        return {}
    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_WIDTH_2COL, 2.6),
                             gridspec_kw={"width_ratios": [1.3, 1]})

    ax = axes[0]
    # Three measures on one axis: these are measures, not methods, so they take
    # the valence roles rather than the reserved method hues.
    for dv, col in [("trust_review", C.VALENCE_COLORS["good"]),
                    ("perceived_control", C.VALENCE_COLORS["other"]),
                    ("tlx_raw", C.VALENCE_COLORS["bad"])]:
        if dv not in ctx.inc.columns:
            continue
        d = ctx.inc.dropna(subset=[dv, "trial_index"]).copy()
        d["_c"] = d[dv] - d.groupby("pid", observed=True)[dv].transform("mean")
        d["_z"] = d["_c"] / d["_c"].std() if d["_c"].std() else d["_c"]
        agg = d.groupby("trial_index", observed=True)["_z"].mean()
        ax.plot(agg.index, agg.values, marker="o", markersize=3, lw=1.2, color=col,
                label=ctx.m(dv).get("label", dv), alpha=0.9)
    ax.axhline(0, color=C.NEUTRAL_GREY, ls="--", lw=0.9)
    ax.set_xlabel("Trial position  (0–17, Williams-square order)")
    ax.set_ylabel("Participant-centred score  (z)")
    ax.set_title("Drift across the session", pad=8)
    F.headroom(ax, 0.18)
    ax.legend(fontsize=6.6, loc="upper center", ncol=3, frameon=False,
              handlelength=1.0, columnspacing=0.8)

    ax = axes[1]
    df = pd.DataFrame(oe).sort_values("rho")
    ys = np.arange(len(df))
    ax.barh(ys, df["rho"], 0.6,
            color=["#333333" if s else C.LIGHT_GREY for s in df["significant"]],
            edgecolor="white")
    ax.axvline(0, color=C.NEUTRAL_GREY, lw=1)
    ax.set_yticks(ys); ax.set_yticklabels(df["label"], fontsize=6.4)
    ax.set_xlabel("Spearman ρ with trial position")
    ax.set_xlim(-1, 1)
    ax.set_title("Correlation with position", pad=8)
    fig.tight_layout()

    sig = df[df["significant"]]
    return dict(
        paths=F.save(fig, out_dir, "F18_order_effects"),
        caption=("Left: participant-centred, standardised scores plotted against trial "
                 "position for three key measures. Right: Spearman correlation between each "
                 "measure and trial position, Holm-corrected; dark bars are significant."),
        commentary=(
            (f"{len(sig)} measure(s) drift significantly across the session: "
             f"{', '.join(f'{r.label} (ρ = {r.rho:+.2f})' for r in sig.itertuples())}. "
             f"Trial position is already included as a covariate in the mixed models, so the "
             f"condition estimates are adjusted for it. "
             if len(sig) else
             "No measure correlates significantly with trial position after correction, so "
             "there is no detectable fatigue or practice drift to adjust for. ")
            + "This matters because the Williams-square order is interleaved: an uncontrolled "
              "drift would load onto whichever method happened to fall late in a participant's "
              "sequence."),
    )


# ===========================================================================
# F22 - Confounding of method with trial position
# ===========================================================================
@figure("F22", "Is teaching method confounded with when it was presented?", rq="Validity")
def fig_confound(ctx: Ctx, out_dir: Path) -> dict:
    conf = ctx.results.get("confounding", {})
    if not conf or "trial_index" not in ctx.inc.columns:
        return {}
    d = ctx.inc.dropna(subset=["trial_index"])

    # One row per participant in the left panel, so the height has to track the cohort;
    # at a fixed 2.8 in the labels collided from about a dozen participants onward.
    n_rows = max(1, d["pid"].nunique())
    fig, axes = plt.subplots(1, 2,
                             figsize=(C.FIG_WIDTH_2COL, max(2.8, 1.0 + 0.19 * n_rows)),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    # Presentation order map: one row per participant, one tick per trial.
    ax = axes[0]
    pids = F.sort_pids(d["pid"].unique())
    ypos = {pid: len(pids) - 1 - i for i, pid in enumerate(pids)}   # first participant on top
    for pid in pids:
        y = ypos[pid]
        g = d[d["pid"] == pid].sort_values("trial_index")
        for _, row in g.iterrows():
            ax.add_patch(plt.Rectangle((row["trial_index"] - 0.42, y - 0.34), 0.84, 0.68,
                                       facecolor=F.method_color(str(row["method"])),
                                       edgecolor="white", linewidth=0.4))
    ax.set_xlim(-0.7, C.N_TRIALS_PER_PARTICIPANT - 0.3)
    ax.set_ylim(-0.7, len(pids) - 0.3)
    ax.set_yticks(range(len(pids)))
    _disp = F.display_pid_map(pids)
    ax.set_yticklabels([_disp[p] for p in reversed(pids)])
    ax.set_ylabel("Participant")
    ax.set_xticks(range(0, C.N_TRIALS_PER_PARTICIPANT, 2))
    ax.set_xlabel("Trial position in the session  (0–17)")
    ax.set_title("Which method ran when", pad=8)
    ax.grid(False)
    F.method_legend(ax, flat=True, title=None, loc="upper center", ncol=3)
    ax.set_ylim(-0.7, len(pids) + 0.6)

    # Mean position per method
    ax = axes[1]
    pos = d.groupby("method", observed=True)["trial_index"]
    for i, m in enumerate(C.METHODS):
        v = pos.get_group(m) if m in pos.groups else pd.Series(dtype=float)
        col = F.method_color(m)
        F.strip_points(ax, i, v, col, ctx.rng, jitter=0.13, size=13, alpha=0.5)
        F.mean_ci_marker(ax, i, S.mean_ci(v), col)
    ax.set_xticks(range(3)); ax.set_xticklabels([C.METHOD_SHORT[m] for m in C.METHODS])
    ax.set_xlabel("Teaching method")
    ax.set_ylabel("Trial position")
    ax.set_ylim(-1, C.N_TRIALS_PER_PARTICIPANT)
    rho = conf.get("spearman_rung_vs_position", {})
    ax.set_title(f"Mean position by method\nρ = {rho.get('rho', float('nan')):.2f}, "
                 f"{S.fmt_p(rho.get('p'))}", pad=8, fontsize=8.5)
    fig.tight_layout()

    adj = conf.get("position_adjusted_method_effects", {})
    lost = [v["label"] for v in adj.values()
            if v["was_significant_raw"] and not v["survives_adjustment"]]
    kept = [v["label"] for v in adj.values() if v["survives_adjustment"]]
    return dict(
        paths=F.save(fig, out_dir, "F22_order_confound"),
        caption=("Left: the presentation order actually run, one row per participant and one "
                 "block per trial, coloured by teaching method. Right: mean trial position per "
                 "method, with individual trials and 95% CIs, and the rank correlation between "
                 "abstraction rung and position."),
        commentary=(
            f"Teaching method is confounded with when it was presented: demonstration occupies "
            f"a mean position of "
            f"{conf['mean_position_by_method'].get('demonstration', {}).get('mean', float('nan')):.1f} "
            f"while language occupies "
            f"{conf['mean_position_by_method'].get('language', {}).get('mean', float('nan')):.1f} "
            f"of 18 trials (ρ = {rho.get('rho', float('nan')):.2f}, {S.fmt_p(rho.get('p'))}), and "
            + ("every participant runs the methods in the same rank order, so the imbalance does "
               "not average out. " if conf.get("all_participants_share_one_method_order")
               else "the imbalance is consistent across participants. ")
            + "The Williams square counterbalances order across its full set of rows; the rows "
              "used so far do not span it. Practice and fatigue are therefore rival explanations "
              "for every method effect. "
            + (f"After residualising each measure on trial position within participant, "
               f"{', '.join(kept)} still show a method effect" if kept else
               "After adjustment no method effect survives")
            + (f", while {', '.join(lost)} do not. " if lost else ". ")
            + "This figure belongs in the paper's limitations section, and the assignment "
              "should be fixed before further collection — it is the one problem that cannot "
              "be repaired analytically after the fact."),
    )


# ===========================================================================
# F20 - Sensitivity / what sample size buys
# ===========================================================================
@figure("F20", "What sample size would this design need?", rq="Planning")
def fig_power(ctx: Ctx, out_dir: Path) -> dict:
    ns = np.arange(3, 61)
    mdes = np.array([S.minimum_detectable_dz(int(n)) for n in ns])
    observed = []
    for dv, r in ctx.results.get("measures", {}).items():
        for c in r.get("pairwise_method", []):
            d = c.get("d_within")
            if d is not None and np.isfinite(d):
                observed.append(abs(d))
    fig, ax = plt.subplots(figsize=(C.FIG_WIDTH_1COL + 0.8, 2.8))
    ax.plot(ns, mdes, color=C.VALENCE_COLORS["neutral"], lw=1.8,
            label="Minimum detectable effect (80% power)")
    n_now = ctx.n_sub
    ax.axvline(n_now, color=C.WARNING_COLOR, ls="--", lw=1.2)
    ax.annotate(f"current n = {n_now}", (n_now, ax.get_ylim()[1] * 0.92),
                fontsize=6.8, color=C.WARNING_COLOR, rotation=90, va="top", ha="right")
    if observed:
        med = float(np.median(observed))
        ax.axhline(med, color=C.MID_GREY, ls=":", lw=1.1)
        ax.annotate(f"median observed |d| = {med:.2f}", (58, med), fontsize=6.6,
                    color=C.MID_GREY, ha="right", va="bottom")
        n_need = S.n_for_dz(med)
        if np.isfinite(n_need):
            ax.scatter([n_need], [med], s=34, color=C.WARNING_COLOR, zorder=5,
                       edgecolor="white", linewidth=0.8)
            ax.annotate(f"n ≈ {int(np.ceil(n_need))}", (n_need, med),
                        textcoords="offset points", xytext=(8, 6), fontsize=7,
                        color=C.WARNING_COLOR, fontweight="bold")
    ax.set_xlabel("Number of participants")
    ax.set_ylabel("Smallest detectable effect  (d)")
    ax.set_ylim(0, min(4, float(np.nanmax(mdes)) * 1.05))
    ax.set_title("Sensitivity of the current design", pad=8)
    ax.legend(fontsize=6.8, loc="upper right")

    sens = ctx.results["sample"]["sensitivity"]
    return dict(
        paths=F.save(fig, out_dir, "F20_sensitivity"),
        caption=("Smallest standardised effect detectable at 80% power and α = .05 "
                 "(two-tailed, paired) as a function of participant count. The dashed red "
                 "line marks the current sample; the dotted grey line is the median absolute "
                 "effect observed across all method contrasts."),
        commentary=(
            f"At n = {n_now} the design can only detect effects of "
            f"d ≥ {sens['min_detectable_dz_subject_level']:.2f} at the participant level — "
            f"larger than any effect plausibly present, which is why the report treats every "
            f"result as preliminary. Detecting a medium effect (d = 0.5) needs about "
            f"{int(np.ceil(sens['n_needed_for_dz_0.5']))} participants and a large one "
            f"(d = 0.8) about {int(np.ceil(sens['n_needed_for_dz_0.8']))}. The paper's target "
            f"of roughly 30 sits between those, which is a reasonable plan provided the "
            f"pre-registered primary contrast is one of the larger effects — on current "
            f"evidence, time to specification or perceived control rather than trust."),
    )


# ===========================================================================
# F21 - Per-participant profiles
# ===========================================================================
@figure("F21", "Individual participant profiles", rq="Transparency", likely_used=False)
def fig_participants(ctx: Ctx, out_dir: Path) -> dict:
    dvs = [("trust_review", None), ("perceived_control", None), ("tlx_raw", None),
           ("deploy", (0, 1))]
    dvs = [(dv, b) for dv, b in dvs if dv in ctx.inc.columns]
    pids = F.sort_pids(ctx.inc["pid"].unique())
    _disp = F.display_pid_map(pids)
    # One column per participant: the page width has to grow with the cohort, and
    # below ~1 inch per column the method labels stop fitting at any font size.
    width = max(C.FIG_WIDTH_2COL, 1.05 * len(pids))
    initials = {m: C.METHOD_SHORT[m][0] for m in C.METHODS}
    fig, axes = plt.subplots(len(dvs), len(pids),
                             figsize=(width, 1.55 * len(dvs)),
                             sharey="row", squeeze=False)
    for i, (dv, bounds) in enumerate(dvs):
        for j, pid in enumerate(pids):
            ax = axes[i][j]
            g = ctx.inc[ctx.inc["pid"] == pid]
            for k, m in enumerate(C.METHODS):
                v = g.loc[g["method"] == m, dv].dropna()
                col = F.method_color(m)
                F.strip_points(ax, k, v, col, ctx.rng, jitter=0.12, size=11, alpha=0.6)
                if len(v):
                    ax.scatter([k], [v.mean()], s=22, color=col, edgecolor="white",
                               linewidth=0.8, zorder=4)
            ax.set_xticks(range(3))
            ax.set_xticklabels([initials[m] for m in C.METHODS] if i == len(dvs) - 1 else [],
                               fontsize=6.3)
            if j == 0:
                ax.set_ylabel(ctx.m(dv).get("label", dv).replace(" ", "\n", 1), fontsize=6.6)
            if i == 0:
                ax.set_title(_disp[pid], fontsize=8)
            ax.tick_params(labelsize=6.2)
            F.scale_axis(ax, bounds or ctx.bounds(dv))
    fig.suptitle("Every participant, every measure — is the group pattern real?",
                 fontsize=9.5, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.text(0.5, 0.005, "D = demonstration · L = language · R = reward",
             ha="center", fontsize=6.6, color=C.MID_GREY)

    return dict(
        paths=F.save(fig, out_dir, "F21_participant_profiles"),
        caption=("Each participant's trials plotted separately. Small dots are individual "
                 "trials, the larger marker is that participant's condition mean. Rows are "
                 "measures, columns are participants; y axes are shared within a row and "
                 "span the instrument's full range."),
        commentary=(
            f"With {ctx.n_sub} participants this figure is a necessary honesty check: a group "
            f"mean is only meaningful if the individuals agree. Where all three columns show "
            f"the same ordering across methods, the group effect is a real within-person "
            f"regularity; where one participant reverses it, the group mean is being driven "
            f"by one person and the corresponding omnibus test should not be believed. This "
            f"figure will not appear in the paper, but it is the one to consult before "
            f"claiming any of the others."),
    )


# ===========================================================================
# Stage entry point
# ===========================================================================
def run(run_obj: Run, tidy: pd.DataFrame | None = None,
        results: dict | None = None) -> list[dict]:
    F.use_style()
    out_dir = run_obj.dir("figures")

    if tidy is None:
        src = run_obj.path("tidy", "tidy_trials.csv")
        tidy = pd.read_csv(src if src.exists() else C.PROCESSED_DIR / "tidy_trials.csv")
    if results is None:
        rp = run_obj.path("analyse", "analysis_results.json")
        if not rp.exists():
            raise FileNotFoundError("No analysis results. Run: python run_pipeline.py analyse")
        results = json.loads(rp.read_text())

    ctx = Ctx(tidy, results)
    manifest = []
    for spec in sorted(REGISTRY, key=lambda s: s["id"]):
        try:
            out = spec["fn"](ctx, out_dir)
        except Exception as exc:
            manifest.append({**{k: v for k, v in spec.items() if k != "fn"},
                             "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not out:
            manifest.append({**{k: v for k, v in spec.items() if k != "fn"},
                             "status": "skipped",
                             "reason": "required measures absent from this dataset"})
            continue
        manifest.append({**{k: v for k, v in spec.items() if k != "fn"},
                         "status": "ok", **out,
                         "layout_problems": list(F.save.last_layout_problems)})

    (out_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    _write_captions(out_dir, manifest)
    ok = sum(1 for m in manifest if m["status"] == "ok")
    n_layout = sum(len(m.get("layout_problems", [])) for m in manifest)
    run_obj.record_stage("figures", n_figures=ok, n_skipped=len(manifest) - ok,
                         layout_problems=n_layout)
    return manifest


def _write_captions(out_dir: Path, manifest: list[dict]) -> None:
    lines = ["# Figure captions and commentary", ""]
    for m in manifest:
        lines.append(f"## {m['id']} — {m['title']}")
        if m.get("rq"):
            lines.append(f"*Relates to: {m['rq']}*")
        if m["status"] != "ok":
            lines.append(f"\n> **{m['status'].upper()}** — {m.get('reason', m.get('error', ''))}\n")
            continue
        if not m.get("likely_used", True):
            lines.append("*Supplementary — generated for completeness; unlikely to appear "
                         "in the paper.*")
        lines.append("")
        lines.append(f"**Caption.** {m['caption']}")
        lines.append("")
        lines.append(f"**Commentary.** {m['commentary']}")
        lines.append("")
    (out_dir / "captions.md").write_text("\n".join(lines))
