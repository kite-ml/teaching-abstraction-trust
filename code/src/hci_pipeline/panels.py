"""
Panel painters — the building blocks of the paper plates.

Each function draws one panel onto an axes you supply and returns a short dict of
the numbers it drew, so the caption generator can quote them without recomputing.

These are deliberately separate from `figures.py`. That module produces the
exploration gallery: one idea per figure, generous annotation, room to breathe.
These are sized and annotated for a two-column ACM page, where a panel is about
two inches wide and every redundant tick is noise. Same data, different job.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from . import figstyle as F
from . import stats_utils as S

# Compact type scale for multi-panel use.
PANEL_TITLE = 8.0
PANEL_LABEL = 7.6
PANEL_TICK = 7.0
PANEL_NOTE = 6.2
PANEL_LEGEND = 6.6


def tidy_panel(ax, title: str = "", ylabel: str = "", xlabel: str = "") -> None:
    if title:
        ax.set_title(title, fontsize=PANEL_TITLE, pad=5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=PANEL_LABEL)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=PANEL_LABEL)
    ax.tick_params(labelsize=PANEL_TICK)


def short_label(ctx, dv: str) -> str:
    """Compact measure name for a panel title; falls back to the full label."""
    return C.MEASURE_SHORT.get(dv, ctx.m(dv).get("label", dv))


def method_ticks(ax, short: bool = True, tiny: bool = False,
                 fontsize: float | None = None) -> None:
    lookup = C.METHOD_TINY if tiny else (C.METHOD_SHORT if short else C.METHOD_LABELS_FLAT)
    ax.set_xticks(range(len(C.METHODS)))
    ax.set_xticklabels([lookup[m] for m in C.METHODS],
                       fontsize=fontsize or PANEL_TICK)


def stat_footer(ax, text: str, color: str = C.MID_GREY, pad_points: float = 30.0) -> None:
    """
    One line of statistics under the panel, where a reader expects it.

    The offset is in points rather than axes fractions: a fractional offset grows
    with the panel, so a tall panel would push its footer far below the axis while
    a short one would tuck it under the tick labels.
    """
    # The footer and a bottom legend share the strip under the axes. If a legend is
    # already there, sit below it; legend_below applies the mirror rule. Order of
    # the two calls inside a panel then does not matter.
    if ax.get_legend() is not None:
        pad_points += 20.0
    ax.annotate(text, (0.5, 0.0), xycoords="axes fraction",
                textcoords="offset points", xytext=(0, -pad_points),
                ha="center", va="top", fontsize=PANEL_NOTE, color=color)
    n_lines = 1 + text.count("\n")
    ax._stat_footer_depth = pad_points + n_lines * (PANEL_NOTE + 2)


def omnibus_footer(ctx, dv: str) -> tuple[str, str]:
    """
    Two short lines rather than one wide one: four panels across a seven-inch
    page leaves roughly 1.5 in each, and a single-line F/p/eta string overruns it
    into the neighbouring footer.

    The order-adjusted p is appended ONLY when a confound was actually detected.
    Printing it unconditionally, in the warning colour, implied a confound in runs
    where the counterbalancing check had passed.
    """
    o = ctx.omnibus(dv)
    if not o or o.get("p") is None:
        return ("", C.MID_GREY)
    line1 = (f"F({o.get('df_effect')},{o.get('df_error')})="
             f"{o.get('statistic', float('nan')):.2f}, {S.fmt_p(o.get('p'))}")
    line2 = f"$\\eta^2_p$={o.get('partial_eta_sq', float('nan')):.2f}"
    colour = "#333333" if (o.get("p") or 1) < C.ALPHA else C.MID_GREY

    if ctx.results.get("confounding", {}).get("confounded"):
        adj = (ctx.results.get("confounding", {})
               .get("position_adjusted_method_effects", {}).get(dv))
        if adj and adj.get("was_significant_raw") and not adj.get("survives_adjustment"):
            line2 += f"; order-adj. {S.fmt_p(adj['position_adjusted']['p'])}"
            colour = C.WARNING_COLOR
    return (f"{line1}\n{line2}", colour)


# ---------------------------------------------------------------------------
# Distribution of a measure across the abstraction ladder
# ---------------------------------------------------------------------------
def panel_method_measure(ax, ctx, dv: str, ylabel: str | None = None,
                         show_subjects: bool = True, brackets: bool = True,
                         footer: bool = True, tiny_ticks: bool = False) -> dict:
    d = ctx.inc.dropna(subset=[dv])
    if d.empty:
        ax.set_visible(False)
        return {}
    pos = {m: i for i, m in enumerate(C.METHODS)}
    bounds = ctx.bounds(dv)
    discrete = F.value_is_discrete(d[dv])

    if show_subjects:
        F.subject_lines(ax, d.assign(method=d["method"].astype(str)), "method", dv, "pid", pos,
                        color=C.LIGHT_GREY, lw=0.6)
    for m in C.METHODS:
        v = d.loc[d["method"] == m, dv]
        col = F.method_color(m)
        if discrete:
            F.discrete_dots(ax, pos[m], v, col, max_width=0.24, size=7, alpha=0.5)
        else:
            F.violin(ax, pos[m], v, col, width=0.5, alpha=0.18)
            F.strip_points(ax, pos[m], v, col, ctx.rng, jitter=0.07, size=6, alpha=0.4)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col, size=18, capsize=2.0)

    method_ticks(ax, tiny=tiny_ticks)
    tidy_panel(ax, ylabel=ylabel if ylabel is not None
               else f"{ctx.m(dv).get('label', dv)} ({ctx.m(dv).get('unit', '')})")
    F.scale_axis(ax, bounds)
    if bounds:
        span = bounds[1] - bounds[0]
        ax.set_yticks(np.arange(bounds[0], bounds[1] + 1e-9, 1 if span <= 8 else span / 4))
    if brackets and any(p.get("significant") for p in ctx.pairwise(dv)):
        # Only make room when something will occupy it; otherwise the panel is
        # mostly empty white space, which reads as missing data.
        _compact_brackets(ax, ctx, dv, pos, F.headroom(ax, 0.24))
    if footer:
        txt, col = omnibus_footer(ctx, dv)
        if txt:
            stat_footer(ax, txt, col)

    means = d.groupby("method", observed=True)[dv].mean()
    return {"means": means.to_dict(), "n_trials": int(len(d))}


def _compact_brackets(ax, ctx, dv: str, pos: dict, top: float) -> None:
    """Only significant contrasts get a bracket; a page has no room for the rest."""
    pw = [p for p in ctx.pairwise(dv) if p.get("significant")]
    y = top
    for p in sorted(pw, key=lambda q: abs(pos[q["level_a"]] - pos[q["level_b"]])):
        x1, x2 = pos[p["level_a"]], p and pos[p["level_b"]]
        y = F.sig_bracket(ax, min(x1, x2), max(x1, x2), y,
                          S.p_stars(p.get("p_adj")), height=0.024,
                          color="#333333", fontsize=PANEL_NOTE)


# ---------------------------------------------------------------------------
# Time to specification (log scale, outliers off-scale)
# ---------------------------------------------------------------------------
def panel_time(ax, ctx, footer: bool = True) -> dict:
    d = ctx.inc.dropna(subset=["time_to_spec_s"])
    if d.empty:
        ax.set_visible(False)
        return {}
    clean = d[~d.get("time_outlier", False)]
    pos = {m: i for i, m in enumerate(C.METHODS)}
    ax.set_yscale("log")
    lo = clean["time_to_spec_s"][clean["time_to_spec_s"] > 0].min() * 0.6
    hi = clean["time_to_spec_s"].max() * 2.4
    ax.set_ylim(lo, hi)

    for m in C.METHODS:
        col = F.method_color(m)
        v = clean.loc[clean["method"] == m, "time_to_spec_s"]
        F.strip_points(ax, pos[m], v, col, ctx.rng, jitter=0.11, size=7, alpha=0.45)
        lg = np.log(v[v > 0])
        st = S.mean_ci(lg)
        if np.isfinite(st["mean"]):
            g = np.exp(st["mean"])
            ax.errorbar(pos[m], g,
                        yerr=[[g - np.exp(st["ci_low"])], [np.exp(st["ci_high"]) - g]]
                        if np.isfinite(st["ci_low"]) else None,
                        fmt="o", color=col, markersize=4.2, capsize=2.0,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    n_out = int(d.get("time_outlier", pd.Series(False, index=d.index)).sum())

    method_ticks(ax)
    tidy_panel(ax, ylabel="Time to specification (s)")
    # No off-scale marker for the excluded session. A lone triangle floating above the
    # data reads as a data point the reader cannot place; the caption states the
    # exclusion instead.
    if footer:
        txt, col = omnibus_footer(ctx, "log_time_to_spec")
        if txt:
            stat_footer(ax, txt, col)
    med = clean.groupby("method", observed=True)["time_to_spec_s"].median()
    return {"median_s": med.to_dict(), "n_outliers": n_out, "n_trials": int(len(clean))}


# ---------------------------------------------------------------------------
# Deploy rate
# ---------------------------------------------------------------------------
def panel_deploy_rate(ax, ctx, by_difficulty: bool = True, footer: bool = True) -> dict:
    rates = pd.DataFrame(ctx.results.get("deploy", {}).get("rates", []))
    if rates.empty:
        ax.set_visible(False)
        return {}
    if by_difficulty:
        md = rates[rates["grouping"] == "method x difficulty"]
        width = 0.36
        for j, diff in enumerate(C.DIFFICULTIES):
            for i, m in enumerate(C.METHODS):
                r = md[(md["method"] == m) & (md["difficulty"] == diff)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (j - 0.5) * width
                ax.bar(x, r["rate"], width * 0.9, color=F.method_color(m),
                       alpha=C.DIFFICULTY_ALPHA[diff], hatch=C.DIFFICULTY_HATCH[diff],
                       edgecolor="white", linewidth=0.5)
                ax.errorbar(x, r["rate"],
                            yerr=[[r["rate"] - r["ci_low"]], [r["ci_high"] - r["rate"]]],
                            fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.8)
    else:
        bym = rates[rates["grouping"] == "method"].set_index("method")
        for i, m in enumerate(C.METHODS):
            if m not in bym.index:
                continue
            r = bym.loc[m]
            ax.bar(i, r["rate"], 0.6, color=F.method_color(m), edgecolor="white", linewidth=0.5)
            ax.errorbar(i, r["rate"],
                        yerr=[[r["rate"] - r["ci_low"]], [r["ci_high"] - r["rate"]]],
                        fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.8)

    method_ticks(ax)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    tidy_panel(ax, ylabel="Trials deployed (%)")
    if footer:
        dep = ctx.results.get("deploy", {})
        o, t = dep.get("omnibus_method", {}), dep.get("trend_abstraction", {})
        stat_footer(ax, f"F({o.get('df_effect')},{o.get('df_error')})="
                        f"{o.get('statistic', float('nan')):.2f}, {S.fmt_p(o.get('p'))}; "
                        f"trend {S.fmt_p(t.get('p'))}",
                    "#333333" if (o.get("p") or 1) < C.ALPHA else C.MID_GREY)
    bym = rates[rates["grouping"] == "method"].set_index("method")["rate"]
    return {"rate_by_method": bym.to_dict()}


# ---------------------------------------------------------------------------
# Trust: before/after and the change score
# ---------------------------------------------------------------------------
def panel_trust_slope(ax, ctx, legend: bool = True) -> dict:
    d = ctx.inc.dropna(subset=["trust_teach", "trust_review"])
    if d.empty:
        ax.set_visible(False)
        return {}
    for m in C.METHODS:
        g = d[d["method"] == m]
        col = F.method_color(m)
        # Trial-level lines are a hairball on a 5-point scale; keep them as texture
        # only, so the reader sees the spread without trying to trace individuals.
        for _, row in g.iterrows():
            ax.plot([0, 1], [row["trust_teach"], row["trust_review"]],
                    color=col, alpha=0.09, lw=0.5, zorder=1)
        ci_t, ci_r = S.mean_ci(g["trust_teach"]), S.mean_ci(g["trust_review"])
        ax.plot([0, 1], [ci_t["mean"], ci_r["mean"]], color=col, lw=1.9, marker="o",
                markersize=4, markeredgecolor="white", markeredgewidth=0.8, zorder=4,
                label=C.METHOD_SHORT[m])
        for x, ci in [(0, ci_t), (1, ci_r)]:
            ax.errorbar(x, ci["mean"],
                        yerr=[[ci["mean"] - ci["ci_low"]], [ci["ci_high"] - ci["mean"]]],
                        color=col, elinewidth=1.1, capsize=1.8, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Teaching", "Rollout"], fontsize=PANEL_TICK)
    ax.set_xlim(-0.25, 1.25)
    F.scale_axis(ax, ctx.bounds("trust_review") or (1, 5))
    tidy_panel(ax, ylabel="Trust (1–5)", xlabel="Measurement point")
    if legend:
        F.legend_below(ax, handles=F.method_handles(), fontsize=PANEL_LEGEND)
    return {"n_trials": int(len(d))}


def panel_trust_delta(ax, ctx, footer: bool = True) -> dict:
    d = ctx.inc.dropna(subset=["trust_delta"])
    if d.empty:
        ax.set_visible(False)
        return {}
    pos = {m: i for i, m in enumerate(C.METHODS)}
    ax.axhline(0, color=C.NEUTRAL_GREY, lw=0.8, ls="--", zorder=1)
    for m in C.METHODS:
        v = d.loc[d["method"] == m, "trust_delta"]
        col = F.method_color(m)
        F.discrete_dots(ax, pos[m], v, col, max_width=0.24, size=7, alpha=0.5)
        F.mean_ci_marker(ax, pos[m], S.mean_ci(v), col, size=18, capsize=2.0)
    method_ticks(ax)
    tidy_panel(ax, ylabel="Trust change (Δ 1–5)")
    if any(p.get("significant") for p in ctx.pairwise("trust_delta")):
        _compact_brackets(ax, ctx, "trust_delta", pos, F.headroom(ax, 0.22))
    if footer:
        txt, col = omnibus_footer(ctx, "trust_delta")
        if txt:
            stat_footer(ax, txt, col)
    return {"delta_by_method": d.groupby("method", observed=True)["trust_delta"].mean().to_dict()}


def panel_trust_vs_outcome(ax, ctx, legend: bool = True, footer: bool = True) -> dict:
    d = ctx.inc[ctx.inc["outcome_observed"]].dropna(subset=["trust_review", "policy_success"])
    if len(d) < 5:
        ax.set_visible(False)
        return {}
    slopes = ((ctx.results.get("calibration", {}) or {}).get("trust_outcome_slope") or {}) \
        .get("slope_per_method", {})
    for m in C.METHODS:
        g = d[d["method"] == m]
        col = F.method_color(m)
        if g.empty:
            continue
        ax.scatter(g["policy_success"] + ctx.rng.uniform(-0.04, 0.04, len(g)),
                   g["trust_review"] + ctx.rng.uniform(-0.07, 0.07, len(g)),
                   s=11, color=col, alpha=0.65, edgecolor="white", linewidth=0.4)
        s = slopes.get(m)
        if s is not None and np.isfinite(s):
            base = g["trust_review"].mean() - s * g["policy_success"].mean()
            # Method name only. The slope values sat in the legend where they
            # collided with the data; they belong in the caption, which quotes
            # them already, not on top of the points they describe.
            ax.plot([0, 1], [base, base + s], color=col, lw=1.5,
                    label=C.METHOD_SHORT[m])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Failed", "Succeeded"], fontsize=PANEL_TICK)
    ax.set_xlim(-0.18, 1.18)
    F.scale_axis(ax, ctx.bounds("trust_review") or (1, 5))
    tidy_panel(ax, ylabel="Trust (1–5)", xlabel="Observed rollout outcome")
    if legend:
        # One horizontal row above the data. Trust saturates at 5, so an in-axes
        # legend always lands on the top-scoring points; the headroom keeps it clear.
        F.legend_below(ax, handles=F.method_handles(), fontsize=PANEL_LEGEND)
    lrt = ((ctx.results.get("calibration", {}) or {}).get("trust_outcome_slope") or {}) \
        .get("interaction_lrt", {})
    if footer and lrt.get("p") is not None:
        stat_footer(ax, f"method × outcome: $\\chi^2$({lrt.get('df')})="
                        f"{lrt.get('chi2', float('nan')):.2f}, {S.fmt_p(lrt.get('p'))}")
    return {"slopes": slopes, "n_trials": int(len(d))}


# ---------------------------------------------------------------------------
# Interaction with difficulty
# ---------------------------------------------------------------------------
def panel_interaction(ax, ctx, dv: str, legend: bool = False, footer: bool = True,
                      tiny_ticks: bool = True) -> dict:
    if dv not in ctx.inc.columns or ctx.inc[dv].notna().sum() < 6:
        ax.set_visible(False)
        return {}
    for diff in C.DIFFICULTIES:
        g = ctx.inc[ctx.inc["difficulty"] == diff]
        xs, ms, los, his = [], [], [], []
        for i, m in enumerate(C.METHODS):
            st = S.mean_ci(g.loc[g["method"] == m, dv])
            if not np.isfinite(st["mean"]):
                continue
            xs.append(i); ms.append(st["mean"])
            los.append(st["mean"] - (st["ci_low"] if np.isfinite(st["ci_low"]) else st["mean"]))
            his.append((st["ci_high"] if np.isfinite(st["ci_high"]) else st["mean"]) - st["mean"])
        if not xs:
            continue
        ax.errorbar(xs, ms, yerr=[los, his], marker=C.DIFFICULTY_MARKER[diff],
                    ls="-" if diff == "medium" else "--", lw=1.3, markersize=3.6,
                    capsize=1.8, elinewidth=0.9,
                    color=C.DIFFICULTY_COLORS[diff],
                    markeredgecolor="white", markeredgewidth=0.6,
                    label=C.DIFFICULTY_LABELS[diff])
    method_ticks(ax, tiny=tiny_ticks)
    tidy_panel(ax, title=short_label(ctx, dv), ylabel=ctx.m(dv).get("unit", ""))
    if legend:
        F.legend_below(ax, handles=F.difficulty_handles(), title="Difficulty",
                       fontsize=PANEL_LEGEND)
    if footer:
        i = ctx.m(dv).get("interaction_permutation", {})
        if i.get("p") is not None:
            stat_footer(ax, f"interaction {S.fmt_p(i['p'])}",
                        "#333333" if i["p"] < C.ALPHA else C.MID_GREY)
    return {}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def panel_reliability_diagram(ax, ctx) -> dict:
    d = ctx.inc[ctx.inc["outcome_observed"]].dropna(
        subset=["expected_success_p", "policy_success"]).copy()
    if len(d) < 5:
        ax.set_visible(False)
        return {}
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color=C.NEUTRAL_GREY, zorder=1)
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
                    fmt="o-", color=C.VALENCE_COLORS["other"], lw=1.4, markersize=4, capsize=2,
                    elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.7, zorder=4)
        for r in grp.itertuples():
            ax.annotate(f"{int(r.n)}", (r.fx, r.oy), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=PANEL_NOTE, color=C.MID_GREY)
    ax.scatter(d["expected_success_p"],
               d["policy_success"] * 0.05 + ctx.rng.uniform(-0.012, 0.012, len(d)) + 0.005,
               marker="|", s=26, color=C.MID_GREY, alpha=0.6, zorder=2)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.07, 1.10)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    tidy_panel(ax, ylabel="Observed success", xlabel="Forecast success")
    br = ((ctx.results.get("calibration", {}) or {}).get("forecast") or {}).get("brier", {})
    stat_footer(ax, f"Brier={br.get('brier', float('nan')):.3f} "
                    f"(floor {br.get('uncertainty', float('nan')):.3f}), "
                    f"skill={br.get('skill_vs_climatology', float('nan')):+.2f}",
                C.WARNING_COLOR if (br.get("skill_vs_climatology") or 0) < 0 else C.MID_GREY)
    return {"brier": br, "n_bins": int(len(grp))}


def panel_brier_decomposition(ax, ctx) -> dict:
    br = ((ctx.results.get("calibration", {}) or {}).get("forecast") or {}).get("brier", {})
    if not br or br.get("brier") is None:
        ax.set_visible(False)
        return {}
    rel, res, unc = br.get("reliability", 0), br.get("resolution", 0), br.get("uncertainty", 0)
    ax.bar([0], [rel], 0.55, color=C.VALENCE_COLORS["bad"], edgecolor="white")
    ax.bar([1], [res], 0.55, color=C.VALENCE_COLORS["good"], edgecolor="white")
    ax.bar([2], [unc], 0.55, color=C.VALENCE_COLORS["neutral"], edgecolor="white")
    for x, v in zip([0, 1, 2], [rel, res, unc]):
        ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=PANEL_NOTE)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Reliab.", "Resol.", "Uncert."], fontsize=PANEL_TICK)
    tidy_panel(ax, ylabel="Brier component")
    F.headroom(ax, 0.16)
    stat_footer(ax, "Brier = reliability − resolution + uncertainty\n"
                    "lower reliability and higher resolution are better")
    return {"reliability": rel, "resolution": res, "uncertainty": unc}


def panel_discrimination(ax, ctx) -> dict:
    cal = ctx.results.get("calibration", {}) or {}
    rows = []
    fc = (cal.get("forecast") or {}).get("discrimination_auc", {})
    tr = (cal.get("trust") or {}).get("discrimination_auc", {})
    if fc.get("auc") is not None:
        rows.append(("Forecast\n$\\rightarrow$ outcome", fc))
    if tr.get("auc") is not None:
        rows.append(("Trust\n$\\rightarrow$ outcome", tr))
    ar = (ctx.results.get("deploy", {}) or {}).get("appropriate_reliance", {})
    cr = ar.get("confidence_resolution", {})
    if cr.get("auc") is not None:
        rows.append(("Confidence\n$\\rightarrow$ correct", cr))
    if not rows:
        ax.set_visible(False)
        return {}
    ax.axvline(0.5, color=C.NEUTRAL_GREY, ls="--", lw=0.9, zorder=1)
    ax.axvspan(0.0, 0.5, color="#00000008", zorder=0)
    ys = np.arange(len(rows))[::-1]
    for y, (lab, r) in zip(ys, rows):
        lo, hi = r.get("ci_low", np.nan), r.get("ci_high", np.nan)
        sig = np.isfinite(lo) and lo > 0.5
        col = C.VALENCE_COLORS["good"] if sig else C.VALENCE_COLORS["bad"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.4, zorder=2)
        ax.scatter([r["auc"]], [y], s=22, color=col, zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_yticks(ys); ax.set_yticklabels([lab for lab, _ in rows], fontsize=PANEL_TICK)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    tidy_panel(ax, xlabel="AUC (0.5 = chance)")
    stat_footer(ax, "bars = 95% CI; red = interval includes chance")
    return {"aucs": {lab.replace(chr(10), " "): r.get("auc") for lab, r in rows}}


# ---------------------------------------------------------------------------
# Reliance
# ---------------------------------------------------------------------------
def panel_reliance_stack(ax, ctx, legend=True) -> dict:
    ar = (ctx.results.get("deploy", {}) or {}).get("appropriate_reliance", {})
    bym = ar.get("by_method", {})
    if not bym:
        ax.set_visible(False)
        return {}
    xs = np.arange(len(C.METHODS))
    corr = np.array([bym.get(m, {}).get("rate_appropriate", np.nan) for m in C.METHODS])
    over = np.array([bym.get(m, {}).get("rate_over_reliance", np.nan) for m in C.METHODS])
    under = np.array([bym.get(m, {}).get("rate_under_reliance", np.nan) for m in C.METHODS])
    ax.bar(xs, corr, 0.6, color=C.VALENCE_COLORS["good"], edgecolor="white",
           linewidth=0.5, label="Appropriate")
    ax.bar(xs, over, 0.6, bottom=corr, color=C.VALENCE_COLORS["bad"], edgecolor="white",
           linewidth=0.5, label="Over-reliance")
    ax.bar(xs, under, 0.6, bottom=corr + over, color=C.VALENCE_COLORS["other"],
           edgecolor="white", linewidth=0.5, label="Under-reliance")
    for i, m in enumerate(C.METHODS):
        ax.annotate(f"n={bym.get(m, {}).get('n', 0)}", (i, 1.015), ha="center",
                    fontsize=PANEL_NOTE, color=C.MID_GREY)
    ax.axhline(0.5, color=C.NEUTRAL_GREY, ls=":", lw=0.9, zorder=4)
    method_ticks(ax)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    tidy_panel(ax, ylabel="Decisions (%)")
    if legend:
        if legend != "figure":
            F.legend_below(ax, fontsize=PANEL_LEGEND, pad=0.32)
    return {"by_method": bym}


def panel_sdt(ax, ctx) -> dict:
    ar = (ctx.results.get("deploy", {}) or {}).get("appropriate_reliance", {})
    ov = ar.get("overall")
    if not ov:
        ax.set_visible(False)
        return {}
    vals = [ov.get("dprime", np.nan), ov.get("criterion", np.nan)]
    # d' and c are not methods, so they must not borrow a method hue.
    cols = [C.VALENCE_COLORS["good"] if (vals[0] or 0) > 0 else C.VALENCE_COLORS["bad"],
            C.VALENCE_COLORS["neutral"]]
    ax.axvline(0, color=C.NEUTRAL_GREY, lw=0.9)
    ax.barh([1, 0], vals, 0.45, color=cols, edgecolor="white", linewidth=0.5)
    for y, v in zip([1, 0], vals):
        if np.isfinite(v):
            ax.annotate(f"{v:+.2f}", (v, y), textcoords="offset points",
                        xytext=(5 if v >= 0 else -5, 0), va="center",
                        ha="left" if v >= 0 else "right", fontsize=PANEL_NOTE)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["$d'$", "$c$"], fontsize=PANEL_TICK + 1)
    lim = max(1.0, np.nanmax(np.abs(vals)) * 1.9)
    ax.set_xlim(-lim, lim)
    tidy_panel(ax, xlabel="Signal-detection estimate")
    stat_footer(ax, f"n={ov.get('n', 0)} trials with an outcome; "
                    f"accuracy {ov.get('accuracy', float('nan'))*100:.0f}%")
    return {"dprime": ov.get("dprime"), "criterion": ov.get("criterion")}


# ---------------------------------------------------------------------------
# Workload profile
# ---------------------------------------------------------------------------
def panel_tlx_profile(ax, ctx, legend: bool = True) -> dict:
    cols = [f"tlx_{s}" for s in C.TLX_SUBSCALES if f"tlx_{s}" in ctx.inc.columns]
    if not cols:
        ax.set_visible(False)
        return {}
    xs = np.arange(len(cols))
    width = 0.26
    for i, m in enumerate(C.METHODS):
        g = ctx.inc[ctx.inc["method"] == m]
        means, errs = [], [[], []]
        for c in cols:
            st = S.mean_ci(g[c])
            means.append(st["mean"])
            errs[0].append(st["mean"] - st["ci_low"] if np.isfinite(st["ci_low"]) else 0)
            errs[1].append(st["ci_high"] - st["mean"] if np.isfinite(st["ci_high"]) else 0)
        ax.bar(xs + (i - 1) * width, means, width, yerr=errs, capsize=1.6,
               color=F.method_color(m), edgecolor="white", linewidth=0.4,
               label=C.METHOD_SHORT[m],
               error_kw=dict(elinewidth=0.7, ecolor="#33333399"))
    ax.set_xticks(xs)
    _tlx = {"mental": "Mental", "physical": "Physical", "temporal": "Temporal",
            "performance": "Perf.*", "effort": "Effort", "frustration": "Frustr."}
    # Six labels under one single-column panel: a smaller size keeps a visible gap
    # between neighbours even though they do not technically collide.
    ax.set_xticklabels([_tlx[s] for s in C.TLX_SUBSCALES], fontsize=PANEL_TICK - 0.7)
    ax.set_ylim(0, 100)
    tidy_panel(ax, ylabel="Subscale rating (0–100)")
    if legend:
        F.legend_below(ax, handles=F.method_handles(), fontsize=PANEL_LEGEND, pad=0.22)
    stat_footer(ax, "*performance reverse-coded so higher = more workload")
    return {}


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------
def panel_order_map(ax, ctx, legend: bool = True) -> dict:
    d = ctx.inc.dropna(subset=["trial_index"])
    if d.empty:
        ax.set_visible(False)
        return {}
    # Numeric order, top row = first participant: rows read like an enrolment list
    # rather than the string order, which interleaves `P02` with bare `07`.
    pids = F.sort_pids(d["pid"].unique())
    # Row 0 is the TOP of the panel, so the list reads downward like an enrolment
    # register. Done by assigning y rather than inverting the axis, which would move
    # the legend headroom below to the wrong end.
    ypos = {pid: len(pids) - 1 - i for i, pid in enumerate(pids)}
    for pid in pids:
        y = ypos[pid]
        for _, row in d[d["pid"] == pid].iterrows():
            ax.add_patch(plt.Rectangle((row["trial_index"] - 0.44, y - 0.36), 0.88, 0.72,
                                       facecolor=F.method_color(str(row["method"])),
                                       edgecolor="white", linewidth=0.3))
    ax.set_xlim(-0.7, C.N_TRIALS_PER_PARTICIPANT - 0.3)
    ax.set_ylim(-0.7, len(pids) - 0.3 + (0.9 if legend else 0))
    disp = F.display_pid_map(pids)
    ax.set_yticks(range(len(pids)))
    ax.set_yticklabels([disp[p] for p in reversed(pids)], fontsize=PANEL_TICK)
    ax.set_xticks(range(0, C.N_TRIALS_PER_PARTICIPANT, 3))
    tidy_panel(ax, xlabel="Trial position in session", ylabel="Participant")
    ax.grid(False)
    if legend:
        F.legend_below(ax, handles=F.method_handles(kind="patch"),
                       fontsize=PANEL_LEGEND, pad=0.34)
    conf = ctx.results.get("confounding", {})
    rho = conf.get("spearman_rung_vs_position", {})
    if rho:
        stat_footer(ax, f"rung vs position: $\\rho$="
                        f"{rho.get('rho', float('nan')):.2f}, {S.fmt_p(rho.get('p'))}",
                    C.ACCENT_RED if conf.get("confounded") else C.MID_GREY)
    return {"confounded": bool(conf.get("confounded"))}


def panel_position_adjustment(ax, ctx) -> dict:
    adj = (ctx.results.get("confounding", {}) or {}).get("position_adjusted_method_effects", {})
    if not adj:
        ax.set_visible(False)
        return {}
    # These labels live in the gutter, so their width is charged to the panel on the
    # left, not to this one -- the tiny forms buy that space back.
    items = [(C.MEASURE_TINY.get(dv, C.MEASURE_SHORT.get(dv, v["label"])), v)
             for dv, v in adj.items()]
    items.sort(key=lambda kv: -(kv[1]["raw"]["partial_eta_sq"] or 0))
    items = items[:8]
    ys = np.arange(len(items))[::-1]
    for y, (lab, v) in zip(ys, items):
        raw = v["raw"]["partial_eta_sq"] or 0
        a = v["position_adjusted"]["partial_eta_sq"] or 0
        ax.plot([a, raw], [y, y], color=C.LIGHT_GREY, lw=1.0, zorder=1)
        ax.scatter([raw], [y], s=20, color=C.MID_GREY, zorder=3, edgecolor="white",
                   linewidth=0.5)
        ax.scatter([a], [y], s=22, zorder=4, edgecolor="white", linewidth=0.5,
                   color=C.VALENCE_COLORS["good"] if v["survives_adjustment"]
                   else (C.WARNING_COLOR if v["was_significant_raw"] else C.MID_GREY))
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for lab, _ in items], fontsize=PANEL_NOTE)
    tidy_panel(ax, xlabel="Partial $\\eta^2$ of teaching method")
    F.legend_below(ax, handles=[
        Line2D([], [], marker="o", ls="", color=C.MID_GREY, markersize=4, label="Raw"),
        Line2D([], [], marker="o", ls="", color=C.VALENCE_COLORS["good"], markersize=4,
               label="Adj., survives"),
        Line2D([], [], marker="o", ls="", color=C.WARNING_COLOR, markersize=4,
               label="Adj., lost"),
    ], fontsize=PANEL_LEGEND, pad=0.34)
    n_lost = sum(1 for _, v in items if v["was_significant_raw"] and not v["survives_adjustment"])
    stat_footer(ax, f"{n_lost} effect(s) lost after position adjustment",
                C.WARNING_COLOR if n_lost else C.MID_GREY)
    return {"n_lost": n_lost}


def panel_sensitivity(ax, ctx) -> dict:
    ns = np.arange(3, 61)
    mdes = np.array([S.minimum_detectable_dz(int(n)) for n in ns])
    ax.plot(ns, mdes, color=C.VALENCE_COLORS["neutral"], lw=1.6)
    n_now = ctx.n_sub
    ax.axvline(n_now, color=C.WARNING_COLOR, ls="--", lw=1.0)
    observed = [abs(c["d_within"]) for r in ctx.results.get("measures", {}).values()
                for c in r.get("pairwise_method", [])
                if c.get("d_within") is not None and np.isfinite(c["d_within"])]
    out = {"n_now": n_now}
    ax.set_ylim(0, 4)
    ax.annotate(f"n={n_now}", (n_now, 3.9), fontsize=PANEL_NOTE, color=C.WARNING_COLOR,
                ha="left", va="top", xytext=(3, 0), textcoords="offset points")
    if observed:
        med = float(np.median(observed))
        need = S.n_for_dz(med)
        ax.axhline(med, color=C.MID_GREY, ls=":", lw=1.0)
        # Below the line at the LEFT edge. Anchoring it right put it at the same x and y
        # as the "n=..." marker, which sits where the curve meets this line -- the two
        # labels described the same point from opposite sides and collided. The curve is
        # still well above the line this early, so the space underneath is clear.
        ax.annotate(f"median |d|={med:.2f}", (float(ns.min()), med), fontsize=PANEL_NOTE,
                    color=C.MID_GREY, ha="left", va="top",
                    xytext=(1, -3), textcoords="offset points")
        if np.isfinite(need) and need <= 60:
            ax.scatter([need], [med], s=26, color=C.WARNING_COLOR, zorder=5,
                       edgecolor="white", linewidth=0.7)
            ax.annotate(f"n≈{int(np.ceil(need))}", (need, med), textcoords="offset points",
                        xytext=(6, 5), fontsize=PANEL_NOTE, color=C.WARNING_COLOR,
                        fontweight="bold")
        out["median_d"] = med
        out["n_needed"] = need
    tidy_panel(ax, ylabel="Min. detectable $d$", xlabel="Participants")
    stat_footer(ax, "paired test, 80% power, $\\alpha$=.05")
    return out


# ---------------------------------------------------------------------------
# Effect-size forest (compact)
# ---------------------------------------------------------------------------
def panel_forest(ax, ctx, only_significant: bool = False, max_rows: int = 30) -> dict:
    rows = []
    for dv, r in ctx.results.get("measures", {}).items():
        for c in r.get("pairwise_method", []):
            d = c.get("d_within")
            if d is None or not np.isfinite(d):
                continue
            if only_significant and not c.get("significant"):
                continue
            rows.append(dict(label=C.MEASURE_SHORT.get(dv, r["label"]),
                             contrast=f"{C.METHOD_SHORT[c['level_a']]}−{C.METHOD_SHORT[c['level_b']]}",
                             d=d, sig=bool(c.get("significant")), n=c.get("n_obs", 1)))
    if not rows:
        ax.set_visible(False)
        return {}
    df = pd.DataFrame(rows)
    df = df.reindex(df["d"].abs().sort_values(ascending=False).index).head(max_rows)
    df = df.sort_values(["label", "contrast"])
    df["se"] = np.sqrt(4 / df["n"] + df["d"] ** 2 / (2 * df["n"]))
    ys = np.arange(len(df))[::-1]
    for band in (0.2, 0.5, 0.8):
        ax.axvspan(-band, band, color="#00000007", zorder=0)
    ax.axvline(0, color=C.NEUTRAL_GREY, lw=0.9, zorder=1)
    for y, r in zip(ys, df.itertuples()):
        col = "#333333" if r.sig else C.MID_GREY
        ax.plot([r.d - 1.96 * r.se, r.d + 1.96 * r.se], [y, y], color=col, lw=1.0, zorder=2)
        ax.scatter([r.d], [y], s=20 if r.sig else 12, color=col,
                   marker="D" if r.sig else "o", zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.label} · {r.contrast}" for r in df.itertuples()],
                       fontsize=PANEL_NOTE)
    tidy_panel(ax, xlabel="Standardised difference $d$")
    # The grey/black distinction carries the plate's main message, so it earns a
    # legend rather than a sentence of prose under the axes.
    F.legend_below(ax, handles=[
        Line2D([], [], marker="D", ls="", color="#333333", markersize=5,
               markeredgecolor="white", markeredgewidth=0.5,
               label="Survives Holm correction"),
        Line2D([], [], marker="o", ls="", color=C.MID_GREY, markersize=4.5,
               markeredgecolor="white", markeredgewidth=0.5,
               label="Does not survive"),
    ], ncol=2, fontsize=PANEL_NOTE + 0.4, pad=0.11)
    # The bands are described in the caption; a footer here only duplicates it
    # and competes with the legend for the strip under a very tall panel.
    return {"n_contrasts": int(len(df)), "n_significant": int(df["sig"].sum())}
