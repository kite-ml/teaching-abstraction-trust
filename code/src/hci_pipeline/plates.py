"""
Stage 5 - PLATES.

Paper-ready composite figures. Where `figures.py` produces a gallery for looking
at the data, this produces the small set of multi-panel plates that actually go
in the submission: sized to the ACM column grid, panel-lettered, with shared
legends and a LaTeX caption block per plate.

Numbering is STABLE. Plate identifiers and their \\label keys are fixed in
PLATES below and do not shift when a plate is skipped for lack of data, so a
\\ref in the manuscript keeps pointing at the same figure as the dataset grows.
Add new plates at the end rather than renumbering.

Outputs, in 05_plates/:
    plate1_tradeoff.pdf / .png ...   one file per plate, vector + raster
    captions.tex                      \\caption blocks, ready to \\input
    figures.tex                       complete \\begin{figure*} blocks
    captions.md                       the same captions plus commentary, readable
    plate_manifest.json               what was drawn, with the numbers quoted
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from . import figstyle as F
from . import panels as P
from . import stats_utils as S
from .figures import Ctx
from .runs import Run

# ACM acmart/sigconf measurements.
COL1 = 3.33      # \columnwidth
COL2 = 7.00      # \textwidth

PLATE_REGISTRY: list = []

# Every plate whose panels call _compact_brackets shows these, so the definition
# lives in one place rather than being written out per caption and drifting.
BRACKET_NOTE = (
    "Brackets mark pairwise contrasts between teaching methods that survive "
    "Holm correction, from the within-participant permutation test "
    "($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$); pairs without a bracket did "
    "not survive correction. ")


def plate(pid: str, number: int, label: str, title: str, width: float,
          placement: str = "figure*", rq: str = ""):
    def deco(fn):
        PLATE_REGISTRY.append({"id": pid, "number": number, "label": label, "title": title,
                               "width": width, "placement": placement, "rq": rq, "fn": fn})
        return fn
    return deco


def _letters(axes, skip=()) -> None:
    """
    Prefix each panel title with its letter, left-aligned.

    A free-floating letter in the margin collides with anything wide — a long
    title, a y-axis label, the neighbouring panel. Folding it into a left-aligned
    title is the house style of most ACM papers and cannot overlap.
    """
    labs = "abcdefghij"
    i = 0
    for ax in axes:
        if not ax.get_visible() or ax in skip:
            continue
        existing = ax.get_title()          # the centre title, if one was set
        ax.set_title("", loc="center")     # matplotlib keeps left/centre/right separately
        ax.set_title(f"({labs[i]}) {existing}".rstrip(), loc="left",
                     fontsize=P.PANEL_TITLE, pad=5)
        i += 1


# ===========================================================================
# Plate 1 — the trade-off (teaser)
# ===========================================================================
@plate("plate1", 1, "fig:tradeoff", "What abstraction costs and what it buys",
       COL2, rq="RQ1 / RQ4")
def plate_tradeoff(ctx: Ctx, out_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.5))
    t = P.panel_time(axes[0], ctx)
    c = P.panel_method_measure(axes[1], ctx, "perceived_control",
                               ylabel="Perceived control (1–7)", show_subjects=False)
    dp = P.panel_deploy_rate(axes[2], ctx, by_difficulty=False)
    for ax, ttl in zip(axes, ["Effort: time to a spec",
                              "Control: felt authorship",
                              "Consequence: deploy rate"]):
        ax.set_title(ttl, fontsize=P.PANEL_TITLE, pad=5)
    for ax in axes:
        ax.set_xlabel("Teaching method", fontsize=P.PANEL_LABEL)
    _letters(axes)
    fig.subplots_adjust(bottom=0.32, wspace=0.38)

    med = t.get("median_s", {})
    rate = dp.get("rate_by_method", {})
    ctrl = c.get("means", {})
    return dict(
        paths=F.save(fig, out_dir, "plate1_tradeoff"),
        caption=(
            "The abstraction ladder trades effort for control, and willingness to deploy "
            "moves with it. (a) Time from trial start to a submitted specification, log "
            "scale; markers are geometric means with 95\\% CIs. One abandoned session "
            "(45\\,h, longer than the whole study) is excluded from panel (a); every other "
            "trial is included. (b) Perceived control over what the robot learned; "
            "markers are means with 95\\% CIs over trials. (c) Proportion of trials the "
            "participant chose to deploy, with 95\\% Wilson intervals. "
            + BRACKET_NOTE
            + f"$N={ctx.n_sub}$ participants, {ctx.n_trials} trials."),
        commentary=(
            f"The three panels are the paper's argument in one row. Median time to a "
            f"specification falls from {med.get('demonstration', float('nan')):.0f} s under "
            f"demonstration to {med.get('reward', float('nan')):.0f} s under reward; perceived "
            f"control falls with it ({ctrl.get('demonstration', float('nan')):.2f} to "
            f"{ctrl.get('reward', float('nan')):.2f} on a 1–7 scale); and the deploy rate rises "
            f"from {rate.get('demonstration', 0)*100:.0f}\\% to {rate.get('reward', 0)*100:.0f}\\%. "
            f"Cheaper, less controlled, and more readily shipped."
            + (" Note the order-adjusted p values in the footers: method is confounded with "
               "trial position in this run, so do not use this as the teaser until the "
               "counterbalancing is fixed."
               if ctx.results.get("confounding", {}).get("confounded") else
               " Counterbalancing checks out in this run, so these read as method effects. "
               "The caveat that remains is that perceived control in (b) is flat across "
               "methods — the panel earns its place by showing the null, not an effect.")),
    )


# ===========================================================================
# Plate 2 — subjective experience (RQ1)
# ===========================================================================
@plate("plate2", 2, "fig:subjective", "Subjective experience across the abstraction ladder",
       COL2, rq="RQ1")
def plate_subjective(ctx: Ctx, out_dir: Path) -> dict:
    dvs = [("trust_teach", "Trust after teaching (1–5)"),
           ("trust_review", "Trust after rollout (1–5)"),
           ("perceived_control", "Perceived control (1–7)"),
           ("tlx_raw", "Workload, Raw TLX (0–100)")]
    dvs = [(dv, lab) for dv, lab in dvs if dv in ctx.inc.columns]
    fig, axes = plt.subplots(1, len(dvs), figsize=(COL2, 2.6))
    axes = np.atleast_1d(axes)
    stats = {}
    for ax, (dv, lab) in zip(axes, dvs):
        stats[dv] = P.panel_method_measure(ax, ctx, dv, ylabel=lab, tiny_ticks=True)
    _letters(axes)
    fig.subplots_adjust(bottom=0.26, wspace=0.5)
    fig.text(0.5, -0.10, "Teaching method  (most concrete to most abstract)",
             ha="center", va="top", fontsize=P.PANEL_LABEL)

    tt = stats.get("trust_teach", {}).get("means", {})
    tr = stats.get("trust_review", {}).get("means", {})
    return dict(
        paths=F.save(fig, out_dir, "plate2_subjective"),
        caption=(
            "Subjective measures by teaching method, ordered from most concrete "
            "(demonstration) to most abstract (reward). Dots are individual trials, the solid "
            "marker is the mean with a 95\\% confidence interval, and faint grey lines join "
            "each participant's condition means. Panel footers report the within-participant "
            "permutation test."
            + (" Where an effect does not survive adjustment for trial position, the adjusted "
               "$p$ follows in the warning colour."
               if ctx.results.get("confounding", {}).get("confounded") else "")
            + " Axes span each instrument's full response range. "
            + BRACKET_NOTE
            + f"$N={ctx.n_sub}$ participants, {ctx.n_trials} trials."),
        commentary=(
            f"Read (a) against (b): trust before seeing the result declines across the ladder "
            f"({tt.get('demonstration', float('nan')):.2f} → {tt.get('reward', float('nan')):.2f}) "
            f"while trust after the result rises "
            f"({tr.get('demonstration', float('nan')):.2f} → {tr.get('reward', float('nan')):.2f}). "
            f"Putting the two panels side by side is the point of the plate — the reversal is "
            f"invisible if either is shown alone. Perceived control declines monotonically; "
            f"workload does not separate the methods, which is itself worth stating, since "
            f"the interfaces differ enormously in what they ask the user to do."),
    )


# ===========================================================================
# Plate 3 — the trust reversal (headline)
# ===========================================================================
@plate("plate3", 3, "fig:trust-reversal",
       "Trust reverses between teaching and seeing the result", COL2, rq="RQ1 / RQ3")
def plate_trust(ctx: Ctx, out_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.7),
                             gridspec_kw={"width_ratios": [1.05, 1, 1.05]})
    # One colour key for the whole plate, so the three panels are read as one figure
    # and no legend sits on any panel's data. Panel-level stat footers are dropped —
    # the same numbers are in the caption, where they do not compete with the marks.
    P.panel_trust_slope(axes[0], ctx, legend=False)
    axes[0].set_title("Trust at both time points", fontsize=P.PANEL_TITLE, pad=5)
    d = P.panel_trust_delta(axes[1], ctx, footer=False)
    axes[1].set_title("Change on seeing the rollout", fontsize=P.PANEL_TITLE, pad=5)
    axes[1].set_xlabel("Teaching method", fontsize=P.PANEL_LABEL)
    tv = P.panel_trust_vs_outcome(axes[2], ctx, legend=False, footer=False)
    axes[2].set_title("Does trust follow the evidence?", fontsize=P.PANEL_TITLE, pad=5)

    # (a) and (c) both show trust on the same 1-5 instrument, so they must share
    # identical limits and ticks; otherwise the eye reads a difference that is not there.
    for ax in (axes[0], axes[2]):
        F.scale_axis(ax, ctx.bounds("trust_review") or (1, 5))
        ax.set_yticks([1, 2, 3, 4, 5])

    _letters(axes)
    fig.subplots_adjust(bottom=0.22, wspace=0.42)
    F.figure_legend_below(fig, F.method_handles(), y=0.03,
                          fontsize=P.PANEL_LEGEND + 0.6)

    deltas = d.get("delta_by_method", {})
    slopes = tv.get("slopes", {})
    # Stats moved off the panels and into the caption; read them here.
    _omn = ctx.omnibus("trust_delta")
    _lrt = ((ctx.results.get("calibration", {}) or {}).get("trust_outcome_slope") or {}) \
        .get("interaction_lrt", {})
    return dict(
        paths=F.save(fig, out_dir, "plate3_trust_reversal"),
        caption=(
            "Trust measured after teaching and again after the rollout. (a) Thin lines are "
            "individual trials, thick lines are method means with 95\\% CIs. (b) The per-trial "
            "change, rollout minus teaching, with zero marked. (c) Trust "
            "against the observed rollout outcome, with the per-method slope from a mixed "
            "model with a participant random intercept. Panels (a) and (c) share the "
            "instrument's full 1--5 range. " + BRACKET_NOTE
            + (f"Method effect on the change score: $F({_omn.get('df_effect')},"
               f"{_omn.get('df_error')})={_omn.get('statistic', float('nan')):.2f}$, "
               f"{S.fmt_p(_omn.get('p')).replace('p', '$p$')}, "
               f"$\\eta^2_p={_omn.get('partial_eta_sq', float('nan')):.2f}$. "
               if _omn.get("p") is not None else "")
            + (f"Method $\\times$ outcome interaction: $\\chi^2({_lrt.get('df')})="
               f"{_lrt.get('chi2', float('nan')):.2f}$, "
               f"{S.fmt_p(_lrt.get('p')).replace('p', '$p$')}. "
               if _lrt.get("p") is not None else "")
            + f"$N={ctx.n_sub}$ participants."),
        commentary=(
            f"This is the plate the paper should be built around. Demonstration sets an "
            f"expectation the rollout punctures ({deltas.get('demonstration', float('nan')):+.2f}), "
            f"reward sets one it exceeds ({deltas.get('reward', float('nan')):+.2f}). Panel (c) "
            f"adds the mechanism: trust tracks the observed outcome at the concrete rung "
            f"({slopes.get('demonstration', float('nan')):+.2f} per unit) and is inverted at the "
            f"abstract one ({slopes.get('reward', float('nan')):+.2f}), i.e. abstraction does not "
            f"only lower trust, it decouples trust from evidence. Both claims are currently "
            f"confounded with trial order and rest on few outcome-bearing trials — the plate is "
            f"the right shape for the argument, but the argument needs the fixed "
            f"counterbalancing and the re-scoring pass behind it."),
    )


# ===========================================================================
# Plate 4 — difficulty (RQ2)
# ===========================================================================
@plate("plate4", 4, "fig:difficulty", "Method effects do not grow with task difficulty",
       COL2, rq="RQ2")
def plate_difficulty(ctx: Ctx, out_dir: Path) -> dict:
    dvs = [dv for dv in ["trust_review", "trust_teach", "perceived_control", "tlx_raw",
                         "log_time_to_spec", "deploy_confidence"]
           if dv in ctx.inc.columns and ctx.inc[dv].notna().sum() > 5]
    # Six panels in one row would put a title wider than its panel above each one.
    ncol = 3
    nrow = int(np.ceil(len(dvs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(COL2, 2.35 * nrow))
    axes = np.atleast_1d(axes).ravel()
    # One difficulty key for the whole plate rather than a legend inside panel (a),
    # which took up plot area in one panel and left the other five unlabelled.
    for ax, dv in zip(axes, dvs):
        P.panel_interaction(ax, ctx, dv, legend=False)
    for ax in axes[len(dvs):]:
        ax.set_visible(False)
    _letters(axes)
    fig.subplots_adjust(bottom=0.10, wspace=0.42, hspace=0.72)
    fig.text(0.5, -0.03, "Teaching method  (most concrete to most abstract)",
             ha="center", va="top", fontsize=P.PANEL_LABEL)
    F.figure_legend_below(fig, F.difficulty_handles(), title="Task difficulty",
                          y=-0.07, fontsize=P.PANEL_LEGEND + 0.6)

    inter_sig = [ctx.m(dv).get("label", dv) for dv in dvs
                 if (ctx.m(dv).get("interaction_permutation", {}).get("p") or 1) < C.ALPHA]
    return dict(
        paths=F.save(fig, out_dir, "plate4_difficulty"),
        caption=(
            "Teaching method by task difficulty for each measure. Points are condition means "
            "with 95\\% confidence intervals; solid grey is the medium variant, dashed red the "
            "hard variant. Footers give Freedman--Lane permutation tests of the interaction, "
            "which hold both main effects fixed. "
            f"$N={ctx.n_sub}$ participants, {ctx.n_trials} trials."),
        commentary=(
            ("The lines are close to parallel throughout" if not inter_sig else
             f"Interactions reach significance only for {', '.join(inter_sig)}")
            + ". RQ2 asked whether method differences emerge only as tasks get harder; on this "
              "evidence they do not. The honest framing is an absence of evidence: the design "
              "at its current size could only detect a very large interaction, so the "
              "sensitivity statement in Plate 7 must accompany this claim. The parallel lines "
              "are still informative — they say difficulty shifts the level of every measure "
              "without changing which method is preferred."),
    )


# ===========================================================================
# Plate 5 — calibration (RQ3)
# ===========================================================================
@plate("plate5", 5, "fig:calibration", "Non-experts cannot tell whether a policy works",
       COL2, rq="RQ3")
def plate_calibration(ctx: Ctx, out_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.5),
                             gridspec_kw={"width_ratios": [1, 0.9, 1.15]})
    rd = P.panel_reliability_diagram(axes[0], ctx)
    axes[0].set_title("Forecast vs. reality", fontsize=P.PANEL_TITLE, pad=5)
    bd = P.panel_brier_decomposition(axes[1], ctx)
    axes[1].set_title("Where the error comes from", fontsize=P.PANEL_TITLE, pad=5)
    dc = P.panel_discrimination(axes[2], ctx)
    axes[2].set_title("Can any signal separate them?", fontsize=P.PANEL_TITLE, pad=5)
    _letters(axes)
    fig.subplots_adjust(bottom=0.34, wspace=0.45)

    br = rd.get("brier", {})
    aucs = dc.get("aucs", {})
    n_out = (ctx.results.get("calibration", {}) or {}).get("n_trials_with_outcome", 0)
    return dict(
        paths=F.save(fig, out_dir, "plate5_calibration"),
        caption=(
            "Calibration of participants' judgements against the observed rollout outcome. "
            "(a) Reliability diagram: forecasts binned into equal-count bins, plotted against "
            "the observed success rate with 95\\% Wilson intervals; the dashed diagonal is "
            "perfect calibration and the rug shows individual trials. (b) Murphy decomposition "
            "of the Brier score into reliability, resolution and the task's uncertainty floor. "
            "(c) Discrimination of each available signal against the outcome, as AUC with "
            "95\\% CIs; red indicates an interval that includes chance. "
            f"Based on {n_out} trials with a recorded outcome."),
        commentary=(
            f"The central result, and the one that survives the design problems because it is "
            f"a null rather than a between-condition comparison. The Brier score "
            f"({br.get('brier', float('nan')):.3f}) sits above the uncertainty floor "
            f"({br.get('uncertainty', float('nan')):.3f}), giving a negative skill score: "
            f"participants' forecasts are worse than always predicting the base rate. Panel (b) "
            f"attributes that to reliability rather than resolution — the numbers are both "
            f"miscalibrated and undiscriminating. Panel (c) makes the practical point: no "
            f"signal available to the user "
            f"({', '.join(f'{k} {v:.2f}' for k, v in aucs.items())}) separates a policy that "
            f"will work from one that will not. That is the design gap the paper argues for."),
    )


# ===========================================================================
# Plate 6 — deploy decision and reliance (RQ4)
# ===========================================================================
@plate("plate6", 6, "fig:deploy", "The deploy decision and its failure modes",
       COL2, rq="RQ4")
def plate_deploy(ctx: Ctx, out_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.6),
                             gridspec_kw={"width_ratios": [1.1, 1, 0.95]})
    dp = P.panel_deploy_rate(axes[0], ctx, by_difficulty=True)
    axes[0].set_title("Willingness to deploy", fontsize=P.PANEL_TITLE, pad=5)
    axes[0].set_xlabel("Teaching method", fontsize=P.PANEL_LABEL)
    from matplotlib.patches import Patch
    rl = P.panel_reliance_stack(axes[1], ctx, legend="figure")
    axes[1].set_title("Was the decision right?", fontsize=P.PANEL_TITLE, pad=5)
    axes[1].set_xlabel("Teaching method", fontsize=P.PANEL_LABEL)
    sd = P.panel_sdt(axes[2], ctx)
    axes[2].set_title("Sensitivity and bias", fontsize=P.PANEL_TITLE, pad=5)
    _letters(axes)
    # Panel (a)'s "Reward" tick ran into panel (b)'s y ticks: the widest method label
    # overhangs its own axes, so the gap has to clear half a label, not zero.
    fig.subplots_adjust(bottom=0.30, wspace=0.62)
    # Both encodings used in this plate, in one row: difficulty (a) and decision
    # outcome (b). Two stacked legends left a band of dead space between them.
    F.figure_legend_below(
        fig,
        [Patch(facecolor=C.NEUTRAL_GREY, alpha=C.DIFFICULTY_ALPHA[d],
               hatch=C.DIFFICULTY_HATCH[d], label=f"{C.DIFFICULTY_LABELS[d]} difficulty")
         for d in C.DIFFICULTIES]
        + [Patch(facecolor=C.VALENCE_COLORS["good"], label="Appropriate"),
           Patch(facecolor=C.VALENCE_COLORS["bad"], label="Over-reliance"),
           Patch(facecolor=C.VALENCE_COLORS["other"], label="Under-reliance")],
        y=-0.05, ncol=5, fontsize=P.PANEL_LEGEND + 0.2)

    ar = (ctx.results.get("deploy", {}) or {}).get("appropriate_reliance", {})
    rate = dp.get("rate_by_method", {})
    return dict(
        paths=F.save(fig, out_dir, "plate6_deploy"),
        caption=(
            "Deploy decisions and appropriate reliance. (a) Proportion of trials deployed by "
            "teaching method and difficulty, with 95\\% Wilson intervals; hatched bars are the "
            "hard variant. (b) Decisions decomposed into appropriate, over-reliance "
            "(deployed a policy that failed) and under-reliance (withheld one that worked), "
            "with the 50\\% chance line marked. (c) Signal-detection sensitivity $d'$ and "
            "criterion $c$, log-linear corrected. Panels (b) and (c) use only the "
            f"{ar.get('n_with_outcome', 0)} trials with a recorded outcome."),
        commentary=(
            f"Deploy rates climb across the ladder "
            f"({', '.join(f'{C.METHOD_SHORT[m]} {rate.get(m, 0)*100:.0f}\\%' for m in C.METHODS)}), "
            f"while (b) and (c) show that the decisions carry almost no information: "
            f"{(ar.get('rate_appropriate') or {}).get('mean', 0)*100:.0f}\\% correct against a "
            f"50\\% chance baseline, $d'={sd.get('dprime', float('nan')):.2f}$. Errors run in both "
            f"directions rather than being systematically optimistic, so the story is noise "
            f"rather than over-trust. The pairing across panels is what matters for design: "
            f"people are most willing to deploy in exactly the condition where Plate 3 shows "
            f"their trust is least connected to evidence."),
    )


# ===========================================================================
# Plate 7 — validity and what the sample can support
# ===========================================================================
@plate("plate7", 7, "fig:validity", "Threats to validity and design sensitivity",
       COL2, rq="Limitations")
def plate_validity(ctx: Ctx, out_dir: Path) -> dict:
    # Panel (a) draws one row per participant, so the plate has to grow with the cohort:
    # at a fixed height the participant labels collide the moment the sample gets large
    # enough to be worth showing. FOOTER_IN is the strip under the axes (legend + the two
    # stat footers), which needs a constant height in inches whatever the plate does.
    FOOTER_IN, TITLE_IN, ROW_IN = 1.32, 0.35, 0.16
    n_rows = max(1, ctx.inc["pid"].nunique())
    _PLATE7_HEIGHT = max(2.5, FOOTER_IN + TITLE_IN + ROW_IN * n_rows)

    fig, axes = plt.subplots(1, 3, figsize=(COL2, _PLATE7_HEIGHT),
                             gridspec_kw={"width_ratios": [1.2, 1.2, 1.1]})
    om = P.panel_order_map(axes[0], ctx)
    axes[0].set_title("Which method ran when", fontsize=P.PANEL_TITLE, pad=5)
    pa = P.panel_position_adjustment(axes[1], ctx)
    axes[1].set_title("Before / after order adjustment",
                      fontsize=P.PANEL_TITLE, pad=5)
    sn = P.panel_sensitivity(axes[2], ctx)
    axes[2].set_title("What this sample can detect", fontsize=P.PANEL_TITLE, pad=5)
    _letters(axes)
    # Panel (a) needs one legible row per participant, so this plate is taller than the
    # others and grows as the cohort does. `bottom` is the fraction reserved for the
    # legend and footers, which need a fixed height in inches -- so it shrinks as the
    # figure grows, otherwise the taller plate would squeeze the rows it exists to show.
    fig.subplots_adjust(bottom=FOOTER_IN / _PLATE7_HEIGHT, wspace=0.60)

    conf = ctx.results.get("confounding", {})
    rho = conf.get("spearman_rung_vs_position", {})
    return dict(
        paths=F.save(fig, out_dir, "plate7_validity"),
        caption=(
            "Validity of the current sample. (a) Presentation order actually run: one row per "
            "participant, one block per trial, coloured by teaching method. (b) Partial "
            "$\\eta^2$ of teaching method before (grey) and after (coloured) regressing each "
            "measure on trial position within participant; green survives adjustment, red was "
            "significant and does not. (c) Smallest standardised effect detectable at 80\\% "
            "power as a function of participant count, with the current sample and the median "
            "observed effect marked."),
        commentary=(
            f"This plate belongs in the limitations section and should be written before the "
            f"results, not after. Panel (a) shows that the Williams rows occupied so far do "
            f"not span the square: demonstration runs early and language late for every "
            f"participant ($\\rho={rho.get('rho', float('nan')):.2f}$, "
            f"{S.fmt_p(rho.get('p'))}). Panel (b) shows the consequence — "
            f"{pa.get('n_lost', 0)} otherwise significant method effect(s) disappear once trial "
            f"position is removed. Panel (c) sets expectations for the full collection: at "
            f"$n={sn.get('n_now')}$ only implausibly large effects are detectable, and the "
            f"median effect observed so far would need about "
            f"{int(np.ceil(sn['n_needed'])) if np.isfinite(sn.get('n_needed', np.nan)) else '—'} "
            f"participants. Publishing (a) and (b) is what makes the rest of the paper "
            f"credible rather than hopeful."),
    )


# ===========================================================================
# Plate 8 — workload profile (single column)
# ===========================================================================
@plate("plate8", 8, "fig:workload", "Where the workload sits", COL2,
       placement="figure*", rq="RQ1")
def plate_workload(ctx: Ctx, out_dir: Path) -> dict:
    # Full text width. At COL1 this came out 3.07 in wide against ~6 in for every
    # other plate, so side by side its type rendered about twice the size. Six
    # subscales x three methods also needs the room.
    fig, ax = plt.subplots(figsize=(COL2, 2.4))
    P.panel_tlx_profile(ax, ctx)
    ax.set_title("NASA-TLX subscale profile", fontsize=P.PANEL_TITLE, pad=5)
    fig.subplots_adjust(bottom=0.30)
    prof = ctx.inc.groupby("method", observed=True)[
        [f"tlx_{s}" for s in C.TLX_SUBSCALES if f"tlx_{s}" in ctx.inc.columns]].mean()
    top = prof.mean(axis=0).idxmax()
    return dict(
        paths=F.save(fig, out_dir, "plate8_workload"),
        caption=("NASA-TLX subscale means by teaching method, with 95\\% confidence intervals. "
                 "The performance subscale is reverse-coded so that higher always means more "
                 f"workload. $N={ctx.n_sub}$ participants, {ctx.n_trials} trials."),
        commentary=(
            f"A single-column figure for the discussion. The composite TLX does not separate "
            f"the methods, but the profile does: load concentrates in "
            f"{top.replace('tlx_', '')} (grand $M={prof[top].mean():.0f}$/100) while physical "
            f"demand sits near floor for all three — expected, since every interface is "
            f"mouse-and-keyboard. This is the actionable version of the workload result: it "
            f"says which kind of effort each rung imposes, which is what an interface designer "
            f"can do something about."),
    )


# ===========================================================================
# Plate 9 — effect sizes (supplementary, single column, tall)
# ===========================================================================
@plate("plate9", 9, "fig:effects", "All pairwise method contrasts", COL2,
       placement="figure*", rq="Supplementary")
def plate_effects(ctx: Ctx, out_dir: Path) -> dict:
    n_rows = sum(len(r.get("pairwise_method", []))
                 for r in ctx.results.get("measures", {}).values())
    # Full text width, not one column. At COL1 this plate came out 4.4 x 5.7 in
    # (aspect 0.78) against 1.17-2.77 for every other plate, so at equal display
    # width its type and marks rendered about 1.4x larger than the rest of the set.
    fig, ax = plt.subplots(figsize=(COL2, min(4.8, 0.13 * n_rows + 1.1)))
    out = P.panel_forest(ax, ctx, max_rows=30)
    ax.set_title("Effect sizes, all measures", fontsize=P.PANEL_TITLE, pad=5)
    fig.subplots_adjust(bottom=0.10)
    return dict(
        paths=F.save(fig, out_dir, "plate9_effects"),
        caption=("Standardised differences for every pairwise contrast between teaching "
                 "methods, on a common axis. Bands mark the conventional small, medium and "
                 "large thresholds; diamonds survive Holm correction within their measure "
                 "family. Bars are approximate 95\\% intervals."),
        commentary=(
            f"Supplementary material rather than a main figure: "
            f"{out.get('n_significant', 0)} of {out.get('n_contrasts', 0)} contrasts survive "
            f"correction and most intervals straddle zero, which at this sample size is "
            f"expected rather than informative. Its use now is planning — contrasts sitting "
            f"near or beyond $d=0.5$ with a consistent sign are the ones worth powering for "
            f"in the pre-registration."),
    )


# ===========================================================================
# LaTeX emission
# ===========================================================================
def _tex_escape(text: str) -> str:
    """Escape only what would break LaTeX; math and \\% in captions are intentional."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" or ch == "$":
            # copy an escape sequence or a math span verbatim
            if ch == "$":
                j = text.find("$", i + 1)
                if j > 0:
                    out.append(text[i:j + 1]); i = j + 1; continue
            out.append(ch); i += 1
            if i < len(text):
                out.append(text[i]); i += 1
            continue
        if ch == "&":
            out.append("\\&")
        elif ch == "_":
            out.append("\\_")
        elif ch == "#":
            out.append("\\#")
        elif ch == "→":
            out.append("$\\rightarrow$")
        elif ch == "×":
            out.append("$\\times$")
        elif ch == "≈":
            out.append("$\\approx$")
        elif ch == "−":
            out.append("$-$")
        elif ch in "–—":
            out.append("--")
        elif ch == " ":
            out.append("\\,")
        elif ch in "“”":
            out.append("''")
        elif ch in "‘’":
            out.append("'")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def write_latex(out_dir: Path, manifest: list[dict]) -> None:
    caps, figs = [], []
    caps.append("% Auto-generated by the analysis pipeline. Do not edit by hand:")
    caps.append("% re-running the pipeline overwrites this file with the current numbers.")
    caps.append("% \\input{captions.tex} then use \\PlateNCaption in your own figure block,")
    caps.append("% or \\input{figures.tex} to get complete figure environments.")
    caps.append("")
    figs.append("% Auto-generated by the analysis pipeline. Do not edit by hand.")
    figs.append("% Copy the PDFs from 05_plates/ next to your .tex, or point \\graphicspath here.")
    figs.append("")

    for m in manifest:
        if m["status"] != "ok":
            continue
        pdf = next((Path(p).name for p in m["paths"] if p.endswith(".pdf")), "")
        cmd = f"\\Plate{_roman(m['number'])}Caption"
        caps.append(f"\\newcommand{{{cmd}}}{{{_tex_escape(m['caption'])}}}")
        caps.append("")
        star = m["placement"] == "figure*"
        width = "\\textwidth" if star else "\\columnwidth"
        figs.append(f"\\begin{{{m['placement']}}}[t]")
        figs.append(f"  \\centering")
        figs.append(f"  \\includegraphics[width={width}]{{{pdf}}}")
        figs.append(f"  \\caption{{{cmd}}}")
        figs.append(f"  \\label{{{m['label']}}}")
        figs.append(f"\\end{{{m['placement']}}}")
        figs.append("")

    (out_dir / "captions.tex").write_text("\n".join(caps))
    (out_dir / "figures.tex").write_text("\n".join(figs))


def _roman(n: int) -> str:
    return ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven",
            "Eight", "Nine", "Ten"][n] if n < 11 else str(n)


def write_markdown(out_dir: Path, manifest: list[dict]) -> None:
    L = ["# Paper plates", "",
         "Composite figures sized for the ACM two-column grid. Plate numbers and `\\label` "
         "keys are stable across runs — a `\\ref` in the manuscript keeps pointing at the "
         "same figure as data is added.", "",
         "| Plate | Label | Width | Covers | File |", "|---|---|---|---|---|"]
    for m in manifest:
        if m["status"] != "ok":
            L.append(f"| {m['number']} | `{m['label']}` | — | {m['rq']} | "
                     f"*{m['status']}: {m.get('reason', m.get('error', ''))}* |")
            continue
        pdf = next((Path(p).name for p in m["paths"] if p.endswith(".pdf")), "")
        w = "2-col" if m["placement"] == "figure*" else "1-col"
        L.append(f"| {m['number']} | `{m['label']}` | {w} | {m['rq']} | `{pdf}` |")
    L += ["", "---", ""]
    for m in manifest:
        L.append(f"## Plate {m['number']} — {m['title']}")
        L.append(f"*{m['rq']} · `\\ref{{{m['label']}}}`*")
        L.append("")
        if m["status"] != "ok":
            L.append(f"> **{m['status'].upper()}** — {m.get('reason', m.get('error', ''))}")
            L.append("")
            continue
        png = next((Path(p).name for p in m["paths"] if p.endswith(".png")), "")
        L.append(f"![Plate {m['number']}]({png})")
        L.append("")
        L.append(f"**Caption.** {m['caption']}")
        L.append("")
        L.append(f"**Why this plate, and how to use it.** {m['commentary']}")
        L.append("")
    (out_dir / "captions.md").write_text("\n".join(L))


# ===========================================================================
# Stage entry point
# ===========================================================================
def run(run_obj: Run, tidy: pd.DataFrame | None = None,
        results: dict | None = None) -> list[dict]:
    F.use_style()
    out_dir = run_obj.dir("plates")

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
    for spec in sorted(PLATE_REGISTRY, key=lambda s: s["number"]):
        meta = {k: v for k, v in spec.items() if k != "fn"}
        try:
            out = spec["fn"](ctx, out_dir)
        except Exception as exc:
            manifest.append({**meta, "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not out:
            manifest.append({**meta, "status": "skipped",
                             "reason": "required measures absent from this dataset"})
            continue
        problems = list(F.save.last_layout_problems)
        manifest.append({**meta, "status": "ok", **out,
                         "layout_problems": problems})

    (out_dir / "plate_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    write_latex(out_dir, manifest)
    write_markdown(out_dir, manifest)
    ok = sum(1 for m in manifest if m["status"] == "ok")
    n_layout = sum(len(m.get("layout_problems", [])) for m in manifest)
    run_obj.record_stage("plates", n_plates=ok, n_skipped=len(manifest) - ok,
                         layout_problems=n_layout)
    return manifest
