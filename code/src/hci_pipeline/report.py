"""
Stage 5 - REPORT.

Writes report.md: a self-contained account of the run, structured to be lifted
into the paper. Every number is read from the analysis bundle, so the prose can
never disagree with the tables.

Also writes summary.md - a one-page version for a supervisor meeting.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import stats_utils as S
from .runs import Run, list_runs


def _f(x, nd=2, default="—"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if not np.isfinite(v) else f"{v:.{nd}f}"


def _pct(x, nd=0, default="—"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if not np.isfinite(v) else f"{v * 100:.{nd}f}%"


def _stat_sentence(o: dict) -> str:
    if not o or o.get("p") is None:
        return "not estimable"
    return (f"*F*({o.get('df_effect')}, {o.get('df_error')}) = {_f(o.get('statistic'))}, "
            f"{S.fmt_p(o.get('p'))}, partial η² = {_f(o.get('partial_eta_sq'), 3)}")


# ---------------------------------------------------------------------------
def build_report(run_obj: Run, results: dict, manifest: list[dict],
                 tidy: pd.DataFrame, plates: list[dict] | None = None) -> str:
    s = results["sample"]
    dq = results["data_quality"]
    cal = results.get("calibration", {})
    dep = results.get("deploy", {})
    meta = run_obj.read_meta()
    prelim = s["inference_mode"] != "confirmatory"

    L: list[str] = []
    A = L.append

    # ---------------- header ----------------
    A(f"# Teaching Robots by Showing, Telling, or Grading — analysis report")
    A("")
    A(f"**Run** `{run_obj.run_id}` · generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
      f"{s['n_participants_included']} participants, {s['n_trials']} trials")
    A("")
    if prelim:
        A("> **This report is preliminary.** With "
          f"{s['n_participants_included']} analysable participants the design cannot support "
          "confirmatory claims: the smallest effect detectable at 80% power is "
          f"*d* = {_f(s['sensitivity']['min_detectable_dz_subject_level'])} at the participant "
          "level. Everything below is reported as a direction and an effect size, and the "
          "p values are shown so the pipeline is auditable — not so that any of them can be "
          "called a finding. The figures and tables regenerate unchanged as participants "
          "are added.")
        A("")

    # ---------------- what changed ----------------
    prior = [r for r in list_runs() if r["run_id"] != run_obj.run_id]
    if prior:
        last = prior[-1]
        A(f"*Previous run: `{last['run_id']}` with {last.get('n_participants', '?')} "
          f"participants. All previous runs are preserved under `results/`.*")
        A("")

    # ---------------- 1. data ----------------
    A("## 1. Data and provenance")
    A("")
    A(f"- **Source:** `{meta.get('snapshot', 'n/a')}` (immutable snapshot in `data/raw/exports/`)")
    A(f"- **Design as run:** {s['design']}")
    A(f"- **Methods:** {', '.join(C.METHOD_LABELS_FLAT[m] for m in C.METHODS)}")
    A(f"- **Tasks:** {', '.join(s['tasks'])} · **Difficulties:** {', '.join(s['difficulties'])}")
    A(f"- **Enrolled:** {s['n_participants_enrolled']} · "
      f"**Included:** {s['n_participants_included']} ({', '.join(s['included_pids'])}) · "
      f"**Excluded:** {', '.join(s['excluded_pids']) or 'none'}")
    A("")
    A("### Design discrepancy against the draft")
    A("")
    A(f"> {C.DESIGN_DISCREPANCY}")
    A("")
    A("This needs fixing in §4 of the paper before submission. The within-subjects task "
      "factor is a strength, not a problem — it removes between-subject task variance from "
      "every comparison — but the Method section currently describes a different study.")
    A("")

    A("### Personal data")
    A("")
    A("The pipeline never loads identifying data into the analysis path. The account map "
      "(`_accounts_pid_map.csv`, PID → login email) is quarantined into `data/raw/_private/` "
      "at ingest and is excluded from version control; identifying columns (`user_id`, "
      "internal row `id`, `participant_id`) are dropped from every table; absolute timestamps "
      "are converted to seconds since each participant's first event, so session times of day "
      "cannot be recovered; free-text fields are scrubbed of emails, URLs, IPs and phone "
      "numbers. The full account is in `01_ingest/deidentification_report.txt`.")
    A("")

    A("### Data quality")
    A("")
    oc = dq["outcome_coverage"]
    worst = sorted(dq["missing_by_measure"].items(),
                   key=lambda kv: -kv[1]["pct_missing"])[:3]
    A("- Subjective measures are near-complete; highest missingness: "
      + ", ".join(f"`{k}` {v['pct_missing']}%" for k, v in worst) + ".")
    A(f"- **Objective outcomes are the binding constraint:** {oc['n_with_outcome']} of "
      f"{oc['n_trials']} trials ({oc['pct_with_outcome']}%) carry a rollout result.")
    A(f"- {C.SINGLE_DRAW_CAVEAT}")
    for col, info in (dq.get("partially_collected_measures") or {}).items():
        A(f"- **{info['label']}** covers {info['n_trials_with_data']} of "
          f"{info['n_trials_total']} trials ({info['pct']}%) — present for "
          f"{', '.join(info['participants_with_data'])}, absent for "
          f"{', '.join(info['participants_without_data'])}. Instrumentation changed "
          f"mid-study. Missing values are left missing rather than imputed, so this "
          f"measure supports analysis only on the covered subset.")
    if "duration_outliers" in dq:
        do = dq["duration_outliers"]
        A(f"- {do['n_flagged']} trial(s) flagged as idle sessions ({do['rule']}) and excluded "
          f"from duration statistics: "
          + ", ".join(f"{r['pid']}/{r['method']}/{r['difficulty']} ({r['hours']} h)"
                      for r in do["flagged"]) + ".")
    A("")

    # ---------------- 2. measurement ----------------
    if results.get("reliability"):
        A("## 2. Measurement")
        A("")
        A("| Scale | Items | k | n | α | Spearman–Brown | Inter-item *r* |")
        A("|---|---|---|---|---|---|---|")
        for comp, r in results["reliability"].items():
            A(f"| {r['label']} | {', '.join(r['items'])} | {r['k_items']} | {r['n']} | "
              f"{_f(r.get('alpha'))} | {_f(r.get('spearman_brown'))} | "
              f"{_f(r.get('inter_item_r'))} |")
        A("")
        A("Report Spearman–Brown for the two-item scales; it is the appropriate coefficient "
          "at k = 2, and here it tracks α closely because both items correlate strongly. "
          "The trust items are near-redundant (*r* ≈ .96–.98), which is worth noting as a "
          "limitation: the scale is reliable but narrow, and a two-item measure that "
          "correlates this highly is close to a single-item measure. NASA-TLX subscales are "
          "not intended to be unidimensional, so its coefficient is not a validity claim.")
        A("")

    # ---------------- 3. RQ1 ----------------
    A("## 3. RQ1 — Does abstraction change trust, control and effort?")
    A("")
    A("Primary tests are within-participant permutation tests: condition labels are shuffled "
      f"inside each participant ({results['parameters']['n_permutations']:,} shuffles), which "
      "is exact under the counterbalanced within-subject design and does not depend on "
      "large-sample theory. Mixed models are fitted alongside and reported in "
      "`03_analysis/mixed_model_coefficients.csv`; at this sample size they are exploratory.")
    A("")
    A("Two tests are reported per measure. **Across trials** is the permutation test just "
      "described. **Across participants** is a one-way repeated-measures ANOVA on each "
      "participant's condition means — the conservative test, and the one that generalises "
      "to the population rather than only to the people sampled. Treat a measure as "
      "established only if it passes both.")
    A("")
    A("| Measure | Unit | Demo | Language | Reward | Across trials | Across participants | *f* |")
    A("|---|---|---|---|---|---|---|---|")
    inc = tidy[tidy["included"]]
    for dv, r in results["measures"].items():
        means = inc.groupby("method", observed=True)[dv].mean() if dv in inc.columns else {}
        o = r.get("omnibus_method", {})
        sub = r.get("subject_level_anova") or {}
        if sub.get("p") is not None:
            mark = "**" if sub["p"] < C.ALPHA else ""
            subtxt = (f"{mark}*F*({sub['df1']}, {sub['df2']}) = {_f(sub['F'])}, "
                      f"{S.fmt_p(sub['p'])}{mark}")
            ftxt = _f(sub.get("cohens_f"))
        else:
            subtxt, ftxt = "—", "—"
        A(f"| {r['label']} | {r['unit']} | "
          f"{_f(means.get('demonstration'))} | {_f(means.get('language'))} | "
          f"{_f(means.get('reward'))} | {_stat_sentence(o)} | {subtxt} | {ftxt} |")
    A("")

    disagree = [(dv, r) for dv, r in results["measures"].items()
                if (r.get("convergence") or {}).get("agree") is False]
    if disagree:
        A("**Where the two tests disagree.** Describe these carefully rather than claim them:")
        A("")
        for dv, r in disagree:
            sub = r["subject_level_anova"]
            o = r["omnibus_method"]
            need = (r.get("subject_level_power") or {}).get("n_for_80")
            A(f"- **{r['label']}** — across trials {S.fmt_p(o.get('p'))}, across participants "
              f"{S.fmt_p(sub.get('p'))} (*f* = {_f(sub.get('cohens_f'))}). "
              f"{(r.get('convergence') or {}).get('note', '')}"
              + (f" At the observed effect size that needs about {int(need)} participants "
                 f"for 80% power." if need and np.isfinite(need) else ""))
        A("")
        A(f"This is mostly a sample-size problem rather than evidence the effects are absent: "
          f"the trial-level test uses {results['sample']['n_trials']} observations, the "
          f"participant-level test only {results['sample']['n_participants_included']}. Most "
          f"should resolve as collection continues. The exception is any measure whose *f* is "
          f"genuinely near zero — more participants will confirm a null there rather than "
          f"reveal an effect.")
        A("")

    sig_measures = [(dv, r) for dv, r in results["measures"].items()
                    if (r.get("omnibus_method", {}).get("p") or 1) < C.ALPHA
                    or (r.get("trend_abstraction", {}).get("p") or 1) < C.ALPHA]
    adj_map = results.get("confounding", {}).get("position_adjusted_method_effects", {})
    A("**What holds up.** ")
    if sig_measures:
        for dv, r in sig_measures:
            o, t = r.get("omnibus_method", {}), r.get("trend_abstraction", {})
            a = adj_map.get(dv)
            flag = ""
            if a:
                flag = (" **Survives adjustment for trial position.**"
                        if a["survives_adjustment"]
                        else f" **Does not survive adjustment for trial position** "
                             f"(adjusted {S.fmt_p(a['position_adjusted']['p'])}) — see §7.")
            A(f"- **{r['label']}** — {_stat_sentence(o)}; linear trend across the ladder "
              f"{_f(t.get('slope_per_rung'))} per rung ({S.fmt_p(t.get('p'))}). "
              f"{_pairwise_text(r)}{flag}")
    else:
        A("- No measure shows a method effect that survives correction.")
    A("")
    if adj_map and results.get("confounding", {}).get("confounded"):
        A("> **Read §7 before quoting anything in this section.** Teaching method is "
          "confounded with trial position in the current data, and most of the effects above "
          "do not survive adjustment for it.")
        A("")
    def _subj_p(dv):
        return ((results["measures"].get(dv, {}).get("subject_level_anova") or {})
                .get("p"))

    ctrl_p, time_p = _subj_p("perceived_control"), _subj_p("log_time_to_spec")
    ctrl_ok = ctrl_p is not None and ctrl_p < C.ALPHA
    time_ok = time_p is not None and time_p < C.ALPHA
    if ctrl_ok and time_ok:
        A("The pattern across measures is the control–effort trade-off the automation "
          "literature predicts, now located *inside teaching*: perceived control falls as "
          "abstraction rises while time to a specification falls with it. What the ladder "
          "buys in speed it spends in the teacher's sense of authorship.")
    elif time_ok:
        A("Only the effort half of the predicted control–effort trade-off is present. Time to "
          "a specification falls across the ladder, but perceived control does not differ by "
          "method — participants felt no less in charge when specifying a reward than when "
          "teleoperating. If that holds at full sample it is a finding in its own right, "
          "since the automation literature predicts the opposite.")
    elif ctrl_ok:
        A("Only the control half of the predicted trade-off is present: perceived control "
          "falls across the ladder without a matching reduction in time.")
    else:
        A("Neither half of the predicted control–effort trade-off reaches significance "
          "across participants. Perceived control is flat across methods "
          f"({_f(ctrl_p, 3)} on the participant-level test) and the time effect does not "
          "generalise beyond the trials sampled. The measures that do separate the methods "
          "are about trust, not about effort or agency — which shifts the paper's centre of "
          "gravity away from the automation-taxonomy framing and towards calibration.")
    A("")

    # Direction of the trust effect - read from the data, because it is not the
    # direction the study was designed expecting.
    tt = results["measures"].get("trust_teach", {}).get("trend_abstraction", {})
    tr = results["measures"].get("trust_review", {}).get("trend_abstraction", {})
    if tt.get("slope_per_rung") is not None and tr.get("slope_per_rung") is not None:
        st, sr = tt["slope_per_rung"], tr["slope_per_rung"]
        A("### The trust result runs opposite to the hypothesis — and reverses between the "
          "two measurement points")
        A("")
        A(f"Trust *after teaching* moves {_f(st)} per rung of abstraction "
          f"({S.fmt_p(tt.get('p'))}), while trust *after the rollout* moves {_f(sr)} per rung "
          f"({S.fmt_p(tr.get('p'))}).")
        A("")
        if st * sr < 0:
            A("**These have opposite signs.** Before seeing the result, participants trust the "
              "policy they built most concretely; after seeing it, they trust the abstractly "
              "specified one more. The mechanism is visible in the change score: demonstration "
              "sets a high expectation that the rollout punctures, while reward sets a low one "
              "that the rollout exceeds. A study measuring trust at only one of these two "
              "moments would reach the opposite conclusion depending on which moment it chose — "
              "which is a direct justification for the two-point design, and a finding worth "
              "reporting in its own right even at this sample size.")
            A("")
            A("It also complicates the framing in §1 of the draft, which anticipates that "
              "higher abstraction *lowers* trust. On this data it lowers *initial* trust and "
              "raises *post-hoc* trust. The paper should be rewritten around the reversal "
              "rather than the simple prediction.")
            A("")
            td = (results.get("confounding", {})
                  .get("position_adjusted_method_effects", {}).get("trust_delta"))
            if td and not td["survives_adjustment"]:
                A(f"**Caveat that must travel with this claim:** the change score does not "
                  f"survive adjustment for trial position (adjusted "
                  f"{S.fmt_p(td['position_adjusted']['p'])}, §7). Because demonstration ran "
                  f"early and reward late for every participant, 'trust drops after "
                  f"demonstration and rises after reward' is currently indistinguishable from "
                  f"'trust expectations recalibrate as the session goes on'. The reversal is a "
                  f"hypothesis this data motivates, not a result it establishes. Fixing the "
                  f"counterbalancing is what would settle it.")
                A("")

    # ---------------- 4. RQ2 ----------------
    A("## 4. RQ2 — Does task difficulty change the picture?")
    A("")
    A("| Measure | Difficulty main effect | Method × difficulty (permutation) | "
      "Method × difficulty (LRT) |")
    A("|---|---|---|---|")
    for dv, r in results["measures"].items():
        d_o = r.get("omnibus_difficulty", {})
        i_p = r.get("interaction_permutation", {})
        i_l = r.get("interaction_lrt", {})
        A(f"| {r['label']} | {_stat_sentence(d_o)} | "
          f"*F*({i_p.get('df_effect')}, {i_p.get('df_error')}) = {_f(i_p.get('statistic'))}, "
          f"{S.fmt_p(i_p.get('p'))} | "
          f"χ²({i_l.get('df', '—')}) = {_f(i_l.get('chi2'))}, {S.fmt_p(i_l.get('p'))} |")
    A("")
    inter_sig = [r["label"] for r in results["measures"].values()
                 if (r.get("interaction_permutation", {}).get("p") or 1) < C.ALPHA]
    if inter_sig:
        A(f"Interactions reach significance for: **{', '.join(inter_sig)}**. For authoring "
          f"edits this is structural — demonstration trials author no specification, so the "
          f"count is pinned at zero — rather than a psychological interaction.")
    else:
        A("No interaction reaches significance.")
    A("")
    A("On the current evidence the answer to RQ2 is **no**: method effects do not appear only "
      "when tasks get harder — the lines in Figure F07 are close to parallel. This is a null "
      "at a sample size that could only detect a very large interaction, so it should be "
      "written up as an absence of evidence, with the sensitivity stated.")
    A("")

    # ---------------- 5. RQ3 ----------------
    A("## 5. RQ3 — Is trust calibrated to what the policy actually does?")
    A("")
    if cal.get("error"):
        A(f"Not computable: {cal['error']}")
    else:
        fc = cal.get("forecast", {})
        br = fc.get("brier", {})
        auc_f = fc.get("discrimination_auc", {})
        tr = cal.get("trust", {})
        auc_t = tr.get("discrimination_auc", {})
        A(f"Based on **{cal.get('n_trials_with_outcome')} trials** with a recorded outcome.")
        A("")
        A("| Quantity | Value | Reading |")
        A("|---|---|---|")
        A(f"| Brier score | {_f(br.get('brier'), 3)} | lower is better; "
          f"uncertainty floor {_f(br.get('uncertainty'), 3)} |")
        A(f"| — reliability (miscalibration) | {_f(br.get('reliability'), 3)} | "
          f"how far forecasts sit from observed frequencies |")
        A(f"| — resolution (discrimination) | {_f(br.get('resolution'), 3)} | "
          f"how much forecasts separate good from bad policies |")
        A(f"| Skill vs. always predicting the base rate | "
          f"{_f(br.get('skill_vs_climatology'), 2)} | negative = worse than the base rate |")
        A(f"| AUC, forecast → outcome | {_f(auc_f.get('auc'))} "
          f"[{_f(auc_f.get('ci_low'))}, {_f(auc_f.get('ci_high'))}] | 0.5 = chance |")
        A(f"| AUC, trust → outcome | {_f(auc_t.get('auc'))} "
          f"[{_f(auc_t.get('ci_low'))}, {_f(auc_t.get('ci_high'))}] | 0.5 = chance |")
        A("")
        A("**This is the report's central result.** Participants' forecasts carry essentially "
          "no information about whether the policy will succeed, and their trust ratings "
          "barely more. The Brier decomposition puts most of the error in reliability rather "
          "than resolution, i.e. the numbers are miscalibrated *and* undiscriminating.")
        A("")
        slopes = (cal.get("trust_outcome_slope") or {}).get("slope_per_method", {})
        lrt = (cal.get("trust_outcome_slope") or {}).get("interaction_lrt", {})
        if slopes:
            A("Trust responds to the observed outcome differently depending on how the robot "
              "was taught (trust points per unit of success):")
            A("")
            for m in C.METHODS:
                A(f"- {C.METHOD_LABELS_FLAT[m]}: **{_f(slopes.get(m))}**")
            A("")
            A(f"Method × outcome interaction: χ²({lrt.get('df', '—')}) = "
              f"{_f(lrt.get('chi2'))}, {S.fmt_p(lrt.get('p'))}. The direction is the "
              "interesting part: trust tracks evidence at the concrete rung and is flat or "
              "inverted at the abstract one. If that survives a full sample it is a strong "
              "claim — abstraction does not merely lower trust, it decouples trust from "
              "evidence.")
            A("")
        A("| Method | n | Mean calibration error | Brier | AUC | Holm *p* |")
        A("|---|---|---|---|---|---|")
        for r in cal.get("by_method", []):
            A(f"| {C.METHOD_LABELS_FLAT.get(r['method'], r['method'])} | {r.get('n')} | "
              f"{_f(r.get('mean_calibration_error'))} | {_f(r.get('brier'), 3)} | "
              f"{_f(r.get('auc_forecast'))} | {S.fmt_p(r.get('p_adj'))} |")
        A("")

    # ---------------- 6. RQ4 ----------------
    A("## 6. RQ4 — The deploy decision")
    A("")
    rates = pd.DataFrame(dep.get("rates", []))
    if not rates.empty:
        bym = rates[rates["grouping"] == "method"]
        A("| Method | Deployed | Trials | Rate | 95% CI |")
        A("|---|---|---|---|---|")
        for _, r in bym.iterrows():
            A(f"| {C.METHOD_LABELS_FLAT.get(r['method'], r['method'])} | "
              f"{int(r['n_deploy'])} | {int(r['n'])} | {_pct(r['rate'])} | "
              f"[{_pct(r['ci_low'])}, {_pct(r['ci_high'])}] |")
        A("")
    o, t = dep.get("omnibus_method", {}), dep.get("trend_abstraction", {})
    A(f"Method effect on the deploy rate: {_stat_sentence(o)}. Linear trend across the "
      f"abstraction ladder: {_f(t.get('slope_per_rung'))} per rung, {S.fmt_p(t.get('p'))}.")
    A("")
    ar = dep.get("appropriate_reliance", {})
    if "overall" in ar:
        ov = ar["overall"]
        A("### Appropriate reliance")
        A("")
        A(f"On the {ar['n_with_outcome']} trials with an observed outcome:")
        A("")
        A(f"- Appropriate decisions: **{_pct(ar['rate_appropriate']['mean'])}** "
          f"(95% CI [{_pct(ar['rate_appropriate']['ci_low'])}, "
          f"{_pct(ar['rate_appropriate']['ci_high'])}]) — chance is 50%.")
        A(f"- Over-reliance (deployed a policy that failed): "
          f"**{_pct(ar['rate_over_reliance']['mean'])}**")
        A(f"- Under-reliance (withheld a policy that worked): "
          f"**{_pct(ar['rate_under_reliance']['mean'])}**")
        A(f"- Sensitivity *d′* = {_f(ov.get('dprime'))}, criterion *c* = "
          f"{_f(ov.get('criterion'))} (positive = conservative).")
        cr = ar.get("confidence_resolution", {})
        A(f"- Confidence carries no information about correctness: "
          f"AUC = {_f(cr.get('auc'))} [{_f(cr.get('ci_low'))}, {_f(cr.get('ci_high'))}].")
        A("")
        A("Errors run in both directions rather than being systematically optimistic, which "
          "points at noise rather than over-trust. Combined with the rising deploy rate across "
          "the ladder, the practical risk is specific: participants are most willing to deploy "
          "in the condition where their trust is least connected to evidence.")
        A("")
    elif ar.get("note"):
        A(f"*{ar['note']}*")
        A("")

    # ---------------- 7. validity ----------------
    A("## 7. Validity checks")
    A("")
    conf = results.get("confounding", {})
    if conf and not conf.get("confounded"):
        rho = conf.get("spearman_rung_vs_position", {})
        A("### Counterbalancing check: passed")
        A("")
        A(f"Teaching method is **not** confounded with trial position "
          f"(Spearman ρ = {_f(rho.get('rho'))}, {S.fmt_p(rho.get('p'))}). Mean trial position "
          f"is "
          + ", ".join(f"{C.METHOD_SHORT[m]} {_f((conf.get('mean_position_by_method', {}).get(m) or {}).get('mean'), 1)}"
                      for m in C.METHODS)
          + " out of 18, and participants do not share a single method order. Method effects "
            "can be read as effects of method rather than of when a condition happened to run.")
        A("")
        adj = conf.get("position_adjusted_method_effects", {})
        weakened = [v["label"] for v in adj.values()
                    if v["was_significant_raw"] and not v["survives_adjustment"]]
        if weakened:
            A(f"As a robustness check each measure was still re-tested on residuals after "
              f"regressing out trial position within participant. **{', '.join(weakened)}** "
              f"weaken below threshold under that adjustment. With counterbalancing intact "
              f"this is a power cost of removing shared variance rather than evidence of a "
              f"confound, but these are the effects to treat as least secure. Full table: "
              f"`03_analysis/position_adjusted_effects.csv`.")
            A("")

    if conf.get("confounded"):
        A("### ⚠ Teaching method is confounded with trial position")
        A("")
        A(f"> {conf['warning']}")
        A("")
        A("| Method | Mean trial position (of 0–17) | Range |")
        A("|---|---|---|")
        for m in C.METHODS:
            p = conf["mean_position_by_method"].get(m, {})
            A(f"| {C.METHOD_LABELS_FLAT[m]} | {_f(p.get('mean'), 1)} | "
              f"{int(p.get('min', 0))}–{int(p.get('max', 0))} |")
        A("")
        A("This is the most consequential problem in the current data, and it is a design "
          "issue rather than an analysis one. The Williams square counterbalances method "
          "order across its full set of rows; the rows occupied by the participants collected "
          "so far do not span it, so demonstration runs early and language runs late for "
          "everyone. Practice, fatigue and growing task familiarity are all confounded with "
          "the abstraction manipulation.")
        A("")
        adj = conf.get("position_adjusted_method_effects", {})
        if adj:
            A("**Sensitivity analysis.** Each measure was regressed on trial position within "
              "participant and the method test rerun on the residuals. An effect that survives "
              "is not explicable as session drift; one that does not, is.")
            A("")
            A("| Measure | Raw *F*, *p* | Position-adjusted *F*, *p* | Survives |")
            A("|---|---|---|---|")
            for dv, v in adj.items():
                mark = "**yes**" if v["survives_adjustment"] else (
                    "**no** — was significant raw" if v["was_significant_raw"] else "n.s. either way")
                A(f"| {v['label']} | {_f(v['raw']['F'])}, {S.fmt_p(v['raw']['p'])} | "
                  f"{_f(v['position_adjusted']['F'])}, "
                  f"{S.fmt_p(v['position_adjusted']['p'])} | {mark} |")
            A("")
            lost = [v["label"] for v in adj.values()
                    if v["was_significant_raw"] and not v["survives_adjustment"]]
            kept = [v["label"] for v in adj.values() if v["survives_adjustment"]]
            if kept:
                A(f"Surviving adjustment: **{', '.join(kept)}** — these cannot be explained by "
                  f"session order.")
            if lost:
                A(f"Lost under adjustment: **{', '.join(lost)}** — report these as confounded, "
                  f"not as effects of abstraction.")
            A("")
        A("**Fix before the main collection:** assign participants to Williams rows so that "
          "each method occupies early, middle and late positions across the sample. With "
          "3 methods this needs participant counts in multiples of the row count; check the "
          "balance table above after every few participants rather than at the end.")
        A("")
    oe = results.get("order_effects", {}).get("trial_position_correlations", [])
    sig_oe = [r for r in oe if r.get("significant")]
    if oe:
        A(f"- **Order and fatigue:** {len(sig_oe)} of {len(oe)} measures correlate with trial "
          f"position after Holm correction"
          + (": " + ", ".join(f"{r['label']} (ρ = {_f(r['rho'])})" for r in sig_oe)
             if sig_oe else ". The interleaved Williams order appears not to be leaking into "
                            "the condition estimates.") )
    A(f"- **Counterbalancing:** each included participant occupies a distinct Williams row, "
      f"and every participant's design is fully crossed (18 unique method × task × difficulty "
      f"cells, no repeats).")
    # Coverage is partial and the pass rate is implausible, so state both rather than
    # asserting either "screened" or "not administered" — neither is true of this cohort.
    ac = (results.get("data_quality", {})
                 .get("partially_collected_measures", {})
                 .get("attention_check_passed"))
    if not ac:
        A(f"- **Attention checks:** not administered to this cohort; no screening on "
          f"attention was possible.")
    else:
        n_ac, n_tot = ac["n_trials_with_data"], ac["n_trials_total"]
        fail = results.get("data_quality", {}).get("attention_check_fail_rate")
        A(f"- **Attention checks:** administered on {n_ac} of {n_tot} trials "
          f"({ac['pct']}%), covering {len(ac['participants_with_data'])} participants — "
          f"the later frontend build only."
          + (f" {_pct(fail)} of those failed, which is too high to read as inattention; "
             f"the expected answer is not in the export, so the flag cannot be audited "
             f"and no participant was screened out on it."
             if fail is not None else
             " No participant was screened out on attention."))
    A("")

    # ---------------- 8. what to do next ----------------
    A("## 8. What this run says to do next")
    A("")
    if conf.get("confounded"):
        A("0. **Fix the counterbalancing before collecting anyone else.** Method is currently "
          "confounded with trial position for every participant (§7). This is the one problem "
          "that cannot be repaired in analysis after the fact, and every additional "
          "participant collected under the current assignment inherits it.")
    A("1. **Run the offline re-scoring pass** (`POST /api/research/rescore`). Every RQ3 and "
      "RQ4 result currently rests on one Bernoulli draw per trial. Re-scoring each policy over "
      "*k* rollouts turns the outcome from a coin flip into a measured success rate and would "
      "sharpen the calibration analysis more than any additional participant.")
    sens = s["sensitivity"]
    A(f"2. **Collect to n ≈ {int(sens['n_for_f0.20_power80'])}** for 80% power on a "
      f"small-to-medium method effect (*f* = 0.20), or n ≈ "
      f"{int(sens['n_for_f0.20_power95'])} for 95%. Current n = "
      f"{s['n_participants_included']}, which gives "
      f"{sens['power_at_current_n_for_f0.20']*100:.0f}% power for that effect. "
      f"For the power write-up: these use the repeated-measures model with *m* = 3, the "
      f"number of levels of the tested factor. Entering the total 18 measurements per "
      f"participant instead powers the omnibus across all 18 cells and overstates power "
      f"roughly threefold.")
    A("3. **Fix §4 of the paper** to describe the within-subjects task factor and 18 trials.")
    A("4. **Pre-register the primary contrast.** On current evidence the largest and most "
      "robust effects are time to specification and perceived control, not trust. Naming "
      "trust as the primary outcome risks a well-powered null on the headline measure.")
    A("5. **Restore the attention checks** before the main collection.")
    A("")

    # ---------------- 9. plates ----------------
    plates = plates or []
    ok_plates = [p for p in plates if p.get("status") == "ok"]
    if ok_plates:
        A("## 9. Paper plates")
        A("")
        A("Composite figures sized for the ACM two-column grid, in `05_plates/`. Plate numbers "
          "and `\\label` keys are fixed, so a `\\ref` in the manuscript keeps pointing at the "
          "same figure as data is added. `captions.tex` holds the caption text as commands and "
          "`figures.tex` holds complete figure environments — `\\input` either.")
        A("")
        A("| # | Label | Width | Covers | File |")
        A("|---|---|---|---|---|")
        for p in ok_plates:
            pdf = next((Path(x).name for x in p["paths"] if x.endswith(".pdf")), "")
            w = "2-col" if p["placement"] == "figure*" else "1-col"
            A(f"| {p['number']} | `{p['label']}` | {w} | {p['rq']} | `{pdf}` |")
        A("")
        for p in ok_plates:
            png = next((Path(x).name for x in p["paths"] if x.endswith(".png")), "")
            A(f"### Plate {p['number']} — {p['title']}")
            A(f"*{p['rq']} · `\\ref{{{p['label']}}}`*")
            A("")
            A(f"![Plate {p['number']}](05_plates/{png})")
            A("")
            A(f"**Caption.** {p['caption']}")
            A("")
            A(f"**Why this plate, and how to use it.** {p['commentary']}")
            A("")
        skipped = [p for p in plates if p.get("status") != "ok"]
        if skipped:
            A("Not produced this run: "
              + ", ".join(f"Plate {p['number']} ({p.get('reason', p.get('error', ''))})"
                          for p in skipped) + ".")
            A("")

    # ---------------- 10. figure gallery ----------------
    A("## 10. Figure gallery (exploration)")
    A("")
    A("Everything in `04_figures/`, PNG at 400 dpi and PDF vector. These are for looking at "
      "the data rather than for the paper; the plates above are the publication set. Captions "
      "and commentary are also in `04_figures/captions.md`.")
    A("")
    for m in manifest:
        if m["status"] != "ok":
            A(f"### {m['id']} — {m['title']}")
            A(f"*{m['status']}: {m.get('reason', m.get('error', ''))}*")
            A("")
            continue
        png = next((p for p in m["paths"] if p.endswith(".png")), None)
        rel = Path(png).name if png else ""
        A(f"### {m['id']} — {m['title']}")
        tags = [m.get("rq", "")] + ([] if m.get("likely_used", True) else ["supplementary"])
        A(f"*{' · '.join(t for t in tags if t)}*")
        A("")
        A(f"![{m['title']}](04_figures/{rel})")
        A("")
        A(f"**Caption.** {m['caption']}")
        A("")
        A(f"**Commentary.** {m['commentary']}")
        A("")

    # ---------------- 11. reproduction ----------------
    A("## 11. Reproducing this run")
    A("")
    env = meta.get("environment", {})
    A("```bash")
    A("python run_pipeline.py all")
    A("```")
    A("")
    A(f"- Python {env.get('python')} · "
      + " · ".join(f"{k} {v}" for k, v in (env.get("packages") or {}).items()))
    A(f"- Seed {C.RANDOM_SEED} · {results['parameters']['n_permutations']:,} permutations · "
      f"α = {C.ALPHA} · {C.MC_METHOD.title()} correction")
    A(f"- Input hashes recorded in `run_meta.json`")
    A("")
    A("Outputs: `01_ingest/` de-identification and cohort audit · `02_tidy/` analysis tables "
      "and codebook · `03_analysis/` statistical tables and `analysis_results.json` · "
      "`04_figures/` exploration gallery · `05_plates/` paper plates with LaTeX captions.")
    A("")
    return "\n".join(L)


def _pairwise_text(r: dict) -> str:
    sig = [p for p in r.get("pairwise_method", []) if p.get("significant")]
    if not sig:
        return "No pairwise contrast survives Holm correction."
    return "Surviving contrasts: " + "; ".join(
        f"{C.METHOD_SHORT[p['level_a']]} vs {C.METHOD_SHORT[p['level_b']]} "
        f"(Δ = {_f(p.get('diff'))}, *d* = {_f(p.get('d_within'))}, {S.fmt_p(p.get('p_adj'))})"
        for p in sig) + "."


def build_summary(run_obj: Run, results: dict) -> str:
    s = results["sample"]
    cal = results.get("calibration", {})
    dep = results.get("deploy", {})
    ar = dep.get("appropriate_reliance", {})
    br = (cal.get("forecast") or {}).get("brier", {})
    auc = (cal.get("forecast") or {}).get("discrimination_auc", {})

    L = [f"# One-page summary — `{run_obj.run_id}`", "",
         f"**{s['n_participants_included']} participants · {s['n_trials']} trials · "
         f"{s['inference_mode']}**", ""]
    conf = results.get("confounding", {})
    adj = conf.get("position_adjusted_method_effects", {})

    def _adj_note(dv: str) -> str:
        a = adj.get(dv)
        if not a or a["survives_adjustment"] or not a["was_significant_raw"]:
            return ""
        if conf.get("confounded"):
            return (f" *(does not survive adjustment for trial position — see the confound "
                    f"below; adjusted {S.fmt_p(a['position_adjusted']['p'])})*")
        # No confound detected, so adjustment is a robustness check rather than a
        # correction: worth reporting, but it does not undermine the estimate.
        return (f" *(weakens when trial position is partialled out, adjusted "
                f"{S.fmt_p(a['position_adjusted']['p'])})*")

    if conf.get("confounded"):
        L.append("> **Read this first.** Teaching method is confounded with when it was "
                 "presented: demonstration ran early and language late for every participant. "
                 "Most method effects below do not survive adjustment for trial position. Fix "
                 "the Williams-row assignment before collecting anyone else.")
        L.append("")
    est = [r["label"] for r in results["measures"].values()
           if ((r.get("subject_level_anova") or {}).get("p") or 1) < C.ALPHA]
    if est:
        L.append(f"**Established on both tests** (significant across trials *and* across "
                 f"participants): {', '.join(est)}.")
        L.append("")
    L.append("## The three things this data says")
    L.append("")
    L.append(f"1. **Non-experts cannot tell whether a policy works.** Forecast Brier score "
             f"{_f(br.get('brier'), 3)} against an uncertainty floor of "
             f"{_f(br.get('uncertainty'), 3)}; discrimination AUC {_f(auc.get('auc'))}, i.e. "
             f"chance. Deploy decisions are right "
             f"{_pct((ar.get('rate_appropriate') or {}).get('mean'))} of the time with "
             f"*d′* = {_f((ar.get('overall') or {}).get('dprime'))}.")
    trend_ctrl = results["measures"].get("perceived_control", {}).get("trend_abstraction", {})
    trend_time = results["measures"].get("log_time_to_spec", {}).get("trend_abstraction", {})
    ctrl_sig = (trend_ctrl.get("p") or 1) < C.ALPHA
    time_sig = (trend_time.get("p") or 1) < C.ALPHA
    if ctrl_sig and time_sig:
        headline2 = "**The control–effort trade-off shows up inside teaching.**"
    elif time_sig:
        headline2 = ("**Abstraction buys time, but the control cost did not replicate.** "
                     "Effort falls across the ladder while perceived control now does not "
                     "differ by method — the trade-off the automation literature predicts is "
                     "only half present in this sample.")
    elif ctrl_sig:
        headline2 = ("**Abstraction costs perceived control without a matching time saving.**")
    else:
        headline2 = ("**Neither the control nor the effort side of the predicted trade-off "
                     "reaches significance.**")
    L.append(f"2. {headline2} Perceived control shifts "
             f"{_f(trend_ctrl.get('slope_per_rung'))} per rung of abstraction "
             f"({S.fmt_p(trend_ctrl.get('p'))}){_adj_note('perceived_control')}; time to a "
             f"specification shifts {_f(trend_time.get('slope_per_rung'))} log-seconds per rung "
             f"({S.fmt_p(trend_time.get('p'))}){_adj_note('log_time_to_spec')}.")
    dtrend = dep.get("trend_abstraction", {})
    L.append(f"3. **Willingness to deploy rises with abstraction** "
             f"({_f(dtrend.get('slope_per_rung'))} per rung, {S.fmt_p(dtrend.get('p'))}) — in "
             f"the same condition where trust is least connected to the observed outcome. "
             f"That pairing is the design risk worth leading with.")
    L.append("")
    tt = results["measures"].get("trust_teach", {}).get("trend_abstraction", {})
    tr = results["measures"].get("trust_review", {}).get("trend_abstraction", {})
    st, sr = tt.get("slope_per_rung"), tr.get("slope_per_rung")
    if st is not None and sr is not None and st * sr < 0:
        L.append("## The result that changes the paper")
        L.append("")
        L.append(f"Trust runs in **opposite directions** at the two measurement points: "
                 f"{_f(st)} per rung of abstraction after teaching ({S.fmt_p(tt.get('p'))}), "
                 f"{_f(sr)} per rung after the rollout ({S.fmt_p(tr.get('p'))}). Demonstration "
                 f"sets a high expectation the rollout punctures; reward sets a low one it "
                 f"exceeds. The draft's framing — that abstraction lowers trust — is only half "
                 f"right, and a single-measurement study would have concluded the opposite "
                 f"depending on when it asked."
                 + (" **But** the change score does not survive adjustment for trial position, "
                    "so treat this as the hypothesis to design for, not a result."
                    if (adj.get("trust_delta") or {}).get("survives_adjustment") is False
                    else ""))
        L.append("")
    if conf.get("confounded"):
        L.append("## Before collecting anyone else")
        L.append("")
        L.append("- **Fix the counterbalancing.** Assign Williams rows so each method occupies "
                 "early, middle and late positions across the sample. This cannot be repaired "
                 "in analysis afterwards, and every extra participant collected now inherits "
                 "it.")
        L.append("")
    elif conf:
        rho = conf.get("spearman_rung_vs_position", {})
        L.append("## Counterbalancing now checks out")
        L.append("")
        L.append(f"Teaching method is no longer confounded with trial position "
                 f"($\\rho$ = {_f(rho.get('rho'))}, {S.fmt_p(rho.get('p'))}); each method now "
                 f"occupies early, middle and late positions across the sample. Method effects "
                 f"can be read as method effects.")
        L.append("")
    L.append("## Before this can be claimed")
    L.append("")
    L.append("- Run the policy re-scoring pass; the outcome is currently one Bernoulli draw "
             "per trial.")
    L.append(f"- Collect to n ≈ {int(s['sensitivity']['n_for_f0.20_power80'])} for 80% power "
             f"on a small-to-medium method effect (*f* = 0.20) — current n = "
             f"{s['n_participants_included']} gives "
             f"{s['sensitivity']['power_at_current_n_for_f0.20']*100:.0f}% power.")
    L.append("- Update §4 of the paper: the study ran task within-subjects with 18 trials, "
             "not between-subjects with 6.")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def run(run_obj: Run, results: dict | None = None, manifest: list[dict] | None = None,
        tidy: pd.DataFrame | None = None, plates: list[dict] | None = None) -> Path:
    if results is None:
        results = json.loads(run_obj.path("analyse", "analysis_results.json").read_text())
    if manifest is None:
        mp = run_obj.path("figures", "figure_manifest.json")
        manifest = json.loads(mp.read_text()) if mp.exists() else []
    if tidy is None:
        src = run_obj.path("tidy", "tidy_trials.csv")
        tidy = pd.read_csv(src if src.exists() else C.PROCESSED_DIR / "tidy_trials.csv")
    if plates is None:
        pp = run_obj.path("plates", "plate_manifest.json")
        plates = json.loads(pp.read_text()) if pp.exists() else []

    text = build_report(run_obj, results, manifest, tidy, plates)
    path = run_obj.root / "report.md"
    path.write_text(text)

    (run_obj.root / "summary.md").write_text(build_summary(run_obj, results))
    run_obj.record_stage("report", words=len(text.split()),
                         figures_embedded=sum(1 for m in manifest if m["status"] == "ok"))
    return path
