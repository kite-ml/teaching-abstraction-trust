# Paper plates

Composite figures sized for the ACM two-column grid. Plate numbers and `\label` keys are stable across runs — a `\ref` in the manuscript keeps pointing at the same figure as data is added.

| Plate | Label | Width | Covers | File |
|---|---|---|---|---|
| 1 | `fig:tradeoff` | 2-col | RQ1 / RQ4 | `plate1_tradeoff.pdf` |
| 2 | `fig:subjective` | 2-col | RQ1 | `plate2_subjective.pdf` |
| 3 | `fig:trust-reversal` | 2-col | RQ1 / RQ3 | `plate3_trust_reversal.pdf` |
| 4 | `fig:difficulty` | 2-col | RQ2 | `plate4_difficulty.pdf` |
| 5 | `fig:calibration` | 2-col | RQ3 | `plate5_calibration.pdf` |
| 6 | `fig:deploy` | 2-col | RQ4 | `plate6_deploy.pdf` |
| 7 | `fig:validity` | 2-col | Limitations | `plate7_validity.pdf` |
| 8 | `fig:workload` | 2-col | RQ1 | `plate8_workload.pdf` |
| 9 | `fig:effects` | 2-col | Supplementary | `plate9_effects.pdf` |

---

## Plate 1 — What abstraction costs and what it buys
*RQ1 / RQ4 · `\ref{fig:tradeoff}`*

![Plate 1](plate1_tradeoff.png)

**Caption.** The abstraction ladder trades effort for control, and willingness to deploy moves with it. (a) Time from trial start to a submitted specification, log scale; markers are geometric means with 95\% CIs. One abandoned session (45\,h, longer than the whole study) is excluded from panel (a); every other trial is included. (b) Perceived control over what the robot learned; markers are means with 95\% CIs over trials. (c) Proportion of trials the participant chose to deploy, with 95\% Wilson intervals. Brackets mark pairwise contrasts between teaching methods that survive Holm correction, from the within-participant permutation test ($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$); pairs without a bracket did not survive correction. $N=17$ participants, 306 trials.

**Why this plate, and how to use it.** The three panels are the paper's argument in one row. Median time to a specification falls from 84 s under demonstration to 23 s under reward; perceived control falls with it (4.44 to 3.40 on a 1–7 scale); and the deploy rate rises from 53\% to 66\%. Cheaper, less controlled, and more readily shipped. Counterbalancing checks out in this run, so these read as method effects. The caveat that remains is that perceived control in (b) is flat across methods — the panel earns its place by showing the null, not an effect.

## Plate 2 — Subjective experience across the abstraction ladder
*RQ1 · `\ref{fig:subjective}`*

![Plate 2](plate2_subjective.png)

**Caption.** Subjective measures by teaching method, ordered from most concrete (demonstration) to most abstract (reward). Dots are individual trials, the solid marker is the mean with a 95\% confidence interval, and faint grey lines join each participant's condition means. Panel footers report the within-participant permutation test. Axes span each instrument's full response range. Brackets mark pairwise contrasts between teaching methods that survive Holm correction, from the within-participant permutation test ($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$); pairs without a bracket did not survive correction. $N=17$ participants, 306 trials.

**Why this plate, and how to use it.** Read (a) against (b): trust before seeing the result declines across the ladder (3.25 → 2.71) while trust after the result rises (3.03 → 3.39). Putting the two panels side by side is the point of the plate — the reversal is invisible if either is shown alone. Perceived control declines monotonically; workload does not separate the methods, which is itself worth stating, since the interfaces differ enormously in what they ask the user to do.

## Plate 3 — Trust reverses between teaching and seeing the result
*RQ1 / RQ3 · `\ref{fig:trust-reversal}`*

![Plate 3](plate3_trust_reversal.png)

**Caption.** Trust measured after teaching and again after the rollout. (a) Thin lines are individual trials, thick lines are method means with 95\% CIs. (b) The per-trial change, rollout minus teaching, with zero marked. (c) Trust against the observed rollout outcome, with the per-method slope from a mixed model with a participant random intercept. Panels (a) and (c) share the instrument's full 1--5 range. Brackets mark pairwise contrasts between teaching methods that survive Holm correction, from the within-participant permutation test ($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$); pairs without a bracket did not survive correction. Method effect on the change score: $F(2,303)=15.87$, $p$ < .001, $\eta^2_p=0.09$. Method $\times$ outcome interaction: $\chi^2(2)=9.11$, $p$ = 0.011. $N=17$ participants.

**Why this plate, and how to use it.** This is the plate the paper should be built around. Demonstration sets an expectation the rollout punctures (-0.22), reward sets one it exceeds (+0.68). Panel (c) adds the mechanism: trust tracks the observed outcome at the concrete rung (+0.86 per unit) and is inverted at the abstract one (+0.08), i.e. abstraction does not only lower trust, it decouples trust from evidence. Both claims are currently confounded with trial order and rest on few outcome-bearing trials — the plate is the right shape for the argument, but the argument needs the fixed counterbalancing and the re-scoring pass behind it.

## Plate 4 — Method effects do not grow with task difficulty
*RQ2 · `\ref{fig:difficulty}`*

![Plate 4](plate4_difficulty.png)

**Caption.** Teaching method by task difficulty for each measure. Points are condition means with 95\% confidence intervals; solid grey is the medium variant, dashed red the hard variant. Footers give Freedman--Lane permutation tests of the interaction, which hold both main effects fixed. $N=17$ participants, 306 trials.

**Why this plate, and how to use it.** Interactions reach significance only for Trust after rollout. RQ2 asked whether method differences emerge only as tasks get harder; on this evidence they do not. The honest framing is an absence of evidence: the design at its current size could only detect a very large interaction, so the sensitivity statement in Plate 7 must accompany this claim. The parallel lines are still informative — they say difficulty shifts the level of every measure without changing which method is preferred.

## Plate 5 — Non-experts cannot tell whether a policy works
*RQ3 · `\ref{fig:calibration}`*

![Plate 5](plate5_calibration.png)

**Caption.** Calibration of participants' judgements against the observed rollout outcome. (a) Reliability diagram: forecasts binned into equal-count bins, plotted against the observed success rate with 95\% Wilson intervals; the dashed diagonal is perfect calibration and the rug shows individual trials. (b) Murphy decomposition of the Brier score into reliability, resolution and the task's uncertainty floor. (c) Discrimination of each available signal against the outcome, as AUC with 95\% CIs; red indicates an interval that includes chance. Based on 225 trials with a recorded outcome.

**Why this plate, and how to use it.** The central result, and the one that survives the design problems because it is a null rather than a between-condition comparison. The Brier score (0.362) sits above the uncertainty floor (0.183), giving a negative skill score: participants' forecasts are worse than always predicting the base rate. Panel (b) attributes that to reliability rather than resolution — the numbers are both miscalibrated and undiscriminating. Panel (c) makes the practical point: no signal available to the user (Forecast $\rightarrow$ outcome 0.56, Trust $\rightarrow$ outcome 0.60, Confidence $\rightarrow$ correct 0.69) separates a policy that will work from one that will not. That is the design gap the paper argues for.

## Plate 6 — The deploy decision and its failure modes
*RQ4 · `\ref{fig:deploy}`*

![Plate 6](plate6_deploy.png)

**Caption.** Deploy decisions and appropriate reliance. (a) Proportion of trials deployed by teaching method and difficulty, with 95\% Wilson intervals; hatched bars are the hard variant. (b) Decisions decomposed into appropriate, over-reliance (deployed a policy that failed) and under-reliance (withheld one that worked), with the 50\% chance line marked. (c) Signal-detection sensitivity $d'$ and criterion $c$, log-linear corrected. Panels (b) and (c) use only the 225 trials with a recorded outcome.

**Why this plate, and how to use it.** Deploy rates climb across the ladder (Demo 53\%, Language 50\%, Reward 66\%), while (b) and (c) show that the decisions carry almost no information: 61\% correct against a 50\% chance baseline, $d'=0.53$. Errors run in both directions rather than being systematically optimistic, so the story is noise rather than over-trust. The pairing across panels is what matters for design: people are most willing to deploy in exactly the condition where Plate 3 shows their trust is least connected to evidence.

## Plate 7 — Threats to validity and design sensitivity
*Limitations · `\ref{fig:validity}`*

![Plate 7](plate7_validity.png)

**Caption.** Validity of the current sample. (a) Presentation order actually run: one row per participant, one block per trial, coloured by teaching method. (b) Partial $\eta^2$ of teaching method before (grey) and after (coloured) regressing each measure on trial position within participant; green survives adjustment, red was significant and does not. (c) Smallest standardised effect detectable at 80\% power as a function of participant count, with the current sample and the median observed effect marked.

**Why this plate, and how to use it.** This plate belongs in the limitations section and should be written before the results, not after. Panel (a) shows that the Williams rows occupied so far do not span the square: demonstration runs early and language late for every participant ($\rho=-0.05$, p = 0.389). Panel (b) shows the consequence — 1 otherwise significant method effect(s) disappear once trial position is removed. Panel (c) sets expectations for the full collection: at $n=17$ only implausibly large effects are detectable, and the median effect observed so far would need about 59 participants. Publishing (a) and (b) is what makes the rest of the paper credible rather than hopeful.

## Plate 8 — Where the workload sits
*RQ1 · `\ref{fig:workload}`*

![Plate 8](plate8_workload.png)

**Caption.** NASA-TLX subscale means by teaching method, with 95\% confidence intervals. The performance subscale is reverse-coded so that higher always means more workload. $N=17$ participants, 306 trials.

**Why this plate, and how to use it.** A single-column figure for the discussion. The composite TLX does not separate the methods, but the profile does: load concentrates in performance (grand $M=59$/100) while physical demand sits near floor for all three — expected, since every interface is mouse-and-keyboard. This is the actionable version of the workload result: it says which kind of effort each rung imposes, which is what an interface designer can do something about.

## Plate 9 — All pairwise method contrasts
*Supplementary · `\ref{fig:effects}`*

![Plate 9](plate9_effects.png)

**Caption.** Standardised differences for every pairwise contrast between teaching methods, on a common axis. Bands mark the conventional small, medium and large thresholds; diamonds survive Holm correction within their measure family. Bars are approximate 95\% intervals.

**Why this plate, and how to use it.** Supplementary material rather than a main figure: 18 of 30 contrasts survive correction and most intervals straddle zero, which at this sample size is expected rather than informative. Its use now is planning — contrasts sitting near or beyond $d=0.5$ with a consistent sign are the ones worth powering for in the pre-registration.
