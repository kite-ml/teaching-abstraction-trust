"""
Statistical primitives shared by the analysis stage.

Two families live here:

  * Classical estimators (means, CIs, effect sizes, reliability, signal detection)
    reported the way a CHI reviewer expects: statistic, df, exact p, corrected p,
    effect size with an interval, and n.

  * Within-participant randomisation tests. With a small number of participants
    each contributing many counterbalanced trials, asymptotic mixed-model
    p-values are not trustworthy, but permuting condition labels *within* a
    participant is exact under the null of no condition effect and respects the
    repeated-measures structure. These are the pipeline's primary inference when
    the sample is small.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


# ---------------------------------------------------------------------------
# Descriptives
# ---------------------------------------------------------------------------
def mean_ci(x, level: float = C.CI_LEVEL) -> dict:
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan,
                    median=np.nan, q1=np.nan, q3=np.nan, min=np.nan, max=np.nan)
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * se if n > 1 else np.nan
    return dict(n=int(n), mean=m, sd=sd, se=se,
                ci_low=m - half if n > 1 else np.nan,
                ci_high=m + half if n > 1 else np.nan,
                median=float(x.median()), q1=float(x.quantile(.25)), q3=float(x.quantile(.75)),
                min=float(x.min()), max=float(x.max()))


def within_subject_ci(df: pd.DataFrame, subject: str, condition: str, value: str,
                      level: float = C.CI_LEVEL) -> pd.DataFrame:
    """
    Cousineau-Morey within-subject confidence intervals.

    Between-subject CIs are misleading for repeated-measures designs: they carry
    between-person variance that the within comparison never sees. Morey's (2008)
    correction removes it and rescales by sqrt(k/(k-1)).
    """
    cell = df.pivot_table(index=subject, columns=condition, values=value,
                          aggfunc="mean", observed=True).dropna(how="any")
    n, k = cell.shape
    base = (df.groupby(condition, observed=True)[value]
            .apply(lambda s: pd.Series(mean_ci(s, level))).unstack().reset_index())
    if n < 2 or k < 2:
        base["se_within"] = base.get("se")
        base["ci_type"] = "between-subject (too few complete cases for a within-subject CI)"
        return base

    normed = cell.sub(cell.mean(axis=1), axis=0).add(cell.to_numpy().mean())
    se = normed.std(ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))
    half = stats.t.ppf(0.5 + level / 2, n - 1) * se
    within = pd.DataFrame({
        condition: cell.columns,
        "n_subjects": n,
        "mean_of_subject_means": cell.mean().to_numpy(),
        "se_within": se.to_numpy(),
        "ci_low_within": (cell.mean() - half).to_numpy(),
        "ci_high_within": (cell.mean() + half).to_numpy(),
    })
    out = base.merge(within, on=condition, how="left")
    out["ci_type"] = "Cousineau-Morey within-subject 95% CI"
    return out


def binom_ci(k: int, n: int, level: float = C.CI_LEVEL) -> tuple[float, float]:
    """Wilson score interval - well behaved at small n and extreme rates."""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------
def cohen_dz(diff, level: float = C.CI_LEVEL) -> dict:
    """Paired standardised mean difference with a non-central-t interval."""
    d = pd.Series(diff).dropna().astype(float)
    n = len(d)
    if n < 2 or not np.isfinite(d.std(ddof=1)) or d.std(ddof=1) == 0:
        return dict(dz=np.nan, ci_low=np.nan, ci_high=np.nan, n=int(n))
    dz = float(d.mean() / d.std(ddof=1))
    t_obs = dz * np.sqrt(n)
    lo = _nct_bound(t_obs, n - 1, (1 - level) / 2, upper=True) / np.sqrt(n)
    hi = _nct_bound(t_obs, n - 1, (1 - level) / 2, upper=False) / np.sqrt(n)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        se = np.sqrt(1 / n + dz**2 / (2 * n))
        z = stats.norm.ppf(0.5 + level / 2)
        lo, hi = dz - z * se, dz + z * se
    return dict(dz=dz, ci_low=float(lo), ci_high=float(hi), n=int(n))


def _nct_bound(t_obs: float, df: int, alpha: float, upper: bool) -> float:
    from scipy.optimize import brentq
    from scipy.stats import nct
    target = 1 - alpha if upper else alpha

    def f(ncp):
        return nct.cdf(t_obs, df, ncp) - target

    span = 10 * (abs(t_obs) + 1)
    try:
        return float(brentq(f, t_obs - span, t_obs + span, maxiter=200))
    except Exception:
        return np.nan


def cohen_d_within(a, b) -> float:
    """
    Standardised difference for two within-participant conditions measured at
    trial level: mean difference over the pooled within-condition SD (d_av).
    """
    a = pd.Series(a).dropna().astype(float)
    b = pd.Series(b).dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else np.nan


def partial_eta_sq(f_stat: float, df_effect: int, df_error: int) -> float:
    if not np.isfinite(f_stat) or df_error <= 0:
        return np.nan
    return float(f_stat * df_effect / (f_stat * df_effect + df_error))


def rank_biserial(x, y) -> float:
    d = (pd.Series(x).astype(float).reset_index(drop=True)
         - pd.Series(y).astype(float).reset_index(drop=True)).dropna()
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return np.nan
    ranks = stats.rankdata(d.abs())
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / (n * (n + 1) / 2))


def cliffs_delta(a, b) -> float:
    a = pd.Series(a).dropna().to_numpy(float)
    b = pd.Series(b).dropna().to_numpy(float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum())
                 / (len(a) * len(b)))


def interpret_d(d: float) -> str:
    if d is None or not np.isfinite(d):
        return "n/a"
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def interpret_eta(e: float) -> str:
    if e is None or not np.isfinite(e):
        return "n/a"
    return "small" if e < 0.06 else "medium" if e < 0.14 else "large"


# ---------------------------------------------------------------------------
# Multiple comparisons and formatting
# ---------------------------------------------------------------------------
def adjust_p(pvals, method: str = C.MC_METHOD) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.full_like(p, np.nan)
    if ok.sum():
        out[ok] = multipletests(p[ok], method=method)[1]
    return out


def p_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "p = n/a"
    return "p < .001" if p < .001 else f"p = {p:.3f}".lstrip("0")


# ---------------------------------------------------------------------------
# Within-participant randomisation tests
# ---------------------------------------------------------------------------
def _centre_within(df: pd.DataFrame, value: str, subject: str) -> pd.Series:
    """Remove each participant's own mean - the within-subject signal is what remains."""
    return df[value] - df.groupby(subject, observed=True)[value].transform("mean")


def _f_between_groups(values: np.ndarray, labels: np.ndarray) -> float:
    """One-way F statistic. Operates on participant-centred values."""
    groups = [values[labels == lv] for lv in np.unique(labels)]
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g) > 0]
    k = len(groups)
    n = sum(len(g) for g in groups)
    if k < 2 or n <= k:
        return np.nan
    grand = np.concatenate(groups).mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_w = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if ss_w <= 0:
        return np.inf if ss_b > 0 else np.nan
    return float((ss_b / (k - 1)) / (ss_w / (n - k)))


def permutation_omnibus(df: pd.DataFrame, value: str, factor: str,
                        subject: str = "pid", strata: list[str] | None = None,
                        n_perm: int = C.N_PERMUTATIONS, seed: int = C.RANDOM_SEED) -> dict:
    """
    Test whether `factor` shifts `value`, permuting factor labels within
    participant (optionally within finer strata, e.g. participant x difficulty).

    Exact under the null of exchangeable condition labels within a participant,
    which is what the counterbalanced within-subject design guarantees.
    """
    strata = strata or [subject]
    d = df[[subject, factor, value] + [s for s in strata if s not in (subject, factor, value)]]
    d = d.dropna(subset=[value, factor]).copy()
    if d.empty or d[factor].nunique() < 2:
        return dict(test="within-participant permutation F", statistic=np.nan, p=np.nan,
                    n_obs=0, n_subjects=0, n_perm=0, levels=[], note="insufficient data")

    d["_centred"] = _centre_within(d, value, subject)
    labels = d[factor].astype(str).to_numpy()
    vals = d["_centred"].to_numpy(float)
    f_obs = _f_between_groups(vals, labels)

    rng = np.random.default_rng(seed)
    stratum_idx = [g.index.to_numpy() for _, g in d.groupby(strata, observed=True)]
    positions = {ix: i for i, ix in enumerate(d.index)}
    stratum_pos = [np.array([positions[i] for i in ix]) for ix in stratum_idx]

    count = 0
    for _ in range(n_perm):
        perm = labels.copy()
        for pos in stratum_pos:
            perm[pos] = rng.permutation(labels[pos])
        f_perm = _f_between_groups(vals, perm)
        if np.isfinite(f_perm) and np.isfinite(f_obs) and f_perm >= f_obs - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)

    k = d[factor].nunique()
    n = len(d)
    return dict(test="within-participant permutation F", statistic=float(f_obs),
                df_effect=int(k - 1), df_error=int(n - k),
                partial_eta_sq=partial_eta_sq(f_obs, k - 1, n - k),
                p=float(p), n_obs=int(n), n_subjects=int(d[subject].nunique()),
                n_perm=int(n_perm), levels=sorted(d[factor].astype(str).unique()),
                strata=strata)


def permutation_contrast(df: pd.DataFrame, value: str, factor: str, level_a: str, level_b: str,
                         subject: str = "pid", strata: list[str] | None = None,
                         n_perm: int = C.N_PERMUTATIONS, seed: int = C.RANDOM_SEED) -> dict:
    """Pairwise contrast under the same within-participant permutation scheme."""
    strata = strata or [subject]
    d = df[df[factor].astype(str).isin([level_a, level_b])]
    d = d[[subject, factor, value] + [s for s in strata if s not in (subject, factor, value)]]
    d = d.dropna(subset=[value, factor]).copy()
    if d.empty or d[factor].astype(str).nunique() < 2:
        return dict(contrast=f"{level_a} - {level_b}", diff=np.nan, p=np.nan, n_obs=0)

    d["_centred"] = _centre_within(d, value, subject)
    labels = d[factor].astype(str).to_numpy()
    vals = d["_centred"].to_numpy(float)

    def stat(lab):
        a, b = vals[lab == level_a], vals[lab == level_b]
        if len(a) == 0 or len(b) == 0:
            return np.nan
        return a.mean() - b.mean()

    obs = stat(labels)
    rng = np.random.default_rng(seed)
    positions = {ix: i for i, ix in enumerate(d.index)}
    stratum_pos = [np.array([positions[i] for i in g.index])
                   for _, g in d.groupby(strata, observed=True)]

    count = 0
    for _ in range(n_perm):
        perm = labels.copy()
        for pos in stratum_pos:
            perm[pos] = rng.permutation(labels[pos])
        s = stat(perm)
        if np.isfinite(s) and abs(s) >= abs(obs) - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)

    raw_a = d.loc[d[factor].astype(str) == level_a, value]
    raw_b = d.loc[d[factor].astype(str) == level_b, value]
    # Per-participant paired difference: the estimate a reader will recognise.
    per_subj = d.pivot_table(index=subject, columns=factor, values=value,
                             aggfunc="mean", observed=True)
    paired = (per_subj[level_a] - per_subj[level_b]).dropna() \
        if level_a in per_subj.columns and level_b in per_subj.columns else pd.Series(dtype=float)

    return dict(contrast=f"{level_a} - {level_b}", level_a=level_a, level_b=level_b,
                mean_a=float(raw_a.mean()), mean_b=float(raw_b.mean()),
                diff=float(obs),
                diff_of_subject_means=float(paired.mean()) if len(paired) else np.nan,
                d_within=cohen_d_within(raw_a, raw_b),
                dz_subject_level=cohen_dz(paired)["dz"] if len(paired) > 1 else np.nan,
                p=float(p), n_obs=int(len(d)), n_subjects=int(d[subject].nunique()),
                n_perm=int(n_perm))


def permutation_interaction(df: pd.DataFrame, value: str, factor_a: str, factor_b: str,
                            subject: str = "pid", n_perm: int = C.N_PERMUTATIONS,
                            seed: int = C.RANDOM_SEED) -> dict:
    """
    Test the factor_a x factor_b interaction by Freedman-Lane permutation.

    The additive model (participant + both main effects) is fitted first; its
    residuals are permuted within participant and added back to the additive
    fit, so the permutation distribution holds both main effects fixed and
    isolates the interaction. Permuting the raw labels instead would test the
    main effect all over again.
    """
    d = df[[subject, factor_a, factor_b, value]].dropna().copy()
    d[factor_a] = d[factor_a].astype(str)
    d[factor_b] = d[factor_b].astype(str)
    if d[factor_a].nunique() < 2 or d[factor_b].nunique() < 2 or len(d) < 12:
        return dict(test="Freedman-Lane permutation (interaction)", statistic=np.nan,
                    p=np.nan, n_obs=int(len(d)), note="insufficient data")

    def design(frame, with_interaction: bool):
        parts = [pd.get_dummies(frame[subject], prefix="s", drop_first=True, dtype=float),
                 pd.get_dummies(frame[factor_a], prefix="a", drop_first=True, dtype=float),
                 pd.get_dummies(frame[factor_b], prefix="b", drop_first=True, dtype=float)]
        if with_interaction:
            inter = frame[factor_a].astype(str) + "|" + frame[factor_b].astype(str)
            parts.append(pd.get_dummies(inter, prefix="ab", drop_first=True, dtype=float)
                         .iloc[:, (frame[factor_a].nunique() - 1) + (frame[factor_b].nunique() - 1):])
        X = pd.concat(parts, axis=1)
        X.insert(0, "const", 1.0)
        return X.to_numpy(float)

    y = d[value].to_numpy(float)
    X_red = design(d, False)
    X_full = design(d, True)
    df_inter = X_full.shape[1] - X_red.shape[1]
    if df_inter <= 0:
        return dict(test="Freedman-Lane permutation (interaction)", statistic=np.nan,
                    p=np.nan, n_obs=int(len(d)), note="interaction not estimable")

    def ss_resid(yy, X):
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        r = yy - X @ beta
        return float(r @ r), r

    def f_stat(yy):
        ss_r, _ = ss_resid(yy, X_red)
        ss_f, _ = ss_resid(yy, X_full)
        df_err = len(yy) - np.linalg.matrix_rank(X_full)
        if df_err <= 0 or ss_f <= 0:
            return np.nan, df_err
        return float(((ss_r - ss_f) / df_inter) / (ss_f / df_err)), df_err

    f_obs, df_err = f_stat(y)
    ss_red, resid_red = ss_resid(y, X_red)
    fitted_red = y - resid_red

    rng = np.random.default_rng(seed)
    positions = {ix: i for i, ix in enumerate(d.index)}
    subj_pos = [np.array([positions[i] for i in g.index])
                for _, g in d.groupby(subject, observed=True)]

    count = 0
    for _ in range(n_perm):
        e = resid_red.copy()
        for pos in subj_pos:
            e[pos] = rng.permutation(resid_red[pos])
        f_p, _ = f_stat(fitted_red + e)
        if np.isfinite(f_p) and np.isfinite(f_obs) and f_p >= f_obs - 1e-12:
            count += 1

    return dict(test="Freedman-Lane permutation (interaction)",
                statistic=float(f_obs), df_effect=int(df_inter), df_error=int(df_err),
                partial_eta_sq=partial_eta_sq(f_obs, df_inter, df_err),
                p=float((count + 1) / (n_perm + 1)),
                n_obs=int(len(d)), n_subjects=int(d[subject].nunique()), n_perm=int(n_perm))


def permutation_trend(df: pd.DataFrame, value: str, order_col: str = "method_rung",
                      subject: str = "pid", n_perm: int = C.N_PERMUTATIONS,
                      seed: int = C.RANDOM_SEED) -> dict:
    """
    Monotone trend across the abstraction ladder.

    The research question is directional - does *more abstraction* change the
    outcome - so a linear contrast across rungs is more powerful and more
    interpretable than an omnibus test.
    """
    d = df[[subject, order_col, value]].dropna().copy()
    if d.empty or d[order_col].nunique() < 3:
        return dict(test="within-participant permutation trend", slope=np.nan, p=np.nan, n_obs=0)
    d["_centred"] = _centre_within(d, value, subject)
    x = d[order_col].to_numpy(float)
    y = d["_centred"].to_numpy(float)

    def slope(xx):
        xc = xx - xx.mean()
        denom = (xc**2).sum()
        return float((xc * y).sum() / denom) if denom > 0 else np.nan

    obs = slope(x)
    rng = np.random.default_rng(seed)
    positions = {ix: i for i, ix in enumerate(d.index)}
    subj_pos = [np.array([positions[i] for i in g.index])
                for _, g in d.groupby(subject, observed=True)]
    count = 0
    for _ in range(n_perm):
        xp = x.copy()
        for pos in subj_pos:
            xp[pos] = rng.permutation(x[pos])
        s = slope(xp)
        if np.isfinite(s) and abs(s) >= abs(obs) - 1e-12:
            count += 1
    r = stats.spearmanr(d[order_col], d["_centred"]).statistic
    return dict(test="within-participant permutation trend",
                slope_per_rung=float(obs), spearman_rho=float(r),
                p=float((count + 1) / (n_perm + 1)),
                n_obs=int(len(d)), n_subjects=int(d[subject].nunique()), n_perm=int(n_perm))


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------
def cronbach_alpha(items: pd.DataFrame) -> dict:
    df = items.dropna()
    k, n = df.shape[1], df.shape[0]
    if k < 2 or n < 3:
        return dict(alpha=np.nan, k_items=int(k), n=int(n), note="too few items or cases")
    item_var = df.var(axis=0, ddof=1).sum()
    total_var = df.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return dict(alpha=np.nan, k_items=int(k), n=int(n), note="zero total variance")
    alpha = (k / (k - 1)) * (1 - item_var / total_var)
    out = dict(alpha=float(alpha), k_items=int(k), n=int(n))
    if k == 2:
        r = df.corr().iloc[0, 1]
        out["spearman_brown"] = float(2 * r / (1 + r)) if np.isfinite(r) and r != -1 else np.nan
        out["inter_item_r"] = float(r)
        out["note"] = "2-item scale: Spearman-Brown is the appropriate coefficient"
    return out


# ---------------------------------------------------------------------------
# Signal detection and discrimination
# ---------------------------------------------------------------------------
def sdt_measures(response: pd.Series, signal: pd.Series) -> dict:
    """
    Deploy decision as a detection response, 'policy met the bar' as signal.
    Log-linear correction (Hautus, 1995) keeps d' finite at ceiling and floor.
    """
    d = pd.DataFrame({"r": response, "s": signal}).dropna()
    if d.empty:
        return dict(n=0, hit_rate=np.nan, fa_rate=np.nan, dprime=np.nan,
                    criterion=np.nan, accuracy=np.nan, n_signal=0, n_noise=0)
    sig, noise = d[d["s"] == 1], d[d["s"] == 0]
    hr = (sig["r"].sum() + 0.5) / (len(sig) + 1) if len(sig) else np.nan
    fr = (noise["r"].sum() + 0.5) / (len(noise) + 1) if len(noise) else np.nan
    if np.isfinite(hr) and np.isfinite(fr):
        zh, zf = stats.norm.ppf(hr), stats.norm.ppf(fr)
        dprime, crit = float(zh - zf), float(-0.5 * (zh + zf))
    else:
        dprime = crit = np.nan
    return dict(n=int(len(d)), hit_rate=float(hr) if np.isfinite(hr) else np.nan,
                fa_rate=float(fr) if np.isfinite(fr) else np.nan,
                dprime=dprime, criterion=crit,
                accuracy=float((d["r"] == d["s"]).mean()),
                n_signal=int(len(sig)), n_noise=int(len(noise)))


def auroc(scores, labels) -> dict:
    """Mann-Whitney AUC with a Hanley-McNeil interval."""
    df = pd.DataFrame({"s": scores, "y": labels}).dropna()
    pos, neg = df.loc[df["y"] == 1, "s"], df.loc[df["y"] == 0, "s"]
    if len(pos) == 0 or len(neg) == 0:
        return dict(auc=np.nan, ci_low=np.nan, ci_high=np.nan,
                    n_pos=int(len(pos)), n_neg=int(len(neg)))
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    a = float(u / (len(pos) * len(neg)))
    q1, q2 = a / (2 - a), 2 * a**2 / (1 + a)
    se = np.sqrt((a * (1 - a) + (len(pos) - 1) * (q1 - a**2)
                  + (len(neg) - 1) * (q2 - a**2)) / (len(pos) * len(neg)))
    z = stats.norm.ppf(0.5 + C.CI_LEVEL / 2)
    return dict(auc=a, ci_low=float(max(0, a - z * se)), ci_high=float(min(1, a + z * se)),
                n_pos=int(len(pos)), n_neg=int(len(neg)))


def brier_decomposition(forecast, outcome) -> dict:
    """
    Murphy's decomposition: Brier = reliability - resolution + uncertainty.
    Separates 'the probabilities are miscalibrated' from 'the forecaster cannot
    tell good policies from bad ones'.
    """
    d = pd.DataFrame({"f": forecast, "o": outcome}).dropna()
    if len(d) < 3:
        return dict(n=int(len(d)), brier=np.nan, reliability=np.nan,
                    resolution=np.nan, uncertainty=np.nan)
    brier = float(((d["f"] - d["o"]) ** 2).mean())
    obar = float(d["o"].mean())
    bins = pd.cut(d["f"], bins=np.linspace(0, 1, 6), include_lowest=True)
    rel = res = 0.0
    for _, g in d.groupby(bins, observed=True):
        if len(g) == 0:
            continue
        w = len(g) / len(d)
        rel += w * (g["f"].mean() - g["o"].mean()) ** 2
        res += w * (g["o"].mean() - obar) ** 2
    return dict(n=int(len(d)), brier=brier, reliability=float(rel), resolution=float(res),
                uncertainty=float(obar * (1 - obar)),
                skill_vs_climatology=float(1 - brier / (obar * (1 - obar)))
                if 0 < obar < 1 else np.nan)


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
def rm_anova_oneway(df: pd.DataFrame, subject: str, condition: str, value: str) -> dict:
    """
    Classic one-way repeated-measures ANOVA on subject x condition cell means.

    This is the test that generalises to the population of participants. The
    permutation tests elsewhere in this module operate on trials and generalise
    only through the participants sampled, so they can reach significance on a
    measure with large between-participant variance where this test does not.
    Report both; disagreement between them is informative, not an error.
    """
    w = df.pivot_table(index=subject, columns=condition, values=value,
                       aggfunc="mean", observed=True).dropna()
    n, k = w.shape
    if n < 3 or k < 2:
        return {"error": "too few complete cases", "n_subjects": int(n), "k": int(k)}
    Y = w.to_numpy(float)
    grand = Y.mean()
    ss_cond = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_err = ((Y - grand) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (n - 1) * (k - 1)
    if ss_err <= 0 or df2 <= 0:
        return {"error": "no residual variance", "n_subjects": int(n), "k": int(k)}
    F = float((ss_cond / df1) / (ss_err / df2))
    eta_p = float(ss_cond / (ss_cond + ss_err))
    return {
        "test": "one-way repeated-measures ANOVA on subject x condition means",
        "F": F, "df1": int(df1), "df2": int(df2), "p": float(stats.f.sf(F, df1, df2)),
        "partial_eta_sq": eta_p,
        "cohens_f": float(np.sqrt(eta_p / (1 - eta_p))) if eta_p < 1 else np.inf,
        "n_subjects": int(n), "k_levels": int(k),
        "cell_means": {str(c): float(v) for c, v in w.mean().items()},
    }


def rm_power(f: float, n: int, m: int, rho: float = 0.5, eps: float = 1.0,
             alpha: float = C.ALPHA) -> float:
    """
    Power of a within-subject main effect, matching G*Power's RM-ANOVA model:
    lambda = f^2 * n * m / (1 - rho), df1 = (m-1)*eps, df2 = (n-1)*(m-1)*eps.

    `m` is the number of LEVELS OF THE TESTED FACTOR, not the total number of
    measurements per participant. Entering the total (e.g. 18 for a 3x3x2 design)
    powers the omnibus across every cell and materially overstates power for a
    three-level main effect.
    """
    if not np.isfinite(f) or f <= 0 or n < 3 or m < 2:
        return float("nan")
    df1 = (m - 1) * eps
    df2 = (n - 1) * (m - 1) * eps
    lam = f**2 * n * m / (1 - rho) * eps
    return float(stats.ncf.sf(stats.f.isf(alpha, df1, df2), df1, df2, lam))


def rm_n_for_power(f: float, m: int, power: float = 0.80, rho: float = 0.5,
                   eps: float = 1.0, alpha: float = C.ALPHA, n_max: int = 2000) -> float:
    """Participants needed for a within-subject main effect of size f."""
    if not np.isfinite(f) or f <= 0:
        return float("nan")
    for n in range(4, n_max + 1):
        if rm_power(f, n, m, rho, eps, alpha) >= power:
            return float(n)
    return float("nan")


def minimum_detectable_dz(n: int, alpha: float = C.ALPHA, power: float = 0.80) -> float:
    """The smallest paired effect this n could detect - how to frame a null honestly."""
    if n is None or n < 3:
        return float("nan")
    try:
        from statsmodels.stats.power import TTestPower
        return float(TTestPower().solve_power(effect_size=None, nobs=n, alpha=alpha,
                                              power=power, alternative="two-sided"))
    except Exception:
        return float("nan")


def n_for_dz(dz: float, alpha: float = C.ALPHA, power: float = 0.80) -> float:
    """Participants needed to detect an effect of this size at 80% power."""
    if not np.isfinite(dz) or dz == 0:
        return float("nan")
    try:
        from statsmodels.stats.power import TTestPower
        return float(TTestPower().solve_power(effect_size=abs(dz), nobs=None, alpha=alpha,
                                              power=power, alternative="two-sided"))
    except Exception:
        return float("nan")


def assumption_checks(residuals) -> dict:
    r = pd.Series(residuals).dropna().astype(float)
    out = {"n": int(len(r))}
    if len(r) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w, p = stats.shapiro(r.to_numpy()[:5000])
        out.update(shapiro_W=float(w), shapiro_p=float(p), normality_ok=bool(p > .05),
                   skew=float(stats.skew(r)), kurtosis=float(stats.kurtosis(r)))
    return out
