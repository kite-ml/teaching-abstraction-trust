"""Shared figure styling and drawing primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from . import stats_utils as S

RC = {
    "figure.dpi": 110,
    "savefig.dpi": C.FIG_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelcolor": "#1A1A1A",
    "axes.edgecolor": "#33333322",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#0000001A",
    "grid.linewidth": 0.6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "text.color": "#1A1A1A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def use_style():
    plt.rcParams.update(RC)


def method_color(method: str) -> str:
    return C.METHOD_COLORS.get(str(method), C.NEUTRAL_GREY)


def method_label(method: str, flat: bool = False) -> str:
    return (C.METHOD_LABELS_FLAT if flat else C.METHOD_LABELS).get(str(method), str(method))


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------
def sig_bracket(ax, x1: float, x2: float, y: float, text: str, height: float = 0.02,
                color: str = "#333333", fontsize: float = 7.5) -> float:
    """Draw a significance bracket and return the y it topped out at."""
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    h = height * span
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, c=color, clip_on=False)
    ax.text((x1 + x2) / 2, y + h * 1.05, text, ha="center", va="bottom",
            fontsize=fontsize, color=color, clip_on=False)
    return y + h * 2.4


def add_n_note(ax, text: str, loc: str = "upper left") -> None:
    xy = {"upper left": (0.01, 0.99, "left", "top"),
          "upper right": (0.99, 0.99, "right", "top"),
          "lower left": (0.01, 0.01, "left", "bottom"),
          "lower right": (0.99, 0.01, "right", "bottom")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3],
            fontsize=6.8, color=C.MID_GREY)


def scale_axis(ax, bounds: tuple[float, float] | None, axis: str = "y",
               pad_frac: float = 0.06) -> None:
    """Pin an axis to the instrument's full response range so scales are honest."""
    if bounds is None:
        return
    lo, hi = bounds
    pad = (hi - lo) * pad_frac
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo - pad, hi + pad)


def legend_below(ax, handles=None, labels=None, title: str | None = None,
                 ncol: int | None = None, fontsize: float = 7.0,
                 pad: float = 0.30) -> None:
    """
    Put a legend under the axes rather than inside it.

    House rule for this project: a legend never sits in the plot area. Inside the
    frame it either covers the marks it describes or takes space from one panel
    that its neighbours keep, which makes a grid read inconsistently.

    `loc="upper center"` anchors the legend's TOP at the bbox point so it grows
    downward; anchoring the bottom makes it grow up into the x-label.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    # A stat footer already occupies the strip directly under the axes. Reserve a
    # fixed slot below it rather than measuring: axes extents are unreliable before
    # the figure is drawn, and the measured version still collided.
    if getattr(ax, "_stat_footer_depth", 0.0):
        pad = max(pad, 0.50)
    ax.legend(handles=handles, labels=labels, title=title,
              loc="upper center", bbox_to_anchor=(0.5, -pad),
              ncol=ncol or len(handles), frameon=False,
              fontsize=fontsize, title_fontsize=fontsize,
              handlelength=1.4, handletextpad=0.4, columnspacing=1.2)


def figure_legend_below(fig, handles, title: str | None = None,
                        ncol: int | None = None, fontsize: float = 7.2,
                        y: float = -0.07) -> None:
    """
    One legend for a whole plate, under the panels.

    Use when every panel shares the same encoding: a per-panel legend would then
    repeat the same key N times, or worse, appear in only the first panel and
    leave the rest unlabelled.
    """
    if not handles:
        return
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(handles), frameon=False,
               fontsize=fontsize, title=title, title_fontsize=fontsize,
               handlelength=1.8, handletextpad=0.5, columnspacing=1.6)


def pid_label(pid) -> str:
    """Display form of a participant id: always P-prefixed and zero-padded to two digits.

    The study ran under two enrolment conventions -- some participants are stored as
    `P02`, others as bare `07` -- which is an artefact of enrolment, not a distinction
    readers should have to decode. Both render as `P02` / `P07`. Ids that are not
    numeric are passed through untouched rather than mangled.
    """
    s = str(pid).strip()
    core = s[1:] if s[:1].upper() == "P" else s
    return f"P{int(core):02d}" if core.isdigit() else s


def sort_pids(pids) -> list:
    """Participant ids in numeric order.

    A plain string sort interleaves the two conventions and puts `11` before `7`, so
    rows appear shuffled. Sorting on the number puts them in enrolment order; anything
    non-numeric sorts last, alphabetically, instead of raising.
    """
    def key(p):
        s = str(p).strip()
        core = s[1:] if s[:1].upper() == "P" else s
        return (0, int(core), "") if core.isdigit() else (1, 0, s)
    return sorted(pids, key=key)


def display_pid_map(pids) -> dict:
    """Map the analysed participants onto a gap-free P01..PN for publication.

    Enrolment ids carry the recruitment history in their gaps -- the study went out to
    more people than finished, so the analysed set reads P02, P05, P06, P11... A reader
    cannot tell a dropout from a numbering scheme, and the gaps invite questions about
    participants who are deliberately not in the analysis.

    NOT stable across runs: the display id is a participant's position in the current
    included set, so adding anyone renumbers everyone after them. Fine for a submitted
    figure, wrong for tracking one participant across runs -- use the real `pid` for
    that, and `participants.csv` carries the crosswalk.
    """
    return {p: f"P{i:02d}" for i, p in enumerate(sort_pids(pids), start=1)}


def method_handles(flat: bool = False, kind: str = "line") -> list:
    """Standard colour key for the three teaching methods."""
    lab = C.METHOD_LABELS_FLAT if flat else C.METHOD_SHORT
    if kind == "patch":
        return [Patch(facecolor=method_color(m), edgecolor="none", label=lab[m])
                for m in C.METHODS]
    return [Line2D([], [], color=method_color(m), lw=2.2, label=lab[m])
            for m in C.METHODS]


def difficulty_handles() -> list:
    """Standard key for the two task difficulties: colour + dash + marker."""
    return [Line2D([], [], marker=C.DIFFICULTY_MARKER[d],
                   linestyle="-" if d == "medium" else "--",
                   color=C.DIFFICULTY_COLORS[d], markersize=4.5, lw=1.5,
                   label=C.DIFFICULTY_LABELS[d]) for d in C.DIFFICULTIES]


def method_legend(ax, flat: bool = True, title: str | None = "Teaching method",
                  loc: str = "best", ncol: int = 1) -> None:
    """Deprecated placement wrapper; routes to the bottom like everything else."""
    legend_below(ax, handles=method_handles(flat=flat, kind="patch"), title=title)


def difficulty_legend(ax, loc: str = "best") -> None:
    legend_below(ax, handles=difficulty_handles(), title="Difficulty")


# ---------------------------------------------------------------------------
# Composite marks
# ---------------------------------------------------------------------------
def strip_points(ax, x: float, values, color: str, rng: np.random.Generator,
                 jitter: float = 0.085, size: float = 9, alpha: float = 0.45,
                 zorder: int = 2) -> None:
    v = pd.Series(values).dropna().to_numpy(float)
    if len(v) == 0:
        return
    ax.scatter(x + rng.uniform(-jitter, jitter, len(v)), v, s=size, color=color,
               alpha=alpha, linewidths=0, zorder=zorder)


def mean_ci_marker(ax, x: float, stats_dict: dict, color: str, size: float = 26,
                   capsize: float = 2.6, zorder: int = 5, ci_key: str = "ci") -> None:
    lo = stats_dict.get("ci_low_within", stats_dict.get("ci_low"))
    hi = stats_dict.get("ci_high_within", stats_dict.get("ci_high"))
    m = stats_dict.get("mean")
    if m is None or not np.isfinite(m):
        return
    if lo is not None and np.isfinite(lo) and hi is not None and np.isfinite(hi):
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=color,
                    elinewidth=1.5, capsize=capsize, capthick=1.2, zorder=zorder)
    ax.scatter([x], [m], s=size, color=color, edgecolor="white", linewidth=0.9,
               zorder=zorder + 1)


def subject_lines(ax, df: pd.DataFrame, x_col: str, y_col: str, subject: str,
                  x_positions: dict, color: str = C.LIGHT_GREY, lw: float = 0.7,
                  alpha: float = 0.85, marker: str = "") -> None:
    """One faint line per participant: makes the within-subject structure visible."""
    agg = df.groupby([subject, x_col], observed=True)[y_col].mean().reset_index()
    for _, g in agg.groupby(subject, observed=True):
        g = g.dropna(subset=[y_col])
        xs = [x_positions.get(str(v)) for v in g[x_col]]
        keep = [(x, y) for x, y in zip(xs, g[y_col]) if x is not None]
        if len(keep) > 1:
            ax.plot([k[0] for k in keep], [k[1] for k in keep], color=color, lw=lw,
                    alpha=alpha, zorder=1, marker=marker, markersize=2.5)


def discrete_dots(ax, x: float, values, color: str, max_width: float = 0.30,
                  size: float = 13, alpha: float = 0.6, zorder: int = 2) -> None:
    """
    Count-preserving dot column for bounded discrete scales (Likert, 0/1).

    A kernel density violin is the wrong mark for a 5-point item: it invents
    density between response options and spills past the scale bounds. Stacking
    the actual responses side by side shows the true distribution.
    """
    v = pd.Series(values).dropna().astype(float)
    if v.empty:
        return
    counts = v.value_counts().sort_index()
    step = min(0.05, max_width / max(counts.max(), 1) * 1.6)
    for val, n in counts.items():
        offs = (np.arange(n) - (n - 1) / 2) * step
        ax.scatter(x + offs, np.full(n, val), s=size, color=color, alpha=alpha,
                   linewidths=0, zorder=zorder)


def value_is_discrete(values, max_levels: int = 8) -> bool:
    v = pd.Series(values).dropna()
    return 0 < v.nunique() <= max_levels


def headroom(ax, frac: float = 0.22) -> float:
    """Extend the top of the axis to make room for brackets; return the new start y."""
    lo, hi = ax.get_ylim()
    data_top = hi
    ax.set_ylim(lo, lo + (hi - lo) * (1 + frac))
    return data_top


def violin(ax, x: float, values, color: str, width: float = 0.34, alpha: float = 0.22):
    v = pd.Series(values).dropna().to_numpy(float)
    if len(v) < 4 or np.allclose(v, v[0]):
        return
    parts = ax.violinplot([v], positions=[x], widths=width, showextrema=False,
                          showmeans=False, showmedians=False)
    for b in parts["bodies"]:
        b.set_facecolor(color)
        b.set_alpha(alpha)
        b.set_edgecolor("none")
        b.set_zorder(0)


def boxlet(ax, x: float, values, color: str, width: float = 0.16, zorder: int = 3):
    v = pd.Series(values).dropna().to_numpy(float)
    if len(v) < 3:
        return
    bp = ax.boxplot([v], positions=[x], widths=width, showfliers=False,
                    patch_artist=True, medianprops=dict(color=color, lw=1.2),
                    whiskerprops=dict(color=color, lw=0.8),
                    capprops=dict(color=color, lw=0.8),
                    boxprops=dict(facecolor="white", edgecolor=color, lw=0.8), zorder=zorder)
    return bp


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def _text_boxes(fig, renderer):
    """Collect the bounding box of every piece of text a reader must be able to read."""
    boxes = []

    # Figure-level artists belong to the figure, not to any axes, so iterating
    # fig.axes alone misses them -- which is how a shared x-label and a figure
    # legend ended up on top of each other.
    fig_artists = [("figure text", t) for t in fig.texts
                   if t.get_text().strip() and t.get_visible()]
    fig_artists += [("figure legend", lg) for lg in getattr(fig, "legends", [])
                    if lg.get_visible()]
    for kind, artist in fig_artists:
        try:
            bb = artist.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        label = ("figure legend" if kind == "figure legend"
                 else artist.get_text().replace("\n", " ")[:40])
        boxes.append({"axes": -1, "kind": kind, "text": label, "bbox": bb})

    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        candidates = [("title", ax.title),
                      ("title-left", getattr(ax, "_left_title", None)),
                      ("title-right", getattr(ax, "_right_title", None)),
                      ("xlabel", ax.xaxis.label),
                      ("ylabel", ax.yaxis.label)]
        # Stat footers and callouts are Annotations, not titles or labels. Leaving them
        # out of the check is how four overlapping panel footers reached a PDF.
        for i_txt, txt in enumerate(ax.texts):
            if txt.get_text().strip() and txt.get_visible():
                candidates.append((f"annotation", txt))

        # A legend can sit on top of the data it describes without touching any
        # other text, so check its frame against the axes' own data extent too.
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            candidates.append(("legend", leg))

        # Tick labels, so that a long categorical label on one panel is caught running
        # into its NEIGHBOUR. Crowding within a single axis is handled by the dedicated
        # x/y passes below; the rule that skips same-axes-same-kind pairs keeps the two
        # checks from reporting the same collision twice.
        for txt in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if txt.get_text().strip() and txt.get_visible():
                candidates.append(("tick label", txt))

        for kind, artist in candidates:
            if artist is None or not artist.get_visible():
                continue
            if kind != "legend" and not artist.get_text().strip():
                continue
            try:
                bb = artist.get_window_extent(renderer)
            except Exception:
                continue
            if bb.width <= 0 or bb.height <= 0:
                continue
            label = ("legend" if kind == "legend"
                     else artist.get_text().replace("\n", " ")[:40])
            boxes.append({"axes": i, "kind": kind, "text": label, "bbox": bb})
    return boxes


def _tick_label_boxes(fig, renderer):
    out = []
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        labels = [t for t in ax.get_xticklabels() if t.get_text().strip() and t.get_visible()]
        row = []
        for t in labels:
            # Rotated labels have wide axis-aligned bounding boxes that overlap even
            # when the text reads perfectly — rotation is the fix for crowding, not a
            # symptom of it. Only straight labels are checked.
            if abs(t.get_rotation() % 180) > 1:
                continue
            try:
                row.append((t.get_text(), t.get_window_extent(renderer)))
            except Exception:
                continue
        out.append((i, row))
    return out


def _ytick_label_boxes(fig, renderer):
    """Y tick labels per axes, bottom to top.

    A crowded categorical y axis (one row per participant) collides exactly the way a
    crowded x axis does, but silently: the labels are short, so nothing runs off the
    canvas and the figure still looks plausible at a glance. Rotated labels are skipped
    for the same reason as on the x axis -- their axis-aligned boxes overlap even when
    the text reads cleanly.
    """
    out = []
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        row = []
        for t in ax.get_yticklabels():
            if not (t.get_text().strip() and t.get_visible()):
                continue
            if abs(t.get_rotation() % 180) > 1:
                continue
            try:
                row.append((t.get_text(), t.get_window_extent(renderer)))
            except Exception:
                continue
        out.append((i, row))
    return out


def _legend_over_data(ax, renderer, min_points: int = 1) -> int:
    """
    Count plotted points that fall underneath the legend box.

    Text-vs-text checking cannot catch this: a legend can obscure the data it
    describes while touching no other label. This is the failure that put the
    slope legend on top of the trust points in Plate 3.
    """
    leg = ax.get_legend()
    if leg is None or not leg.get_visible():
        return 0
    try:
        box = leg.get_window_extent(renderer)
    except Exception:
        return 0

    hits = 0
    for coll in ax.collections:                      # scatter marks
        try:
            pts = ax.transData.transform(coll.get_offsets())
        except Exception:
            continue
        for x, y in np.atleast_2d(pts):
            if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1:
                hits += 1
    for line in ax.lines:                            # line vertices
        if not line.get_visible() or line.get_linestyle() in ("None", ""):
            continue
        try:
            pts = ax.transData.transform(line.get_xydata())
        except Exception:
            continue
        for x, y in np.atleast_2d(pts):
            if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1:
                hits += 1
    return hits if hits >= min_points else 0


def _overlap(a, b, pad: float = 0.5) -> bool:
    return (a.x0 < b.x1 - pad and b.x0 < a.x1 - pad
            and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad)


def layout_check(fig, name: str = "") -> list[str]:
    """
    Report text that collides with other text in the rendered figure.

    Label lengths change with the data — a longer measure name or a wider number
    can push a title into its neighbour on a later run. Checking the actual
    rendered geometry catches that automatically instead of relying on someone
    noticing it in the PDF.
    """
    problems: list[str] = []
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception:
        return problems

    boxes = _text_boxes(fig, renderer)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a["axes"] == b["axes"] and a["kind"] == b["kind"]:
                continue
            if _overlap(a["bbox"], b["bbox"]):
                problems.append(
                    f"{a['kind']} '{a['text']}' overlaps {b['kind']} '{b['text']}'")

    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        n = _legend_over_data(ax, renderer)
        if n:
            problems.append(f"legend covers {n} plotted point(s) (axes {i})")

    for ax_i, row in _tick_label_boxes(fig, renderer):
        for k in range(len(row) - 1):
            if _overlap(row[k][1], row[k + 1][1]):
                problems.append(
                    f"x tick labels '{row[k][0]}' and '{row[k + 1][0]}' overlap "
                    f"(axes {ax_i})")

    for ax_i, row in _ytick_label_boxes(fig, renderer):
        for k in range(len(row) - 1):
            if _overlap(row[k][1], row[k + 1][1]):
                problems.append(
                    f"y tick labels '{row[k][0]}' and '{row[k + 1][0]}' overlap "
                    f"(axes {ax_i})")

    # A tick label that overhangs into a NEIGHBOURING panel's plotting rectangle. This
    # is invisible to every text-vs-text rule above, because what it lands on is data,
    # not text: long categorical labels on one panel print straight over the marks of
    # the panel beside it and nothing else moves. Checked against the axes rectangle
    # rather than the artists in it, so it fires on an empty region too -- a label
    # inside someone else's frame is wrong regardless of what happens to be drawn there.
    frames = [(i, ax.get_window_extent(renderer))
              for i, ax in enumerate(fig.axes) if ax.get_visible()]
    for ax_i, row in _tick_label_boxes(fig, renderer) + _ytick_label_boxes(fig, renderer):
        for text, bb in row:
            for other_i, frame in frames:
                if other_i != ax_i and _overlap(bb, frame):
                    problems.append(
                        f"tick label '{text}' (axes {ax_i}) reaches into axes {other_i}")
    return problems


def save(fig, out_dir, name: str, formats=None, check_layout: bool = True) -> list[str]:
    formats = formats or C.FIG_FORMATS
    problems = layout_check(fig, name) if check_layout else []
    paths = []
    for ext in formats:
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, format=ext)
        paths.append(str(p))
    plt.close(fig)
    save.last_layout_problems = problems
    return paths


save.last_layout_problems = []
