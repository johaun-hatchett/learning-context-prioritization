"""Every paper figure, drawn at its exact printed size for each venue.

Files go to ``paper/assets/figures/<venue>/<name>.pdf``. The manuscript includes them unscaled with
``\\venuefig{<name>}``, so a figure's size, aspect and font sizes are set here and nowhere else. To
redesign a figure for one venue, change its entry in ``SIZES`` (inches) or branch on ``venue``. Widths, fonts and
mark sizes come from the venue template (``study_style.venue``): text at the caption size, marks scaled from it.

    python -m src.paper_analysis --render-only
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from .plotstyle import apply_venue_style, venue as template
from .endpoint import average_learner, endpoint_reference, shared_gains, utilities
from .paper_analysis import K, MODELS, entropy, pair_maps

# Printed widths in inches, from each class: acmart sigconf and llncs.
EDM_COLUMN, EDM_TEXT, AIED_TEXT = template("edm").width("column"), template("edm").width("text"), template("aied").width("text")
SIZES = {
    "edm": {
        "example-pair": (EDM_TEXT, 2.9), "rule-r2": (EDM_COLUMN, 3.2),
        "parameters": (EDM_COLUMN, 1.9), "triangles": (EDM_TEXT, 2.05),
        "affinity-coefficients": (EDM_TEXT, 2.0), "consistency-coefficients": (EDM_COLUMN, 2.0),
    },
    "aied": {
        "example-pair": (AIED_TEXT, 2.8), "rule-r2": (AIED_TEXT, 2.6),
        "parameters": (AIED_TEXT * .62, 1.65), "triangles": (AIED_TEXT, 1.75),
        "affinity-coefficients": (AIED_TEXT, 1.9), "consistency-coefficients": (AIED_TEXT, 1.6),
    },
}
# Mark sizes (pt) the helpers below use. emit() sets them from the venue template; these defaults (an 8 pt
# caption) are what the side analyses, which import the helpers, draw with.
M = {"ms": 4.5, "mew": .5, "interval": 1., "ref": .8, "grid": .6, "scale": 1.}


def S(x):
    """A hand-set size (pt, chosen at an 8 pt caption) scaled to the current venue's caption size."""
    return x * M["scale"]


def S2(area):
    """A hand-set scatter area (pt^2) scaled like S."""
    return area * M["scale"] ** 2

# Okabe-Ito, always paired with a marker shape.
BLUE, VERMILLION, ORANGE, GREEN, PURPLE, SKY = "#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"
MODEL = dict(zip(MODELS, [
    {"color": BLUE, "marker": "o", "label": "Gemini"}, {"color": GREEN, "marker": "D", "label": "Luna"},
    {"color": VERMILLION, "marker": "^", "label": "Haiku"}]))
OFFSET = dict(zip(MODELS, (-.25, 0., .25)))
RULE_LABEL = {"Profile-index targeting": "Profile index", "Capped geometric pool": "Geometric pool",
              "Kalai-Smorodinsky": "Kalai–Smorodinsky", "One learner at random": "Random learner",
              "Noise": "Sampling noise", "Fitted blend": "Fitted blend"}


def _save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches=None)  # no cropping: the page is exactly figsize
    plt.close(fig)


def _model_handles():
    return [Line2D([], [], ls="none", marker=s["marker"], color=s["color"], ms=M["ms"], label=s["label"])
            for s in MODEL.values()]


def _top_legend(fig, handles, ncol):
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol, handletextpad=.3, columnspacing=1.1,
               borderaxespad=0.)


def _rows(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.tick_params(axis="y", length=0)
    for y in range(len(labels) - 1):
        ax.axhline(y + .5, color=".9", lw=M["grid"], zorder=0)


def _intervals(ax, values):
    """``values[model]`` is a list of (estimate, low, high), one per row."""
    for model, rows in values.items():
        s = MODEL[model]
        for y, (value, low, high) in enumerate(rows):
            ax.plot([low, high], [y + OFFSET[model]] * 2, color=s["color"], lw=M["interval"])
            ax.plot(value, y + OFFSET[model], ls="none", marker=s["marker"], color=s["color"], ms=M["ms"],
                    mec="white", mew=M["mew"])


def _unit_ticks(ax):
    ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])


def example_policies(size, p, r, q, support, top=5):
    keep = sorted(set().union(*(np.argsort(-x)[:top] for x in (p, r, q))), key=lambda k: -(p + r + q)[k])
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(keep))
    for shift, x, color, label in [(-.27, p, "0.72", "Learner 1 alone"), (0, r, "0.35", "Learner 2 alone"),
                                   (.27, q, BLUE, "Together")]:
        ax.barh(y + shift, x[keep], .25, color=color, label=label, edgecolor="none")
    ax.set_yticks(y, [support[k] for k in keep])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, .2)
    ax.set_xticks([0, .05, .1, .15, .2], ["0", "0.05", "0.1", "0.15", "0.2"])
    ax.set_xlabel("Probability in policy")
    _top_legend(fig, ax.get_legend_handles_labels()[0], 3 if size[0] > 3 else 2)  # two rows when narrow
    return fig


def example_frontier(size, p, r, q, predictions, venue):
    reference = endpoint_reference(p, r)

    def share(policy):  # 0 = the other learner's policy, 1 = the learner's own
        return (utilities(p, r, np.asarray(policy)) - reference) / -reference

    grid = np.linspace(0, 1, 501)[:, None]
    line = share(grid * p + (1 - grid) * r)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(*line.T, color="black", lw=S(1), zorder=1)
    observed, projected = share(q), share(predictions["Fitted blend"])
    ax.plot(*zip(observed, projected), color=BLUE, lw=S(.8), ls="--", zorder=2)
    for label, xy, style in [
            ("Group policy", observed, dict(marker="o", color=BLUE, s=S2(26), zorder=6)),
            ("Its projection", projected, dict(marker="o", facecolor="white", edgecolor=BLUE, linewidths=1, s=S2(26), zorder=5)),
            ("Utilitarian", share(predictions["Utilitarian"]), dict(marker="s", color=ORANGE, s=S2(20), zorder=4)),
            ("Nash", share(predictions["Nash"]), dict(marker="^", color=GREEN, s=S2(24), zorder=4)),
            ("Egalitarian", share(predictions["Egalitarian"]), dict(marker="D", color=PURPLE, s=S2(18), zorder=4)),
            ("Geometric pool", share(predictions["Capped geometric pool"]), dict(marker="P", color=SKY, s=S2(26), zorder=3))]:
        ax.scatter(*xy, label=label, **style)
    low = min(0, *observed) - .04
    _unit_ticks(ax)
    ax.set(xlim=(low, 1.04), ylim=(low, 1.04), aspect="equal", xlabel="Learner 1 tailoring kept",
           ylabel="Learner 2 tailoring kept")
    if venue == "edm":
        fig.legend(loc="outside right center", handletextpad=.2, borderaxespad=0., fontsize=plt.rcParams["legend.fontsize"] - .5)
    else:
        fig.legend(loc="outside upper center", ncol=2, handletextpad=.1, columnspacing=.6, borderaxespad=0., fontsize=plt.rcParams["legend.fontsize"] - 1)
    return fig


def retention(size, benchmarks, *, limits=(-.25, 1.02), ticks=(0, .25, .5, .75, 1),
              labels=("Better-off\nlearner", "Worse-off\nlearner")):
    fig, ax = plt.subplots(figsize=size)
    for row, key in enumerate(["better", "worse"]):
        for model, s in MODEL.items():
            r = benchmarks["models"][model]["retention"]
            low, q1, median, q3, high = r[f"{key}_quantiles"]
            y = row + OFFSET[model]
            ax.plot([low, high], [y, y], color=s["color"], lw=S(.9))
            ax.plot([q1, q3], [y, y], color=s["color"], lw=S(3.2), solid_capstyle="butt", alpha=.45)
            ax.plot(median, y, marker=s["marker"], color=s["color"], ms=S(4.8), mec="white", mew=S(.5), ls="none")
            ax.plot([r["equal_blend_with_noise"][f"{key}_median"]["mean"]] * 2, [y - .11, y + .11], color=ORANGE, lw=S(2),
                    solid_capstyle="butt", zorder=1.5)
    _rows(ax, labels)
    ax.axvline(0, color=".5", lw=S(.7), ls=":", zorder=0)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, [f"{value:g}" for value in ticks])
    ax.set_xlabel("Tailoring kept")
    _top_legend(fig, _model_handles() + [Line2D([], [], ls="none", marker="|", mew=S(2), ms=S(7), color=ORANGE, label="Equal blend")], 4)
    return fig


def rule_losses(size, result, benchmarks):
    names = ["Profile-index targeting", "One learner at random", "Egalitarian", "Capped geometric pool", "Utilitarian",
             "Kalai-Smorodinsky", "Nash", "Projection", "Noise"]
    values = {}
    for model in MODELS:
        saved, extra = result["models"][model], benchmarks["models"][model]["losses"]
        # Larger of the two sampling references for a policy that is exactly its projection.
        noise = max((v for k, v in saved["simulation"]["references"].items() if k.endswith("_projection")),
                    key=lambda v: v["mean"])
        rows = [extra.get(name) or saved["losses"].get(name) for name in names[:-1]]
        values[model] = [(e["estimate"], *e["ci"]) for e in rows] + [(noise["mean"], *noise["range95"])]
    fig, ax = plt.subplots(figsize=size)
    _rows(ax, [RULE_LABEL.get(n, n) for n in names])
    _intervals(ax, values)
    ax.set_xscale("log")
    ax.set_xlim(min(v[1] for rows in values.values() for v in rows) / 1.12,
                max(v[2] for rows in values.values() for v in rows) * 1.12)
    ax.xaxis.set_major_locator(FixedLocator([.03, .05, .1, .2, .3]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Loss, log scale")
    _top_legend(fig, _model_handles(), 3)
    return fig


def order_scatter(size, model, w, i, j):
    _, _, ab, ba = pair_maps(i, j)
    s = MODEL[model]
    fig, ax = plt.subplots(figsize=size)
    for x, low, high in [((0, .5), .5, 1), ((.5, 1), 0, .5)]:  # the favored learner changes with the order
        ax.fill_between(x, low, high, color=".9", lw=0, zorder=0)
    ax.plot([0, 1], [0, 1], color=".4", ls="--", lw=S(.7), zorder=1)
    ax.scatter(w[ab], 1 - w[ba], s=S2(9), marker=s["marker"], color=s["color"], alpha=.55, lw=0, clip_on=False, zorder=2)
    _unit_ticks(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Weight when first", ylabel="Weight when second")
    return fig


def consistency(size, result):
    from scipy.stats import t
    names = ["Entropy", "Profile index", "Atypicality"]
    critical = t.ppf(.975, result["models"][MODELS[0]]["n_learners"] - 1)
    values = {}
    for model in MODELS:
        rows = [result["models"][model]["regression"]["rows"][n] for n in names]
        values[model] = [(r["coef"], r["coef"] - critical * r["se"], r["coef"] + critical * r["se"]) for r in rows]
    fig, ax = plt.subplots(figsize=size)
    ax.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    _rows(ax, names)
    _intervals(ax, values)
    ax.set_xlabel("Change in weight per learner-level SD")
    _top_legend(fig, _model_handles(), 3)
    return fig


def _logit(policy):
    """Log-odds of selection with the pick-five maximum of 1/5."""
    policy = np.asarray(policy, float)
    return np.log(policy / (1 / K - policy))


def _sentence(name):
    return name[:1].upper() + name[1:].lower()


TARGETS = (.8, .5, .2)  # where the group sits between B (0) and A (1): favors A, halfway, favors B


def _positions(zA, zB, zG, pool=10, separation=.35):
    """For the strategies where the two learners differ most, and clearly (at least ``separation`` of the largest
    difference): where the group lands between them, 1 at A and 0 at B."""
    gap = np.abs(zA - zB)
    top = [k for k in np.argsort(-gap)[:pool] if gap[k] >= separation * gap.max()]
    top = np.array(top)
    return top, (zG[top] - zB[top]) / (zA[top] - zB[top])


def _mixed_strategies(zA, zB, zG, rows=5, pool=10):
    """Strategies where the group favors A, sits about halfway, and favors B (closest to TARGETS), then the largest
    remaining clear differences; ordered from most A-leaning to most B-leaning learner difference."""
    top, t = _positions(zA, zB, zG, pool)
    chosen = []
    for target in TARGETS:
        for k in np.argsort(np.abs(t - target)):
            if top[k] not in chosen:
                chosen.append(top[k])
                break
    for k in top:
        if len(chosen) >= rows:
            break
        if k not in chosen:
            chosen.append(k)
    chosen = np.array(chosen)
    return chosen[np.argsort(-(zA[chosen] - zB[chosen]))]


def typical_pair(result, arrays, model, pool=10):
    """Example pair for Figure 1, chosen to illustrate a compromise: among ordered pairs whose blend weight is near
    one half (|w - 1/2| <= 0.1) and whose tailoring strength is within half an interquartile range of its median, the
    one whose clear strategy differences come closest to showing the group favoring A, halfway, and favoring B."""
    ar, r = arrays[model], result["models"][model]
    i, j, p, q, d = ar["i"], ar["j"], ar["p"], ar["q"], ar["base"]
    gamma, w = np.array((r.get("strength") or {})["values"]), np.asarray(ar["w"])
    z = (gamma - np.median(gamma)) / np.subtract(*np.quantile(gamma, [.75, .25]))
    candidates = np.flatnonzero((np.abs(w - .5) <= .1) & (np.abs(z) <= .5))
    if not len(candidates):
        candidates = np.argsort(np.abs(w - .5))[:20]
    def miss(k):
        zA, zB, zG = (_logit(x) - _logit(d) for x in (p[i[k]], p[j[k]], q[k]))
        top, t = _positions(zA, zB, zG, pool)
        if len(top) < 5:
            return np.inf
        return sum(np.abs(t - target).min() for target in TARGETS)
    return int(min(candidates, key=lambda k: (miss(k), abs(w[k] - .5))))


def example_pair(size, p, r, q, d, predictions, support, rows=5):
    """Figure 1. Left: each learner's and the pair's preference for a strategy, in log-odds relative to the generic
    policy (the shared disagreement point). Right: each learner's gain over that policy,
    KL(p_k || d) - KL(p_k || pi), in a window around the frontier (the arithmetic blends). The left panel shows strategies
    where the group lands near A, near B and in between (see _mixed_strategies)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=size, gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
    zA, zB, zG = (_logit(x) - _logit(d) for x in (p, r, q))
    pick = _mixed_strategies(zA, zB, zG, rows)
    _rows(left, [_sentence(support[k]) for k in pick])
    style = dict(ms=M["ms"] * 1.1, mec="white", mew=M["mew"], ls="none")
    for row, k in enumerate(pick):
        left.plot([zA[k], zB[k]], [row, row], color=".65", lw=S(1), zorder=1)
        left.plot(zA[k], row, marker="o", color=BLUE, zorder=3, **style)
        left.plot(zB[k], row, marker="s", color=ORANGE, zorder=3, **style)
        left.plot(zG[k], row, marker="D", color=GREEN, zorder=4, **{**style, "ms": style["ms"] * .9})
    left.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    edge = 1.1 * np.abs(np.concatenate([zA[pick], zB[pick], zG[pick]])).max()
    left.set_xlim(-edge, edge)
    left.set_xticks([-.8 * edge, 0, .8 * edge], ["Less", "Generic", "More"])
    left.tick_params(axis="x", length=0)
    left.set_xlabel("How often chosen")

    gain = lambda policy: shared_gains(p, r, d, np.asarray(policy))
    frontier = gain(np.linspace(0, 1, 401)[:, None] * p + (1 - np.linspace(0, 1, 401)[:, None]) * r)
    right.plot(*frontier.T, color="black", lw=S(1.2), zorder=2)
    for name, marker in [("Utilitarian", "^"), ("Egalitarian", "v"), ("Nash", "p")]:
        right.plot(*gain(predictions[name]), marker=marker, color=PURPLE, zorder=4, **style)
    A, B, G = gain(p), gain(r), gain(q)
    right.plot(*A, marker="o", color=BLUE, zorder=4, **style)
    right.plot(*B, marker="s", color=ORANGE, zorder=4, **style)
    right.plot(*G, marker="D", color=GREEN, zorder=5, **style)
    points = np.vstack([frontier, G])  # the window spans the frontier: B at top left, A at bottom right
    pad = .08 * np.ptp(points, 0)
    right.set(xlim=(points[:, 0].min() - pad[0], points[:, 0].max() + pad[0]),
              ylim=(points[:, 1].min() - pad[1], points[:, 1].max() + pad[1]), xticks=[], yticks=[],
              xlabel="Alignment with A", ylabel="Alignment with B")
    mk = lambda marker, color, label: Line2D([], [], marker=marker, color=color, label=label, **style)
    fig.legend(handles=[mk("o", BLUE, "Learner A"), mk("s", ORANGE, "Learner B"), mk("D", GREEN, "Both learners"),
                        mk("^", PURPLE, "Utilitarian"), mk("v", PURPLE, "Egalitarian"), mk("p", PURPLE, "Nash")],
               loc="outside upper center", ncol=6, handletextpad=.15, columnspacing=1.0, borderaxespad=0.)
    return fig


def premise(size, arrays, result, support, model=MODELS[0], rows=8):
    """Figure 1: shared plans are largely explained by blends of the two learners' plans.

    Left: one pair (``model``) whose closest blend explains a typical share of its departure from the average shared
    plan. For the strategies where the two learners differ most: each learner's plan, the shared plan (green), and the
    closest blend's prediction (hollow), in log-odds relative to the generic plan. Right: for every pair and strategy,
    each model's observed against predicted departure from that model's average shared plan, in selection rate (the
    share of the five picks), with the pooled R^2 (deviance explained) of the closest blend.
    """
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=size, layout="constrained")
    grid = GridSpec(3, 2, figure=fig, width_ratios=[3.6, 1])
    left = fig.add_subplot(grid[:, 0])
    ar = arrays[model]
    i, j, p, q, d = ar["i"], ar["j"], ar["p"], ar["q"], ar["base"]
    fit = ar["predictions"]["Fitted blend"]
    qbar = q.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        explained = 1 - (q * np.log(q / fit)).sum(1) / (q * np.log(q / qbar)).sum(1)
    w = np.asarray(ar["w"])
    # Pairs with a typical fit (explained share within 0.05 of the median) and a balanced blend; among them, the one
    # whose learners differ most on their most different strategies, so each learner's marker is visible.
    spread = lambda k: np.sort(np.abs(_logit(p[i[k]]) - _logit(p[j[k]])))[-rows:].sum()
    ok = np.flatnonzero((np.abs(w - .5) <= .25) & (np.abs(explained - np.median(explained)) <= .05))
    k = int(max(ok, key=spread)) if len(ok) else int(np.argmin(np.abs(explained - np.median(explained))))
    zA, zB, zG, zP = (_logit(x) - _logit(d) for x in (p[i[k]], p[j[k]], q[k], fit[k]))
    gap = np.abs(zA - zB)
    pick = np.argsort(-gap)[:rows]
    pick = pick[np.argsort(-(zA[pick] - zB[pick]))]
    _rows(left, [_sentence(support[s]) for s in pick])
    style = dict(ms=M["ms"] * 1.1, mec="white", mew=M["mew"], ls="none")
    for row, s in enumerate(pick):
        left.plot([zA[s], zB[s]], [row, row], color=".7", lw=S(1), zorder=1)
        left.plot(zP[s], row, marker="o", mfc="none", mec="black", mew=S(.8), ms=style["ms"] * 1.9, ls="none", zorder=3)
        left.plot(zG[s], row, marker="D", color=GREEN, zorder=4, **style)
        left.plot(zA[s], row, marker="o", color=BLUE, zorder=5, **style)
        left.plot(zB[s], row, marker="s", color=ORANGE, zorder=5, **style)
    left.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    edge = 1.1 * np.abs(np.concatenate([zA[pick], zB[pick], zG[pick], zP[pick]])).max()
    left.set_xlim(-edge, edge)
    left.set_xticks([-.8 * edge, 0, .8 * edge], ["Less", "Generic", "More"])
    left.tick_params(axis="x", length=0)
    left.set_xlabel("How often chosen")

    panels = [fig.add_subplot(grid[r, 1]) for r in (0, 1, 2)]
    devs = {}
    for m in MODELS:
        a = arrays[m]
        qm, fm = a["q"], a["predictions"]["Fitted blend"]
        devs[m] = (K * (fm - qm.mean(0))).ravel(), (K * (qm - qm.mean(0))).ravel()
    lim = np.quantile(np.abs(np.concatenate([np.concatenate(v) for v in devs.values()])), .998) * 1.05
    for ax, m in zip(panels, MODELS):
        x, y = devs[m]
        ax.plot([-lim, lim], [-lim, lim], color=".5", lw=S(.7), ls="--", zorder=0)
        ax.scatter(x, y, s=S2(1.2), color=MODEL[m]["color"], alpha=.18, lw=0, rasterized=True, zorder=1)
        r2 = result["models"][m]["r2"]["Fitted blend"]["estimate"]
        ax.text(.04, .96, f"{MODEL[m]['label']}\n$R^2={r2:.2f}$", transform=ax.transAxes, ha="left", va="top",
                color=MODEL[m]["color"])
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
        ticks = [-.5, 0, .5] if lim > .55 else [-.25, 0, .25]
        labels = [f"{t:g}".replace("-", "\u2212") for t in ticks]
        ax.set_xticks(ticks, labels if ax is panels[-1] else [])
        ax.set_yticks(ticks, labels)
    panels[1].set_ylabel("Observed change from\nthe average shared plan")
    panels[-1].set_xlabel("Predicted change")
    mk = lambda marker, color, label, **kw: Line2D([], [], marker=marker, color=color, label=label, **{**style, **kw})
    fig.legend(handles=[mk("o", BLUE, "Learner A"), mk("s", ORANGE, "Learner B"), mk("D", GREEN, "Both learners"),
                        mk("o", "black", "Closest blend", mfc="none", mec="black", ms=style["ms"] * 1.9, mew=S(.8))],
               loc="outside upper center", ncol=4, handletextpad=.15, columnspacing=1.2, borderaxespad=0.)
    return fig, (int(i[k]), int(j[k]), float(explained[k]))


FAIR_RULES = ("Utilitarian", "Nash", "Kalai-Smorodinsky", "Egalitarian")
RULE_BAND = "#B3E2D5"  # Okabe-Ito bluish green (#009E73) at 30% on white, opaque


def premise_pair(size, arrays, support, model=MODELS[0], rows=10):
    """Figure 1: one pair, full width. For the strategies where the two learners differ most: each learner's policy,
    the shared policy (black diamond), and the range spanned by the four bargaining rules' policies (band), in
    log-odds relative to the generic policy. The pair is typical in how far the best-fitting rule falls short of the
    closest blend (gap within the middle 20% of pairs) and, among those, has the learners who differ most."""
    ar = arrays[model]
    i, j, p, q, d = ar["i"], ar["j"], ar["p"], ar["q"], ar["base"]
    kl_to = lambda pred: (q * np.log(q / pred)).sum(1)
    best_rule = np.min([kl_to(ar["predictions"][n]) for n in FAIR_RULES], axis=0)
    gap = best_rule - kl_to(ar["predictions"]["Fitted blend"])
    lo, hi = np.quantile(gap, [.4, .6])
    spread = lambda k: np.sort(np.abs(_logit(p[i[k]]) - _logit(p[j[k]])))[-rows:].sum()
    ok = np.flatnonzero((gap >= lo) & (gap <= hi))
    k = int(max(ok, key=spread))
    zA, zB, zG = (_logit(x) - _logit(d) for x in (p[i[k]], p[j[k]], q[k]))
    zR = np.stack([_logit(ar["predictions"][n][k]) - _logit(d) for n in FAIR_RULES])
    pick = np.argsort(-np.abs(zA - zB))[:rows]
    pick = pick[np.argsort(-(zA[pick] - zB[pick]))]
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    style = dict(ms=M["ms"] * 1.1, mec="white", mew=M["mew"], ls="none")
    band = S(5.5)
    _rows(ax, [_sentence(support[s]) for s in pick])
    for r, s in enumerate(pick):
        ax.plot([zA[s], zB[s]], [r, r], color=".8", lw=S(.6), zorder=1)
        ax.plot([zR[:, s].min(), zR[:, s].max()], [r, r], color=RULE_BAND, lw=band, solid_capstyle="round", zorder=2)
        ax.plot(zA[s], r, marker="o", color=BLUE, zorder=4, **style)
        ax.plot(zB[s], r, marker="s", color=ORANGE, zorder=4, **style)
        ax.plot(zG[s], r, marker="D", color="black", zorder=5, **style)
    ax.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    values = np.concatenate([zA[pick], zB[pick], zG[pick], zR[:, pick].ravel()])
    lo, hi = values.min(), values.max()
    pad = .06 * (hi - lo)
    left, right = min(lo - pad, -pad), max(hi + pad, pad)
    ax.set_xlim(left, right)
    ax.set_xticks([left, 0, right], ["Lower", "Generic", "Higher"])
    for label, align in zip(ax.get_xticklabels(), ("left", "center", "right")):
        label.set_horizontalalignment(align)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Odds of being chosen")
    mk = lambda marker, color, label: Line2D([], [], marker=marker, color=color, label=label, **style)
    fig.legend(handles=[mk("o", BLUE, "Learner A alone"), mk("s", ORANGE, "Learner B alone"),
                        mk("D", "black", "Both learners"),
                        Line2D([], [], color=RULE_BAND, lw=band, solid_capstyle="butt", label="Any fairness rule")],
               loc="outside upper center", ncol=4, handletextpad=.5, handlelength=1.4, columnspacing=1.4, borderaxespad=0.)
    outside = np.mean([(zG[s] < zR[:, s].min() - 1e-9) or (zG[s] > zR[:, s].max() + 1e-9) for s in pick])
    return fig, (int(i[k]), int(j[k]), float(outside))


def rule_r2(size, result):
    """Deviance explained by each aggregation rule of Section 3.4, against the noise ceiling."""
    # Only the rules Section 3.4 defines; the projection is introduced later (Section 5), so it is not shown here.
    names = ["First-listed learner", "Second-listed learner", "Profile-index targeting", "Egalitarian",
             "Capped geometric pool", "Nash", "Kalai-Smorodinsky", "Utilitarian", "Noise"]
    values = {}
    for model in MODELS:
        saved = result["models"][model]
        noise = max((v for k, v in saved["simulation"]["references"].items() if k.endswith("_projection")),
                    key=lambda v: v["mean"])
        ref = saved["r2_reference_loss"]
        ceiling = (1 - noise["mean"] / ref, 1 - noise["range95"][1] / ref, 1 - noise["range95"][0] / ref)
        values[model] = [(saved["r2"][n]["estimate"], *saved["r2"][n]["ci"]) for n in names[:-1]] + [ceiling]
    fig, ax = plt.subplots(figsize=size)
    _rows(ax, [{"Noise": "Noise ceiling", "Generic policy": "Generic policy"}.get(n, RULE_LABEL.get(n, n)) for n in names])
    ax.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    _intervals(ax, values)
    low = max(-1.5, min(v[1] for rows in values.values() for v in rows))
    ax.set_xlim(low - .05, 1.02)
    ax.set_xlabel("$R^2$ (deviance explained)")
    for model in MODELS:  # rows off the left edge are marked with an arrow
        for y, (value, *_ ) in enumerate(values[model]):
            if value < low:
                ax.annotate("", (low - .03, y + OFFSET[model]), (low + .07, y + OFFSET[model]),
                            arrowprops=dict(arrowstyle="->", color=MODEL[model]["color"], lw=S(.8)))
    _top_legend(fig, _model_handles(), 3)
    return fig


STYLE_LINE = dict(zip(MODELS, ("-", "--", ":")))


def pair_parameters(size, result):
    """Histograms over pairs of dilution gamma_ij (ordered pairs), order effect beta_ij and affinity strength |alpha_ij|
    (unordered pairs), one step outline per model, with each model's mean (line) and 95% learner-jackknife interval
    (band). Grey band on beta: the middle 95% of per-pair beta when responses are shuffled between the two orders."""
    fig, axes = plt.subplots(1, 3, figsize=size, layout="constrained")
    panels = [("gamma", r"Tailoring strength $\gamma_{ij}$", (0, 1)), ("beta", r"Order effect $\beta_{ij}$", (-1, 1)),
              ("alpha", r"Affinity strength $|\alpha_{ij}|$", (0, 1))]
    for ax, (key, label, (lo, hi)) in zip(axes, panels):
        bins = np.linspace(lo, hi, 21)
        top = 0
        for model in MODELS:
            r, s = result["models"][model], MODEL[model]
            values, e = {"gamma": (r["strength"]["values"], r["strength"]["gamma"]),
                         "beta": (r["betas"], r["order"]),
                         "alpha": (np.abs(r["affinity"]["signed"]), r["affinity"]["strength"])}[key]
            values = np.clip(values, lo, hi)
            share = np.histogram(values, bins)[0] / len(values)
            top = max(top, share.max())
            ax.stairs(share, bins, color=s["color"], ls=STYLE_LINE[model], lw=S(1))
            ax.axvspan(*e["ci"], color=s["color"], alpha=.18, lw=0, zorder=0)
            ax.axvline(e["estimate"], color=s["color"], ls=STYLE_LINE[model], lw=S(1.3))
            if key == "beta" and r["permutation"].get("null_beta_quantiles"):
                null = r["permutation"]["null_beta_quantiles"]
                ax.axvspan(null[0], null[-1], color=".92", lw=0, zorder=-1)
        if key == "beta":
            ax.axvline(0, color=".5", lw=S(.7), ls="--", zorder=0)
        ax.set(xlim=(lo, hi), ylim=(0, top * 1.08), xlabel=label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of pairs")
    handles = [Line2D([], [], color=MODEL[m]["color"], ls=STYLE_LINE[m], lw=S(1.3), label=MODEL[m]["label"]) for m in MODELS]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=2.4, borderaxespad=0.)
    return fig


def affinity_coefficients(size, result):
    """Change in affinity alpha per learner-level SD difference in each attribute, one no-intercept regression per
    attribute, laid out across the page: profile index first, then the 15 MSLQ constructs (abbreviated)."""
    regs = {m: result["models"][m]["affinity"]["regressions"] for m in MODELS}
    names = list(regs[MODELS[0]])
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.axhline(0, color=".5", lw=S(.7), ls="--", zorder=0)
    for k in range(len(names) - 1):
        ax.axvline(k + .5, color=".9", lw=M["grid"], zorder=0)
    ax.axvline(.5, color=".6", lw=M["grid"], zorder=0)  # separates the profile index from the constructs
    for model, s in MODEL.items():
        for x, name in enumerate(names):
            e = regs[model][name]
            ax.plot([x + OFFSET[model]] * 2, e["ci"], color=s["color"], lw=M["interval"])
            ax.plot(x + OFFSET[model], e["estimate"], ls="none", marker=s["marker"], color=s["color"], ms=M["ms"],
                    mec="white", mew=M["mew"])
    ax.set_xticks(range(len(names)), [regs[MODELS[0]][n]["abbreviation"] for n in names])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-.6, len(names) - .4)
    ax.set_ylabel("Change in learner affinity per SD")
    fig.legend(handles=_model_handles(), loc="outside upper center", ncol=3, handletextpad=.3, columnspacing=1.1,
               borderaxespad=0.)
    return fig


def parameter_histograms(size, result, key):
    """One fitted parameter across pairs, one panel per model: a filled histogram, the mean (solid line) and its 95%
    learner-level jackknife interval (shaded). Order effect: the middle 95% of beta with each pair's responses shuffled
    between its two orders (grey). Affinity strength: the mean expected from equal blends with the same noise (dashed)."""
    fig, axes = plt.subplots(1, 3, figsize=size, sharex=True, sharey=True, layout="constrained")
    spec = {"gamma": (np.linspace(0, 1, 21), (0, 1), r"Tailoring strength $\gamma_{ij}$", "Pairs"),
            "beta": (np.linspace(-1, 1, 25), (-1, 1), r"Order effect $\beta_{ij}$", "Pairs"),
            "alpha": (np.linspace(0, 1, 21), (0, 1), r"Affinity $|\alpha_{ij}|$", "Pairs")}[key]
    bins, limits, xlabel, ylabel = spec
    for ax, model in zip(axes, MODELS):
        r, s = result["models"][model], MODEL[model]
        if key == "gamma":
            values, summary = np.array(r["strength"]["values"]), r["strength"]["gamma"]
        elif key == "beta":
            values, summary = np.array(r["betas"]), r["order"]
            null = r.get("permutation", {}).get("null_beta_quantiles")
            if null:
                ax.axvspan(null[0], null[-1], color=".88", lw=0, zorder=0)
        else:
            values, summary = np.abs(np.array(r["affinity"]["signed"])), r["affinity"]["strength"]
            reference = r["affinity"].get("strength_if_equal_blends")
            if reference:
                ax.axvline(reference["mean"], color=".35", ls="--", lw=S(.9), zorder=3)
        ax.hist(values, bins=bins, color=s["color"], alpha=.55, edgecolor=s["color"], lw=S(.5), zorder=1)
        ax.axvspan(*summary["ci"], color=s["color"], alpha=.25, lw=0, zorder=2)
        ax.axvline(summary["estimate"], color=s["color"], lw=S(1.4), zorder=4)
        ax.set_xlim(*limits)
        right = key != "gamma"  # direct label, clear of the bars (strength piles up near one)
        ax.text(.96 if right else .04, .95, s["label"], transform=ax.transAxes, ha="right" if right else "left", va="top",
                color=s["color"])
    top = max(ax.get_ylim()[1] for ax in axes)
    axes[0].set_ylim(0, top * 1.3)  # headroom for the direct labels; the y-axis is shared
    fig.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    axes[0].set_ylabel(ylabel)
    if key == "beta":
        axes[0].set_xticks([-1, 0, 1], ["−1", "0", "1"])
    else:
        axes[0].set_xticks([0, .5, 1], ["0", "0.5", "1"])
    return fig


def parameter_grid(size, result):
    """Shapes of the per-pair blend parameters: one row per model, one column per parameter (tailoring strength gamma
    and the weight w on the first-listed learner, over all ordered pairs), each column's name as its x-axis label.
    Each unordered pair contributes both orders, w_ij = (1 + beta + alpha)/2 and w_ji = (1 + beta - alpha)/2, so the
    mean of w is 0.5 + mean(beta)/2 and its spread around that mean reflects learner affinity. Filled histograms with
    white bar outlines; the dashed line is the mean (intervals are in Table 1)."""
    cols = [("gamma", "Tailoring strength,\n$\\gamma$"), ("w", "Weight on first-listed\nlearner, $w$")]
    bins = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(3, 2, figsize=size, sharex="col", layout="constrained")
    for row, model in enumerate(MODELS):
        r, s = result["models"][model], MODEL[model]
        for col, (key, label) in enumerate(cols):
            ax = axes[row, col]
            if key == "gamma":
                values = np.array(r["strength"]["values"])
                mean = r["strength"]["gamma"]["estimate"]
            else:
                beta, alpha = np.array(r["betas"]), np.array(r["affinity"]["signed"])
                values = np.concatenate([(1 + beta + alpha) / 2, (1 + beta - alpha) / 2])
                mean = float(values.mean())
            ax.hist(values, bins=bins, color=s["color"], edgecolor="white", lw=S(.4), zorder=1)
            ax.axvline(mean, color="black", lw=S(.7), ls=(0, (3, 1.5)), zorder=3)
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="x", length=S(2), pad=1)
            ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
            if col == 0:
                ax.set_ylabel(s["label"], rotation=0, ha="right", va="center")
            if row == 2:
                ax.set_xlabel(label)
    return fig


TRIANGLE_HEIGHT = np.sqrt(3) / 2


def _triangle_point(w, gamma):
    """Place a closest blend (1-gamma) generic + gamma [w left + (1-w) right] in the triangle whose top edge is the
    frontier (w from 0 at the left to 1 at the right) and whose bottom vertex is the generic policy. These are
    barycentric coordinates: constant gamma is a horizontal line, constant w a ray from the generic vertex."""
    w, gamma = np.asarray(w), np.asarray(gamma)
    return gamma * w + (1 - gamma) / 2, -(1 - gamma) * TRIANGLE_HEIGHT


def _triangle_frame(ax, xlabel, ylabel):
    H = TRIANGLE_HEIGHT
    ax.fill([0, 1, .5], [0, 0, -H], color=".96", lw=0, zorder=0)
    ax.plot([0, .5, 1], [0, -H, 0], color=".6", lw=S(.7), zorder=1)
    ax.plot([0, 1], [0, 0], color="black", lw=S(1.4), zorder=2)
    for v in (.25, .5, .75):
        (x0, x1), y = _triangle_point([0, 1], v)
        ax.plot([x0, x1], [y, y], color=".86", lw=S(.5), zorder=1)
        ax.plot([v, .5], [0, -H], color=".86", lw=S(.5), zorder=1)
    ticks, labels = [0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"]
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(ticks, labels)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_yticks([-(1 - v) * H for v in ticks], labels)
    if ylabel:
        ax.set_ylabel("Tailoring strength, $\\gamma$")
    for side in ("right", "bottom"):
        ax.spines[side].set_visible(False)
    for side in ("left", "top"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(S(.6))
        ax.spines[side].set_position(("outward", 3))
    ax.spines["left"].set_bounds(-H, 0)
    ax.spines["top"].set_bounds(0, 1)
    ax.tick_params(bottom=False, right=False)
    ax.grid(False)
    ax.set(xlim=(-.02, 1.02), ylim=(-H - .02, .02), aspect="equal")


def blend_triangles(size, result, arrays):
    """Every ordered pair's closest blend as a position in a triangle: the frontier of blends of the two learners'
    policies on top (weight w on the first-listed learner from 0 at the left to 1 at the right), the generic policy at
    the bottom vertex, tailoring strength gamma as height. One panel per model, each in its own marker; the large
    marker is the mean weight (0.5 + mean beta / 2) and mean tailoring strength."""
    fig, axes = plt.subplots(1, 3, figsize=size, layout="constrained")
    for k, (ax, model) in enumerate(zip(axes, MODELS)):
        s = MODEL[model]
        w = np.asarray(arrays[model]["w"])
        gamma = np.asarray(result["models"][model]["strength"]["values"])
        # At the narrower AIED width the three labels would collide, so only the middle panel carries it.
        _triangle_frame(ax, "Weight on first-listed learner, $w$" if size[0] > 5.5 or k == 1 else None, k == 0)
        ax.set_title(s["label"], loc="center")
        ax.scatter(*_triangle_point(w, gamma), s=6 * M["scale"] ** 2, marker=s["marker"], color=s["color"],
                   alpha=.35, lw=0, zorder=3, clip_on=False)
        ax.plot(*_triangle_point(w.mean(), gamma.mean()), marker=s["marker"], color=s["color"], ms=M["ms"] * 1.3,
                mec="black", mew=S(.6), ls="none", zorder=4)
    fig.align_titles()
    return fig


def emit(result, benchmarks, arrays, paper):
    gemini = arrays[MODELS[0]]
    k = typical_pair(result, arrays, MODELS[0])
    p, r, q = gemini["p"][gemini["i"][k]], gemini["p"][gemini["j"][k]], gemini["q"][k]
    example = {name: policy[k] for name, policy in gemini["predictions"].items()}
    defaults = dict(M)
    lows = [benchmarks["models"][m]["retention"]["worse_quantiles"][0] for m in MODELS]
    retention_limits = (min(-.25, np.floor(min(lows) * 4) / 4 - .05), 1.02)
    for venue, sizes in SIZES.items():
        if venue != "edm":  # the AIED version is no longer maintained
            continue
        out = paper / "assets/figures" / venue
        out.mkdir(parents=True, exist_ok=True)
        t = apply_venue_style(venue)
        M.update({k: t.marks[k] for k in ("ms", "mew", "interval", "ref", "grid")}, scale=t.caption / 8)
        _save(premise_pair(sizes["example-pair"], arrays, result["example_support"])[0], out, "example-pair")

        _save(rule_r2(sizes["rule-r2"], result), out, "rule-r2")
        _save(parameter_grid(sizes["parameters"], result), out, "parameters")
        _save(blend_triangles(sizes["triangles"], result, arrays), out, "triangles")
        _save(consistency(sizes["consistency-coefficients"], result), out, "consistency-coefficients")
        if "regressions" in result["models"][MODELS[0]]["affinity"]:
            _save(affinity_coefficients(sizes["affinity-coefficients"], result), out, "affinity-coefficients")
    M.update(defaults)

