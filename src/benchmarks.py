"""Benchmarks and paired contrasts that give the main estimates a scale. No model calls.

- Retention: how much of each learner's tailoring the group policy keeps (0 = the generic policy, the
  shared disagreement point; 1 = the learner's own), against equal blends and fitted blends
  that carry the same sampling noise.
- Order: how often reversing a pair changes which learner has the higher weight, and how far the
  policy itself moves, against the conditional shuffle of `paper_analysis.order_permutations`.
- Contrasts on the same pairs: between models, between rules, between effort settings.
- Reference losses: one learner's policy chosen at random, the first-listed learner's policy, and
  blends of two unrelated learners' policies.
- The entropy slope each learner-symmetric rule would produce.

All of these were chosen after seeing the data; none was preregistered. Intervals are learner-level
jackknife intervals, unadjusted for multiplicity.

    python -m src.benchmarks        # writes results/benchmarks.json
"""
from __future__ import annotations

import json

import numpy as np

from .composition import visible_risk_scores
from .endpoint import average_learner
from .cache import cached, progress
import time
from .paper_analysis import (
    K, MODELS, N, RULES, STUDY, Trials, blend_weight, entropy, estimate, fit_blend, held_out_losses, kl, load_run,
    mixture_counts, pair_maps, power_pool, resample_counts, rule_predictions, smooth,
)

RESULT = STUDY / "results/benchmarks.json"
REPLICATES, PERMUTATIONS, SEED, FOLD_SEED = 500, 2000, 20261216, 20261117
MARGIN = .1  # both weights at least this far from one half
QUANTILES = [.1, .25, .5, .75, .9]


def retention(p, r, q, d):
    """Share of tailoring each learner keeps over the shared policy d: 1 - KL(own || q) / KL(own || d).

    NaN where a learner's policy coincides with d.
    """
    def share(own):
        gap = kl(own, d)
        return 1 - np.divide(kl(own, q), gap, out=np.full(len(gap), np.nan), where=gap > 1e-12)
    return share(p), share(r)


def retention_summary(p, r, q, d):
    first, second = retention(p, r, q, d)
    ok = np.isfinite(first) & np.isfinite(second)
    low, high = np.minimum(first, second)[ok], np.maximum(first, second)[ok]
    return {"mean": float(np.mean((first[ok] + second[ok]) / 2)), "worse_median": float(np.median(low)),
            "better_median": float(np.median(high)), "both_positive": float(np.mean(low > 0)),
            "undefined": int((~ok).sum())}


def switched(first, second, margin=0.):
    """Whether the favored learner changes: one learner's weight when listed first, then second."""
    return ((first - .5) * (second - .5) < 0) & (np.minimum(abs(first - .5), abs(second - .5)) > margin)


def typical_pair(worse, better):
    """Pair whose worse- and better-off retention lie closest to the two medians."""
    return int(np.argmin(abs(worse - np.median(worse)) + abs(better - np.median(better))))


def spread(values):
    return {"mean": float(np.mean(values)), "range95": np.quantile(values, [.025, .975]).tolist(),
            "maximum": float(np.max(values))}


def retention_block(d, p, q, w, rng, replicates, base):
    i, j = d["i"], d["j"]
    center = base  # the generic policy, held fixed across replicates (estimated from 500 trials)
    first, second = retention(p[i], p[j], q, center)
    worse, better = np.minimum(first, second), np.maximum(first, second)
    out = {"mean": estimate((first + second) / 2, i, j, len(p)),
           "worse_quantiles": np.quantile(worse, QUANTILES).tolist(),
           "better_quantiles": np.quantile(better, QUANTILES).tolist(), "quantiles": QUANTILES,
           "both_positive": float(np.mean(worse > 0)),
           "exact_equal_blend": retention_summary(p[i], p[j], (p[i] + p[j]) / 2, center)}
    k = typical_pair(worse, better)
    out["typical_pair"] = {"learners": [int(i[k]), int(j[k])], "worse": float(worse[k]), "better": float(better[k]),
                           "rule": "Ordered pair minimizing the summed distance of worse- and better-off retention from their medians"}
    for name, weight in [("equal_blend_with_noise", np.full(len(i), .5)), ("fitted_blend_with_noise", w)]:
        runs = []
        start = time.time()
        for rep in range(replicates):
            if rep: progress(name.replace("_", " "), rep - 1, replicates, start)
            solo = smooth(resample_counts(d["solo"], rng))
            runs.append(retention_summary(solo[i], solo[j], smooth(mixture_counts(d["solo"], i, j, weight, rng)), center))
        out[name] = {key: spread([r[key] for r in runs]) for key in ("worse_median", "better_median", "both_positive")}
        # Individual ratios explode when two resampled policies nearly coincide, so summarize means by their median.
        out[name]["mean"] = float(np.median([r["mean"] for r in runs]))
    return out


def order_block(d, p, base, rng, permutations):
    a, b, ab, ba = pair_maps(d["i"], d["j"])

    def weights(x, y):
        return blend_weight(smooth(x.sum(1)), p[a], p[b], base), 1 - blend_weight(smooth(y.sum(1)), p[b], p[a], base)

    def moved(x, y):  # total variation in expected selections out of five
        return K * .5 * abs(x.mean(1) - y.mean(1)).sum(1).mean() / K

    def statistics(x, y):
        first, second = weights(x, y)
        return {"switch": switched(first, second).mean(), "switch_margin": switched(first, second, MARGIN).mean(),
                "mean_square": np.mean((first - second) ** 2), "selections_changed": moved(x, y)}

    first, second = weights(d["group"][ab], d["group"][ba])
    observed = statistics(d["group"][ab], d["group"][ba])
    pooled = np.concatenate([d["group"][ab], d["group"][ba]], axis=1)
    null = []
    start = time.time()
    for k in range(permutations):
        if k: progress("order-switch shuffles", k - 1, permutations, start)
        order = np.argsort(rng.random((len(a), 2 * N)), axis=1)[:, :, None]
        x = np.take_along_axis(pooled, order, axis=1)
        null.append(statistics(x[:, :N], x[:, N:]))
    out = {key: {"observed": float(value), "null": spread([r[key] for r in null]),
                 "exceedances": int(np.sum([r[key] >= value - 1e-15 for r in null]))} for key, value in observed.items()}
    out["switch"]["interval"] = estimate(switched(first, second).astype(float), a, b, len(p))["ci"]
    excess = out["mean_square"]["observed"] - out["mean_square"]["null"]["mean"]
    out["rms_beyond_noise"] = float(np.sqrt(max(excess, 0)))
    return out, first - second


def unrelated_blend_loss(p, q, i, j, base):
    """Mean loss of each group policy to its best diluted blend of two learners outside its pair."""
    means = []
    for k in range(len(q)):
        other = ~np.isin(i, [i[k], j[k]]) & ~np.isin(j, [i[k], j[k]]) & (i < j)
        target = np.broadcast_to(q[k], (other.sum(), q.shape[1]))
        means.append(fit_blend(target, p[i[other]], p[j[other]], base)[3].mean())
    return estimate(np.array(means), i, j, len(p))


def run(trials, replicates=REPLICATES, permutations=PERMUTATIONS):
    from . import paper_analysis as pa
    global DEPENDS
    DEPENDS = pa.SLOW_DEPENDS + (retention, retention_summary, switched, spread, typical_pair)
    risk = visible_risk_scores(STUDY / "outputs")
    out = {"seed": SEED, "replicates": replicates, "permutations": permutations, "switch_margin": MARGIN,
           "status": "Post hoc, not preregistered; jackknife intervals unadjusted for multiplicity", "models": {}}
    betas = {}
    for offset, model in enumerate(MODELS):
        print(f"Benchmarks: {model}", flush=True)
        rng = np.random.default_rng(SEED + offset)
        d = load_run(model, trials)
        i, j, n = d["i"], d["j"], len(d["solo"])
        p, q, base = smooth(d["solo"].sum(1)), smooth(d["group"].sum(1)), smooth(d["baseline"].sum(0))
        a, b, ab, ba = pair_maps(i, j)
        predictions, w = rule_predictions(p, q, base, i, j, risk)
        loss = {name: kl(q, policy) for name, policy in predictions.items()}
        loss["One learner at random"] = (kl(q, p[i]) + kl(q, p[j])) / 2
        loss["First-listed learner"] = kl(q, p[i])
        order, betas[model] = cached("order-switch shuffles", order_block, d, p, base, rng, permutations, depends=DEPENDS)
        held, _ = held_out_losses(q, p, base, i, j, FOLD_SEED)

        h = entropy(p)
        x = (h[a] - h[b]) / h.std()
        slope = lambda policy: float(x @ ((blend_weight(policy[ab], p[a], p[b], base) + 1
                                           - blend_weight(policy[ba], p[b], p[a], base)) / 2 - .5) / (x @ x))
        symmetric = {name: predictions[name] for name in
                     ["Utilitarian", "Nash", "Kalai-Smorodinsky", "Capped geometric pool", "Egalitarian"]}
        symmetric["Power mean, exponent 0.5"] = power_pool(p[i], p[j], .5)
        out["models"][model] = {
            "retention": cached("retention references", retention_block, d, p, q, w, rng, replicates, base, depends=DEPENDS),
            "order": order,
            "losses": {name: estimate(loss[name], i, j, n) for name in ["One learner at random", "First-listed learner"]},
            "unrelated_blend_loss": unrelated_blend_loss(p, q, i, j, base),
            "rule_contrasts": {f"{x1} minus {x2}": estimate(loss[x1] - loss[x2], i, j, n) for x1, x2 in [
                ("Nash", "Utilitarian"), ("Nash", "Kalai-Smorodinsky"), ("Capped geometric pool", "Utilitarian"),
                ("Egalitarian", "Utilitarian"), ("Profile-index targeting", "One learner at random")]},
            # Share of ordered pairs in which the first rule has strictly lower loss than the second.
            "win_shares": {f"{x1} beats {x2}": float(np.mean(loss[x1] < loss[x2] - 1e-12)) for x1 in RULES[:-1]
                           for x2 in RULES[:-1] if x1 != x2},
            "held_out_contrasts": {f"{name} minus Equal blend": estimate(held[name] - held["Equal blend"], i, j, n)
                                   for name in ["Generic mixture", "Power mean"]},
            "entropy_slopes": {"Observed": slope(q), **{name: slope(policy) for name, policy in symmetric.items()}},
        }
    a, b, _, _ = pair_maps(i, j)  # every model uses the same pairs
    out["model_contrasts"] = {f"{x} minus {y}": estimate(betas[x] - betas[y], a, b, n)
                              for x, y in [(MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[2])]}

    learners = sorted(np.random.default_rng(2026).choice(64, 24, replace=False).tolist())
    subset = {}
    for model in [MODELS[0], MODELS[2]]:
        for effort in ["low", "high"]:
            d = load_run(model, trials, effort, learners)
            p, q, base = smooth(d["solo"].sum(1)), smooth(d["group"].sum(1)), smooth(d["baseline"].sum(0))
            a, b, ab, ba = pair_maps(d["i"], d["j"])
            subset[model, effort] = (blend_weight(q[ab], p[a], p[b], base) + blend_weight(q[ba], p[b], p[a], base) - 1)
    out["effort_contrasts"] = {
        **{f"{model}: high minus low": estimate(subset[model, "high"] - subset[model, "low"], a, b, len(learners))
           for model in [MODELS[0], MODELS[2]]},
        "high effort: Gemini minus Haiku": estimate(subset[MODELS[0], "high"] - subset[MODELS[2], "high"], a, b, len(learners))}
    return out


def save(trials=None):
    out = run(trials or Trials())
    RESULT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {RESULT}", flush=True)
    return out


if __name__ == "__main__":
    save()
