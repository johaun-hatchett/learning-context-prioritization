"""Write every number the paper quotes as a keyed LaTeX value: assets/generated/results.tex.

The text cites values as \\res{<model>.<quantity>[.<variant>][.<stat>]}, e.g. \\res{gemini.r2.closest-blend}.
Models are gemini, luna and haiku; design holds study constants. Suffixes:
  (none)  point estimate          .lo / .hi  95% learner-jackknife bounds
  .ci     "lo to hi"              .pct       a share, as a percentage
  .p      a p-value with its relation, "= 0.020" or "< 0.001"
Names here are the paper's, not the JSON's, so the text does not depend on how the analysis stores results.
Rounding is set per quantity below, so the text never rounds by hand. Values are wrapped in \\ensuremath, so
they typeset the same in or out of math.
"""
from __future__ import annotations

import json
from pathlib import Path

NAMES = {"gemini-3.5-flash-lite": "gemini", "gpt-6-luna": "luna", "claude-haiku-5-5": "haiku"}
RULES = {"closest-blend": "Fitted blend", "utilitarian": "Utilitarian", "nash": "Nash",
         "kalai-smorodinsky": "Kalai-Smorodinsky", "egalitarian": "Egalitarian",
         "geometric-pool": "Capped geometric pool", "profile-index": "Profile-index targeting",
         "first-listed": "First-listed learner", "second-listed": "Second-listed learner",
         "generic": "Generic policy"}
DILUTED = {"utilitarian": "Utilitarian", "nash": "Nash", "kalai-smorodinsky": "Kalai-Smorodinsky",
           "egalitarian": "Egalitarian", "geometric-pool": "Capped geometric pool", "profile-index": "Profile-index targeting"}
HELD_OUT = {"equal-blend": "Equal blend", "geometric-pool": "Capped geometric pool", "power-mean": "Power mean",
            "generic-mixture": "Generic mixture"}
SWAP = {"original": "order_original", "swapped": "order_swapped", "position": "position", "label": "label_one"}


def _num(v, digits):
    return f"\\ensuremath{{{v:.{digits}f}}}".replace("-0." + "0" * digits + "}", "0." + "0" * digits + "}")


def _p(v):
    """Two significant figures, so a permutation p of 3/2001 reads 0.0015 rather than rounding to 0.001."""
    return "\\ensuremath{< 0.001}" if v < .001 else f"\\ensuremath{{= {float(f'{v:.2g}')}}}"


def _estimate(out, key, e, digits):
    """A point estimate with its interval: key, key.lo, key.hi, key.ci."""
    lo, hi = e["ci"]
    out[key] = _num(e["estimate"], digits)
    out[key + ".lo"], out[key + ".hi"] = _num(lo, digits), _num(hi, digits)
    out[key + ".ci"] = f"{_num(lo, digits)} to {_num(hi, digits)}"


def keys(result, label_swap=None):
    out = {}
    first = next(iter(result["models"].values()))
    out["design.learners"] = str(first["n_learners"])
    out["design.pairs.ordered"] = str(first["n_ordered"])
    out["design.pairs.unordered"] = str(first["n_unordered"])
    for model, r in result["models"].items():
        m = NAMES[model]
        for name, source in RULES.items():
            if source in r["r2"]:
                _estimate(out, f"{m}.r2.{name}", r["r2"][source], 2)
        for name, source in DILUTED.items():
            if f"Diluted {source}" in r["r2"]:
                _estimate(out, f"{m}.r2.diluted.{name}", r["r2"][f"Diluted {source}"], 2)
        best = max((r["r2"][RULES[name]]["estimate"], name) for name in
                   ("utilitarian", "nash", "kalai-smorodinsky", "egalitarian", "geometric-pool", "profile-index",
                    "first-listed", "second-listed"))
        out[f"{m}.r2.best-rule"] = _num(best[0], 2)
        noise = max((v for k, v in r["simulation"]["references"].items() if k.endswith("_projection")),
                    key=lambda v: v["mean"])
        ref = r["r2_reference_loss"]
        _estimate(out, f"{m}.r2.ceiling", {"estimate": 1 - noise["mean"] / ref,
                                           "ci": [1 - noise["range95"][1] / ref, 1 - noise["range95"][0] / ref]}, 2)
        _estimate(out, f"{m}.gamma", r["strength"]["gamma"], 2)
        out[f"{m}.gamma.pct"] = f"{100 * r['strength']['gamma']['estimate']:.0f}\\%"
        out[f"{m}.generic-share.pct"] = f"{100 * (1 - r['strength']['gamma']['estimate']):.0f}\\%"
        out[f"{m}.gamma.at-one.pct"] = f"{100 * r['strength']['at_one']:.0f}\\%"
        _estimate(out, f"{m}.beta", r["order"], 3)
        out[f"{m}.beta.p"] = _p(r["order"]["p"])
        out[f"{m}.beta.t"] = _num(r["order"]["estimate"] / r["order"]["se"], 2)
        out[f"{m}.weight-first"] = _num(r["weight_first"], 2)
        out[f"{m}.first-gains.pct"] = f"{100 * r['first_more'] / r['n_unordered']:.0f}\\%"
        permutation = r.get("permutation", {})
        if "mean_p_holm" in permutation:
            out[f"{m}.permutation.p"] = _p(permutation["mean_p_holm"])
        if "square_multiple_null" in permutation:
            out[f"{m}.beta-squared.ratio"] = _num(permutation["square_multiple_null"], 1)
        affinity = r["affinity"]
        _estimate(out, f"{m}.alpha-abs", affinity["strength"], 2)
        out[f"{m}.alpha-abs.noise"] = _num(affinity["strength_if_equal_blends"]["mean"], 2)
        out[f"{m}.boundary.pct"] = f"{100 * r['extreme_weight_share']:.0f}\\%"
        for half, v in {k: v for k, v in affinity.get("by_dissimilarity", {}).items() if k in ("dissimilar", "similar")}.items():
            out[f"{m}.alpha-abs.{half}"] = _num(v, 2)
        for rule, v in affinity.get("rule_implied", {}).items():
            k = f"{m}.rule-implied.{rule.lower()}"
            out[k + ".corr"] = _num(v["correlation"], 2)
            out[k + ".same-sign.pct"] = f"{100 * v['same_sign']:.0f}\\%"
            out[k + ".diff"] = _num(v["mean_abs_difference"], 2)
        for v in affinity.get("regressions", {}).values():
            _estimate(out, f"{m}.regression.{v['abbreviation'].lower()}", v, 2)
        out[f"{m}.exceeds-both.pct"] = f"{100 * r['extra_mass']:.1f}\\%"
        out[f"{m}.both-gain.pct"] = f"{100 * r['endpoint']['both_improve'] / r['endpoint']['eligible']:.0f}\\%"
    for model, s in (label_swap or {}).get("models", {}).items():
        for name, source in SWAP.items():
            if source in s:
                _estimate(out, f"{NAMES[model]}.swap.{name}", s[source], 3)
        m = NAMES[model]
        if "first_more" in s.get("order_swapped", {}):
            out[f"{m}.swap.first-gains"] = str(s["order_swapped"]["first_more"])
        if "permutation_p" in s.get("order_swapped", {}):
            out[f"{m}.swap.swapped.permutation.p"] = _p(s["order_swapped"]["permutation_p"])
        if "permutation_p" in s.get("label_one", {}):
            out[f"{m}.swap.label.permutation.p"] = _p(s["label_one"]["permutation_p"])
    for model, efforts in result.get("high_effort", {}).items():  # the 24-learner reasoning-effort subset
        for effort, r in efforts.items():
            m = NAMES[model]
            out[f"{m}.effort.{effort}.beta"] = _num(r["order"]["estimate"], 3)
            out[f"{m}.effort.{effort}.r2.projection"] = _num(r["r2"]["Fitted blend"]["estimate"], 2)
    return out


def mmd_keys(mmd):
    """Whole-response alternation test for the projection (response_alternation_mmd.py), headline kernel."""
    out = {}
    for model, r in (mmd or {}).get("models", {}).items():
        test = r.get("kernels", {}).get("gaussian_median", {}).get("projection")
        if test:
            m = NAMES[model]
            out[f"{m}.alternation.p"] = _p(test["mc_p"])
    if mmd and "replicates" in mmd:
        out["design.alternation.replicates"] = str(mmd["replicates"])
    return out


def benchmark_keys(benchmarks):
    """Pairwise win shares between rules (results/benchmarks.json)."""
    out, profile = {}, []
    for model, b in (benchmarks or {}).get("models", {}).items():
        wins = b.get("win_shares", {})
        if "Nash beats Utilitarian" in wins:
            out[f"{NAMES[model]}.pairwise.nash-beats-utilitarian.pct"] = f"{100 * wins['Nash beats Utilitarian']:.0f}\\%"
        profile += [v for k, v in wins.items() if k.startswith("Profile-index targeting beats")]
    if profile:
        out["design.pairwise.profile-index-beats.range"] = f"{100 * min(profile):.0f}--{100 * max(profile):.0f}\\%"
    return out


def write(result, dest, label_swap_path=None, mmd_path=None, benchmarks_path=None):
    swap = json.loads(Path(label_swap_path).read_text()) if label_swap_path and Path(label_swap_path).exists() else None
    mmd = json.loads(Path(mmd_path).read_text()) if mmd_path and Path(mmd_path).exists() else None
    bench = json.loads(Path(benchmarks_path).read_text()) if benchmarks_path and Path(benchmarks_path).exists() else None
    lines = ["% Generated by paper_analysis.py (results_keys.py); do not edit. Cite as \\res{key}."]
    lines += [f"\\resdef{{{k}}}{{{v}}}" for k, v in sorted({**keys(result, swap), **mmd_keys(mmd), **benchmark_keys(bench)}.items())]
    (Path(dest) / "results.tex").write_text("\n".join(lines) + "\n")
    return len(lines) - 1
