"""Do the paper's conclusions hold at reasoning effort ``high``?

``reasoning_check.py`` found that ``high`` shifts Gemini's and Haiku's policies beyond
sampling noise. This script re-estimates a subset of the design at ``high`` and computes
the paper's headline quantities on that subset at both efforts:

- retention: share of ordered pairs where both learners' gains are non-negative;
- aggregation: loss to the generic policy, each rule, and the projection, plus the
  noise floor;
- order effect: mean fitted weight on the first-listed learner and mean beta.

Subset: SUBSET_SIZE learners drawn with a fixed seed, every design pair among them (both
orders), the generic policy (500 trials). Low-effort values come from the paper's own
trials for the same learners and pairs.

    python -m src.high_effort_check run --dry-run
    python -m src.high_effort_check run
    python -m src.high_effort_check analyze
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import find_dotenv, load_dotenv

from lcv.context.core import GroupLearningContext, pluralize_objective
from lcv.data.loaders import load_instructional_strategies
from lcv.estimate.tensor import CountTensor
from lcv.estimate.trials import TrialConfig, run_trials
from lcv.llm import LLMConfig
from lcv.experimental.defaults import DIVERGENCES, N_SELECTED_STRATEGIES, N_TRIALS
from .utils import UTILITY_KERNEL, load_contexts

STUDY_DIR = Path(__file__).resolve().parents[1]
DESIGN = STUDY_DIR / "runs/gemini-3.5-flash-lite/reasoning-low/pair-policies/design.json"
RESULTS = STUDY_DIR / "results/high-effort-check.json"

MODELS = ["gemini-3.5-flash-lite", "claude-haiku-5-5"]
EFFORTS = ["low", "high"]
SUBSET_SIZE = 24
SEED = 2026
N_GENERIC = 500
PSEUDOCOUNT = 0.5


def subset_design(n_contexts: int) -> tuple[list[int], list[tuple[int, int]]]:
    learners = sorted(np.random.default_rng(SEED).choice(n_contexts, SUBSET_SIZE, replace=False).tolist())
    keep = set(learners)
    pairs = [tuple(p) for p in json.loads(DESIGN.read_text())["indices"]
             if p[0] in keep and p[1] in keep]
    return learners, pairs


def stem(idx: tuple[int, ...]) -> str:
    return "targeted-" + "-".join(f"{i:02d}" for i in idx)


def trial_dirs(model: str, effort: str) -> dict[str, Path]:
    run = STUDY_DIR / "runs" / model / f"reasoning-{effort}"
    return {"generic": run / "pair-policies/tmp/baseline-trials",
            "solo": run / "solo-policies/tmp", "pair": run / "pair-policies/tmp"}


def run(dry_run: bool) -> None:
    contexts = load_contexts(STUDY_DIR / "outputs/contexts.jsonl")
    learners, pairs = subset_design(len(contexts))
    objective = pluralize_objective(contexts[0].objective)
    n_calls = N_GENERIC + N_TRIALS * (len(learners) + len(pairs))
    print(f"{len(learners)} learners, {len(pairs)} ordered pairs "
          f"({len({tuple(sorted(p)) for p in pairs})} unordered)")
    print(f"~{n_calls:,} calls per model, {len(MODELS)} models")
    if dry_run:
        return

    def per_model(model: str) -> None:
        llm = LLMConfig(model=model, reasoning_effort="high")
        dirs = trial_dirs(model, "high")
        jobs = [((), dirs["generic"], N_GENERIC)]
        jobs += [((i,), dirs["solo"] / f"{stem((i,))}-trials", N_TRIALS) for i in learners]
        jobs += [(p, dirs["pair"] / f"{stem(p)}-trials", N_TRIALS) for p in pairs]
        for k, (idx, cache, n) in enumerate(jobs):
            ctx = GroupLearningContext(*(contexts[i] for i in idx), objective=objective)
            run_trials(ctx, TrialConfig(llm=llm, n_trials=n, n_selected=N_SELECTED_STRATEGIES,
                                        cache_dir=cache, n_workers=10))
            print(f"{model}: {k + 1}/{len(jobs)} {stem(idx) if idx else 'generic'}", flush=True)

    with ThreadPoolExecutor(len(MODELS)) as pool:
        list(pool.map(per_model, MODELS))


# ----------------------------------------------------------------------------- analysis

def counts_from_dir(trial_dir: Path, support: list[str], n: int) -> np.ndarray:
    pos = {s: k for k, s in enumerate(support)}
    files = sorted(trial_dir.glob("trial-*.json"))[:n]
    if len(files) < n:
        raise FileNotFoundError(f"{trial_dir}: {len(files)} of {n} trials")
    counts = np.zeros(len(support))
    for f in files:
        for s in json.loads(f.read_text())["strategies"]:
            counts[pos[s]] += 1
    return counts


def load_subset(model: str, effort: str, learners, pairs, support):
    """Individual / group / generic PolicyTensors indexed by position in ``learners``,
    so the learner-level jackknife runs over the subset's learners only."""
    dirs = trial_dirs(model, effort)
    S, n = len(support), len(learners)
    pos = {g: k for k, g in enumerate(learners)}
    solo = np.zeros((n, S)); solo_obs = np.ones(n, bool)
    for i in learners:
        solo[pos[i]] = counts_from_dir(dirs["solo"] / f"{stem((i,))}-trials", support, N_TRIALS)
    pair = np.zeros((n, n, S)); pair_obs = np.zeros((n, n), bool)
    for p in pairs:
        k = (pos[p[0]], pos[p[1]])
        pair[k] = counts_from_dir(dirs["pair"] / f"{stem(p)}-trials", support, N_TRIALS)
        pair_obs[k] = True
    generic = counts_from_dir(dirs["generic"], support, N_GENERIC)
    sup = np.asarray(support, dtype=str)
    norm = dict(pseudocount=PSEUDOCOUNT)
    return (CountTensor(counts=solo, support=sup, observed=solo_obs).normalize(**norm),
            CountTensor(counts=pair, support=sup, observed=pair_obs).normalize(**norm),
            CountTensor(counts=generic, support=sup, observed=np.array(True)).normalize(**norm))


def headline(individual, group, baseline, risk: np.ndarray, rng) -> dict:
    from lcv.experimental.social import compromise_policies, fit_compromise_weights, make_compromise_solver
    from lcv.experimental.social.analysis import compute_summary
    from lcv.stats import jackknife_mean
    from .composition import (
        dictatorship_policies, frontier_projections, geometric_pool, loss_noise_floor,
        pooled_policies,
    )
    from .plotstyle import METHOD2NAME, METHODS

    loss_div = DIVERGENCES[UTILITY_KERNEL]
    ind, grp, base = np.asarray(individual), np.asarray(group), np.asarray(baseline)
    observed = np.asarray(group.observed)
    I, J = np.nonzero(observed)

    # retention: both gains non-negative
    both = [make_compromise_solver(ind[[i, j]], base, utility_kernel=UTILITY_KERNEL)
            .game.gains(grp[i, j]).min() >= 0 for i, j in zip(I, J)]

    # aggregation: rule losses, generic loss, projection loss, noise floor
    rules = compromise_policies(individual, group, baseline=baseline, methods=METHODS,
                                utility_kernel=UTILITY_KERNEL, autosave=False)
    extra = {"Geometric pool": pooled_policies(ind, observed, geometric_pool),
             "At-risk targeting": dictatorship_policies(ind, observed, risk)}
    losses = np.concatenate([
        loss_div(grp, np.broadcast_to(base, grp.shape), axis=-1)[..., None],
        rules.losses,
        np.stack([loss_div(grp, s, axis=-1) for s in extra.values()], axis=-1),
    ], axis=-1)
    names = ["Generic"] + [METHOD2NAME[m] for m in METHODS] + list(extra)
    summary = compute_summary(losses, names, edges=observed)
    _, proj = frontier_projections(grp, ind, I, J)
    proj_mat = np.full(observed.shape, np.nan); proj_mat[I, J] = proj
    proj_est = jackknife_mean(proj_mat, edges=observed)
    floor = loss_noise_floor(ind, I, J, n_trials=N_TRIALS, k=N_SELECTED_STRATEGIES, rng=rng)

    def est(e):
        lo, hi = e.confidence_interval(alpha=0.05)
        return {"estimate": float(e.estimate), "ci": [float(lo), float(hi)]}

    loss_rows = {n: {"estimate": float(summary.loss.loc[n, "estimate"]),
                     "ci": [float(x) for x in summary.loss.loc[n, "ci"]]} for n in names}
    loss_rows["Projection"] = est(proj_est)
    generic_loss = loss_rows["Generic"]["estimate"]
    for row in loss_rows.values():
        row["share_of_generic"] = row["estimate"] / generic_loss

    # order effect, on pairs observed in both orders
    w = fit_compromise_weights(individual, group, baseline=baseline,
                               utility_kernel=UTILITY_KERNEL, method="util", require_ir=False)
    triu = np.triu(np.ones_like(observed), k=1) & observed & observed.T
    beta = w + w.T - 1
    beta_est = jackknife_mean(beta, edges=triu)
    t = beta_est.ttest_1samp(0.0, alternative="two-sided")
    fwd, rev = w[triu], w.T[triu]
    return {
        "n_ordered_pairs": int(observed.sum()),
        "n_unordered_pairs": int(triu.sum()),
        "both_gains_nonneg_share": float(np.mean(both)),
        "losses": loss_rows,
        "noise_floor_mean": float(floor.mean()),
        "mean_weight_first": est(jackknife_mean(w, edges=observed)),
        "beta": {**est(beta_est), "t": float(t.statistic), "df": int(t.df), "p": float(t.pvalue)},
        "first_gains_share": float(np.mean(fwd > 1 - rev)),
        "beta_by_pair": {f"{i}-{j}": float(beta[i, j]) for i, j in zip(*np.nonzero(triu))},  # subset positions
    }


def analyze() -> None:
    support = list(load_instructional_strategies())
    contexts = load_contexts(STUDY_DIR / "outputs/contexts.jsonl")
    learners, pairs = subset_design(len(contexts))
    from .composition import visible_risk_scores
    risk = visible_risk_scores(STUDY_DIR / "outputs", n=len(contexts))[learners]
    rng = np.random.default_rng(SEED)
    out = {"learners": learners, "pairs": [list(p) for p in pairs], "models": {}}
    for model in MODELS:
        out["models"][model] = {}
        for effort in EFFORTS:
            pols = load_subset(model, effort, learners, pairs, support)
            out["models"][model][effort] = headline(*pols, risk, rng)
        # paired comparison of beta on the same pairs
        b = {e: out["models"][model][e]["beta_by_pair"] for e in EFFORTS}
        d = np.array([b["high"][k] - b["low"][k] for k in b["low"]])
        out["models"][model]["beta_high_minus_low"] = {
            "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": int(len(d))}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2))
    report(out)


def report(out: dict) -> None:
    for model, d in out["models"].items():
        print(f"\n=== {model} ({d['low']['n_ordered_pairs']} ordered pairs)")
        for e in EFFORTS:
            r = d[e]
            print(f"  [{e}] both gains >= 0: {r['both_gains_nonneg_share']:.0%}   "
                  f"noise floor {r['noise_floor_mean']:.3f}")
            for name, row in r["losses"].items():
                print(f"      {name:<20} {row['estimate']:.3f} [{row['ci'][0]:.3f}, {row['ci'][1]:.3f}]"
                      f"  ({row['share_of_generic']:.0%} of generic)")
            b = r["beta"]
            print(f"      weight on first {r['mean_weight_first']['estimate']:.3f}  "
                  f"beta {b['estimate']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] "
                  f"t({b['df']})={b['t']:.2f} p={b['p']:.3f}  first gains in {r['first_gains_share']:.0%}")
        print(f"  beta high - low (same pairs): {d['beta_high_minus_low']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["run", "analyze"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))  # nearest .env at or above the working folder
    os.chdir(STUDY_DIR)
    run(args.dry_run) if args.step == "run" else analyze()


if __name__ == "__main__":
    main()
