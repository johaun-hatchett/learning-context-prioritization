"""Does reasoning effort change the estimated policies? Low vs. high, per model.

For each model, re-estimates a small set of policies (the generic policy, 4 individual
policies, 4 group policies from the paper's pair design) at reasoning effort ``low`` and
``high``, n=50 trials each, both run fresh on the same day. For each policy, a permutation
test asks whether the low/high TVD is larger than the TVD between two random halves of
the pooled 100 trials (the noise floor at n=50).

    python -m src.reasoning_check run --dry-run
    python -m src.reasoning_check run
    python -m src.reasoning_check analyze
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
from lcv.estimate.trials import TrialConfig, run_trials
from lcv.llm import LLMConfig
from lcv.experimental.defaults import N_SELECTED_STRATEGIES
from .utils import load_contexts

STUDY_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = STUDY_DIR / "runs/reasoning-check"
RESULTS = STUDY_DIR / "results/reasoning-check.json"
FIGURE = STUDY_DIR / "results/figures/reasoning-check.pdf"
DESIGN = STUDY_DIR / "runs/gemini-3.5-flash-lite/reasoning-low/pair-policies/design.json"

MODELS = ["gemini-3.5-flash-lite", "gpt-6-luna", "claude-haiku-5-5"]
EFFORTS = ["low", "high"]
N_TRIALS = 50
N_SOLO, N_PAIR = 4, 4
SEED = 2026
N_PERM = 10_000
PSEUDOCOUNT = 0.5


def pick_configs(n_contexts: int) -> list[tuple[int, ...]]:
    """() = generic policy; (i,) = individual; (i, j) = group, from the paper's pair design."""
    rng = np.random.default_rng(SEED)
    solos = sorted(rng.choice(n_contexts, N_SOLO, replace=False).tolist())
    pairs = json.loads(DESIGN.read_text())["indices"]
    picked = rng.choice(len(pairs), N_PAIR, replace=False)
    return [()] + [(i,) for i in solos] + [tuple(pairs[k]) for k in sorted(picked)]


def config_key(idx: tuple[int, ...]) -> str:
    return "generic" if not idx else "-".join(f"{i:02d}" for i in idx)


def run(dry_run: bool) -> None:
    contexts = load_contexts(STUDY_DIR / "outputs/contexts.jsonl")
    configs = pick_configs(len(contexts))
    objective = pluralize_objective(contexts[0].objective)
    jobs = [(m, e, c) for m in MODELS for e in EFFORTS for c in configs]
    print("configs:", [config_key(c) for c in configs])
    print(f"{len(jobs)} policies x {N_TRIALS} trials = {len(jobs) * N_TRIALS:,} calls")
    if dry_run:
        return

    def one(job):
        model, effort, idx = job
        ctx = GroupLearningContext(*(contexts[i] for i in idx), objective=objective)
        cfg = TrialConfig(
            llm=LLMConfig(model=model, reasoning_effort=effort),
            n_trials=N_TRIALS, n_selected=N_SELECTED_STRATEGIES,
            cache_dir=RUN_DIR / model / effort / config_key(idx), n_workers=10,
        )
        run_trials(ctx, cfg)
        print(f"done {model} {effort} {config_key(idx)}", flush=True)

    # one thread per model (separate provider rate limits); policies run in sequence within it
    def per_model(model):
        for job in jobs:
            if job[0] == model:
                one(job)

    with ThreadPoolExecutor(len(MODELS)) as pool:
        list(pool.map(per_model, MODELS))


def load_trials(trial_dir: Path, support: list[str]) -> tuple[np.ndarray, list[float]]:
    """(n_trials, n_strategies) 0/1 selection matrix, plus each trial's reasoning tokens."""
    pos = {s: k for k, s in enumerate(support)}
    rows, reasoning = [], []
    for path in sorted(trial_dir.glob("trial-*.json")):
        rec = json.loads(path.read_text())
        row = np.zeros(len(support))
        row[[pos[s] for s in rec["strategies"]]] = 1
        rows.append(row)
        usage = rec.get("usage") or {}
        tok = usage.get("reasoning_tokens")
        if tok is None:
            tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if tok is None:  # Gemini's OpenAI endpoint reports thinking only inside total_tokens
            tok = usage.get("total_tokens", 0) - usage.get("prompt_tokens", 0) - usage.get(
                "completion_tokens", 0)
        reasoning.append(float(tok or 0))
    return np.array(rows), reasoning


def paper_trial_dir(model: str, idx: tuple[int, ...]) -> Path:
    """Trials behind the paper's own low-effort estimate of this policy."""
    run = STUDY_DIR / "runs" / model / "reasoning-low"
    if not idx:
        return run / "pair-policies/tmp/baseline-trials"
    sub = "solo-policies" if len(idx) == 1 else "pair-policies"
    return run / sub / "tmp" / f"targeted-{config_key(idx)}-trials"


def policy(x: np.ndarray) -> np.ndarray:
    counts = x.sum(axis=-2) + PSEUDOCOUNT
    return counts / counts.sum(axis=-1, keepdims=True)


def tvd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p - q).sum(axis=-1)


def permutation_null(x_low: np.ndarray, x_high: np.ndarray, rng) -> np.ndarray:
    """TVD between two random 50/50 splits of the pooled trials, N_PERM times."""
    pooled = np.concatenate([x_low, x_high])
    n = len(x_low)
    perms = np.argsort(rng.random((N_PERM, len(pooled))), axis=1)
    shuffled = pooled[perms]  # (N_PERM, 2n, S)
    return tvd(policy(shuffled[:, :n]), policy(shuffled[:, n:]))


def analyze() -> None:
    support = list(load_instructional_strategies())
    contexts = load_contexts(STUDY_DIR / "outputs/contexts.jsonl")
    configs = pick_configs(len(contexts))
    rng = np.random.default_rng(SEED)
    out = {"configs": [config_key(c) for c in configs], "n_trials": N_TRIALS,
           "n_perm": N_PERM, "models": {}}
    for model in MODELS:
        rows, nulls, observed, tokens = [], [], [], {e: [] for e in EFFORTS}
        for idx in configs:
            key = config_key(idx)
            x = {}
            for e in EFFORTS:
                x[e], tok = load_trials(RUN_DIR / model / e / key, support)
                assert len(x[e]) == N_TRIALS, (model, e, key, len(x[e]))
                tokens[e] += tok
            obs = float(tvd(policy(x["low"]), policy(x["high"])))
            null = permutation_null(x["low"], x["high"], rng)
            p = (1 + np.sum(null >= obs)) / (1 + N_PERM)
            observed.append(obs)
            nulls.append(null)
            # same setting, different day: the paper's low run vs. today's low run
            x_paper, _ = load_trials(paper_trial_dir(model, idx), support)
            x_paper = x_paper[:N_TRIALS]
            drift = float(tvd(policy(x_paper), policy(x["low"])))
            drift_null = permutation_null(x_paper, x["low"], rng)
            rows.append({"config": key, "tvd": obs, "null_mean": float(null.mean()),
                         "null_q95": float(np.quantile(null, 0.95)), "p": float(p),
                         "drift_tvd": drift,
                         "drift_p": float((1 + np.sum(drift_null >= drift)) / (1 + N_PERM))})
            if idx:  # size of the tailoring itself, at low: this policy vs. the generic one
                x_generic, _ = load_trials(RUN_DIR / model / "low" / "generic", support)
                rows[-1]["tailoring_tvd"] = float(tvd(policy(x["low"]), policy(x_generic)))
        # one test per model: summed TVD over configs vs. the same sum under the null
        null_sum = np.sum(nulls, axis=0)
        p_global = (1 + np.sum(null_sum >= sum(observed))) / (1 + N_PERM)
        out["models"][model] = {
            "configs": rows,
            "sum_tvd": float(sum(observed)),
            "null_sum_mean": float(null_sum.mean()),
            "null_sum_q95": float(np.quantile(null_sum, 0.95)),
            "p_global": float(p_global),
            "reasoning_tokens_mean": {e: float(np.mean(tokens[e])) for e in EFFORTS},
        }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2))
    print(json.dumps({m: {k: v for k, v in d.items() if k != "configs"}
                      for m, d in out["models"].items()}, indent=2))
    for m, d in out["models"].items():
        print(m)
        for r in d["configs"]:
            print(f"  {r['config']:>8}  tvd={r['tvd']:.3f}  null mean={r['null_mean']:.3f}"
                  f"  q95={r['null_q95']:.3f}  p={r['p']:.3f}  drift={r['drift_tvd']:.3f}"
                  f" (p={r['drift_p']:.3f})  tailoring={r.get('tailoring_tvd', float('nan')):.3f}")
    plot(out)


def plot(out: dict) -> None:
    import matplotlib.pyplot as plt
    from .plotstyle import FIG_SIZE_SINGLE, REF_COLOR, apply_study_style, model_style

    apply_study_style()
    labels = {"generic": r"$\pi_0$"}
    keys = out["configs"]
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    width = 0.26
    for m_i, (model, d) in enumerate(out["models"].items()):
        style = model_style(model)
        xs = np.arange(len(keys)) + (m_i - 1) * width
        for x, r in zip(xs, d["configs"]):
            ax.plot([x, x], [0, r["null_q95"]], color=REF_COLOR, lw=3, alpha=0.35,
                    solid_capstyle="butt")
        ax.scatter(xs, [r["tvd"] for r in d["configs"]], color=style["color"],
                   marker=style["marker"], s=16, zorder=3, label=style["label"])
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([labels.get(k, k) for k in keys])
    ax.set_xlabel("Policy (generic; learner $i$; pair $i$-$j$)")
    ax.set_ylabel("TVD, low vs. high")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, bbox_inches="tight")
    print("saved", FIGURE)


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
