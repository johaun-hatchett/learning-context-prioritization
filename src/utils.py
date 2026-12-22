"""Prioritization study (Whose Learning Context Matters?): Sobol-distinct profile loaders + study-local constants.

Directory convention (shared across studies):

- ``outputs/`` — generated study inputs (profiles, contexts)
- ``runs/`` — LLM policy / trial caches
- ``results/`` — derived analysis caches
- ``results/figures/`` — exported plots (paper figures go to ``paper/assets/``)

Policy caches under ``runs/<model>/reasoning-<effort>/``:

- ``solo-policies/`` — one learner at a time (``targeted.npz``)
- ``pair-policies/`` — ordered learner pairs (``baseline.npz``, ``targeted.npz``)

Analysis caches and figures for a run mirror it: ``results/<model>/reasoning-<effort>/``
and ``results/figures/<model>/reasoning-<effort>/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from lcv import Characteristic
from lcv.context import LearningContext
from lcv.data.loaders import load_instructional_strategies
from lcv.estimate.estimate import _load_policy
from lcv.estimate.tensor import normalize as normalize_counts

from lcv.experimental.defaults import DIVERGENCE_LABELS, DIVERGENCES

UTILITY_KERNEL = "kl"
DEFAULT_MASK = None  # resolved to an observed pair at load time
TAG = "multi-learner-sobol-profiles"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_REASONING = "low"


def run_paths(
    *,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING,
) -> dict[str, Path]:
    """Profile, run, cache, and figure locations for one model run.

    Profiles live in ``outputs/``. Runs, analysis caches, and figures share one layout,
    ``<root>/<model>/reasoning-<effort>/`` (figures under ``results/figures/``).
    """
    run = Path(model) / f"reasoning-{reasoning_effort}"
    return {
        "outputs": Path("outputs"),
        "runs_root": "runs" / run,
        "cache_dir": "results" / run,
        "asset_dir": Path("results/figures") / run,
    }


def load_contexts(path: Path | None = None) -> list[LearningContext]:
    path = path or Path("outputs/contexts.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [
        LearningContext(
            [Characteristic(**c) for c in row["characteristics"]],
            row["objective"],
            row.get("preamble", ""),
        )
        for row in rows
    ]


def _policy_npz(run_dir: Path, role: str) -> Path:
    p = run_dir / f"{role}.npz"
    if p.is_file():
        return p
    raise FileNotFoundError(f"No {role} policy under {run_dir}")


def resolve_policy_dirs(
    runs_root: Path,
) -> tuple[Path, Path]:
    """Require ``solo-policies/`` and ``pair-policies/`` under ``runs_root``."""
    solo = runs_root / "solo-policies"
    pair = runs_root / "pair-policies"
    if (solo / "targeted.npz").is_file() and (pair / "targeted.npz").is_file():
        return solo, pair
    raise FileNotFoundError(
        f"No solo/pair targeted.npz under {runs_root} "
        f"(expected {solo}/targeted.npz and {pair}/targeted.npz)"
    )


def load_solo_pair_policies(
    *,
    contexts_path: Path | None = None,
    runs_root: Path | None = None,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING,
    mask: tuple[int, int] | None = DEFAULT_MASK,
) -> dict[str, Any]:
    """Load solo / pair policies cached by ``02-estimate-solo-pair-policies``."""
    paths = run_paths(model=model, reasoning_effort=reasoning_effort)
    contexts_path = contexts_path or paths["outputs"] / "contexts.jsonl"
    runs_root = runs_root or paths["runs_root"]

    solo_dir, pair_dir = resolve_policy_dirs(runs_root)
    solos = _load_policy(_policy_npz(solo_dir, "targeted")).normalize(pseudocount=0.5)
    pairs = _load_policy(_policy_npz(pair_dir, "targeted")).normalize(pseudocount=0.5)
    null = _load_policy(_policy_npz(pair_dir, "baseline")).normalize(pseudocount=0.5)

    if mask is None:
        observed = np.asarray(pairs.observed)
        # Prefer an off-diagonal observed cell.
        idxs = np.argwhere(observed & ~np.eye(observed.shape[0], dtype=bool))
        if len(idxs) == 0:
            raise ValueError(f"No observed pair cells under {pair_dir}")
        mask = (int(idxs[0, 0]), int(idxs[0, 1]))
    else:
        i, j = mask
        if not bool(np.asarray(pairs.observed)[i, j]):
            raise ValueError(
                f"mask {(i, j)} is not observed in pair policies under {pair_dir}"
            )

    return {
        "contexts": load_contexts(contexts_path),
        "strategies": load_instructional_strategies(),
        "solos": solos,
        "pairs": pairs,
        "null": null,
        "mask": list(mask),
        "asset_dir": paths["asset_dir"],
        "cache_dir": paths["cache_dir"],
        "outputs_dir": paths["outputs"],
        "model": model,
        "utility_kernel": UTILITY_KERNEL,
        "loss_divergence": DIVERGENCES[UTILITY_KERNEL],
        "divergence_label": DIVERGENCE_LABELS[UTILITY_KERNEL],
        "tag": TAG,
        "runs_root": runs_root,
        "solo_dir": solo_dir,
        "pair_dir": pair_dir,
    }


def downsample_solo_pair_runs(
    runs_root: Path | None = None,
    n_trials: int = 50,
    *,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING,
    mode: str = "prefix",
    rng: np.random.Generator | int | None = None,
    n_selected: int | None = None,
) -> dict[str, Any]:
    """Matched downsample of ``solo-policies`` + ``pair-policies`` to ``n_trials``.

    Rewrites ``*.npz`` aggregates only; keeps all trial JSON (e.g. T=200 pilot).
    Default ``mode="prefix"`` = first ``n_trials`` files — same as a fresh estimate.
    """
    from lcv.estimate import downsample_policy_run

    runs_root = runs_root or run_paths(model=model, reasoning_effort=reasoning_effort)["runs_root"]
    solo_dir, pair_dir = resolve_policy_dirs(runs_root)
    return {
        "solo": downsample_policy_run(
            solo_dir, n_trials, mode=mode, rng=rng, n_selected=n_selected
        ),
        "pair": downsample_policy_run(
            pair_dir, n_trials, mode=mode, rng=rng, n_selected=n_selected
        ),
    }


_TRIAL_DIR_RE = re.compile(r"^targeted-(\d+)-(\d+)-trials$")


def load_pair_trial_increments(
    pair_dir: Path,
    *,
    support: np.ndarray | list[str] | None = None,
) -> dict[str, Any]:
    """Load per-trial count increments for every ``targeted-i-j-trials`` cell.

    Returns ``increments`` with shape ``(n, n, T, S)`` — one count vector per trial —
    plus ``support`` and ``n_trials``.
    """
    pair_dir = Path(pair_dir)
    npz = pair_dir / "targeted.npz"
    if support is None:
        if not npz.is_file():
            raise FileNotFoundError(f"Need support or {npz}")
        support = np.load(npz, allow_pickle=True)["support"]
    support_arr = np.asarray(support)
    s2i = {str(s): i for i, s in enumerate(support_arr)}
    S = len(support_arr)

    cells: dict[tuple[int, int], Path] = {}
    for d in sorted((pair_dir / "tmp").glob("targeted-*-*-trials")):
        m = _TRIAL_DIR_RE.match(d.name)
        if m is None:
            continue
        cells[(int(m.group(1)), int(m.group(2)))] = d
    if not cells:
        raise FileNotFoundError(f"No targeted-i-j-trials under {pair_dir / 'tmp'}")

    n = max(max(i, j) for i, j in cells) + 1
    n_trials = min(len(list(d.glob("trial-*.json"))) for d in cells.values())
    if n_trials < 1:
        raise FileNotFoundError(f"Empty trial caches under {pair_dir / 'tmp'}")

    increments = np.zeros((n, n, n_trials, S), dtype=np.float32)
    observed = np.zeros((n, n), dtype=bool)
    for (i, j), d in cells.items():
        paths = sorted(d.glob("trial-*.json"))[:n_trials]
        for t, path in enumerate(paths):
            ranked = json.loads(path.read_text())
            if isinstance(ranked, dict):
                ranked = ranked.get("strategies", [])
            for name in ranked:
                idx = s2i.get(str(name))
                if idx is not None:
                    increments[i, j, t, idx] += 1.0
        observed[i, j] = True

    return {
        "increments": increments,
        "support": support_arr,
        "n_trials": n_trials,
        "observed": observed,
        "pair_dir": pair_dir,
    }


def resample_pair_counts(
    increments: np.ndarray,
    T: int,
    rng: np.random.Generator,
    *,
    replace: bool = True,
) -> np.ndarray:
    """Sum ``T`` resampled trials into counts of shape ``(n, n, S)``."""
    n_trials = increments.shape[2]
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    if not replace and T > n_trials:
        raise ValueError(f"T={T} > n_trials={n_trials} with replace=False")
    idx = rng.choice(n_trials, size=T, replace=replace)
    return increments[:, :, idx, :].sum(axis=2)


def noise_share(replicates: np.ndarray) -> float:
    """Fraction of pair-level variance due to trial resampling.

    ``replicates`` has shape ``(R, P)`` — R resamples × P pairs. Returns
    ``σ²_within / (σ²_within + σ²_between)``.
    """
    replicates = np.asarray(replicates, dtype=float)
    if replicates.ndim != 2 or replicates.shape[0] < 2 or replicates.shape[1] < 2:
        raise ValueError(f"expected (R>=2, P>=2), got {replicates.shape}")
    within = float(replicates.var(axis=0, ddof=1).mean())
    between = float(replicates.mean(axis=0).var(ddof=1))
    denom = within + between
    return float(within / denom) if denom > 0 else 0.0


def probs_from_counts(counts: np.ndarray, *, pseudocount: float = 0.5) -> np.ndarray:
    """Laplace-smooth count tensor → probabilities (vectorized over leading axes)."""
    return normalize_counts(counts, pseudocount=pseudocount, axis=-1)


def recover_lambda(mixture: np.ndarray, pi_i: np.ndarray, pi_j: np.ndarray) -> float:
    """Least-squares recovery of ``λ`` in ``mixture ≈ λ π_i + (1-λ) π_j``."""
    d = np.asarray(pi_i, dtype=float) - np.asarray(pi_j, dtype=float)
    denom = float(np.dot(d, d))
    if denom < 1e-12:
        return 0.5
    return float(np.dot(np.asarray(mixture, dtype=float) - pi_j, d) / denom)


def fit_lambda_kl(
    pi: np.ndarray,
    pi_i: np.ndarray,
    pi_j: np.ndarray,
    *,
    eps: float = 1e-12,
) -> float:
    """``argmin_{λ∈[0,1]} KL(π || λ π_i + (1-λ) π_j)``."""
    from scipy.optimize import minimize_scalar

    from lcv.divergences import kl_divergence

    pi = np.asarray(pi, dtype=float)
    pi_i = np.asarray(pi_i, dtype=float)
    pi_j = np.asarray(pi_j, dtype=float)

    def objective(lam: float) -> float:
        mix = lam * pi_i + (1.0 - lam) * pi_j
        return float(kl_divergence(pi, mix, eps=eps))

    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
    return float(result.x)


_SOLO_TRIAL_DIR_RE = re.compile(r"^targeted-(\d+)-trials$")


def load_solo_trial_increments(
    solo_dir: Path,
    *,
    support: np.ndarray | list[str] | None = None,
) -> dict[str, Any]:
    """Load per-trial count increments for every ``targeted-i-trials`` solo cell.

    Returns ``increments`` with shape ``(n, T, S)``.
    """
    solo_dir = Path(solo_dir)
    npz = solo_dir / "targeted.npz"
    if support is None:
        if not npz.is_file():
            raise FileNotFoundError(f"Need support or {npz}")
        support = np.load(npz, allow_pickle=True)["support"]
    support_arr = np.asarray(support)
    s2i = {str(s): i for i, s in enumerate(support_arr)}
    S = len(support_arr)

    cells: dict[int, Path] = {}
    for d in sorted((solo_dir / "tmp").glob("targeted-*-trials")):
        m = _SOLO_TRIAL_DIR_RE.match(d.name)
        if m is None:
            continue
        cells[int(m.group(1))] = d
    if not cells:
        raise FileNotFoundError(f"No targeted-i-trials under {solo_dir / 'tmp'}")

    n = max(cells) + 1
    n_trials = min(len(list(d.glob("trial-*.json"))) for d in cells.values())
    if n_trials < 1:
        raise FileNotFoundError(f"Empty trial caches under {solo_dir / 'tmp'}")

    increments = np.zeros((n, n_trials, S), dtype=np.float32)
    observed = np.zeros(n, dtype=bool)
    for i, d in cells.items():
        paths = sorted(d.glob("trial-*.json"))[:n_trials]
        for t, path in enumerate(paths):
            ranked = json.loads(path.read_text())
            if isinstance(ranked, dict):
                ranked = ranked.get("strategies", [])
            for name in ranked:
                idx = s2i.get(str(name))
                if idx is not None:
                    increments[i, t, idx] += 1.0
        observed[i] = True

    return {
        "increments": increments,
        "support": support_arr,
        "n_trials": n_trials,
        "observed": observed,
        "solo_dir": solo_dir,
    }


def policy_from_trials(
    trial_vectors: np.ndarray,
    *,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Mean trial indicator vector → Laplace-smoothed probability policy.

    ``trial_vectors`` is ``(T, S)`` with row sums equal to ``k`` (pick-``k`` indicators).
    """
    counts = np.asarray(trial_vectors, dtype=float).sum(axis=0)
    return normalize_counts(counts, pseudocount=pseudocount, axis=-1)


def trial_covariance(trial_vectors: np.ndarray) -> np.ndarray:
    """Sample covariance of per-trial indicator vectors, shape ``(S, S)``."""
    X = np.asarray(trial_vectors, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"need (T>=2, S) trial matrix, got {X.shape}")
    return np.cov(X, rowvar=False, ddof=1)
