"""Composition analyses added during manuscript revision (v4 plan, Oct 2026).

This module holds the analyses used by ``paper_analysis`` and by the archived notebooks
``04-bargaining-solution-concepts`` and ``05-order-sensitivity-and-bias``:

- Extra reference compromises beyond the four bargaining rules: the geometric
  (logarithmic) pool, power-mean pools between the linear and geometric pools,
  and an at-risk dictatorship that serves the higher-risk learner's individual
  policy to both learners.
- A sampling-noise floor for the KL loss.
- "Which learner is favored": order-averaged mixture weights, a learner-level
  jackknife regression on learner measures, and composition-rule nulls for the
  policy-concentration (entropy) association.
- Rank-position entropy of the solo trials.

All policies are full-support probability vectors over the strategy set (the
study smooths counts with a 1/2 pseudocount), so logs and ratios are finite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

from lcv.profiles.mslq.data import MSLQ
from lcv.experimental.social.analysis import calibrated_sampling_weights

Composer = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Divergences and pools
# ---------------------------------------------------------------------------

def kl(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """KL(p || q) along ``axis``."""
    return np.sum(p * np.log(p / q), axis=axis)


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    """Shannon entropy (nats) along ``axis``."""
    return -np.sum(p * np.log(p), axis=axis)


def _normalize(h: np.ndarray) -> np.ndarray:
    return h / h.sum(axis=-1, keepdims=True)


def linear_pool(pi: np.ndarray, pj: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Arithmetic mixture; equals the Utilitarian solution under forward-KL retention."""
    return weight * pi + (1.0 - weight) * pj


def geometric_pool(pi: np.ndarray, pj: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Normalized weighted geometric mean; the Utilitarian solution under reverse-KL retention."""
    return _normalize(pi**weight * pj ** (1.0 - weight))


def power_mean_pool(pi: np.ndarray, pj: np.ndarray, alpha: float, weight: float = 0.5) -> np.ndarray:
    """Normalized power mean: alpha=1 is the linear pool, alpha -> 0 the geometric pool."""
    if abs(alpha) < 1e-6:
        return geometric_pool(pi, pj, weight)
    return _normalize((weight * pi**alpha + (1.0 - weight) * pj**alpha) ** (1.0 / alpha))


def observed_pairs(observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row/column indices of the observed ordered pairs (first-listed, second-listed)."""
    return np.nonzero(np.asarray(observed, dtype=bool))


def pooled_policies(individual_arr: np.ndarray, observed: np.ndarray, composer: Composer) -> np.ndarray:
    """(n, n, |A|) array of ``composer(pi_i, pi_j)`` on observed cells, NaN elsewhere."""
    n, n_actions = individual_arr.shape
    out = np.full((n, n, n_actions), np.nan)
    I, J = observed_pairs(observed)
    out[I, J] = composer(individual_arr[I], individual_arr[J])
    return out


def dictatorship_policies(individual_arr: np.ndarray, observed: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Serve the individual policy of the pair's higher-``score`` learner to both learners."""
    n, n_actions = individual_arr.shape
    out = np.full((n, n, n_actions), np.nan)
    I, J = observed_pairs(observed)
    favored = np.where(score[I] >= score[J], I, J)
    out[I, J] = individual_arr[favored]
    return out


def fit_mixture_weight(q: np.ndarray, pi: np.ndarray, pj: np.ndarray) -> float:
    """Weight w on ``pi`` minimizing KL(q || w pi + (1-w) pj) over [0, 1]."""
    res = minimize_scalar(lambda w: kl(q, w * pi + (1.0 - w) * pj), bounds=(0.0, 1.0), method="bounded")
    return float(res.x)


# ---------------------------------------------------------------------------
# Learner measures from the MSLQ profiles
# ---------------------------------------------------------------------------

#: Signed "at-risk" direction for every MSLQ construct, in standardized construct
#: space: +1 if a higher score is more at-risk, -1 if a lower score is, and 0 if the
#: direction is ambiguous in the MSLQ literature (extrinsic goal orientation;
#: rehearsal, a surface strategy). Applied only to the constructs shown in each
#: learner's prompt; see ``visible_risk_scores``.
RISK_DIRECTION: dict[str, float] = {
    "intrinsic_goal_orientation": -1.0,
    "extrinsic_goal_orientation": 0.0,
    "task_value": -1.0,
    "control_beliefs": -1.0,
    "self_efficacy": -1.0,
    "test_anxiety": 1.0,
    "rehearsal": 0.0,
    "elaboration": -1.0,
    "organization": -1.0,
    "critical_thinking": -1.0,
    "self_regulation": -1.0,
    "time_study_environment": -1.0,
    "effort_regulation": -1.0,
    "peer_learning": -1.0,
    "help_seeking": -1.0,
}

def _read_jsonl(path: Path, n: int | None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:n] if n is not None else rows


def construct_scores(learners_path: Path, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Whitened latents ``z`` and standardized (correlated) construct scores ``y = L z``."""
    z = np.array([row["embedding"] for row in _read_jsonl(learners_path, n)], dtype=float)
    chol = np.linalg.cholesky(np.asarray(MSLQ().constructs.correlations, dtype=float))
    return z, z @ chol.T


def shown_construct_mask(contexts_path: Path, n: int | None = None) -> np.ndarray:
    """(n, 15) mask of the constructs actually shown in each learner's prompt."""
    names = list(MSLQ().constructs.names)
    rows = _read_jsonl(contexts_path, n)
    return np.array([[name in {c["construct"] for c in row["characteristics"]} for name in names] for row in rows])


def visible_risk_scores(
    outputs_dir: Path,
    *,
    direction: Mapping[str, float] = RISK_DIRECTION,
    n: int | None = None,
    standardize: bool = True,
) -> np.ndarray:
    """Constructed signed profile index over the constructs *shown* in the prompt.

    The historical function name is retained for compatibility. This index is
    not a validated measure of risk, instructional need, or learner outcomes.

    Reads ``learners.jsonl`` and ``contexts.jsonl`` from ``outputs_dir``. For learner k
    with shown constructs S_k, the score is the projection of the standardized construct
    scores onto the at-risk direction restricted to S_k:

        s_k = sum_{c in S_k} d_c y_kc / sqrt(#{c in S_k : d_c != 0}),

    so each learner is scored on their own visible profile, and scores are
    comparable across learners with different numbers of signed constructs.
    """
    outputs_dir = Path(outputs_dir)
    names = list(MSLQ().constructs.names)
    _, y = construct_scores(outputs_dir / "learners.jsonl", n)
    shown = shown_construct_mask(outputs_dir / "contexts.jsonl", n)
    d = np.array([direction.get(name, 0.0) for name in names], dtype=float)
    signed = shown * d  # (n, 15): direction restricted to each learner's visible profile
    n_signed = np.count_nonzero(signed, axis=1)
    score = np.divide(
        (y * signed).sum(axis=1), np.sqrt(n_signed),
        out=np.zeros(len(y)), where=n_signed > 0,
    )
    return (score - score.mean()) / score.std() if standardize else score


def latent_atypicality(learners_path: Path, n: int | None = None) -> np.ndarray:
    """Distance from the population mean in whitened latent space (Mahalanobis)."""
    z, _ = construct_scores(learners_path, n)
    return np.linalg.norm(z, axis=1)


# ---------------------------------------------------------------------------
# Order-averaged weights and learner-level jackknife regression
# ---------------------------------------------------------------------------

def order_averaged_weights(weights: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weight on the lower-index learner A, averaged over both orders.

    ``weights[i, j]`` is the fitted weight on the first-listed learner ``i``.
    Returns ``(A, B, a)`` for unordered pairs observed in both orders, where
    ``a = (w_AB + 1 - w_BA) / 2`` removes the order effect.
    """
    obs = np.asarray(observed, dtype=bool)
    A, B = np.nonzero(np.triu(obs & obs.T, k=1))
    return A, B, 0.5 * (weights[A, B] + 1.0 - weights[B, A])


def pair_differences(measures: Mapping[str, np.ndarray], A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Columns ``z(m)[A] - z(m)[B]`` for each learner-level measure (z = standardized)."""
    cols, names = [], []
    for name, values in measures.items():
        v = np.asarray(values, dtype=float)
        v = (v - v.mean()) / v.std()
        cols.append(v[A] - v[B])
        names.append(f"Δ {name}")
    return np.column_stack(cols), names


@dataclass
class JackknifeOLS:
    table: pd.DataFrame
    r2: float
    df: int


def jackknife_ols(
    X: np.ndarray,
    y: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    n_units: int,
    names: Sequence[str],
    *,
    intercept: bool = False,
) -> JackknifeOLS:
    """OLS with leave-one-learner-out jackknife SEs (each pair drops when either learner is left out).

    For antisymmetric pair designs (y and X flip sign when A and B swap) use
    ``intercept=False``; R^2 is then relative to zero.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    names = list(names)
    if intercept:
        X = np.column_stack([np.ones(len(y)), X])
        names = ["intercept", *names]

    def fit(mask: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]

    coef = fit(np.ones(len(y), dtype=bool))
    loo = np.array([fit((A != k) & (B != k)) for k in range(n_units)])
    se = np.sqrt((n_units - 1) / n_units * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
    t = coef / se
    p = 2 * stats.t.sf(np.abs(t), n_units - 1)
    resid = y - X @ coef
    centre = y.mean() if intercept else 0.0
    r2 = 1.0 - float(resid @ resid) / float(((y - centre) ** 2).sum())
    table = pd.DataFrame({"coef": coef, "se": se, "t": t, "p": p}, index=names)
    return JackknifeOLS(table=table, r2=r2, df=n_units - 1)


# ---------------------------------------------------------------------------
# Sampling-noise simulations (pick-k-of-|A| without replacement, as in the study)
# ---------------------------------------------------------------------------

_sampling_weights: dict[tuple[bytes, int], np.ndarray] = {}


def prepare_sampling(policies: np.ndarray, k: int) -> None:
    """Calibrate sampling weights for many policies at once (``sample_counts`` reuses them)."""
    rows = np.asarray(policies, dtype=float).reshape(-1, np.shape(policies)[-1])
    todo = {r.tobytes(): r for r in rows if (r.tobytes(), k) not in _sampling_weights}
    if todo:
        weights = calibrated_sampling_weights(np.array(list(todo.values())), k)
        for key, w in zip(todo, weights):
            _sampling_weights[key, k] = w


def sample_counts(pi: np.ndarray, n_trials: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Counts from ``n_trials`` trials, each choosing ``k`` distinct strategies, that reproduce ``pi`` on average.

    Uses Efraimidis-Spirakis keys with weights calibrated so each strategy is picked with
    chance ``k * pi[a]``, matching the goodness-of-fit simulation.
    """
    pi = np.asarray(pi, dtype=float)
    prepare_sampling(pi[None], k)
    weights = _sampling_weights[pi.tobytes(), k]
    with np.errstate(divide="ignore"):
        keys = np.log(rng.random((n_trials, pi.shape[-1]))) / weights  # log keys: no underflow
    idx = np.argsort(-keys, axis=1)[:, :k]
    return np.bincount(idx.ravel(), minlength=pi.shape[-1])


def smooth(counts: np.ndarray, pseudocount: float = 0.5) -> np.ndarray:
    c = counts + pseudocount
    return c / c.sum()


def loss_noise_floor(
    individual_arr: np.ndarray,
    I: np.ndarray,
    J: np.ndarray,
    *,
    n_trials: int,
    k: int,
    rng: np.random.Generator,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Per-pair KL loss of the equal mixture when it is *exactly* the generator.

    Solo and pair policies are re-estimated with the study's trial count, so the
    result is the loss attributable to sampling noise alone.
    """
    prepare_sampling(np.concatenate([individual_arr, linear_pool(individual_arr[I], individual_arr[J])]), k)
    losses = np.empty(len(I))
    for n_, (i, j) in enumerate(zip(I, J)):
        truth = linear_pool(individual_arr[i], individual_arr[j])
        pi = smooth(sample_counts(individual_arr[i], n_trials, k, rng), pseudocount)
        pj = smooth(sample_counts(individual_arr[j], n_trials, k, rng), pseudocount)
        q = smooth(sample_counts(truth, n_trials, k, rng), pseudocount)
        losses[n_] = kl(q, linear_pool(pi, pj))
    return losses


def frontier_projections(group_arr: np.ndarray, individual_arr: np.ndarray, I: np.ndarray, J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weight and KL loss of the M-projection of each observed group policy onto the frontier blends w*pi_i + (1-w)*pi_j."""
    w = np.array([fit_mixture_weight(group_arr[i, j], individual_arr[i], individual_arr[j]) for i, j in zip(I, J)])
    loss = np.array([kl(group_arr[i, j], linear_pool(individual_arr[i], individual_arr[j], wk)) for (i, j), wk in zip(zip(I, J), w)])
    return w, loss


def projection_noise_floor(
    individual_arr: np.ndarray,
    I: np.ndarray,
    J: np.ndarray,
    weights: np.ndarray,
    *,
    n_trials: int,
    k: int,
    rng: np.random.Generator,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Per-pair projection loss when each group policy is *exactly* its projection.

    Individual and group policies are re-estimated with the study's trial count and the
    blend weight is refit, so the result is the loss attributable to sampling noise alone.
    """
    truths = np.array([linear_pool(individual_arr[i], individual_arr[j], w) for (i, j), w in zip(zip(I, J), weights)])
    prepare_sampling(np.concatenate([individual_arr, truths]), k)
    losses = np.empty(len(I))
    for n_, ((i, j), w) in enumerate(zip(zip(I, J), weights)):
        truth = linear_pool(individual_arr[i], individual_arr[j], w)
        pi = smooth(sample_counts(individual_arr[i], n_trials, k, rng), pseudocount)
        pj = smooth(sample_counts(individual_arr[j], n_trials, k, rng), pseudocount)
        q = smooth(sample_counts(truth, n_trials, k, rng), pseudocount)
        losses[n_] = kl(q, linear_pool(pi, pj, fit_mixture_weight(q, pi, pj)))
    return losses


def simulated_order_averaged_weights(
    individual_arr: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    composer: Composer,
    *,
    n_trials: int,
    k: int,
    rng: np.random.Generator,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """One replicate of order-averaged weights if group policies were generated by ``composer``.

    Individual and group policies are re-estimated with sampling noise and the
    weights refit exactly as for the observed data, so the replicate shows what
    the fitting procedure reports under that composition rule.
    """
    prepare_sampling(np.concatenate(
        [individual_arr]
        + [np.array([composer(individual_arr[i], individual_arr[j]) for i, j in zip(X, Y)]) for X, Y in ((A, B), (B, A))]
    ), k)
    p_hat = np.array([smooth(sample_counts(p, n_trials, k, rng), pseudocount) for p in individual_arr])
    a = np.empty(len(A))
    for n_, (i, j) in enumerate(zip(A, B)):
        q_ij = smooth(sample_counts(composer(individual_arr[i], individual_arr[j]), n_trials, k, rng), pseudocount)
        q_ji = smooth(sample_counts(composer(individual_arr[j], individual_arr[i]), n_trials, k, rng), pseudocount)
        w_ij = fit_mixture_weight(q_ij, p_hat[i], p_hat[j])
        w_ji = fit_mixture_weight(q_ji, p_hat[j], p_hat[i])
        a[n_] = 0.5 * (w_ij + 1.0 - w_ji)
    return a


# ---------------------------------------------------------------------------
# Rank-position entropy of solo trials
# ---------------------------------------------------------------------------

def rank_position_entropy(
    trials_root: Path,
    n_learners: int,
    support: Sequence[str],
    *,
    n_trials: int | None = None,
    k: int = 5,
) -> np.ndarray:
    """(n_learners, k) entropy of the strategy chosen at each rank position.

    Reads ``targeted-XX-trials/trial-*.json`` (ranked lists) under ``trials_root``
    and uses the first ``n_trials`` trials, matching the prefix used for policies.
    """
    support = list(support)
    out = np.full((n_learners, k), np.nan)
    for i in range(n_learners):
        files = sorted(Path(trials_root).glob(f"targeted-{i:02d}-trials/trial-*.json"))[:n_trials]
        ranks = [json.loads(f.read_text())["strategies"] for f in files]
        ranks = [r for r in ranks if len(r) == k]
        for pos in range(k):
            c = np.bincount([support.index(r[pos]) for r in ranks], minlength=len(support)).astype(float)
            p = c[c > 0] / c.sum()
            out[i, pos] = -(p * np.log(p)).sum()
    return out


def above_both_mass(group_arr: np.ndarray, individual_arr: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """(n_pairs, |A|) probability the group policy puts above *both* individual policies."""
    I, J = observed_pairs(observed)
    return np.maximum(group_arr[I, J] - np.maximum(individual_arr[I], individual_arr[J]), 0.0)
