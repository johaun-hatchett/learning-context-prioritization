"""Two-learner forward-KL bargaining against explicit reference utilities.

Study-local: the library's baseline-policy API remains unchanged. The reference
has two utility coordinates; it need not be realized by one shared policy.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import rel_entr

TOL = 1e-12


def utilities(p, r, policy):
    return -np.stack([rel_entr(p, policy).sum(-1),
                      rel_entr(r, policy).sum(-1)], axis=-1)


def endpoint_reference(p, r):
    return -np.array([rel_entr(p, r).sum(), rel_entr(r, p).sum()])


def endpoint_policy(p, r, reference_utilities, rule):
    """Optimize a named rule on the arithmetic frontier, validating feasibility.

    Utilitarian maximizes the unnormalized equal-weight utility sum. Other
    rules use increments relative to the explicit two-coordinate reference.
    Equal input policies return their common policy; normalized endpoint
    quantities are handled separately because their denominator is zero.
    """
    p, r, reference = map(lambda x: np.asarray(x, float),
                          (p, r, reference_utilities))
    if p.ndim != 1 or r.shape != p.shape or reference.shape != (2,):
        raise ValueError("Expected two policy vectors and two reference utilities")
    if (not np.isfinite(p).all() or not np.isfinite(r).all()
            or not np.isfinite(reference).all() or np.any(p <= 0)
            or np.any(r <= 0) or not np.isclose(p.sum(), 1)
            or not np.isclose(r.sum(), 1)):
        raise ValueError("Finite full-support normalized policies are required")
    if rule not in {"Utilitarian", "Nash", "Kalai-Smorodinsky", "Egalitarian"}:
        raise ValueError(f"Unknown endpoint rule: {rule}")
    if np.array_equal(p, r):
        return p.copy()
    if rule == "Utilitarian":
        return (p + r) / 2

    def increments(w):
        return utilities(p, r, w*p + (1-w)*r) - reference

    if rule == "Nash":
        left, right = increments(0), increments(1)
        if right[0] <= 0 or left[1] <= 0:
            raise ValueError("No strictly positive reference-increment interval")
        lo = 0. if left[0] > 0 else brentq(lambda w: increments(w)[0], 0, 1, xtol=1e-14)
        hi = 1. if right[1] > 0 else brentq(lambda w: increments(w)[1], 0, 1, xtol=1e-14)
        if lo >= hi:
            raise ValueError("No strictly positive reference-increment interval")

        def objective(w):
            g = increments(w)
            return -float(np.log(g).sum()) if np.all(g > 0) else np.inf

        result = minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-12, "maxiter": 1000})
        if not result.success:
            raise RuntimeError(result.message)
        w = min([lo, float(result.x), hi], key=objective)
        if not np.isfinite(objective(w)):
            raise ValueError("Nash failed the positive-increment check")
    else:
        scale = -reference if rule == "Kalai-Smorodinsky" else np.ones(2)
        if np.any(scale <= 0):
            raise ValueError("KS needs positive distances from reference to ideal utility")
        difference = lambda w: float(np.diff(increments(w)/scale)[0])
        if difference(0) * difference(1) <= 0:
            w = brentq(difference, 0, 1, xtol=1e-14)
        else:
            w = max([0., 1.], key=lambda x: np.min(increments(x)/scale))
        if np.min(increments(w)) < -TOL:
            raise ValueError("Rule failed the nonnegative-increment check")
    return w*p + (1-w)*r


def average_learner(p):
    """The shared disagreement policy: the mean of the individual policies, which minimizes their summed KL to it."""
    return np.asarray(p, float).mean(0)


def shared_gains(p, r, d, policy):
    """Each learner's gain over the shared policy d: KL(p_k || d) - KL(p_k || policy)."""
    return utilities(p, r, policy) - utilities(p, r, d)


def shared_policy(p, r, d, rule, points=2001):
    """A named rule on the arithmetic frontier, with gains measured over one shared disagreement policy d.

    Gains can be negative for both learners on part of the frontier. Nash maximizes the product of gains over the
    blends where both are positive; when there are none it falls back to the Egalitarian (max-min) blend. Every
    objective is concave in the blend weight, so a grid search refined by a bounded scalar search finds it.
    """
    p, r, d = (np.asarray(x, float) for x in (p, r, d))
    if rule not in {"Utilitarian", "Nash", "Kalai-Smorodinsky", "Egalitarian"}:
        raise ValueError(f"Unknown rule: {rule}")
    if np.array_equal(p, r) or rule == "Utilitarian":  # the equal blend maximizes the summed gains
        return (p + r) / 2
    ideal = -utilities(p, r, d)  # KL(p_k || d): each learner's largest possible gain, at their own policy

    def gains(w):
        w = np.atleast_1d(w)[:, None]
        return shared_gains(p, r, d, w*p + (1-w)*r)

    grid = np.linspace(0, 1, points)
    values = gains(grid)
    if rule == "Nash":
        if (values > 0).all(1).any():
            objective = lambda g: np.where((g > 0).all(-1), np.log(np.maximum(g, 1e-300)).sum(-1), -np.inf)
        else:
            rule = "Egalitarian"
    if rule != "Nash":
        scale = ideal if rule == "Kalai-Smorodinsky" else np.ones(2)
        objective = lambda g: (g / scale).min(-1)
    k = int(np.argmax(objective(values)))
    lo, hi = grid[max(k-1, 0)], grid[min(k+1, points-1)]
    result = minimize_scalar(lambda w: -float(objective(gains(w))[0]), bounds=(lo, hi), method="bounded",
                             options={"xatol": 1e-12, "maxiter": 500})
    w = max([grid[k], float(result.x)], key=lambda w: float(objective(gains(w))[0]))
    return w*p + (1-w)*r


def endpoint_comparison(p, q, i, j, tol=TOL, d=None):
    """Strict pass, equality, failure, and degenerate counts for pairs.

    With ``d``, a group policy passes when it improves on the shared policy d for both learners; without it, when it
    beats each learner's opposite endpoint (the other learner's individual policy).
    """
    if d is None:
        cross = np.stack([rel_entr(p[i], p[j]).sum(-1),
                          rel_entr(p[j], p[i]).sum(-1)], axis=-1)
    else:
        cross = np.stack([rel_entr(p[i], d).sum(-1), rel_entr(p[j], d).sum(-1)], axis=-1)
    loss = -utilities(p[i], p[j], q)
    increments = cross-loss
    eligible = np.all(cross > tol, axis=-1)
    positive = eligible & np.all(increments > tol, axis=-1)
    negative = eligible & np.any(increments < -tol, axis=-1)
    ties = eligible & ~positive & ~negative
    normalized = np.full_like(increments, np.nan)
    np.divide(increments, cross, out=normalized, where=cross > tol)
    return {"eligible": int(eligible.sum()), "both_improve": int(positive.sum()),
            "ties_without_loss": int(ties.sum()), "at_least_one_worse": int(negative.sum()),
            "degenerate": int((~eligible).sum()), "tolerance": tol}, normalized
