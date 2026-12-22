"""Whole-response alternation test using maximum mean discrepancy (MMD).

Run from the lcv root:
    python -m src.response_alternation_mmd [--replicates 2000]

Each accepted response is a 22-dim binary vector with exactly five ones. For every
ordered pair ij the alternation-only null is

    Q0_ij = w_ij Q_i + (1 - w_ij) Q_j,

with Q_i, Q_j the empirical distributions of complete solo responses and w_ij the
paper's arithmetic-projection weight (fitted from smoothed marginals). The statistic is
the unbiased (U-statistic) squared MMD between the observed group responses and Q0_ij.
The "projection" entry repeats the test for the paper's projection, which adds the generic policy:
Q0_ij = gamma_ij [w_ij Q_i + (1 - w_ij) Q_j] + (1 - gamma_ij) Q_0 (see mmd_test_diluted).
The global statistic is its mean over the 448 ordered pairs.

Monte Carlo null (Dufour-style: the whole procedure is re-simulated, including w):
  * truth: empirical solo response distributions and the observed weights w_ij;
  * each replicate draws a fresh 50-response sample for every learner (reused across
    that learner's pairs), draws each pair's 50 group responses by choosing source i
    with probability w_ij and then one entire observed response of that learner,
    refits w from the replicate's smoothed marginals, and recomputes the statistic;
  * p = (1 + #{T* >= T}) / (R + 1)   (Phipson & Smyth 2010).

Not part of the manuscript table/figure pipeline: writes only results/response-alternation-mmd.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .paper_analysis import (
    MODELS, N, STUDY, Trials, fit_blend, load_run, project, smooth,
)

OUT = STUDY / "results/response-alternation-mmd.json"


def median_sq_distance(solo, group):
    x = np.concatenate([solo.reshape(-1, solo.shape[-1]), group.reshape(-1, group.shape[-1])]).astype(float)
    # distances take few values (overlap 0..5); use all rows
    overlap = x @ x.T
    sq = 10.0 - 2.0*overlap
    return float(np.median(sq[np.triu_indices(len(x), 1)]))


def u_within(c, K, diag):
    n = c.sum(-1)
    quad = np.einsum("pa,pab,pb->p", c, K, c)
    return (quad - (c*diag).sum(-1))/(n*(n-1))


def cross(ca, cb, K):
    return np.einsum("pa,pab,pb->p", ca, K, cb)/(ca.sum(-1)*cb.sum(-1))


def statistic(K, diag, c_i, c_j, c_g):
    """Unbiased MMD^2 between group sample and w*S_i + (1-w)*S_j. Counts over 2N atoms."""
    n = N
    ci = np.zeros_like(c_g); ci[:, :n] = c_i
    cj = np.zeros_like(c_g); cj[:, n:] = c_j
    uii, ujj, ugg = u_within(ci, K, diag), u_within(cj, K, diag), u_within(c_g, K, diag)
    cij, cgi, cgj = cross(ci, cj, K), cross(c_g, ci, K), cross(c_g, cj, K)
    return dict(uii=uii, ujj=ujj, ugg=ugg, cij=cij, cgi=cgi, cgj=cgj)


def mmd2(parts, w):
    u = parts
    return (u["ugg"] - 2*(w*u["cgi"]+(1-w)*u["cgj"])
            + w**2*u["uii"] + 2*w*(1-w)*u["cij"] + (1-w)**2*u["ujj"])


def best_w(parts):
    """w minimising the quadratic MMD^2(w), clipped to [0,1]."""
    u = parts
    a = u["uii"] - 2*u["cij"] + u["ujj"]
    b = -2*(u["cgi"]-u["cgj"]) + 2*(u["cij"]-u["ujj"])
    w = np.where(a > 1e-14, -b/(2*np.where(a > 1e-14, a, 1)), np.where(b < 0, 1., 0.))
    return np.clip(w, 0, 1)


def gram(x, y, kind, scale_sq):
    ov = np.einsum("pas,pbs->pab", x.astype(float), y.astype(float))
    if kind == "linear":
        return ov
    if kind == "quadratic":
        return (1.0+ov)**2
    return np.exp(-(10.0-2.0*ov)/(2.0*scale_sq))


def mmd_test(solo, group, i, j, kind, scale_sq, R, rng, with_variants=True):
    """Global MMD alternation test for one dataset. Returns observed/null pair statistics."""
    P, n = len(i), N
    p = smooth(solo.sum(1)); q = smooth(group.sum(1))
    w_obs, _ = project(q, p[i], p[j])
    atoms = np.concatenate([solo[i], solo[j]], axis=1)                       # (P,2N,22)
    K = gram(atoms, atoms, kind, scale_sq)
    diag = np.einsum("paa->pa", K)
    Kgs, Kgg = gram(group, atoms, kind, scale_sq), gram(group, group, kind, scale_sq)
    obs = dict(uii=u_within_full(K[:, :n, :n]), ujj=u_within_full(K[:, n:, n:]), ugg=u_within_full(Kgg),
               cij=K[:, :n, n:].mean((1, 2)), cgi=Kgs[:, :, :n].mean((1, 2)), cgj=Kgs[:, :, n:].mean((1, 2)))
    variants = {"projection_weight": lambda u, w_fit: mmd2(u, w_fit),
                "mmd_optimal_weight": lambda u, w_fit: mmd2(u, best_w(u)),
                "equal_weight": lambda u, w_fit: mmd2(u, np.full(P, .5))}
    if not with_variants:
        variants = {"projection_weight": variants["projection_weight"]}
    T_obs = {k: f(obs, w_obs) for k, f in variants.items()}
    T_null = {k: np.empty((R, P)) for k in variants}
    X = atoms.astype(float); L = solo.shape[0]
    for r in range(R):
        solo_draw = rng.integers(n, size=(L, n))
        solo_counts = np.zeros((L, n))
        np.add.at(solo_counts, (np.repeat(np.arange(L), n), solo_draw.ravel()), 1)
        c_i, c_j = solo_counts[i], solo_counts[j]
        src_i = rng.random((P, n)) < w_obs[:, None]
        atom_idx = np.where(src_i, rng.integers(n, size=(P, n)), n+rng.integers(n, size=(P, n)))
        c_g = np.zeros((P, 2*n))
        np.add.at(c_g, (np.repeat(np.arange(P), n), atom_idx.ravel()), 1)
        parts = statistic(K, diag, c_i, c_j, c_g)
        sp_i = smooth(np.einsum("pa,pas->ps", c_i, X[:, :n])); sp_j = smooth(np.einsum("pa,pas->ps", c_j, X[:, n:]))
        w_star, _ = project(smooth(np.einsum("pa,pas->ps", c_g, X)), sp_i, sp_j)
        for k, f in variants.items():
            T_null[k][r] = f(parts, w_star)
    return w_obs, T_obs, T_null


def _quad(ca, K, cb):
    return np.einsum("pa,pab,pb->p", ca, K, cb)


def mmd_test_diluted(solo, group, generic, i, j, kind, scale_sq, R, rng):
    """Alternation null for the paper's projection, which includes the generic policy:

        Q0_ij = gamma_ij [w_ij Q_i + (1 - w_ij) Q_j] + (1 - gamma_ij) Q_0,

    with Q_0 the empirical distribution of the generic (no-learner) responses. Each simulated group
    response is one entire observed response: the generic policy's with probability 1 - gamma, otherwise
    learner i's with probability w and learner j's otherwise. Each replicate redraws the solo and generic
    samples, simulates the group samples, refits (gamma, w) from the replicate's smoothed marginals, and
    recomputes the statistic. Returns observed and null per-pair MMD^2."""
    P, n, G = len(i), N, len(generic)
    X0 = generic.astype(float)
    base = smooth(generic.sum(0))
    p = smooth(solo.sum(1)); q = smooth(group.sum(1))
    w_obs, g_obs, _, _ = fit_blend(q, p[i], p[j], base)
    a = np.stack([g_obs*w_obs, g_obs*(1-w_obs), 1-g_obs], 1)                    # mixture weights (P,3)
    Xi, Xj = solo[i].astype(float), solo[j].astype(float)
    k = lambda x, y: gram(x, y, kind, scale_sq)
    Kii, Kjj, Kij = k(Xi, Xi), k(Xj, Xj), k(Xi, Xj)
    K00 = gram(X0[None], X0[None], kind, scale_sq)[0]
    Ki0 = gram(Xi, np.broadcast_to(X0, (P,)+X0.shape), kind, scale_sq)
    Kj0 = gram(Xj, np.broadcast_to(X0, (P,)+X0.shape), kind, scale_sq)
    di, dj, d0 = np.einsum("paa->pa", Kii), np.einsum("paa->pa", Kjj), np.diag(K00)

    def parts(ci, cj, c0, gi, gj, g0):
        """U-statistic pieces for counts over the solo i, solo j and generic atoms (group counts g*)."""
        ni, nj, n0, ng = ci.sum(-1), cj.sum(-1), c0.sum(-1), (gi.sum(-1)+gj.sum(-1)+g0.sum(-1))
        within = lambda c, K, dg, m: (_quad(c, K, c) - (c*c*0 + c*dg).sum(-1))/(m*(m-1))
        u = {"ii": within(ci, Kii, di, ni), "jj": within(cj, Kjj, dj, nj),
             "00": (np.einsum("pa,ab,pb->p", c0, K00, c0) - (c0*d0).sum(-1))/(n0*(n0-1)),
             "ij": _quad(ci, Kij, cj)/(ni*nj), "i0": _quad(ci, Ki0, c0)/(ni*n0), "j0": _quad(cj, Kj0, c0)/(nj*n0)}
        gg = (_quad(gi, Kii, gi) + _quad(gj, Kjj, gj) + np.einsum("pa,ab,pb->p", g0, K00, g0)
              + 2*_quad(gi, Kij, gj) + 2*_quad(gi, Ki0, g0) + 2*_quad(gj, Kj0, g0)
              - (gi*di).sum(-1) - (gj*dj).sum(-1) - (g0*d0).sum(-1))
        u["gg"] = gg/(ng*(ng-1))
        u["gi"] = (_quad(gi, Kii, ci) + np.einsum("pa,pab,pb->p", gj, Kij.transpose(0, 2, 1), ci)
                   + np.einsum("pa,pba,pb->p", g0, Ki0, ci))/(ng*ni)
        u["gj"] = (_quad(gi, Kij, cj) + _quad(gj, Kjj, cj) + np.einsum("pa,pba,pb->p", g0, Kj0, cj))/(ng*nj)
        u["g0"] = (_quad(gi, Ki0, c0) + _quad(gj, Kj0, c0) + np.einsum("pa,ab,pb->p", g0, K00, c0))/(ng*n0)
        return u

    def mmd2(u, a):
        A, B, C = a[:, 0], a[:, 1], a[:, 2]
        return (u["gg"] - 2*(A*u["gi"] + B*u["gj"] + C*u["g0"])
                + A*A*u["ii"] + B*B*u["jj"] + C*C*u["00"] + 2*(A*B*u["ij"] + A*C*u["i0"] + B*C*u["j0"]))

    # Observed: group responses are not among the atoms, so compute their pieces directly.
    Xg = group.astype(float)
    Kgg, Kgi, Kgj = k(Xg, Xg), k(Xg, Xi), k(Xg, Xj)
    Kg0 = gram(Xg, np.broadcast_to(X0, (P,)+X0.shape), kind, scale_sq)
    ones_n, ones_0 = np.ones((P, n)), np.ones((P, G))
    with np.errstate(divide="ignore", invalid="ignore"):  # the group pieces are replaced just below
        obs = parts(ones_n, ones_n, ones_0, np.zeros((P, n)), np.zeros((P, n)), np.zeros((P, G)))
    obs["gg"] = u_within_full(Kgg)
    obs["gi"], obs["gj"], obs["g0"] = Kgi.mean((1, 2)), Kgj.mean((1, 2)), Kg0.mean((1, 2))
    T_obs = mmd2(obs, a)
    T_null = np.empty((R, P))
    L = solo.shape[0]
    for r in range(R):
        draw = lambda size, m: np.bincount(rng.integers(m, size=size).ravel()
                                           + np.repeat(np.arange(size[0])*m, size[1]), minlength=size[0]*m).reshape(size[0], m)
        solo_counts = draw((L, n), n).astype(float)
        c_i, c_j = solo_counts[i], solo_counts[j]
        c_0 = np.broadcast_to(draw((1, G), G).astype(float), (P, G))
        u = rng.random((P, n))
        src = np.where(u < a[:, :1], 0, np.where(u < a[:, :1]+a[:, 1:2], 1, 2))
        gi = np.zeros((P, n)); gj = np.zeros((P, n)); g0 = np.zeros((P, G))
        rows = np.repeat(np.arange(P), n)
        pick_n = rng.integers(n, size=(P, n)).ravel(); pick_0 = rng.integers(G, size=(P, n)).ravel()
        s = src.ravel()
        np.add.at(gi, (rows[s == 0], pick_n[s == 0]), 1)
        np.add.at(gj, (rows[s == 1], pick_n[s == 1]), 1)
        np.add.at(g0, (rows[s == 2], pick_0[s == 2]), 1)
        sp_i = smooth(np.einsum("pa,pas->ps", c_i, Xi)); sp_j = smooth(np.einsum("pa,pas->ps", c_j, Xj))
        sb = smooth(c_0[0] @ X0)
        sq = smooth(np.einsum("pa,pas->ps", gi, Xi) + np.einsum("pa,pas->ps", gj, Xj) + g0 @ X0)
        w_r, g_r, _, _ = fit_blend(sq, sp_i, sp_j, sb)
        T_null[r] = mmd2(parts(c_i, c_j, c_0, gi, gj, g0), np.stack([g_r*w_r, g_r*(1-w_r), 1-g_r], 1))
    return w_obs, g_obs, T_obs, T_null


def u_within_full(Kx):
    n = Kx.shape[1]
    return (Kx.sum((1, 2)) - np.einsum("paa->p", Kx))/(n*(n-1))


def summarize(T_o, T_n, R):
    P = len(T_o)
    g_obs = float(T_o.mean()); g_null = T_n.mean(1)
    pm, ps = T_n.mean(0), T_n.std(0, ddof=1)
    z = (T_o-pm)/ps
    pair_p = (1+(T_n >= T_o[None]).sum(0))/(R+1)
    excess = T_o - pm
    order = np.argsort(-excess); pos = excess[excess > 0].sum()
    def trimmed(frac):
        keep = order[int(round(frac*P)):]
        o = float(T_o[keep].mean()); nn = T_n[:, keep].mean(1)
        return {"observed": o, "null_mean": float(nn.mean()), "p": float((1+np.sum(nn >= o))/(R+1))}
    std_obs = float(z.mean()); std_null = ((T_n-pm)/ps).mean(1)
    top = lambda f: float(excess[order[:int(round(f*P))]].clip(0).sum()/pos) if pos > 0 else None
    return {
        "global_observed": g_obs, "global_null_mean": float(g_null.mean()), "global_null_sd": float(g_null.std(ddof=1)),
        "global_null_range95": np.quantile(g_null, [.025, .975]).tolist(), "global_null_max": float(g_null.max()),
        "mc_p": float((1+np.sum(g_null >= g_obs))/(R+1)),
        "standardized_global": {"observed": std_obs, "null_mean": float(std_null.mean()),
                                "p": float((1+np.sum(std_null >= std_obs))/(R+1))},
        "pair_mmd2": {"quantiles": dict(zip(["min", "q05", "q25", "median", "q75", "q95", "max"],
                      map(float, np.quantile(T_o, [0, .05, .25, .5, .75, .95, 1])))), "share_negative": float((T_o < 0).mean())},
        "pair_excess_over_null_mean": {"share_positive": float((excess > 0).mean()),
                                       "top10pct_share_of_positive_excess": top(.10), "top25pct_share_of_positive_excess": top(.25)},
        "pair_z": {"median": float(np.median(z)), "q90": float(np.quantile(z, .9)), "max": float(z.max()),
                   "share_z_gt_2": float((z > 2).mean())},
        "pair_descriptive_p": {"share_le_0.05": float((pair_p <= .05).mean()), "share_le_0.10": float((pair_p <= .10).mean()),
                               "median": float(np.median(pair_p))},
        "drop_top10pct_pairs_by_excess": trimmed(.10), "drop_top25pct_pairs_by_excess": trimmed(.25),
        "pair_values": {"observed": T_o.tolist(), "null_mean": pm.tolist(), "null_sd": ps.tolist(),
                        "z": z.tolist(), "p": pair_p.tolist()},
        "null_global_values": g_null.tolist()}


def run_model(model, trials, replicates, seed, kernel_specs, diluted=True):
    d = load_run(model, trials)
    solo, group, i, j = d["solo"], d["group"], d["i"], d["j"]
    base_sq = median_sq_distance(solo, group)
    rng = np.random.default_rng(seed)
    result = {"model": model, "pairs": int(len(i)), "median_sq_distance": base_sq, "kernels": {}}
    for name, (kind, scale) in kernel_specs.items():
        w_obs, T_obs, T_null = mmd_test(solo, group, i, j, kind, scale*base_sq, replicates, rng)
        result["weights"] = {"mean": float(w_obs.mean()), "sd": float(w_obs.std())}
        result["kernels"][name] = {k: summarize(T_obs[k], T_null[k], replicates) for k in T_obs}
        print(f"{model} {name}: T={T_obs['projection_weight'].mean():.5f} "
              f"null={T_null['projection_weight'].mean():.5f} p={result['kernels'][name]['projection_weight']['mc_p']:.4f}", flush=True)
        if diluted:
            w_d, g_d, To, Tn = mmd_test_diluted(solo, group, d["baseline"], i, j, kind, scale*base_sq, replicates, rng)
            result["kernels"][name]["projection"] = summarize(To, Tn, replicates)
            print(f"{model} {name} (projection with generic share): T={To.mean():.5f} null={Tn.mean():.5f} "
                  f"p={result['kernels'][name]['projection']['mc_p']:.4f}", flush=True)
    return result


KERNELS = {"gaussian_median": ("gaussian", 1.0), "gaussian_half": ("gaussian", .5),
           "gaussian_double": ("gaussian", 2.0), "linear_marginals": ("linear", 1.0),
           "quadratic_pairs": ("quadratic", 1.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--kernels", nargs="*", default=list(KERNELS), help="Kernel names to run (default: all)")
    args = ap.parse_args()
    trials = Trials()
    out = {"replicates": args.replicates, "seed": args.seed,
           "kernels": {k: {"kind": v[0], "bandwidth_scale_on_median_sq_distance": v[1] if v[0] == "gaussian" else None}
                       for k, v in KERNELS.items()}, "models": {}}
    for mi, m in enumerate(args.models):
        out["models"][m] = run_model(m, trials, args.replicates, args.seed+mi, {k: KERNELS[k] for k in args.kernels})
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False)+"\n")
    print(f"Wrote {args.out}")
    if args.out == OUT:  # refresh the paper's keyed values (assets/generated/results.tex) with the new p-values
        from .paper_analysis import BENCHMARKS, RESULT, upgrade  # noqa: F401
        from .results_keys import write
        if RESULT.exists():
            write(upgrade(json.loads(RESULT.read_text())), STUDY/"paper/assets/generated",
                  STUDY/"results/label-swap.json", OUT, BENCHMARKS)
            print("Updated paper/assets/generated/results.tex")


if __name__ == "__main__":
    main()
