"""Checks on attainable marginal generators and the paper's statistical geometry."""
import numpy as np
from scipy.optimize import minimize_scalar

from src.paper_analysis import capped, project, systematic_counts, K


def test_pick_five_generator_preserves_target_marginals_and_max_count():
    # Nonuniform, full-support, attainable probabilities including certainty.
    p = np.array([[.2, .18, .15, .12] + [.35/18]*18])
    n = 100000
    counts = systematic_counts(p, n, np.random.default_rng(19))
    assert counts.sum() == K*n
    assert counts.max() <= n
    np.testing.assert_allclose(counts/(K*n), p, atol=.001)
    assert counts[0,0] == n


def test_capped_pool_is_feasible_and_beats_naive_clipping():
    q = np.array([[.35, .25] + [.4/20]*20])
    c = capped(q)
    assert np.all(c <= .2+1e-12)
    np.testing.assert_allclose(c.sum(-1), 1)
    # The optimizer's stationarity ratio is constant on all unsaturated cells.
    ratio = c[c < .2-1e-10] / q[c < .2-1e-10]
    np.testing.assert_allclose(ratio, ratio[0], atol=1e-12)


def test_projection_agrees_with_scalar_optimization_and_includes_boundaries():
    p = np.array([[.7, .2, .1], [.7, .2, .1], [.7, .2, .1]])
    r = np.array([[.1, .2, .7]]*3)
    q = np.stack([r[0], .34*p[0]+.66*r[0], p[0]])
    w, loss = project(q,p,r)
    np.testing.assert_allclose(w, [0,.34,1], atol=1e-10)
    np.testing.assert_allclose(loss, 0, atol=1e-14)
    extra = np.array([[.25,.5,.25]])
    expected = minimize_scalar(lambda x: -np.sum(extra*np.log(x*p[:1]+(1-x)*r[:1])),
                               bounds=(0,1), method="bounded").x
    actual,_ = project(extra,p[:1],r[:1])
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_newton_projection_handles_boundaries_degeneracy_and_random_policies():
    from src.paper_analysis import fast_project_weight
    rng = np.random.default_rng(41)
    p = rng.dirichlet(np.ones(22), 200)
    r = rng.dirichlet(np.ones(22), 200)
    q = rng.dirichlet(np.ones(22), 200)
    q[:2] = [p[0], r[1]];r[2] = p[2]
    np.testing.assert_allclose(fast_project_weight(q,p,r),project(q,p,r)[0],atol=1e-8)
    assert project(q[2:3],p[2:3],r[2:3])[0][0] == .5


def test_overlap_counts_equal_enumerated_distinct_response_intersections():
    responses = np.array([[1,1,0,0],[1,0,1,0],[0,1,1,0]])
    counts = responses.sum(0)
    direct = sum(np.dot(a,b) for i,a in enumerate(responses) for j,b in enumerate(responses) if i != j)/6
    assert np.sum(counts*(counts-1))/(3*2) == direct


def test_weighted_capped_geometric_fit_recovers_known_interior_parameters():
    from src.paper_analysis import weighted_geometric
    rng=np.random.default_rng(73)
    p=capped(rng.dirichlet(np.full(22,.5),3));r=capped(rng.dirichlet(np.full(22,.5),3))
    truth=np.array([.17,.53,.86])
    q=np.exp(truth[:,None]*np.log(p)+(1-truth[:,None])*np.log(r));q=capped(q/q.sum(1,keepdims=True))
    weights,pred=weighted_geometric(q,p,r,True)
    np.testing.assert_allclose(weights,truth,atol=1e-7)
    np.testing.assert_allclose(pred,q,atol=1e-8)


def test_fit_blend_matches_a_slow_reference_and_stays_in_bounds():
    from scipy.optimize import minimize
    from src.paper_analysis import fit_blend, kl
    rng = np.random.default_rng(3)
    m, A = 25, 8
    p, r, base = rng.dirichlet(np.ones(A), m), rng.dirichlet(np.ones(A), m), rng.dirichlet(np.ones(A))
    # Targets inside, on the edges of, and outside the family.
    g, w = rng.uniform(0, 1, m), rng.uniform(0, 1, m)
    q = g[:, None]*(w[:, None]*p + (1-w[:, None])*r) + (1-g[:, None])*base
    q[:8] = rng.dirichlet(np.ones(A), 8)
    q[8:12] = p[8:12]
    fw, fg, fit, loss = fit_blend(q, p, r, base)
    assert ((fw >= 0) & (fw <= 1) & (fg >= 0) & (fg <= 1)).all()
    np.testing.assert_allclose(loss, kl(q, fit), atol=1e-12)
    for k in range(m):
        comps = np.stack([p[k], r[k], base])
        obj = lambda th: kl(q[k], th[0]*comps[0] + th[1]*comps[1] + (1-th[0]-th[1])*comps[2])
        best = min((minimize(obj, x0, method="SLSQP", bounds=[(0, 1), (0, 1)],
                             constraints=[{"type": "ineq", "fun": lambda th: 1-th[0]-th[1]}],
                             options={"ftol": 1e-14, "maxiter": 500})
                    for x0 in ([.33, .33], [.9, .05], [.05, .9])), key=lambda res: res.fun)
        assert loss[k] <= best.fun + 1e-8
    np.testing.assert_allclose(loss[12:], 0, atol=1e-9)  # exact members of the family
