import numpy as np
import pytest

from src.endpoint import (
    endpoint_policy, endpoint_reference, endpoint_comparison, utilities,
)


@pytest.mark.parametrize("rule", ["Nash", "Kalai-Smorodinsky", "Egalitarian"])
def test_endpoint_rule_matches_dense_independent_search_and_swaps(rule):
    p = np.array([.65, .25, .1]); r = np.array([.1, .45, .45])
    reference = endpoint_reference(p, r)
    q = endpoint_policy(p, r, reference, rule)
    assert np.all(utilities(p, r, q)-reference > 0)
    swapped = endpoint_policy(r, p, reference[::-1], rule)
    np.testing.assert_allclose(q, swapped, atol=1e-7)
    grid = np.linspace(0, 1, 20001)
    policies = grid[:, None]*p+(1-grid[:, None])*r
    inc = utilities(p, r, policies)-reference
    if rule == "Nash":
        score = np.prod(inc, axis=1)
    else:
        scale = -reference if rule == "Kalai-Smorodinsky" else np.ones(2)
        score = np.min(inc/scale, axis=1)
    np.testing.assert_allclose(q, policies[score.argmax()], atol=4e-5)


def test_identical_policies_have_undefined_normalized_endpoint_comparison():
    p = np.array([.5, .3, .2])
    for rule in ["Utilitarian", "Nash", "Kalai-Smorodinsky", "Egalitarian"]:
        np.testing.assert_array_equal(endpoint_policy(p, p, np.zeros(2), rule), p)
    result, normalized = endpoint_comparison(np.stack([p, p]), p[None], np.array([0]), np.array([1]))
    assert result["degenerate"] == 1 and result["eligible"] == 0
    assert np.isnan(normalized).all()


def test_endpoint_pass_separates_tie_from_improvement():
    p = np.array([[.7, .2, .1], [.1, .2, .7]])
    i, j = np.array([0]), np.array([1])
    tie, _ = endpoint_comparison(p, p[:1], i, j)
    blend, _ = endpoint_comparison(p, p.mean(0)[None], i, j)
    assert tie["both_improve"] == 0 and tie["ties_without_loss"] == 1
    assert blend["both_improve"] == 1


def test_arbitrary_reference_is_not_ignored():
    p = np.array([.7, .2, .1]); r = np.array([.1, .2, .7])
    base = endpoint_reference(p, r)
    q = endpoint_policy(p, r, base, "Nash")
    shifted = endpoint_policy(p, r, base + np.array([.2, 0]), "Nash")
    assert shifted[0] > q[0]
    with pytest.raises(ValueError, match="positive"):
        endpoint_policy(p, r, np.zeros(2), "Nash")
