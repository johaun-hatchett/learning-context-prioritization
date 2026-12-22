"""Checks on the retention and order benchmarks, and on exact figure sizes."""
import re

import numpy as np
import pytest

from src.benchmarks import retention, switched, typical_pair
from src.paper_analysis import PAPER
from src.paper_figures import SIZES


def test_retention_is_one_at_own_policy_and_zero_at_the_shared_policy():
    p, r, d = np.array([[.6, .3, .1]]), np.array([[.1, .3, .6]]), np.array([1/3, 1/3, 1/3])
    np.testing.assert_allclose(retention(p, r, p, d)[0], [1], atol=1e-12)
    np.testing.assert_allclose(retention(p, r, r, d)[1], [1], atol=1e-12)
    np.testing.assert_allclose(np.ravel(retention(p, r, np.broadcast_to(d, p.shape), d)), [0, 0], atol=1e-12)
    first, second = retention(p, r, (p + r) / 2, d)
    np.testing.assert_allclose(first, second)
    assert np.isnan(retention(np.broadcast_to(d, p.shape), r, r, d)[0]).all()


def test_switched_needs_weights_on_opposite_sides_and_beyond_the_margin():
    first, second = np.array([.7, .55, .8, .5]), np.array([.3, .45, .6, .2])
    assert switched(first, second).tolist() == [True, True, False, False]
    assert switched(first, second, .1).tolist() == [True, False, False, False]


def test_typical_pair_minimizes_distance_to_both_medians():
    assert typical_pair(np.array([.1, .4, .5]), np.array([.9, .8, .6])) == 1


@pytest.mark.parametrize("venue", SIZES)
def test_figures_are_saved_at_exactly_the_specified_size(venue):
    folder = PAPER / "assets/figures" / venue
    if not folder.is_dir():
        pytest.skip("figures not rendered")
    for name, size in SIZES[venue].items():
        files = list(folder.glob(f"{name}*.pdf"))
        assert files, name
        for file in files:
            box = re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", file.read_bytes())
            np.testing.assert_allclose([float(v) / 72 for v in box.groups()], size, atol=1e-3)
