"""Checks for the matched nomination control and Pilot's census breakdown."""

import numpy as np
import pytest

from matched import paired


def run(diff, delta, first, binary=True):
    return paired(diff, delta, first, binary, np.random.default_rng(11), np.random.default_rng(23))


def test_nonempty_nominees_and_negative_stop():
    diff = np.array([[1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=bool)
    delta = np.array([[1, -1, 1, 0], [0, 0, 0, 0], [0, -1, 1, 1]])
    picks, costs, pilot, price, strata = run(diff, delta, np.arange(4)[:, None])
    np.testing.assert_array_equal(picks, [[1, 0, 1, 1], [3, 0, 3, 3]])
    np.testing.assert_array_equal(costs, [[3, 1, 3, 4], [4, 1, 3, 3]])
    np.testing.assert_array_equal(pilot, [1, 0, 1, 3])
    np.testing.assert_array_equal(price, [3, 1, 3, 3])
    np.testing.assert_array_equal(strata["stopped"], [False, True, False, False])
    np.testing.assert_array_equal(strata["census"], ~strata["stopped"])
    assert not strata["partial"].any()


def test_census_boundary_and_tied_disagreements():
    diff = np.ones((2, 65), dtype=bool)
    diff[0, -1] = False
    delta = np.zeros_like(diff, dtype=int)
    delta[0, 0] = delta[1, 64] = 1
    first = np.array([np.arange(16), np.arange(49, 65)])
    picks, costs, pilot, price, strata = run(diff, delta, first, False)
    # With one unreviewed disagreement a one-win lead may still tie.
    np.testing.assert_array_equal(pilot, [1, 0])
    np.testing.assert_array_equal(price, [64, 64])
    np.testing.assert_array_equal(picks, [[1, 0], [0, 0]])
    np.testing.assert_array_equal(costs, np.full((2, 2), 64))
    np.testing.assert_array_equal(strata["census"], [True, False])
    np.testing.assert_array_equal(strata["partial"], [False, True])


def test_one_nominee_is_pilot():
    diff = np.ones((1, 100), dtype=bool)
    delta = np.where(np.arange(100)[None, :] < 60, 1, -1)
    first = np.arange(96).reshape(6, 16)
    picks, costs, pilot, price, _ = run(diff, delta, first)
    np.testing.assert_array_equal(picks[0], pilot)
    np.testing.assert_array_equal(costs[0], price)
    with pytest.raises(ValueError, match="nonempty"):
        run(~diff, np.zeros_like(delta), first)
