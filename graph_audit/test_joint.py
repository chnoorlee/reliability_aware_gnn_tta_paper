"""Check joint release by exact small-population enumeration and paired examples."""

from itertools import product
from math import comb

import numpy as np
import pytest

from joint import paired, tail


def test_objective():
    for bits in product((0, 1), repeat=12):
        truth, source, candidate = np.array(bits).reshape(3, 4)
        gain = int((candidate == truth).sum() - (source == truth).sum())
        tp = (candidate-source) @ truth
        change = int(candidate.sum()-source.sum())
        assert gain == 2*tp-change
        assert (gain >= max(1, -change)) == (gain > 0 and tp >= 0)


def test_envelope():
    cases, expected = [], []
    for d in range(9):
        for h in range(d+1):
            for k, a, change in product(range(h+1), range(5), range(-12, 5)):
                cases.append((d, h, k, a, change))
                tails = []
                for w in range(d+1):
                    if a + 2*w-d < max(1, -change):
                        tails.append(sum(comb(w, i)*comb(d-w, h-i)
                                         for i in range(k, h+1))/comb(d, h))
                expected.append(max(tails, default=0.))
    np.testing.assert_allclose(tail(*np.array(cases).T), expected, atol=1e-13)


@pytest.mark.parametrize("good, accepted", [(5, 1), (4, 0)])
def test_census(good, accepted):
    # Only positive predictions are dropped. Any lost positive blocks adoption.
    pred = np.array([[1]*5, [0]*5])
    delta = np.array([[1]*good+[-1]*(5-good)])
    for width in (0, 3, 5):
        sample = np.arange(width).reshape(1, -1)
        p, j, cost = paired(pred, delta, sample, np.random.default_rng(7))
        assert (p[0], j[0], cost[0]) == (1, accepted, 5)


def test_mixed_replay():
    pred = np.array([[0]*80, [1]*80, [1]*70+[0]*10])
    first = np.array([np.arange(16), np.arange(64, 80), np.arange(16, 32)])
    truth = np.r_[np.ones(64, dtype=int), np.zeros(16, dtype=int)]
    correct = (pred == truth).astype(int)
    p, j, cost = paired(pred, correct[1:]-correct[:1], first, np.random.default_rng(29))
    np.testing.assert_array_equal(cost, [64, 16, 64])
    np.testing.assert_array_equal(j, p)
    assert p[1] == 0


def test_empty_and_invalid():
    p, j, cost = paired(np.zeros((2, 5), dtype=int), np.zeros((1, 5), dtype=int),
                        np.empty((2, 0), dtype=int), np.random.default_rng(2))
    assert not (p.any() or j.any() or cost.any())
    with pytest.raises(ValueError):
        tail(1, 2, 0, 0, 0)
    with pytest.raises(TypeError):
        tail(3, 2, 1, 0, -.5)
