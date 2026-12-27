"""Independent enumeration of query subsets and the single policy's endpoints."""
from itertools import combinations

import numpy as np
import pytest

import audit
import single


def brute(d, decisive, wins, h, binary):
    # Each subset is equally likely. Evaluate its production p-value directly,
    # with neither a hypergeometric mixing distribution nor a cutoff search.
    sample = np.array(list(combinations(range(d), h)), dtype=np.int64)
    m = (sample < decisive).sum(1)
    k = (sample < wins).sum(1)
    return (audit.pvalues(d, h, m, k, binary) <= audit.LEVEL).mean()


@pytest.mark.parametrize("binary", [False, True])
def test_small_populations(binary):
    for d in range(10):
        for decisive in ([d] if binary else range(d + 1)):
            for wins in range(decisive + 1):
                for h in range(d + 1):
                    observed = single.adoption(d, decisive, wins, h, binary)
                    expected = brute(d, decisive, wins, h, binary)
                    assert observed == pytest.approx(expected, abs=1e-12), (
                        d, decisive, wins, h, binary)


def test_nonpositive_has_nonzero_adoption():
    # Four wins in a draw of four have null probability 5 / 210.
    assert single.adoption(10, 10, 5, 4, True) == pytest.approx(5 / 210)
    assert single.adoption(10, 10, 4, 4, True) == pytest.approx(1 / 210)
    assert single.adoption(10, 10, 5, 10, True) == 0.
    assert single.adoption(10, 0, 0, 4, False) == 0.


def test_reject_inconsistent_inputs():
    with pytest.raises(ValueError):
        single.adoption(10, 7, 1, 5, True)
    with pytest.raises(ValueError):
        single.adoption(10, 2, 3, 5, False)
    with pytest.raises(ValueError):
        single.adoption(10, 10, 3, 11, False)


def test_refreshed_and_incumbent_scores():
    y = np.zeros((100, 40), dtype=np.uint8)
    y[:, 0] = 1
    pred = np.zeros((6, 100), dtype=np.uint8)
    pred[0, :4] = 1
    pred[1, :2] = 1
    pred[3, :1] = 1
    for group, action, gain in (("rolling", 1, 2.), ("refreshed", 3, 1.)):
        rows = list(single.score(group, "2018", 11, pred, y))
        assert [r["budget"] for r in rows] == list(single.ext.BUDGETS)
        for r in rows:
            assert r["action"] == action
            assert r["cost"] == r["d"] == r["wins"] == r["decisive"] == gain
            assert r["gain"] == r["fixed_gain"] == gain
            assert r["cover"] == 1.
            assert r["improve"] == float(gain > 1.)


def test_membership_ties_and_strict_loss_endpoint():
    y = np.zeros((100, 5), dtype=np.uint8)
    y[:10, :2] = 1
    y[10:, 0] = 1
    pred = np.zeros((6, 100), dtype=np.uint8)
    pred[0, 10:20] = 1
    pred[3, :10] = pred[3, 20:31] = 1
    r = next(single.score("pooled_citation", "ACMv9", 17, pred, y))
    assert (r["d"], r["decisive"], r["wins"]) == (31, 21, 10)
    assert r["fixed_gain"] == -1.
    assert r["false"] == r["cover"] > 0.
    assert r["gain"] == -r["cover"]
    assert r["harm"] == 0.
