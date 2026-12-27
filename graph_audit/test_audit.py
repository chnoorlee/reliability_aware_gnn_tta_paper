import itertools
from math import comb
import numpy as np
import pytest
from audit import allocate, holm, panel_rows, pvalues, replay


def tail(n, w, m, k):
    return sum(comb(w, j)*comb(n-w, m-j) for j in range(k, m+1)) / comb(n, m)


def test_exact_envelope():
    rows = [(d,h,m,k) for d in range(19) for h in range(d+1)
            for m in range(h+1) for k in range(m+1)]
    p = pvalues(*np.array(rows).T, False)
    for (d,h,m,k), value in zip(rows, p):
        if 2*k <= m:
            assert value == 1
        else:
            bound = max(tail(t, t//2, m, k) for t in range(m, d-h+m+1))
            assert value == pytest.approx(bound, abs=1e-14)


def test_binary_and_census():
    assert pvalues(7, 3, 3, 3, True) == pytest.approx(1/35)
    assert pvalues(7, 3, 3, 3, False) == pytest.approx(1/20)
    assert pvalues(10, 10, 3, 2, False) == 0
    assert pvalues(10, 10, 4, 2, False) == 1
    assert pvalues(0, 0, 0, 0, True) == 1
    with pytest.raises(ValueError):
        pvalues(5, 3, 2, 1, True)


def test_holm():
    p = np.array([[.04, .01, .03], [.04, .01, .02], [.017, .02, .021]])
    np.testing.assert_equal(holm(p), [[False,True,False], [True,True,True], [False]*3])


def test_topup():
    d = np.array([2, 5, 20, 40, 80])
    q = allocate(d, 90, 32, 16)
    assert q.sum() == 16 and q[0] == 2 and not q[-1]
    assert np.all(allocate(d, 90, 256, 90) == 0)


@pytest.mark.parametrize("nc", [2,5])
def test_replay(nc):
    rng = np.random.default_rng(77)
    y = np.eye(nc, dtype=int)[rng.integers(nc, size=19)]
    if nc == 5:
        y[:3, :2] = 1
    pred = rng.integers(nc, size=(6, 19))
    pred[3] = pred[0]
    pred[1] = y.argmax(1)
    for b, name, chosen, info in replay(pred, y, rng, (4,16,128), 20):
        assert info["cost"] <= min(b, 19)
        assert not np.any(chosen == 3)
        if b == 128:
            assert (chosen == 1).all()


def test_empty_union():
    y = np.eye(2)[[1,0,1]]
    pred = np.zeros((6,3), dtype=int)
    for b,name,chosen,info in replay(pred, y, np.random.default_rng(1), (4,), 10):
        assert not chosen.any()
        assert info["cost"] == (3 if name == "uniform" else 0)


def test_harm_strict():
    y = np.eye(2, dtype=int)[np.zeros(100, dtype=int)]
    pred = np.zeros((6,100), dtype=int)
    pred[1,0] = 1
    pred[2,:2] = 1
    _,rows = panel_rows("twitch", "DE_ES_gcn_11", pred, y, np.ones(6))
    assert rows[1]["harm"] == 0
    assert rows[2]["harm"] == 1
