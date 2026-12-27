"""Small exact checks, independent of SciPy's hypergeometric implementation."""
from itertools import permutations, product
from math import comb

import numpy as np
import pytest

import audit
from confirmation import alpha, confirmation, pilot


def tail(n, w, m, k):
    return sum(comb(w, j)*comb(n-w, m-j) for j in range(k, m+1))/comb(n, m)


def cases(binary):
    for d in range(17):
        for h in range(d+1):
            for m in range(h if binary else 0, h+1):
                for k in range(m+1):
                    for a in range(7):
                        yield d, h, m, k, a


@pytest.mark.parametrize("binary", [False, True])
def test_envelope(binary):
    rows = list(cases(binary))
    result = confirmation(*np.array(rows).T, binary)
    bounds = []
    for d, h, m, k, a in rows:
        ts = [d] if binary else range(m, d-h+m+1)
        worst = max((tail(t, (t-a)//2, m, k) for t in ts if t >= a), default=0.)
        if not binary and 2*k <= m and worst > 0:
            worst = 1.
        bounds.append(worst)
    np.testing.assert_allclose(result, bounds, rtol=1e-11, atol=1e-14)
    print("Exact envelope cases", binary, len(rows))


def test_zero_and_census():
    for binary in (False, True):
        d, h, m, k, a = np.asarray(list(cases(binary))).T
        p = confirmation(d, h, m, k, a, binary)
        np.testing.assert_array_equal(p[h == d] == 0, (a+2*k > m)[h == d])
        # At zero offset only agreement on rejection is required.
        base = audit.pvalues(d, h, m, k, binary)
        np.testing.assert_array_equal(p[a == 0] <= .05, base[a == 0] <= .05)


def test_alpha():
    for d in range(1, 9):
        for w in range(d//2+1):
            for z in range(d-2*w+1):
                pop = [1]*w + [0]*z + [-1]*(d-w-z)
                x = np.asarray(sorted(set(permutations(pop))))[None, :, :]
                # Inserting skipped positions may not affect the test.
                p = alpha(np.array([d]), np.ones_like(x, bool), x)[:, 0]
                filled = np.zeros((*x.shape[:2], 2*d), dtype=int)
                filled[:, :, ::2] = x
                hit = np.zeros_like(filled, dtype=bool)
                hit[:, :, ::2] = True
                np.testing.assert_allclose(p, alpha(np.array([d]), hit, filled)[:, 0])
                assert np.all(np.sort(p) + 1e-12 >= np.arange(1, len(p)+1)/len(p))


class Last:
    def __init__(self, first):
        self.first = set(first)

    def choice(self, ids, h, replace):
        assert not replace and self.first.isdisjoint(ids)
        return ids[:h]


def test_pilot_census():
    first = np.array([[0, 2]])
    for vals in product((-1, 0, 1), repeat=6):
        delta = np.reshape(vals, (2, 3))
        diff = np.ones_like(delta, bool)
        net = delta[:, first[0]].sum(1)
        choice = np.argmax(net)
        picks, cost = pilot(diff, delta, first, False, Last(first[0]))
        expected = choice+1 if net.max() >= 0 and delta[choice].sum() > 0 else 0
        assert picks[0, 0] == expected
        assert cost[0] == 2+int(net.max() >= 0)


def test_invalid():
    for bad in [(1, 2, 1, 1, 0), (2, 2, 1, 2, 0), (2, 2, 2, 1, -1)]:
        with pytest.raises(ValueError):
            confirmation(*bad, False)
    with pytest.raises(ValueError):
        confirmation(2, 1, 0, 0, 0, True)
    with pytest.raises(TypeError):
        confirmation(2, 1, 1, .5, 0, True)
