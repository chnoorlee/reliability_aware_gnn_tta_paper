"""Fixed pilot, conditional confirmation and a finite-population ALPHA comparator."""

import numpy as np
from scipy.stats import hypergeom

import audit


def confirmation(d, h, m, k, a, binary):
    """d, h, m, k refer only to the remaining frame. Pilot net a is fixed."""
    d, h, m, k, a = np.broadcast_arrays(d, h, m, k, a)
    if not all(x.dtype.kind in "iu" for x in (d, h, m, k, a)):
        raise TypeError("Integer counts required")
    d, h, m, k, a = (x.astype(np.int64, copy=False) for x in (d, h, m, k, a))
    if not ((d >= h) & (h >= m) & (m >= k) & (k >= 0) & (a >= 0)).all():
        raise ValueError("Invalid count or negative pilot")
    if binary and np.any(h != m):
        raise ValueError("Binary disagreements are decisive")

    bound = d - h + m
    population = d if binary else bound - (bound - a) % 2
    wins = (population - a) // 2
    # Even making every unsampled disagreement a loss cannot undo the gain.
    impossible = a + 2*k - m > d - h
    use = ~impossible & (m > 0) & ((2*k > m) | binary)
    p = np.ones(d.shape)
    p[impossible] = 0.
    if use.any():
        p[use] = hypergeom.sf(k[use]-1, population[use], wins[use], m[use])
    if not np.isfinite(p).all():
        raise ArithmeticError("Invalid confirmation tail")
    return p


def pilot(diff, delta, first, binary, rng, remaining=48):
    """delta is an offline label oracle. Only requested entries are accessed."""
    d = diff.sum(1)
    net = delta[:, first].sum(2).T
    which = np.where(d > 0, net, -np.inf).argmax(1)
    a = net[np.arange(len(first)), which]
    active = (a >= 0) & (d[which] > 0)
    choices = np.zeros((2, len(first)), dtype=int)
    cost = np.full(len(first), first.shape[1])
    ids = [np.flatnonzero(row) for row in diff]
    draws = []
    for r in np.flatnonzero(active):
        j = which[r]
        pool = np.setdiff1d(ids[j], first[r], assume_unique=True)
        h = min(remaining, len(pool))
        confirm = rng.choice(pool, h, replace=False)
        x = delta[j, confirm]
        cost[r] += h
        draws.append((len(pool), h, np.count_nonzero(x), np.sum(x > 0)))
    if draws:
        counts = np.asarray(draws).T
        for i, margin in enumerate((a[active], np.zeros(active.sum(), dtype=int))):
            passed = confirmation(*counts, margin, binary) <= audit.LEVEL
            choices[i, active] = np.where(passed, which[active]+1, 0)
    return choices, cost


def alpha(d, hit, delta):
    """Stark's ALPHA on ordered disagreements, shrinkage 100 toward .6.

    hit, delta axes are candidate, randomization, sample position. Skip
    agreements. Test only at the fixed cap, using peak evidence through it.
    """
    if not hit.size:
        return np.ones(hit.shape[:2][::-1])
    if np.any((delta != 0) & ~hit):
        raise ValueError("A nonzero score must be on a disagreement")
    z = (delta.astype(float)+1)*hit/2
    t = np.cumsum(hit, axis=2) - hit
    prior = np.cumsum(z, axis=2) - z
    size = d[:, None, None]
    mu = (size/2 - prior)/np.maximum(1, size-t)
    eta = np.maximum((60+prior)/(100+t), mu+.05/np.sqrt(100+t))
    eta = np.minimum(eta, 1.)
    bet = hit & (mu > 0) & (mu < 1)
    x, a, b = z[bet], eta[bet], mu[bet]
    factors = np.ones_like(z)
    factors[bet] = x*a/b + (1-x)*(1-a)/(1-b)
    peak = np.cumprod(factors, axis=2).max(2)
    p = 1 / np.maximum(1., peak)
    p[z.sum(2) > d[:, None]/2] = 0.
    if not np.isfinite(p).all():
        raise ArithmeticError("Invalid ALPHA p-value")
    return p.T
