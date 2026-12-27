"""Integrate the 0.05 fixed-budget decision for the nominations in SINGLE.md.

The unknown release counts are used only for offline integration. Given d
disagreements, the deployed decision needs h sampled labels and uses only m
decisive outcomes and k wins. Rates are unconditional fractions. Gains are
percentage points relative to the incumbent, scored on the entire release.
"""
import argparse
import math

import numpy as np
from scipy.stats import hypergeom

import audit
import extension_score as ext


ACTION = {"pooled_twitch": 3, "pooled_citation": 3, "rolling": 1, "refreshed": 3}


def minimum_wins(d, h, m, binary):
    """First k passing the one-sided test for each m, or the sentinel m+1."""
    # At floor(m/2) the test returns one. Above that point the upper tail
    # cannot increase with k. Maintain a failing lower and passing upper bound.
    low = m // 2
    high = m + 1
    while True:
        active = high - low > 1
        if not active.any():
            return high
        mid = (low[active] + high[active]) // 2
        reject = audit.pvalues(d, h, m[active], mid, binary) <= audit.LEVEL
        high[active] = np.where(reject, mid, high[active])
        low[active] = np.where(reject, low[active], mid)


def adoption(d, decisive, wins, h, binary):
    """Exact finite sum over all attainable decisive counts and winning tails."""
    if not (0 <= wins <= decisive <= d and 0 <= h <= d):
        raise ValueError("Invalid population or sample counts")
    if binary and decisive != d:
        raise ValueError("Every binary disagreement must be decisive")
    if not h or not wins:
        return 0.
    if h == d:
        return float(2 * wins > decisive)

    # M ~ HG(d, decisive, h). When each disagreement is decisive, M=h.
    m = np.arange(max(0, h - (d - decisive)), min(h, decisive) + 1, dtype=np.int64)
    mass = hypergeom.pmf(m, d, decisive, h)
    if not math.isclose(math.fsum(mass), 1., rel_tol=1e-9, abs_tol=1e-12):
        raise ArithmeticError("Decisive counts do not exhaust the sample space")
    threshold = minimum_wins(d, h, m, binary)
    # K | M=m ~ HG(decisive, wins, m). The sentinel has zero tail.
    conditional = hypergeom.sf(threshold - 1, decisive, wins, m)
    probability = math.fsum(mass * conditional)
    if not 0. <= probability <= 1. + 1e-9:
        raise ArithmeticError("Adoption probability outside [0,1]")
    if 2 * wins <= decisive and probability > audit.LEVEL + 1e-9:
        raise ArithmeticError("Nonpositive alternative exceeds the test level")
    return min(1., probability)


def score(group, target, seed, pred, y):
    """Take original input rows, even when the incumbent is refreshed."""
    incumbent = 1 if group == "refreshed" else 0
    action = ACTION[group]
    d = int(np.count_nonzero(pred[action] != pred[incumbent]))
    n = len(y)
    delta = (y[np.arange(n), pred[action]].astype(np.int8)
             - y[np.arange(n), pred[incumbent]].astype(np.int8))
    decisive = int(np.count_nonzero(delta))
    wins = int((delta > 0).sum())
    gain_count = 2 * wins - decisive
    fixed_gain = 100 * gain_count / n
    for budget in ext.BUDGETS:
        cost = min(d, budget)
        cover = adoption(d, decisive, wins, cost, group == "pooled_twitch")
        yield dict(group=group, target=target, seed=seed, budget=budget, action=action,
                   cost=cost, d=d, decisive=decisive, wins=wins, cover=cover,
                   gain=cover * fixed_gain, fixed_gain=fixed_gain,
                   false=cover if gain_count <= 0 else 0.,
                   harm=cover if 100 * gain_count < -n else 0.,
                   improve=cover if 100 * gain_count > n else 0., n=n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=ACTION)
    group = parser.parse_args().group
    files = "rolling" if group == "refreshed" else group
    rows = []
    for target, seed, path in ext.inventory(files):
        pred, y = ext.load_inputs(files, target, path)
        rows.extend(score(group, target, seed, pred, y))
        print(group, target, seed, len(rows), flush=True)
    out = ext.ROOT / "single"
    out.mkdir(exist_ok=True, parents=True)
    audit.write_csv(out / f"{group}.csv", rows)


if __name__ == "__main__":
    main()
