"""Sensitivity to census sampling and pilot size. Supplement to REFEREE.md.

Added after seeing pilot results on earlier pooled and annual menus. For
Elliptic compare smaller caps (one quarter for the pilot) and uniform draws.
Keep 16+48 as the primary comparison even if another split performs better.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binom

import audit
import confirmation
from extension_score import choose, mcse
from referee import GROUPS, ROOT, menus, rng_for


def evaluate(group):
    rows = []
    for family, target, seed, pred, y, order, _ in menus(group):
        diff = pred[1:] != pred[:1]
        n = len(y)
        d = diff.sum(1)
        ids = np.flatnonzero(diff.any(0))
        rng = rng_for(f"{family}|{target}_{seed}|extension|1227")
        shared = audit.orders(rng, ids, audit.REPS, 1024)
        binary = y.shape[1] == 2
        correct = y[np.arange(n), pred]
        delta = correct[1:]-correct[:1]
        net = np.r_[0, delta.sum(1)]
        if family == "elliptic":
            uniform = audit.orders(rng, np.arange(n), audit.REPS, 64)
        for cap in ((8, 16, 32, 64) if family == "elliptic" else (64,)):
            picks, costs = {}, {}
            samples = {"union": shared[:, :cap]}
            if family == "elliptic":
                samples["uniform"] = uniform[:, :cap]
            for name, sample in samples.items():
                h = diff[:, sample].sum(2).T
                x = delta[:, sample]
                m = np.count_nonzero(x, axis=2).T
                k = (x > 0).sum(2).T
                estimate = d*(2*k-m)/np.maximum(1, h)
                p = audit.pvalues(d, h, m, k, binary)
                picks[name] = choose(estimate, audit.holm(p))
                costs[name] = sample.shape[1]
                if name == "union":
                    tail = np.where(2*k > m, binom.sf(k-1, m, .5), 1.)
                    picks["binomial"] = choose(estimate, audit.holm(tail))
                    costs["binomial"] = sample.shape[1]
            for width in ((8, 16, 32) if cap == 64 else (cap//4,)):
                label = f"pilot{width}"
                salt = f"pilot|{group}|{target}|{seed}"
                if cap != 64 or width != 16:
                    salt += f"|{cap}|{width}"
                (picks[label], _), costs[label] = confirmation.pilot(
                    diff, delta, shared[:, :width], binary, rng_for(salt), cap-width)
            for method, action in picks.items():
                gain = 100*net[action]/n
                rows.append(dict(group=group, target=target, seed=seed, incumbent=order[0],
                                 n=n, u=len(ids), budget=cap, method=method,
                                 cost=np.mean(costs[method]), gain=gain.mean(), mcse=mcse(gain),
                                 pair_se=mcse(gain-100*net[picks["union"]]/n),
                                 cover=np.mean(action != 0),
                                 np=np.mean((action != 0) & (net[action] <= 0)),
                                 changes=np.sum(action != picks["union"])))
    dest = ROOT / "caps"
    dest.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(dest / f"{group}.csv", index=False, float_format="%.14g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    for name in parser.parse_args().groups:
        evaluate(name)
        print("Completed", name, flush=True)
