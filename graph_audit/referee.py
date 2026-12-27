"""Referee-stage policy comparisons at 64 labels. See REFEREE.md."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

import audit
import confirmation
import extension_score as ext
from single import adoption

ROOT = Path("review")
GROUPS = (*ext.TARGETS, "refreshed", "history", "elliptic", "carried")
N = (30, 15, 25, 25, 20, 75, 75)


def menus(group):
    if group not in GROUPS:
        raise ValueError(group)
    for seed in audit.SEEDS:
        prior = None
        if group in ("elliptic", "carried"):
            data = [(str(t), ROOT / "elliptic" / f"{t}_{seed}.npz") for t in range(34, 50)]
            family = "elliptic"
        else:
            family = group if group in ext.TARGETS else "rolling"
            data = [(t, path) for t, s, path in ext.inventory(family) if s == seed]
        for target, path in data:
            base = prior if group in ("history", "carried") else int(group == "refreshed")
            if family == "elliptic":
                digests = json.loads((path.parent / "manifest.json").read_text())["output_sha256"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != digests[path.name]:
                    raise ValueError(f"Digest mismatch for {path}")
                with np.load(path, allow_pickle=False) as f:
                    pred, y = f["pred"], f["y"]
                if any(a.dtype.kind not in "iu" for a in (pred, y)):
                    raise TypeError(f"Expected integer arrays in {path}")
                if (pred.shape != (6, len(y)) or y.shape != (len(y), 2) or not len(y)
                        or not np.isin(pred, [0, 1]).all() or not np.isin(y, [0, 1]).all()
                        or not (y.sum(1) == 1).all()):
                    raise ValueError(path)
                pred, y = pred.astype(np.int32), y.astype(np.int8)
            else:
                pred, y = ext.load_inputs(family, target, path)
            if base is not None and target != "34":
                order = [base] + [j for j in range(6) if j != base]
                yield family, target, seed, pred[order], y, order, prior
            if family in ("rolling", "elliptic"):
                prior = int(y[np.arange(len(y)), pred].sum(1).argmax())


def rng_for(name):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))


def decisions(diff, delta, shared, binary, rng):
    hit = diff[:, shared]
    x = delta[:, shared]
    d = diff.sum(1)
    h = hit.sum(2).T
    m = np.count_nonzero(x, axis=2).T
    k = (x > 0).sum(2).T
    net = 2*k-m
    estimate = net*d/np.maximum(h, 1)
    full = audit.pvalues(d, h, m, k, binary)
    loose = audit.pvalues(d, m, m, k, binary)
    coin = np.where(net > 0, binom.sf(k-1, m, .5), 1.)
    if (full > loose+1e-10).any() or (loose > coin+1e-10).any():
        raise ArithmeticError("Tail ordering")
    candidates = {"union": full, "loose": loose, "binomial": coin,
                  "alpha": confirmation.alpha(d, hit, x)}
    chosen = {name: ext.choose(estimate, audit.holm(p)) for name, p in candidates.items()}
    chosen["empirical"] = ext.choose(net, net > 0)
    cost = {key: shared.shape[1] for key in chosen}
    (chosen["pilot"], chosen["zero"]), labels = confirmation.pilot(
        diff, delta, shared[:, :16], binary, rng)
    cost.update(pilot=labels, zero=labels)
    return chosen, cost, np.c_[np.zeros(len(shared), dtype=int), net], full, loose


def summarize(meta, name, gain, cost, prob, recall, ref=None, picks=None, residual=None):
    value = prob @ gain
    info = dict(**meta, method=name, cost=np.mean(cost), gain=value, accuracy=meta["base"]+value,
                cover=1-prob[0], np=prob[1:] @ (gain[1:] <= 0), harm=prob @ (gain < -1),
                recall=None if recall is None else prob @ recall,
                compromise=None if recall is None else prob @ ((gain > 0) & (recall < recall[0])),
                **{f"prob{j}": prob[j] for j in range(6)})
    if picks is not None:
        info.update(mcse=ext.mcse(gain[picks]), pair_se=ext.mcse(gain[ref]-gain[picks]),
                    changes=np.sum(picks != ref),
                    residual_np=np.sum((residual <= 0) & (picks > 0)) if residual is not None else None,
                    residual_loss=np.sum(residual < 0) if residual is not None else None)
    return info


def evaluate(group):
    rows, counts, rates, graphs, patterns = [], [], [], [], []
    for family, target, seed, pred, y, order, prior in menus(group):
        n = len(y)
        binary = y.shape[1] == 2
        diff = pred[1:] != pred[:1]
        ids = np.flatnonzero(diff.any(0))
        key = dict(group=group, target=target, seed=seed)
        rng = rng_for(f"{family}|{target}_{seed}|extension|1227")
        shared = audit.orders(rng, ids, audit.REPS, 1024)[:, :64]
        correct = y[np.arange(n), pred]
        delta = correct[1:] - correct[:1]
        chosen, cost, sample, full, loose = decisions(
            diff, delta, shared, binary, rng_for(f"pilot|{group}|{target}|{seed}"))
        # Only scoring and exact offline integration below this point.
        total = correct.sum(1)
        net = total-total[0]
        gain = 100*net/n
        recall, pos = None, None
        if family == "elliptic":
            pos = y[:, 1].sum()
            if pos:
                recall = 100*correct[:, y[:, 1] == 1].mean(1)
        meta = dict(**key, n=n, positives=pos, incumbent=order[0], prior=prior,
                    best=order[int(total.argmax())], oracle=gain.max(), u=len(ids),
                    base=100*total[0]/n)
        ref = chosen["union"]
        for method, picks in chosen.items():
            residual = None
            if method not in ("pilot", "zero"):
                residual = net[picks]-sample[np.arange(audit.REPS), picks]
            rows.append(summarize(meta, method, gain, cost[method],
                                  np.bincount(picks, minlength=6)/audit.REPS, recall,
                                  ref, picks, residual))
        counts.append(dict(**key, tie_changes=np.count_nonzero(ref != chosen["loose"]),
                           tie_tails=np.count_nonzero(full < loose-1e-12),
                           corrected_picks=np.count_nonzero(chosen["pilot"] != chosen["zero"]),
                           tested=full.size, draws=len(ref), census=int(len(ids) <= 64)))
        unit = np.eye(6)
        probs = [unit[0]]
        costs = [0]
        for j in range(6):
            rows.append(summarize(meta, f"fixed{order[j]}", gain, 0, unit[j], recall))
            if not j:
                continue
            d = int(diff[j-1].sum())
            m = int(np.count_nonzero(delta[j-1]))
            k = int(np.sum(delta[j-1] > 0))
            h = min(64, d)
            rate = adoption(d, m, k, h, binary)
            rates.append(dict(**key, row=order[j], d=d, decisive=m, wins=k, cost=h,
                              cover=rate, gain=rate*gain[j]))
            probs.append(unit[0]*(1-rate)+unit[j]*rate)
            costs.append(h)
        rows.append(summarize(meta, "random", gain, costs[1:], np.mean(probs[1:], 0), recall))
        if prior is not None:
            i = order.index(prior)
            rows.append(summarize(meta, "prior", gain, 0, unit[i], recall))
            rows.append(summarize(meta, "tested_prior", gain, costs[i], probs[i], recall))
        if group == "elliptic":
            for j in (0, 2):
                # A matched graph update over its local counterpart.
                dx = correct[j] - correct[j+1]
                d = np.count_nonzero(dx)
                k = int(np.sum(dx > 0))
                power = adoption(d, d, k, min(64, d), True)
                graphs.append(dict(**key, weighted=j//2, n=n, d=d, wins=k, frac=d/n,
                                   gain=100*dx.sum()/n, cover=power, tested=100*dx.sum()/n*power))
        code = np.where(diff, 2+delta, 0)
        cells, mult = np.unique(code.T, axis=0, return_counts=True)
        for cell, freq in zip(cells, mult, strict=True):
            patterns.append(dict(**key, pattern="x"+"".join(map(str, cell)), count=freq))
    if len(counts) != N[GROUPS.index(group)]:
        raise ValueError("Incomplete menus")
    for label, data in (("scores", rows), ("counts", counts), ("single", rates),
                        ("graphs", graphs), ("histogram", patterns)):
        if data:
            out = ROOT / label
            out.mkdir(exist_ok=True, parents=True)
            pd.DataFrame(data).to_csv(out/f"{group}.csv", index=False, float_format="%.14g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    for name in parser.parse_args().groups:
        evaluate(name)
        print("Completed", name, flush=True)
