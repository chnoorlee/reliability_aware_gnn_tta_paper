"""Fixed-noise adaptation of Model Selector. Protocol and deviations in ACTIVE.md."""
import argparse
import hashlib

import numpy as np
import pandas as pd

from audit import REPS, SEEDS
from extension_report import GROUPS, KEY, check, equal, validate
from extension_score import ROOT, TARGETS, inventory, load_inputs

OUT = ROOT / "active"
EPS = (.40, .30, .45)
BUDGET = 64


def partitions(pred):
    """One row per equality pattern, one column per observed agreement mask."""
    bits = (1 << np.arange(6)).astype(np.uint8)
    masks = (pred.T[:, :, None] == pred.T[:, None, :]) @ bits
    keys, inv, sizes = np.unique(masks, axis=0, return_inverse=True, return_counts=True)
    used, cols = np.unique(keys, return_inverse=True)
    changes = ((used[:, None] & bits) > 0).astype(float)
    weights = np.zeros((len(used), len(keys)))
    np.add.at(weights, (cols.reshape(-1), np.repeat(np.arange(len(keys)), 6)), 1/6)
    return changes, weights, inv.ravel(), sizes


def entropy(scores, changes, weights, log_odds):
    logits = (scores[:, None, :] + changes[None, :, :]) * log_odds
    logits -= logits.max(axis=2, keepdims=True)
    prob = np.exp(logits)
    z = prob.sum(axis=2)
    ent = np.log(z) - (prob*logits).sum(axis=2)/z
    return ent @ weights


def acquire(parts, correct, eps, rng, reps=REPS, budget=BUDGET):
    changes, weights, inv, sizes = parts
    n = len(inv)
    check(0 < budget <= n, "Insufficient pool")
    odds = np.log((1-eps)/eps)
    row = np.arange(reps)
    offsets = sizes.cumsum()-sizes
    left = np.tile(sizes, (reps, 1))
    pool = np.tile(np.argsort(inv, kind="stable").astype(np.int32), (reps, 1))
    scores = np.zeros((reps, 6), dtype=np.int32)
    queries = np.empty((reps, budget), dtype=np.int32)
    for i in range(budget):
        value = entropy(scores, changes, weights, odds)
        value[left == 0] = np.inf
        ties = value <= value.min(axis=1, keepdims=True) + 1e-12
        ends = np.cumsum(ties*left, axis=1)
        rank = rng.integers(ends[:, -1])
        group = (ends > rank[:, None]).argmax(axis=1)
        last = offsets[group] + left[row, group] - 1
        index = last - (ends[row, group] - rank - 1)
        ids = pool[row, index]
        queries[:, i] = ids
        scores += correct[:, ids].T
        pool[row, index] = pool[row, last]
        left[row, group] -= 1
    check(np.diff(np.sort(queries, axis=1), axis=1) > 0, "Repeated node")
    equal(scores, correct[:, queries].sum(axis=2).T, "Queried accuracy")
    return scores, queries


def simulate(group, target, seed, path):
    pred, y = load_inputs(group, target, path)
    correct = y[np.arange(len(y)), pred]
    totals = correct.sum(axis=1, dtype=np.int64)
    parts = partitions(pred)
    for eps in EPS:
        key = f"active|{group}|{target}|{seed}|{eps}"
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
        scores, _ = acquire(parts, correct, eps, rng)
        for name in ([group, "refreshed"] if group == "rolling" else [group]):
            order = [1, 0, 2, 3, 4, 5] if name == "refreshed" else list(range(6))
            pick = scores[:, order].argmax(1)
            change = totals[order][pick] - totals[order[0]]
            gain = 100*change / len(y)
            yield dict(group=name, target=target, seed=seed, eps=eps, n=len(y), cost=BUDGET,
                       gain=gain.mean(), mcse=gain.std(ddof=1)/np.sqrt(REPS),
                       cover=(pick > 0).mean(), false=((pick > 0) & (change <= 0)).mean(),
                       harm=(100*change < -len(y)).mean(),
                       **{f"pick_{i}": (pick == i).sum() for i in range(6)})


def report():
    data = pd.concat([pd.read_csv(p, dtype={"target": str})
                      for p in sorted((OUT/"parts").glob("*.csv"))], ignore_index=True)
    keys = KEY + ["eps"]
    data = data.sort_values(keys)
    expected = {(g, t, seed, e) for g, targets in GROUPS.items()
                for t in targets for seed in SEEDS for e in EPS}
    check(len(data) == len(expected) and set(data[keys].itertuples(index=False, name=None)) == expected,
          "Active inventory")
    raw = validate()
    fixed = raw[raw.budget == 0].pivot(index=KEY, columns="method", values="gain")
    fixed = fixed[["source", *(f"fixed_{i}" for i in range(1, 6))]]
    idx = pd.MultiIndex.from_frame(data[KEY])
    equal(data.n, raw[raw.method == "source"].set_index(KEY).n.reindex(idx), "Size")
    gains = fixed.reindex(idx).to_numpy()
    counts = data[[f"pick_{i}" for i in range(6)]].to_numpy()
    check((counts >= 0) & (counts % 1 == 0), "Selection counts")
    equal(counts.sum(1), REPS, "Draw count")
    equal(data.cost, BUDGET, "Query count")
    net = np.rint(gains * data.n.to_numpy()[:, None]/100)
    equal(data.gain, (counts*gains).sum(1)/REPS, "Gain")
    equal(data.mcse, np.sqrt((counts*(gains-data.gain.to_numpy()[:, None])**2).sum(1)
                             /(REPS*(REPS-1))), "MCSE")
    equal(data.cover, 1-counts[:, 0]/REPS, "Coverage")
    equal(data["false"], (counts[:, 1:]*(net[:, 1:] <= 0)).sum(1)/REPS, "NP")
    equal(data.harm, (counts*(100*net < -data.n.to_numpy()[:, None])).sum(1)/REPS, "Harm")
    for name, group in [("summary", ["group", "eps"]), ("by_target", ["group", "target", "eps"])]:
        by = data.groupby(group)
        avg = by[["gain", "cover", "false", "harm"]].mean()
        avg["menus"] = by.size()
        avg["mcse"] = by.mcse.agg(lambda x: np.linalg.norm(x)/len(x))
        avg.to_csv(OUT/f"{name}.csv", float_format="%.12g")
    print("Checked", len(data), "active comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", action="store_true")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.report:
        report()
    else:
        tasks = [(g, *t) for g in TARGETS for t in inventory(g)]
        if not 0 <= args.part < args.workers <= len(tasks):
            p.error("Worker range")
        (OUT/"parts").mkdir(exist_ok=True, parents=True)
        rows = []
        for task in tasks[args.part::args.workers]:
            rows.extend(simulate(*task))
            print(*task[:3], flush=True)
        pd.DataFrame(rows).to_csv(OUT/"parts"/f"{args.part}.csv", index=False, mode="x")
