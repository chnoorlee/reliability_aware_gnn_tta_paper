"""Offline release decisions for pooled and yearly graph transfers. See EXT_METRICS.md."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom

import audit
from sensitivity import SIZES


ROOT = Path("extension")
TARGETS = {
    "pooled_twitch": audit.GROUPS["twitch"],
    "pooled_citation": audit.GROUPS["citation"],
    "rolling": tuple(str(y) for y in range(2016, 2021)),
}
CLASSES = {"pooled_twitch": 2, "pooled_citation": 5, "rolling": 40}
BUDGETS = (16, 32, 64, 128, 256, 512, 1024)
BASE = 6


def inventory(group):
    folder = ROOT / "pred" / group
    expected = [(target, seed, folder / f"{target}_{seed}.npz")
                for target in TARGETS[group] for seed in audit.SEEDS]
    actual = set(folder.glob("*.npz"))
    wanted = {path for _, _, path in expected}
    if actual != wanted:
        raise ValueError(f"Unexpected inventory for {group}: {actual ^ wanted}")
    return expected


def load_inputs(group, target, path):
    dataset = group.removeprefix("pooled_")
    root = ROOT / "year_labels" if group == "rolling" else Path("prepared") / dataset
    with np.load(root / f"{target}_y.npz", allow_pickle=False) as f:
        y = f["y"]
    with np.load(path, allow_pickle=False) as f:
        pred = f["pred"]
    if (y.ndim != 2 or len(y) == 0 or y.shape[1] != CLASSES[group]
            or not np.isin(y, [0, 1]).all() or not y.any(axis=1).all()
            or (group != "pooled_citation" and not (y.sum(1) == 1).all())
            or (group != "rolling" and len(y) != SIZES[dataset][target])):
        raise ValueError(f"Invalid labels for {path}")
    if (pred.shape != (BASE, len(y)) or pred.dtype.kind not in "iu"
            or pred.min() < 0 or pred.max() >= y.shape[1]):
        raise ValueError(f"Invalid predictions in {path}")
    return pred.astype(np.int32), y.astype(np.int8)


def choose(score, eligible):
    """Original column order breaks ties; action zero is the incumbent."""
    return np.where(eligible.any(1), np.where(eligible, score, -np.inf).argmax(1) + 1, 0)


def prefixes(pred, y, ids, shared):
    """Accumulate only the new prefix block, with one sample per row."""
    different = pred[1:] != pred[:1]
    d = different.sum(axis=1, dtype=np.int64)
    h = np.zeros((len(ids), len(d)), dtype=np.int64)
    k, m = np.zeros_like(h), np.zeros_like(h)
    votes = np.zeros((len(ids), y.shape[1]), dtype=np.int64)
    start = 0
    base = slice(0, BASE - 1)
    for b in BUDGETS:
        stop = min(b, ids.shape[1])
        if stop > start:
            sample = ids[:, start:stop]
            h += different[:, sample].sum(axis=2).T
            correct = y[sample, pred[:, sample]]
            delta = correct[1:] - correct[:1]
            k += (delta > 0).sum(axis=2).T
            m += np.count_nonzero(delta, axis=2).T
            if not shared:
                votes += y[sample].sum(1)
            start = stop
        p = audit.pvalues(d, h, m, k, y.shape[1] == 2)
        net = 2 * k - m
        estimate = net * d / np.maximum(h, 1)
        selected = choose(estimate[:, base], audit.holm(p[:, base]))
        empirical = choose(net[:, base], net[:, base] > 0)
        if shared:
            tail = np.where(2 * k > m, binom.sf(k - 1, m, .5), 1.)
            if not np.isfinite(tail).all() or (p > tail + 1e-10).any():
                raise ValueError("Unexpected ordering of finite and binomial tails")
            actions = dict(union=selected, binomial=choose(estimate, audit.holm(tail)),
                           emp_union=empirical, naive=choose(estimate, estimate > 0))
        else:
            actions = dict(uniform=selected, emp_all=empirical, plurality=BASE + votes.argmax(1))
            if len(pred) > BASE:
                actions["expanded"] = choose(estimate, audit.holm(p))
        yield b, stop, actions


def mcse(values):
    return values.std(ddof=1) / math.sqrt(len(values)) if len(values) > 1 else 0.


def outcome(meta, delta, method, budget, cost, index, reference=None):
    value = delta[index]
    gain = 100 * value / meta["n"]
    replace = index != 0
    false = replace & (value <= 0)
    harm = 100 * value < -meta["n"]
    improve = 100 * value > meta["n"]
    counts = np.bincount(index, minlength=len(delta))
    pair = None if reference is None else 100 * (delta[reference] - value) / meta["n"]
    return dict(**meta, method=method, budget=budget, cost=cost, gain=gain.mean(),
                accuracy=meta["source_acc"] + gain.mean(), mcse=mcse(gain),
                cover=replace.mean(), false=false.mean(), harm=harm.mean(), improve=improve.mean(),
                draws=len(index), replaced=replace.sum(), nonpositive=false.sum(),
                harmed=harm.sum(), improved=improve.sum(),
                **{f"pick_{j}": counts[j] for j in range(BASE)},
                pick_constant=counts[BASE:].sum(),
                union_diff=None if pair is None else pair.mean(),
                union_diff_mcse=None if pair is None else mcse(pair))


def score(group, target, seed, pred, y):
    n, classes = y.shape
    different = pred[1:] != pred[:1]
    union = np.flatnonzero(different.any(0))
    salt = f"{group}|{target}_{seed}|extension|1227".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(salt).digest()[:8], "little"))
    shared = audit.orders(rng, union, audit.REPS, max(BUDGETS))
    uniform = audit.orders(rng, np.arange(n), audit.REPS, max(BUDGETS))
    all_menu = pred
    if group != "rolling":
        constants = np.broadcast_to(np.arange(classes, dtype=np.int32)[:, None], (classes, n))
        all_menu = np.vstack((pred, constants))
    # Full-release counts are available only to evaluation, never to prefixes().
    totals = y[np.arange(n), pred].sum(1, dtype=np.int64)
    constant = y.sum(0, dtype=np.int64)
    delta = np.r_[totals, constant] - totals[0]
    oracle = totals.argmax()
    meta = dict(group=group, panel=f"{target}_{seed}", target=target, seed=seed, n=n,
                source_acc=100 * totals[0] / n, best_constant=100 * constant.max() / n,
                oracle=100 * delta[oracle] / n, union_fraction=len(union) / n,
                reuse=different.sum() / max(1, len(union)))
    for j in range(BASE):
        yield outcome(meta, delta, f"fixed_{j}" if j else "source", 0, 0, np.array([j]))
    yield outcome(meta, delta, "oracle", 0, 0, np.array([oracle]))
    for left, right in zip(prefixes(pred, y, shared, True), prefixes(all_menu, y, uniform, False),
                           strict=True):
        b, _, actions = left
        if b != right[0]:
            raise ValueError("Mismatched prefixes")
        for _, cost, decisions in (left, right):
            for method, index in decisions.items():
                yield outcome(meta, delta, method, b, cost, index, actions["union"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=TARGETS)
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--refresh", action="store_true", help="Swap annual incumbent and refresh")
    args = parser.parse_args()
    if args.refresh and args.group != "rolling":
        parser.error("Only rolling supports a refreshed incumbent")
    output_group = "refreshed" if args.refresh else args.group
    items = inventory(args.group)
    if not 0 <= args.part < args.workers <= len(items):
        parser.error("Require 0 <= part < workers <= menu count")
    dest = ROOT / "scores" / output_group
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for target, seed, path in items[args.part::args.workers]:
        pred, y = load_inputs(args.group, target, path)
        if args.refresh:
            pred = pred[[1, 0, 2, 3, 4, 5]]
        for row in score(args.group, target, seed, pred, y):
            row["group"] = output_group
            rows.append(row)
        print(args.group, path.stem, len(y), len(rows), flush=True)
    audit.write_csv(dest / f"{args.part}.csv", rows)


if __name__ == "__main__":
    main()
