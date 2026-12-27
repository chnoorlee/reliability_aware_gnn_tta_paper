"""Post hoc finite-budget constant actions on the fresh collections."""
import csv
import gzip
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

import audit
import sensitivity

BUDGET = 64
METHODS = ("plurality", "expanded", "five")
FIELDS = ("accuracy", "gain", "cover", "false", "harm", "constant_action")


def choices(pred, y, ids):
    """Use only the sampled labels, plus frozen predictions on all nodes."""
    changed = pred[1:] != pred[:1]
    sizes = changed.sum(1)
    hits = changed[:, ids].sum(2).T
    correct = y[ids, pred[:, ids]].astype(np.int8)
    diff = correct[1:] - correct[:1]
    wins = (diff > 0).sum(2).T
    decisive = (diff != 0).sum(2).T
    p = audit.pvalues(sizes, hits, decisive, wins, y.shape[1] == 2)
    passed = audit.holm(p)
    score = sizes * (2 * wins - decisive) / np.maximum(hits, 1)
    return np.where(passed.any(1), np.where(passed, score, -np.inf).argmax(1) + 1, 0)


def evaluate(group, path, ref, best_hits):
    target = path.stem.split("_")[1]
    with np.load(Path("prepared") / group / (target + "_y.npz")) as data:
        y = data["y"]
    n, classes = y.shape
    with np.load(path) as data:
        z = data["logits"]
    if z.shape != (len(audit.FRESH), n, classes) or not np.isfinite(z).all():
        raise ValueError(path)
    base = z.argmax(2)
    offset = len(base)
    constants = np.broadcast_to(np.arange(classes)[:, None], (classes, n))
    pred = np.vstack([base, constants])
    if not (pred[1:] != pred[:1]).any(0).all():
        raise ValueError("Expanded union misses nodes")
    seed = hashlib.sha256(f"{group}|{path.stem}|constant|1227".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    ids = audit.orders(rng, np.arange(n), audit.REPS, BUDGET)
    if ids.shape != (audit.REPS, BUDGET) or (np.diff(np.sort(ids, axis=1)) == 0).any():
        raise ValueError("Sample size or duplicates")
    actions = (offset + y[ids].sum(1).argmax(1), choices(pred, y, ids), choices(base, y, ids))
    # Verify independently against the production shared-draw implementation.
    replay_rng = np.random.default_rng(int.from_bytes(seed, "little"))
    _, _, check, _ = next(audit.replay(pred, y, replay_rng, (BUDGET,), reduced=True))
    if not np.array_equal(actions[1], check):
        raise ValueError("Inconsistent shared decisions")
    totals = y[np.arange(n), pred].sum(1, dtype=np.int64)
    if (abs(100 * totals[0] / n - float(ref["source_acc"])) > 1e-10
            or totals[offset:].max() != best_hits):
        raise ValueError("Inconsistent reference data")
    exact = None
    if classes == 2:
        prob_first = hypergeom.sf(BUDGET // 2 - 1, n, totals[offset], BUDGET)
        exact = 100 * (prob_first * totals[offset] + (1 - prob_first) * totals[offset+1]) / n
    for method, idx in zip(METHODS, actions, strict=True):
        counts = totals[idx]
        gain = counts - totals[0]
        pp = 100 * gain / n
        yield dict(group=group, panel=path.stem, method=method, accuracy=100 * counts.mean() / n,
                   gain=pp.mean(), mcse=pp.std(ddof=1) / math.sqrt(audit.REPS),
                   cover=(idx != 0).mean(), false=((idx != 0) & (gain <= 0)).mean(),
                   harm=(100 * gain < -n).mean(), constant_action=(idx >= offset).mean(),
                   exact_accuracy=exact if method == "plurality" else None)


def main():
    best = sensitivity.target_counts(None)
    with gzip.open("report/panels.csv.gz", "rt", newline="") as stream:
        refs = [r for r in csv.DictReader(stream) if r["group"] in sensitivity.SIZES]
    index = {(r["group"], r["panel"]): r for r in refs}
    rows, summary = [], []
    for group in sensitivity.SIZES:
        paths = audit.inventory(group)
        for path in paths:
            rows.extend(evaluate(group, path, index[group, path.stem], best[group, path.stem.split("_")[1]]))
        for method in METHODS:
            subset = [r for r in rows if r["group"] == group and r["method"] == method]
            n = len(paths)
            if len(subset) != n:
                raise ValueError("Incomplete policy results")
            item = dict(group=group, method=method, menus=n,
                        **{k: math.fsum(r[k] for r in subset)/n for k in FIELDS},
                        mcse=math.sqrt(math.fsum(r["mcse"]**2 for r in subset))/n,
                        exact_accuracy=None)
            if group == "twitch" and method == "plurality":
                item["exact_accuracy"] = math.fsum(r["exact_accuracy"] for r in subset)/n
                if abs(item["accuracy"] - item["exact_accuracy"]) > 6 * item["mcse"] + 1e-10:
                    raise ValueError("Check binary sample-based accuracy")
            summary.append(item)
    if len(index) != len(refs) or len(rows) != len(index) * len(METHODS):
        raise ValueError("Unexpected menu count")
    dest = Path("constant")
    dest.mkdir()
    audit.write_csv(dest / "menus.csv", rows)
    audit.write_csv(dest / "summary.csv", summary)


if __name__ == "__main__":
    main()
