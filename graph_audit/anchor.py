"""Post hoc change of incumbent at 64 labels. See ANCHOR.md."""
import csv
import gzip
import hashlib
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import audit


GROUPS = ("twitch", "citation")
METHODS = ("union", "uniform")
FIELDS = ("accuracy", "oracle", "gain", "cover", "false", "harm", "cost")


def evaluate(task):
    group, path, ref = task
    target = path.stem.split("_")[1]
    with np.load(Path("prepared") / group / (target + "_y.npz")) as f:
        y = f["y"]
    with np.load(path) as f:
        pred = f["logits"].argmax(axis=2)[[1, 0, 2, 3, 4, 5]]
    n = len(y)
    correct = y[np.arange(n), pred].astype(np.int64).sum(axis=1)
    delta = correct - correct[0]
    accuracy = 100 * correct[0] / n
    oracle = 100 * delta.max() / n
    if (abs(accuracy - float(ref["source_acc"]) - float(ref["g_stats"])) > 1e-10
            or abs(oracle + float(ref["g_stats"]) - float(ref["best"])) > 1e-10):
        raise ValueError(f"Inconsistent incumbent or oracle in {path}")
    stream = hashlib.sha256(f"{group}|{path.stem}|stats-base|1227".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(stream[:8], "little"))
    rows = []
    for _, method, choice, details in audit.replay(pred, y, rng, (64,)):
        if method not in METHODS:
            continue
        gains = delta[choice]
        pp = 100 * gains / n
        rows.append(dict(group=group, panel=path.stem, method=method, accuracy=accuracy,
                         beats_constant=int(correct[0] > y.sum(axis=0).max()), oracle=oracle,
                         gain=pp.mean(), mcse=pp.std(ddof=1)/math.sqrt(audit.REPS),
                         cover=(choice != 0).mean(), false=((choice != 0) & (gains <= 0)).mean(),
                         harm=(100*gains < -n).mean(), cost=details["cost"]))
        if len(rows) == len(METHODS):
            break
    if tuple(r["method"] for r in rows) != METHODS:
        raise ValueError("Unexpected replay order")
    return rows


def main():
    with gzip.open("report/panels.csv.gz", "rt", newline="") as f:
        records = [r for r in csv.DictReader(f) if r["group"] in GROUPS]
    refs = {(r["group"], r["panel"]): r for r in records}
    tasks = [(g, p, refs[g, p.stem]) for g in GROUPS for p in audit.inventory(g)]
    if len(tasks) != len(refs) or len(refs) != len(records):
        raise ValueError("Inconsistent fresh panels")
    with Pool(4) as pool:
        results = [r for pair in pool.map(evaluate, tasks, chunksize=4) for r in pair]
    summary = []
    for g in GROUPS:
        for method in METHODS:
            subset = [r for r in results if r["group"] == g and r["method"] == method]
            n = len(subset)
            summary.append(dict(group=g, method=method, menus=n,
                                beats_constant=sum(r["beats_constant"] for r in subset),
                                **{k: math.fsum(r[k] for r in subset)/n for k in FIELDS},
                                mcse=math.sqrt(math.fsum(r["mcse"]**2 for r in subset))/n))
    out = Path("anchor")
    out.mkdir()
    audit.write_csv(out / "menus.csv", results)
    audit.write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
