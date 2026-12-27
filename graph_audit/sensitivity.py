"""Post hoc source strength at budget 64. No policy or menu is changed.

Run beside report/ with prepared/ or --counts FILE. Accuracies and rates are
fractions. Gains, the hindsight oracle and the Union gain MCSE are in pp.
"""
import argparse
import csv
import gzip
import math
from itertools import product
from pathlib import Path


SIZES = {
    "twitch": {"DE": 9498, "ENGB": 7126, "ES": 4648, "FR": 6549, "PTBR": 1912, "RU": 4385},
    "citation": {"ACMv9": 9360, "Citationv1": 8935, "DBLPv7": 5484},
}
TARGETS = {(g, t): n for g, sizes in SIZES.items() for t, n in sizes.items()}
CLASSES = {"twitch": 2, "citation": 5}
METHODS = ("union", "uniform")


def check(ok, context):
    if not ok:
        raise ValueError(context)


def target_counts(path):
    if path:
        counts = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                g = row["group"]
                key = (g, row["target"])
                n, hits = int(row["n"]), int(row["best_constant_hits"])
                check(key not in counts and TARGETS.get(key) == n
                      and n <= hits * CLASSES[g] and hits <= n, key)
                counts[key] = hits
        check(counts.keys() == TARGETS.keys(), "Incomplete destination counts")
        return counts

    import numpy as np

    counts = {}
    for (g, t), n in TARGETS.items():
        with np.load(Path("prepared") / g / f"{t}_y.npz", allow_pickle=False) as data:
            y = data["y"]
        check(y.shape == (n, CLASSES[g]) and np.isin(y, (0, 1)).all()
              and y.any(1).all() and (g != "twitch" or (y.sum(1) == 1).all()), (g, t))
        # Count membership for each possible constant answer, including multi-label rows.
        counts[g, t] = int(y.sum(0).max())
    return counts


def report_rows(name):
    with gzip.open(Path("report") / (name + ".csv.gz"), "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            g = r["group"]
            if g == "temporal":
                continue
            key = (g, r["panel"])
            check(g in SIZES and r["panel"] == "_".join(
                r[k] for k in ("origin", "target", "model", "seed")), key)
            yield key, r


def join(counts):
    expected = {(g, f"{o}_{t}_{model}_{seed}") for g, sizes in SIZES.items()
                for o, t, model, seed in product(sizes, sizes, ("gcn", "sage"), (11, 17, 23, 31, 47))
                if o != t}
    panels = {}
    for key, r in report_rows("panels"):
        target = (r["group"], r["target"])
        n, acc, best = int(r["n"]), float(r["source_acc"]), float(r["best"])
        check(key in expected and key not in panels and n == TARGETS[target], key)
        hits = round(acc * n / 100)
        check(0 <= hits <= n and abs(acc - 100 * hits / n) < 1e-10
              and 0 <= best <= 100 - acc + 1e-10, key)
        panels[key] = dict(above=hits > counts[target], source_accuracy=hits / n,
                           constant_accuracy=counts[target] / n, oracle=best)
    check(panels.keys() == expected, "Incomplete panel inventory")

    seen = set()
    for key, r in report_rows("by_panel"):
        method = r["method"]
        if method not in METHODS or int(r["budget"]) != 64:
            continue
        check(key in panels and (key, method) not in seen and int(r["panels"]) == 1, key)
        seen.add((key, method))
        p = panels[key]
        gain = float(r["gain"])
        check(abs(float(r["oracle"]) - p["oracle"]) < 1e-10
              and -100 * p["source_accuracy"] - 1e-10 <= gain <= p["oracle"] + 1e-10, key)
        if method == "uniform":
            p["all_nodes_gain"] = gain
        else:
            cover, false, harm, se = (float(r[k]) for k in ("cover", "false", "harm", "mcse"))
            check(0 <= harm <= false <= cover <= 1 and 0 <= se <= 100, key)
            p.update(union_cover=cover, union_false=false, union_harm=harm,
                     union_gain=gain, union_mcse=se)
    check(seen == set(product(expected, METHODS)), "Incomplete budget-64 method join")
    return panels


def summarize(panels):
    for group in SIZES:
        menus = [p for (g, _), p in panels.items() if g == group]
        for name, flag in (("all", None), ("below_or_equal", False), ("strictly_above", True)):
            subset = [p for p in menus if flag is None or p["above"] == flag]
            n = len(subset)
            row = dict(group=group, stratum=name, menus=n)
            for field in ("source_accuracy", "constant_accuracy", "oracle", "union_cover",
                          "union_false", "union_harm", "union_gain", "all_nodes_gain"):
                row[field] = math.fsum(p[field] for p in subset) / n if n else None
            # Independent audit streams across fixed menus. This is not a cross-graph SE.
            variance = math.fsum(p["union_mcse"] ** 2 for p in subset)
            row["union_mcse"] = math.sqrt(variance) / n if n else None
            yield row


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, help="target_counts.csv instead of prepared labels")
    parser.add_argument("--out", type=Path, default=Path("sensitivity"), help="new output directory")
    args = parser.parse_args()
    counts = target_counts(args.counts)
    rows = list(summarize(join(counts)))
    args.out.mkdir(parents=True)
    write(args.out / "target_counts.csv", [
        dict(group=g, target=t, n=n, best_constant_hits=counts[g, t]) for (g, t), n in TARGETS.items()])
    write(args.out / "source_strength.csv", rows)
