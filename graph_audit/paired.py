"""Post hoc 64-label contrasts. Run beside diagnostics/ and report/.

Union, binomial and Bonferroni use the same nodes. All nodes (uniform)
uses a separate sample paired by menu and replay index. Gain differences
are Union minus comparator in pp. MCSE conditions on all fixed menus.
"""
import csv
import gzip
import hashlib
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binom

import audit


BUDGET = 64
COMPARATORS = ("binomial", "bonf", "uniform")
COUNTS = ("draws", "changed", "primary_only", "comparator_only", "both_different")
ROOT = Path("diagnostics")


def inventory():
    menus = set()
    for group, targets in audit.GROUPS.items():
        origins = ("pre2018",) if group == "temporal" else targets
        for o, t, model, seed in product(origins, targets, ("gcn", "sage"), audit.SEEDS):
            if o != t:
                menus.add((group, f"{o}_{t}_{model}_{seed}"))
    return menus


def references(menus):
    rows = {}

    def collect(stream, methods, group=None):
        for r in csv.DictReader(stream):
            if r["method"] not in methods or int(r["budget"]) != BUDGET:
                continue
            key = (r["group"], r["panel"], r["method"])
            if key in rows or (group is not None and group != r["group"]):
                raise ValueError(f"Duplicate or misplaced reference {key}")
            rows[key] = r

    with gzip.open("report/results.csv.gz", "rt", newline="") as stream:
        collect(stream, ("union", "bonf", "uniform"))
    for group in audit.GROUPS:
        for path in (ROOT / group).glob("diagnostics_*.csv"):
            with path.open(newline="") as stream:
                collect(stream, ("binomial",), group)
    if rows.keys() != {(g, p, m) for g, p in menus for m in ("union", *COMPARATORS)}:
        raise ValueError("Unexpected or missing budget-64 reference")
    return rows


def compare(group, panel, code, refs):
    names = audit.ARCHIVED if group == "temporal" else audit.FRESH
    if (code.ndim != 2 or code.shape[0] != len(names) - 1 or code.shape[1] == 0
            or code.dtype != np.uint8 or code.max() > 3):
        raise ValueError(f"Invalid disagreement codes for {panel}")
    diff = code != 0
    d = diff.sum(1)
    n = code.shape[1]
    total = np.r_[0, (code == 2).sum(1) - (code == 3).sum(1)]
    seed = hashlib.sha256(f"{group}|{panel}|False|1227".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    actions = {}
    for method, pool in (("union", np.flatnonzero(diff.any(0))), ("uniform", np.arange(n))):
        # Replay the complete order length before taking its 64-label prefix.
        ids = audit.orders(rng, pool, audit.REPS, max(audit.BUDGETS))[:, :BUDGET]
        sample = code[:, ids]
        h = (sample != 0).sum(2).T
        m = (sample >= 2).sum(2).T
        k = (sample == 2).sum(2).T
        p = audit.pvalues(d, h, m, k, group == "twitch")
        score = (2 * k - m) * d / np.maximum(h, 1)
        tests = {method: audit.holm(p)}
        if method == "union":
            tests["bonf"] = p <= audit.LEVEL / len(d)
            tests["binomial"] = audit.holm(np.where(2*k <= m, 1., binom.sf(k-1, m, .5)))
        for name, passed in tests.items():
            chosen = np.where(passed.any(1), np.where(passed, score, -np.inf).argmax(1) + 1, 0)
            ref = refs[group, panel, name]
            gain = (100 * total[chosen] / n).mean()
            if (not math.isclose(gain, float(ref["gain"]), abs_tol=1e-12, rel_tol=0)
                    or any((chosen == j).mean() != float(ref["pick_" + x])
                           for j, x in enumerate(names))):
                raise ValueError(f"Replay mismatch for {group}/{panel}/{name}")
            actions[name] = chosen

    primary = actions["union"]
    for name in COMPARATORS:
        other = actions[name]
        changed = primary != other
        delta = 100 * (total[primary] - total[other]) / n
        yield dict(group=group, panel=panel, comparator=name, menus=1, draws=len(delta),
                   changed=int(changed.sum()), primary_only=int((changed & (other == 0)).sum()),
                   comparator_only=int((changed & (primary == 0)).sum()),
                   both_different=int((changed & (primary != 0) & (other != 0)).sum()),
                   gain_diff=delta.mean(), mcse=delta.std(ddof=1) / math.sqrt(len(delta)))


def summarize(rows):
    for group, method in product(audit.GROUPS, COMPARATORS):
        subset = [r for r in rows if r["group"] == group and r["comparator"] == method]
        n = len(subset)
        yield dict(group=group, comparator=method, menus=n,
                   **{f: sum(r[f] for r in subset) for f in COUNTS},
                   gain_diff=math.fsum(r["gain_diff"] for r in subset) / n,
                   mcse=math.sqrt(math.fsum(r["mcse"] ** 2 for r in subset)) / n)


def main():
    remaining = inventory()
    refs = references(remaining)
    rows = []
    for group in audit.GROUPS:
        for path in sorted((ROOT / group).glob("private_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    if key.endswith("_code"):
                        panel = key.removesuffix("_code")
                        if (group, panel) not in remaining:
                            raise ValueError(f"Duplicate or unexpected menu {group}/{panel}")
                        remaining.remove((group, panel))
                        rows.extend(compare(group, panel, data[key], refs))
    if remaining:
        raise ValueError(f"Missing codes for {len(remaining)} menus")
    rows.sort(key=lambda r: (r["group"], r["panel"], r["comparator"]))
    summary = list(summarize(rows))
    out = Path("paired")
    out.mkdir()
    audit.write_csv(out / "menus.csv", rows)
    audit.write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
