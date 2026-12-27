"""Export joint temporal counts and independently replay Union and All."""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

import audit
import summarize


NAMES = audit.ARCHIVED
SIZES = summarize.SIZES["temporal"]
MENUS = {f"pre2018_{t}_{m}_{s}": SIZES[t] for t, m, s in
         product(audit.GROUPS["temporal"], ("gcn", "sage"), audit.SEEDS)}
FIELDS = ("panel", *NAMES[1:], "count")
METHODS = ("union", "uniform")


def references(root):
    panels = {}
    for path in sorted((root / "tables/temporal").glob("panels_*.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, strict=True):
                panel = row["panel"]
                if row["group"] != "temporal" or panel in panels:
                    raise ValueError(f"Duplicate or misplaced reference {panel}")
                panels[panel] = summarize.parse_panel(row, "temporal", NAMES)
    if panels.keys() != MENUS.keys():
        raise ValueError("Unexpected or missing archived temporal references")
    return panels


def compress(root):
    folder = root / "diagnostics/temporal"
    paths = [folder / f"private_{i}.npz" for i in range(4)]
    if set(paths) != set(folder.glob("private_*.npz")):
        raise ValueError("Expected four original temporal diagnostic shards")
    hist = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if not key.endswith("_code"):
                    continue
                panel = key.removesuffix("_code")
                if panel not in MENUS or panel in hist:
                    raise ValueError(f"Unexpected or duplicate menu {panel}")
                code = data[key]
                if (code.shape != (len(NAMES) - 1, MENUS[panel])
                        or code.dtype != np.uint8 or code.max() > 3):
                    raise ValueError(f"Invalid diagnostic codes for {panel}")
                patterns, counts = np.unique(code.T, axis=0, return_counts=True)
                hist[panel] = dict(zip(map(tuple, patterns.tolist()), counts.tolist()))
    if hist.keys() != MENUS.keys():
        raise ValueError("Missing temporal diagnostic codes")
    return hist


def read_counts(path):
    hist = {panel: {} for panel in MENUS}
    with path.open(newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(FIELDS):
            raise ValueError("Unexpected histogram header")
        for row in reader:
            if len(row) != len(FIELDS) or row[0] not in hist:
                raise ValueError(f"Invalid histogram row {reader.line_num}")
            panel, count = row[0], int(row[-1])
            pattern = tuple(map(int, row[1:-1]))
            if (not 0 < count <= MENUS[panel] or pattern in hist[panel]
                    or any(x not in range(4) for x in pattern)):
                raise ValueError(f"Invalid or duplicate cell at row {reader.line_num}")
            hist[panel][pattern] = count
    return hist


def reconstruct(panel, cells, reference):
    """Realize the four outcomes with three synthetic classes and a shared source."""
    n = MENUS[panel]
    if sum(cells.values()) != n:
        raise ValueError(f"Wrong cohort size for {panel}")
    keys, counts = zip(*sorted(cells.items()))
    code = np.repeat(np.array(keys, dtype=np.uint8), counts, axis=0).T
    # Source always chooses 0. A loss forces 0 to be correct. Otherwise use 1.
    # Class 2 allows an alternative and the source to be wrong in different ways.
    y = np.eye(3, dtype=np.uint8)[(~(code == 3).any(0)).astype(int)]
    pred = np.vstack([np.zeros(n, dtype=np.uint8), np.array([0, 2, 1, 1], dtype=np.uint8)[code]])
    changed = pred[1:] != pred[:1]
    correct = y[np.arange(n), pred].astype(int)
    signs = correct[1:] - correct[:1]
    if (not np.array_equal(changed, code != 0)
            or not np.array_equal(signs, np.array([0, 0, 1, -1])[code])):
        raise ValueError(f"Infeasible single-label pattern in {panel}")
    delta = np.r_[0, signs.sum(1)]
    info = dict(n=n, union=int(changed.any(0).sum()), changes=int(changed.sum()),
                ties=int((code == 1).sum()), best=100 * delta.max() / n,
                full_only=int((changed[-1] & ~changed[:-1].any(0)).sum()))
    for name, effect, d in zip(NAMES, delta, np.r_[0, changed.sum(1)]):
        info["g_" + name] = 100 * effect / n
        info["d_" + name] = int(d)
    if reference is not None:
        for field, value in info.items():
            if not summarize.equal(value, reference[field]):
                raise ValueError(f"{panel}: reference mismatch for {field}")
    return pred, y, delta, info


def simulate(panel, pred, y, delta):
    seed = hashlib.sha256(f"temporal-patterns-v1|{panel}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    for budget, method, which, details in audit.replay(pred, y, rng):
        if method not in METHODS:
            continue
        effect = delta[which]
        gain = 100 * effect / len(y)
        yield dict(group="temporal", panel=panel, method=method, budget=budget,
                   gain=gain.mean(), mcvar=gain.var(ddof=1) / len(gain),
                   cover=(which != 0).mean(), false=((which != 0) & (effect <= 0)).mean(),
                   harm=(100 * effect < -len(y)).mean(), improve=(100 * effect > len(y)).mean(),
                   **{f"pick_{x}": (which == j).mean() for j, x in enumerate(NAMES)}, **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    export = commands.add_parser("export")
    export.add_argument("--root", type=Path, default=Path("."))
    export.add_argument("--out", type=Path, default=Path("temporal_patterns.csv"))
    replay = commands.add_parser("replay")
    replay.add_argument("counts", type=Path)
    replay.add_argument("--root", type=Path, help="Also check original panel CSVs")
    replay.add_argument("--out", type=Path, default=Path("pattern_replay"))
    args = parser.parse_args()
    if audit.REPS != summarize.REPS or NAMES != ("source", "t3a", "tent", "full"):
        raise ValueError("Incompatible temporal protocol")
    refs = references(args.root) if args.root is not None else {}
    hist = compress(args.root) if args.mode == "export" else read_counts(args.counts)
    panels, rows = [], []
    for panel in sorted(MENUS):
        pred, y, delta, info = reconstruct(panel, hist[panel], refs.get(panel))
        panels.append(info)
        if args.mode == "replay":
            rows.extend(simulate(panel, pred, y, delta))
    if args.mode == "export":
        cells = [dict(zip(FIELDS, (panel, *key, count))) for panel in sorted(hist)
                 for key, count in sorted(hist[panel].items())]
        audit.write_csv(args.out, cells)
        print(f"Verified {len(panels)} menus against panels, exported {len(cells)} cells")
        return
    summary = []
    for budget, method in product(audit.BUDGETS, METHODS):
        subset = [r for r in rows if r["budget"] == budget and r["method"] == method]
        if [r["panel"] for r in subset] != sorted(MENUS):
            raise ValueError("Incomplete replay")
        summary.append(dict(group="temporal", method=method, budget=budget, menus=len(panels),
                            **summarize.average(method, budget, NAMES, panels, subset)))
    args.out.mkdir()
    audit.write_csv(args.out / "menus.csv", rows)
    audit.write_csv(args.out / "summary.csv", summary)
    print(f"Replayed {len(rows)} menu comparisons, checked {len(refs)} original panels")


if __name__ == "__main__":
    main()
