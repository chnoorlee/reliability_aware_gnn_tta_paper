"""Read-only annual snapshot and decision validation, independent of training.

Run in the extension workspace with python extension_check.py. To check the
snapshots before scoring, pass --stage snapshots. After scoring, the decisions
stage defaults to the first seed for every destination, year and incumbent.
Use --stage decisions --all-seeds for an exhaustive primary-policy check.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import hypergeom

import extension_score


ROOT = Path("extension")
RAW_HASHES = {
    "edge": "47629e986116407d27eff4c9d2e923f06bf5da5c85cbae93b660f530bc9355df",
    "node_year": "fb97e19d6003deb09197f6df6b10ea1ab86ee49d98885836c3c857ab58d897f3",
    "node-feat": "60a844c7aff2f129335d34da2f6b9271bd1cac03aff8c70c229e6f0d13624718",
    "node-label": "b06e7cf75d909de66ce49bc4188a6dc525224f85dd6dcb36137de3d9321830d1",
}
ANNUAL = {"2016": 16339, "2017": 21442, "2018": 29799, "2019": 39711, "2020": 8892}
TARGETS = {
    "pooled_twitch": ("DE", "ENGB", "ES", "FR", "PTBR", "RU"),
    "pooled_citation": ("ACMv9", "Citationv1", "DBLPv7"),
    "rolling": tuple(ANNUAL),
    "refreshed": tuple(ANNUAL),
}
CAPS = (16, 32, 64, 128, 256, 512, 1024)
REPS = 512


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read_raw(folder, name, dtype):
    path = folder / f"{name}.csv.gz"
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == RAW_HASHES[name], path)
    return np.loadtxt(path, delimiter=",", dtype=dtype)


def verify_features(a, raw, records):
    """Recompute means in double precision, 16 coordinates at a time.

    records holds (global IDs, stored feature table) for all relevant subsets.
    An FP32 reciprocal followed by products and a sum of d terms on each
    row allows a conservative (d+2)-operation accumulation bound. Propagate
    the first-hop bound through the second average as well.
    """
    size = np.diff(a.indptr)
    divisor = np.maximum(size, 1).astype(np.float64)
    unit = 2.**-24
    eps = (size + 2) * unit
    require(eps.max() < 1, "Excessive degree")
    gamma = eps / (1 - eps)
    scale = np.abs(raw).max(axis=1).astype(np.float64)
    hop_scale = (a @ scale) / divisor
    tol1 = gamma * hop_scale
    tol2 = (a @ tol1 + gamma * (a @ (hop_scale + tol1))) / divisor
    maxima = [0., 0.]
    for ids, table in records:
        require(table.shape == (len(ids), 384) and table.dtype == np.float32, "Feature shape")
    for start in range(0, 128, 16):
        block = raw[:, start:start+16].astype(np.float64)
        for ids, table in records:
            require(np.array_equal(table[:, start:start+16], block[ids]), "Wrong raw features")
        for hop, bound in enumerate((tol1, tol2)):
            block = (a @ block) / divisor[:, None]
            column = 128 * (hop + 1) + start
            for ids, table in records:
                err = np.abs(table[:, column:column+16] - block[ids])
                require((err <= bound[ids, None] + 1e-12).all(), f"Incorrect {hop+1}-hop mean")
                maxima[hop] = max(maxima[hop], float(err.max()))
    return maxima


def check_year(t, years, labels, edges, raw):
    folder = ROOT / "snapshots"
    n = len(years)
    # Keep original global IDs, with all later rows and columns empty. The
    # unordered pairs have already been deduplicated, including reciprocal edges.
    u, v = edges
    keep = np.maximum(years[u], years[v]) <= t
    i, j = u[keep], v[keep]
    a = sp.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    ids = np.flatnonzero(years <= t)
    records = []
    log = dict(cutoff=t, nodes=len(ids), undirected=len(i))
    if t < 2020:
        history = np.load(folder / f"history_{t}.npy")
        require(np.array_equal(history, labels[ids]), f"Wrong history through {t}")
        records.append((ids, np.load(folder / f"train_{t}.npy", mmap_mode="r")))
    if str(t) in ANNUAL:
        cohort = np.flatnonzero(years == t)
        require(len(cohort) == ANNUAL[str(t)], t)
        with np.load(ROOT / "year_labels" / f"{t}_y.npz") as f:
            require(np.array_equal(f["y"], np.eye(40)[labels[cohort]]), f"Wrong labels in {t}")
        # Identify earlier neighbors directly in the original unordered edge
        # list. Reject both same-year and future neighbors from the votes.
        left = (years[u] == t) & (years[v] < t)
        right = (years[v] == t) & (years[u] < t)
        current = np.r_[u[left], v[right]]
        earlier = np.r_[v[left], u[right]]
        keys = 40 * np.searchsorted(cohort, current) + labels[earlier]
        counts = np.bincount(keys, minlength=40 * len(cohort)).reshape(-1, 40)
        with np.load(folder / f"release_{t}.npz") as f:
            require(set(f.files) == {"ids", "vote", "x"}, f"Unexpected fields in {t}")
            require(np.array_equal(f["ids"], cohort), f"Wrong IDs in {t}")
            require(np.array_equal(f["vote"], counts), f"Wrong historical votes in {t}")
            records.append((cohort, f["x"]))
        log.update(release=len(cohort), votes=len(keys), no_votes=int((counts.sum(1) == 0).sum()))
    log["max_abs_error_by_hop"] = verify_features(a, raw, records)
    print(json.dumps(log), flush=True)


def snapshots(folder):
    years = read_raw(folder, "node_year", np.int32)
    labels = read_raw(folder, "node-label", np.int32)
    raw = read_raw(folder, "node-feat", np.float32)
    n = len(years)
    require(n == 169343 and labels.shape == (n,) and raw.shape == (n, 128), "Raw shape")
    directed = read_raw(folder, "edge", np.int64)
    require(directed.shape == (1166243, 2) and directed.min() >= 0 and directed.max() < n,
            "Edge inventory")
    directed.sort(axis=1)
    key = np.unique(directed[:, 0] * n + directed[:, 1])
    first, last = np.divmod(key, n)
    keep = first != last
    edges = (first[keep], last[keep])
    del directed, key, first, last
    for year in range(2014, 2021):
        check_year(year, years, labels, edges, raw)
    print("SNAPSHOTS_MATCHED", flush=True)


def decision(pred, correct, ids, binary):
    """Full-prefix reference via a loss-count CDF and explicit step-down."""
    ntests = len(pred) - 1
    tails = np.ones((len(ids), ntests))
    gains = np.zeros_like(tails)
    for j in range(ntests):
        changed = pred[j+1] != pred[0]
        size = int(changed.sum())
        hits = changed[ids].sum(axis=1)
        difference = correct[j+1, ids] - correct[0, ids]
        wins = (difference == 1).sum(1)
        losses = (difference == -1).sum(1)
        decisive = wins + losses
        population = size - hits + decisive
        if binary:
            require((hits == decisive).all(), "Unexpected Twitch tie")
        else:
            population -= population % 2
        # At the null boundary, losses are the majority on odd binary sets.
        possible = (wins > losses) & (population >= decisive)
        tails[wins > losses, j] = 0.
        pop = population[possible]
        tails[possible, j] = hypergeom.cdf(losses[possible], pop, (pop+1)//2, decisive[possible])
        gains[:, j] = size * (wins - losses) / np.maximum(hits, 1)
    require(np.isfinite(tails).all(), "Invalid reference CDF")
    active = np.ones(len(ids), dtype=bool)
    passed = np.zeros_like(tails, dtype=bool)
    row = np.arange(len(ids))
    for rank, columns in enumerate(tails.argsort(axis=1, kind="stable").T):
        active &= tails[row, columns] <= .05 / (ntests - rank)
        passed[row, columns] = active
    choice = np.zeros(len(ids), dtype=int)
    top = np.full(len(ids), -np.inf)
    for j in range(ntests):
        better = passed[:, j] & (gains[:, j] > top)
        top[better] = gains[better, j]
        choice[better] = j+1
    return choice


def check_row(row, totals, n, choice, shared_choice, cost):
    diff = totals[choice] - totals[0]
    pp = 100. * diff / n
    pair = 100. * (totals[shared_choice] - totals[choice]) / n
    replaced = choice != 0
    counts = dict(replaced=replaced.sum(), nonpositive=(replaced & (diff <= 0)).sum(),
                  harmed=(100 * diff < -n).sum(), improved=(100 * diff > n).sum())
    expected = dict(n=n, cost=cost, draws=REPS, pick_constant=0, source_acc=100.*totals[0]/n,
                    gain=pp.mean(), accuracy=100.*totals[choice].mean()/n,
                    mcse=pp.std(ddof=1)/math.sqrt(REPS), union_diff=pair.mean(),
                    union_diff_mcse=pair.std(ddof=1)/math.sqrt(REPS), **counts)
    for key, count in zip(("cover", "false", "harm", "improve"), counts.values(), strict=True):
        expected[key] = count / REPS
    for j in range(6):
        expected[f"pick_{j}"] = (choice == j).sum()
    for k, value in expected.items():
        require(math.isclose(float(row[k]), value, rel_tol=0., abs_tol=1e-10),
                (row["group"], row["panel"], row["method"], row["budget"], k, row[k], value))


def check_menu(group, target, seed, rows):
    base = "rolling" if group == "refreshed" else group
    panel = f"{target}_{seed}"
    path = ROOT / "pred" / base / f"{panel}.npz"
    with np.load(path) as f:
        pred = f["pred"].astype(np.int32)
    if group == "refreshed":
        pred = pred[[1, 0, 2, 3, 4, 5]]
    folder = ROOT / "year_labels" if base == "rolling" else Path("prepared") / base[7:]
    with np.load(folder / f"{target}_y.npz") as f:
        y = f["y"].astype(np.int8)
    n, classes = y.shape
    require(pred.shape == (6, n) and pred.min() >= 0 and pred.max() < classes, path)
    correct = np.stack([y[np.arange(n), row] for row in pred])
    totals = correct.sum(axis=1, dtype=np.int64)
    union = np.flatnonzero(pred.max(0) != pred.min(0))
    salt = f"{base}|{panel}|extension|1227".encode()
    random = np.random.default_rng(int.from_bytes(hashlib.sha256(salt).digest()[:8], "little"))
    reference = {}
    for method, frame in (("union", union), ("uniform", np.arange(n))):
        width = min(1024, len(frame))
        ordered = np.stack([random.choice(frame, size=width, replace=False) for _ in range(REPS)])
        actions = pred
        if method == "uniform" and base != "rolling":
            constants = np.broadcast_to(np.arange(classes)[:, None], (classes, n))
            actions = np.vstack((pred, constants))
        actual = extension_score.prefixes(actions, y, ordered, method == "union")
        for b, (cap, cost, choices) in zip(CAPS, actual, strict=True):
            require((cap, cost) == (b, min(b, width)), (panel, method, b))
            selected = decision(pred, correct, ordered[:, :b], classes == 2)
            require(np.array_equal(selected, choices[method]), (group, panel, method, b, "actions"))
            if method == "union":
                reference[b] = selected
            check_row(rows[panel, method, b], totals, n, selected, reference[b], cost)


def decisions(all_seeds):
    seeds = (11, 17, 23, 31, 47) if all_seeds else (11,)
    for group, targets in TARGETS.items():
        rows = {}
        for path in sorted((ROOT / "scores" / group).glob("*.csv")):
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    if int(row["seed"]) not in seeds or row["method"] not in ("union", "uniform"):
                        continue
                    k = row["panel"], row["method"], int(row["budget"])
                    require(row["group"] == group and k not in rows
                            and row["panel"] == row["target"] + "_" + row["seed"], (group, k))
                    rows[k] = row
        require(len(rows) == len(targets) * len(seeds) * 2 * len(CAPS), (group, len(rows)))
        for target in targets:
            for seed in seeds:
                check_menu(group, target, seed, rows)
        print(json.dumps(dict(group=group, seeds=seeds, rows=len(rows),
                              decisions=len(rows)*REPS)), flush=True)
    print("DECISIONS_MATCHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("snapshots", "decisions", "both"), default="both")
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    if args.stage != "decisions":
        snapshots(args.raw)
    if args.stage != "snapshots":
        decisions(args.all_seeds)
