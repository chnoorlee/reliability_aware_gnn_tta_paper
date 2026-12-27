"""Finite-population menu audits. No updates are fitted during a replay."""
import argparse
import csv
import hashlib
import itertools

from pathlib import Path

import numpy as np
from scipy.special import softmax, xlogy
from scipy.stats import hypergeom

GROUPS = {"twitch": ("DE", "ENGB", "ES", "FR", "PTBR", "RU"),
          "citation": ("ACMv9", "Citationv1", "DBLPv7"),
          "temporal": ("2018", "2019plus")}
SEEDS = (11, 17, 23, 31, 47)
FRESH = ("source", "stats", "affine", "proto", "smooth", "full")
ARCHIVED = ("source", "t3a", "tent", "full")
BUDGETS = (16, 32, 64, 128, 256)
REPS = 512
LEVEL = .05


def pvalues(d, h, m, k, binary):
    d, h, m, k = np.broadcast_arrays(d, h, m, k)
    if not ((d >= h) & (h >= m) & (m >= k) & (k >= 0)).all():
        raise ValueError("Inconsistent sample counts")
    if binary and np.any(m != h):
        raise ValueError("Binary disagreements must be decisive")
    pop = d if binary else ((d - h + m) // 2) * 2
    out = np.ones(h.shape)
    maj = 2*k > m
    out[maj] = 0.
    support = maj & (pop >= m) & (k <= pop//2)
    n = pop[support]
    out[support] = hypergeom.sf(k[support]-1, n, n//2, m[support])
    if not np.isfinite(out).all():
        raise ArithmeticError("Invalid hypergeometric tail")
    return out


def holm(p):
    order = p.argsort(axis=1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=1)
    passed = np.logical_and.accumulate(ordered <= LEVEL / np.arange(p.shape[1], 0, -1), axis=1)
    out = np.zeros_like(passed)
    np.put_along_axis(out, order, passed, axis=1)
    return out


def allocate(d, union, b, common, equal=False):
    # Integer arithmetic for comparisons of expected hit counts.
    q = np.zeros(len(d), dtype=int)
    if equal:
        q[:] = (b-common)//len(d)
        q[:(b-common) % len(d)] += 1
        return q
    for _ in range(b-common):
        expected = d * common + q * union
        ok = expected < d * union
        if not ok.any():
            break
        q[np.where(ok, expected, np.iinfo(np.int64).max).argmin()] += 1
    return q


def orders(rng, ids, reps, cap):
    width = min(cap, len(ids))
    return np.array([rng.choice(ids, width, replace=False) for _ in range(reps)], dtype=np.int32)


def replay(pred, y, rng, budgets=BUDGETS, reps=REPS, reduced=False):
    # Every row of y is the set of valid answers to a node query.
    a = pred.shape[0]-1
    n = pred.shape[1]
    diff = pred[1:] != pred[:1]
    d = diff.sum(axis=1)
    union = np.flatnonzero(diff.any(0))
    maxb = max(budgets)
    shared = orders(rng, union, reps, maxb)
    if not reduced:
        uniform = orders(rng, np.arange(n), reps, maxb)
        private = [orders(rng, np.flatnonzero(row), reps, maxb) for row in diff]
    binary = y.shape[1] == 2  # The only two-class schema is one-hot Twitch.
    row_ids = np.arange(reps)[:, None]

    def observed(ids):
        # Decisions use only the requested labels, including multi-positive ties.
        h = diff[:, ids].sum(2).T
        hit = y[ids, pred[:, ids]].astype(np.int8)
        delta = hit[1:] - hit[:1]
        return h, np.count_nonzero(delta, axis=2).T, (delta > 0).sum(2).T

    def decide(name, h, m, k, cost, variants=False):
        p = pvalues(d, h, m, k, binary)
        gain = (2*k-m) * d / np.maximum(h, 1)
        methods = {name: holm(p)}
        if variants:
            methods.update(naive=gain > 0, raw=p <= LEVEL, bonf=p <= LEVEL/a)
        for label, ok in methods.items():
            which = np.where(ok.any(1), np.where(ok, gain, -np.inf).argmax(1)+1, 0)
            yield label, which, dict(cost=np.mean(cost), hits=h.sum(1).mean(),
                                    minimum=h[:, d > 0].min(1).mean() if d.any() else 0.,
                                    decisive=m.sum(1).mean())

    for b in budgets:
        ids = shared[:, :b]
        for result in decide("small" if reduced else "union", *observed(ids), ids.shape[1], not reduced):
            yield b, *result
        if reduced:
            continue
        ids = uniform[:, :b]
        for result in decide("uniform", *observed(ids), ids.shape[1]):
            yield b, *result
        for name in ("split", "reserve", "half_equal"):
            size = 0 if name == "split" else min(b//2, len(union))
            q = allocate(d, len(union), b, size, equal=name != "reserve")
            ids = shared[:, :size]
            h, m, k = observed(ids)
            seen = np.zeros((reps, n), dtype=bool)
            seen[row_ids, ids] = True
            charged = seen.copy()
            for j, need in enumerate(q):
                if need == 0:
                    continue
                # Prefix of an independent SRS order after removing the common hits.
                pool = private[j][:, :size+need]
                available = ~seen[row_ids, pool]
                take = available & (np.cumsum(available, axis=1) <= need)
                rr, cc = np.nonzero(take)
                index = pool[rr, cc]
                charged[rr, index] = True
                alt = y[index, pred[j+1, index]].astype(int)
                src = y[index, pred[0, index]].astype(int)
                h[:, j] += np.bincount(rr, minlength=reps)
                m[:, j] += np.bincount(rr[alt != src], minlength=reps)
                k[:, j] += np.bincount(rr[alt > src], minlength=reps)
            for result in decide(name, h, m, k, charged.sum(1)):
                yield b, *result


def panel_rows(group, stem, pred, y, ent):
    root, target, model, seed = stem.split("_")
    labels = ARCHIVED if group == "temporal" else FRESH
    if pred.shape != (len(labels), len(y)) or not np.isfinite(ent).all():
        raise ValueError(stem)
    correct = y[np.arange(len(y)), pred].astype(int)
    count = correct.sum(1)
    delta = count - count[0]
    changes = pred[1:] != pred[:1]
    union = int(changes.any(0).sum())
    d = changes.sum(1)
    info = dict(group=group, panel=stem, origin=root, target=target, model=model,
                seed=seed, n=len(y), union=union, reuse=d.sum()/max(1, union),
                source_acc=100*count[0]/len(y), best=100*delta.max()/len(y),
                ties=int(changes.sum()-np.abs(correct[1:]-correct[0]).sum()),
                changes=int(d.sum()), full_only=int((changes[-1] & ~changes[:-1].any(0)).sum()))
    for j, name in enumerate(labels):
        info["g_"+name] = 100*delta[j]/len(y)
        info["d_"+name] = 0 if not j else d[j-1]
    info["entropy"] = labels[np.argmin(ent)]
    rows = []
    def record(name, b, which, details):
        values = delta[which]
        gain = 100*values/len(y)
        chosen = which != 0
        rows.append(dict(panel=stem, method=name, budget=b, gain=gain.mean(),
                         mcvar=gain.var(ddof=1)/len(gain) if len(gain)>1 else 0.,
                         cover=chosen.mean(), false=(chosen & (values <= 0)).mean(),
                         harm=(100*values < -len(y)).mean(),
                         improve=(100*values > len(y)).mean(),
                         **{f"pick_{v}": (which == j).mean() for j,v in enumerate(labels)},
                         **details))
    for j, name in enumerate(labels):
        record(name, 0, np.array([j]), {})
    record("entropy", 0, np.array([ent.argmin()]), {})
    record("oracle", 0, np.array([delta.argmax()]), {})
    for small in (False, True):
        stream = hashlib.sha256(f"{group}|{stem}|{small}|1227".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(stream[:8], "little"))
        for b, name, which, details in replay(pred[:-1] if small else pred, y, rng, reduced=small):
            record(name, b, which, details)
    return info, rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory(group):
    domains = GROUPS[group]
    origins = ("pre2018",) if group == "temporal" else domains
    names = {f"{o}_{t}_{b}_{s}" for o,t,b,s in itertools.product(
        origins, domains, ("gcn","sage"), SEEDS) if o != t}
    root = Path("predictions") / group
    files = sorted(root.glob("*.npz"))
    if names != {p.stem for p in files}:
        raise ValueError(f"Incomplete menu for {group}")
    return files


def run(group, part, workers):
    dest = Path("tables") / group
    dest.mkdir(exist_ok=True, parents=True)
    panels, results = [], []
    for path in inventory(group)[part::workers]:
        target = path.stem.split("_")[1]
        if group == "temporal":
            y = np.eye(40, dtype=np.uint8)[np.load(path.parent / "labels" / (target+".npz"))["labels"]]
        else:
            y = np.load(Path("prepared") / group / (target+"_y.npz"))["y"]
        with np.load(path) as f:
            logits = f["logits"]
        if logits.shape[1:] != y.shape or not np.isfinite(logits).all() or not y.any(1).all():
            raise ValueError(path)
        prob = softmax(logits.astype(float), axis=2)
        ent = -xlogy(prob, prob).sum(2).mean(1)
        pred = logits.argmax(2)
        info, rows = panel_rows(group, path.stem, pred, y, ent)
        panels.append(info)
        results.extend(rows)
        print(path.stem, len(rows), flush=True)
    write_csv(dest / f"panels_{part}.csv", panels)
    write_csv(dest / f"results_{part}.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("part", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    run(args.group, args.part, args.workers)

