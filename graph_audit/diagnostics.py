"""Independent budget-64 diagnostics from per-node sign codes, with a replay cross-check."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom

import audit

B = 64


def encode(pred, y):
    """0 agreement, 1 neutral change, 2 gain, 3 loss. No raw class identities."""
    correct = y[np.arange(len(y)), pred].astype(np.int8)
    sign = correct[1:] - correct[:1]
    code = np.where(sign > 0, 2, np.where(sign < 0, 3, pred[1:] != pred[:1])).astype(np.uint8)
    counts = (pred[:, None] == pred[None, :]).sum(1)
    # Product of multiplicities over voters. Smaller means higher vote entropy.
    return code, np.prod(counts, axis=0).astype(np.uint16)


def diverse(rng, products, size):
    n = len(products)
    cutoff = np.partition(products, size-1)[size-1]
    common = np.flatnonzero(products < cutoff)
    extra = audit.orders(rng, np.flatnonzero(products == cutoff), audit.REPS, size-len(common))
    return np.hstack([np.broadcast_to(common, (audit.REPS, len(common))), extra])


def analyze(group, stem, code, products, reference):
    diff = code != 0
    sign = np.array([0, 0, 1, -1], dtype=np.int8)[code]
    d = diff.sum(1)
    n = code.shape[1]
    union = np.flatnonzero(diff.any(0))
    keys = audit.ARCHIVED if group == 'temporal' else audit.FRESH
    seed = hashlib.sha256(f"{group}|{stem}|False|1227".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    shared = audit.orders(rng, union, audit.REPS, max(audit.BUDGETS))[:, :B]
    uniform = audit.orders(rng, np.arange(n), audit.REPS, max(audit.BUDGETS))[:, :B]
    vote = diverse(rng, products, min(B, n))
    data = sign[:, shared]
    h = diff[:, shared].sum(2).T
    k = (data == 1).sum(2).T
    m = np.count_nonzero(data, axis=2).T
    exact = audit.pvalues(d, h, m, k, group == 'twitch')
    large = np.where(2*k <= m, 1., binom.sf(k-1, m, .5))
    if np.any(exact > large + 1e-10):
        raise ValueError("Invalid ordering of tails")
    total = np.r_[0, sign.sum(1)]

    def record(name, util, size):
        which = np.column_stack([np.zeros(len(util)), util]).argmax(1)
        if name == "union":
            np.testing.assert_array_equal(which, reference)
        val = total[which]
        gains = 100 * val/n
        return dict(group=group, panel=stem, method=name, budget=B, cost=size,
                    gain=gains.mean(), mcvar=gains.var(ddof=1)/len(gains),
                    cover=(which != 0).mean(), false=((which != 0) & (val <= 0)).mean(),
                    harm=(100*val < -n).mean(), improve=(100*val > n).mean(),
                    **{f"pick_{v}": (which == j).mean() for j, v in enumerate(keys)})

    for name, p in [('union', exact), ('binomial', large)]:
        util = np.where(audit.holm(p), (2*k-m)*d/np.maximum(h, 1), -np.inf)
        yield record(name, util, shared.shape[1])
    for name, ids in [('erm_union', shared), ('erm_all', uniform), ('erm_vote', vote)]:
        yield record(name, sign[:, ids].sum(2).T, ids.shape[1])


def graph_stats(group, stem, code):
    target = stem.split('_')[1]
    with np.load(Path("prepared") / group / (target + ".npz")) as data:
        degree = np.bincount(data['row'], minlength=code.shape[1])
    upper = degree >= np.quantile(degree, .75)
    for name, flag in zip((*audit.FRESH[1:], "union"), [*(code != 0), (code != 0).any(0)]):
        yield dict(group=group, panel=stem, method=name, n=len(upper),
                   high=int(upper.sum()), changes=int(flag.sum()), high_changes=int(flag[upper].sum()))


def run(group, part, parts):
    if not 0 <= part < parts <= 20:
        raise ValueError("Invalid partition")
    out = Path("diagnostics") / group
    out.mkdir(exist_ok=True, parents=True)
    panels = {}
    for f in (Path('tables') / group).glob('results_*.csv'):
        with f.open() as stream:
            for r in csv.DictReader(stream):
                if r['method'] == 'union' and r['budget'] == str(B):
                    if r['panel'] in panels:
                        raise ValueError("Repeated reference")
                    panels[r['panel']] = r
    files = audit.inventory(group)
    if set(panels) != {f.stem for f in files}:
        raise ValueError("Missing primary results")
    results, degree = [], []
    compact = {}
    for path in files[part::parts]:
        t = path.stem.split('_')[1]
        if group == 'temporal':
            with np.load(path.parent / 'labels' / f'{t}.npz') as f:
                y = np.eye(40, dtype=np.uint8)[f['labels']]
        else:
            with np.load(Path('prepared') / group / f'{t}_y.npz') as f:
                y = f['y']
        with np.load(path) as f:
            pred = f['logits'].argmax(2)
            code, products = encode(pred, y)
        seed = hashlib.sha256(f"{group}|{path.stem}|False|1227".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(seed, "little"))
        b, rule, reference, _ = next(audit.replay(pred, y, rng, (B, max(audit.BUDGETS))))
        if b != B or rule != "union":
            raise RuntimeError("Unexpected reference draw")
        compact[path.stem + '_code'] = code
        compact[path.stem + '_product'] = products
        rows = list(analyze(group, path.stem, code, products, reference))
        for field, value in rows[0].items():
            if field not in ('method', 'panel', 'group'):
                if not math.isclose(value, float(panels[path.stem][field]), abs_tol=1e-12, rel_tol=0):
                    raise ValueError((path.stem, field))
        if group != 'temporal':
            degree.extend(graph_stats(group, path.stem, code))
        results.extend(rows)
    with (out/f'private_{part}.npz').open("xb") as out_file:
        np.savez_compressed(out_file, **compact)
    audit.write_csv(out/f'diagnostics_{part}.csv', results)
    if degree:
        audit.write_csv(out/f'degree_{part}.csv', degree)
    print(group, part, len(results)//5, 'CHECKED')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=audit.GROUPS)
    parser.add_argument('part', type=int)
    parser.add_argument('parts', type=int)
    args = parser.parse_args()
    run(args.group, args.part, args.parts)
