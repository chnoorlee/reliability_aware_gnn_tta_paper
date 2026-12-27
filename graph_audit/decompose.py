"""Trace one fixed nomination through the five stages in REFEREE.md.

Input requires the extension predictions, labels and Single and Union results.
Every probability targets the originally nominated action. Report rates in
[0, 1]. The last two stages are simulated, with matched earlier stages to
identify changes on the same random draws.
"""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

import audit
import extension_score as ext
import single


BUDGET = 64
BONF = audit.LEVEL / (ext.BASE - 1)
OUT = Path("review")


def integrate(u, d, decisive, wins, budget, binary, cutoff):
    """Mix over H, M | H and K | M for a test limited to union hits.

    Setting u=d gives the focused test. Full population counts are used
    only in these offline probabilities, never for a simulated decision.
    """
    if not (0 <= wins <= decisive <= d <= u and budget >= 0 and 0 < cutoff < 1):
        raise ValueError("Invalid population, budget or cutoff")
    if binary and d != decisive:
        raise ValueError("Binary disagreements must be decisive")
    if not wins or not budget:
        return 0.
    s = min(u, budget)
    h, m = np.tril_indices(min(d, s) + 1)
    feasible = (h >= s - (u - d)) & (m <= decisive) & (h - m <= d - decisive)
    h, m = h[feasible], m[feasible]
    mass = hypergeom.pmf(h, u, d, s) * hypergeom.pmf(m, d, decisive, h)
    if not math.isclose(math.fsum(mass), 1., abs_tol=1e-10):
        raise ArithmeticError("Missing probability mass")
    # Search all (h,m) cells together. A sentinel of m+1 denotes no rejection.
    lo, hi = m // 2, m + 1
    while (hi - lo > 1).any():
        active = hi - lo > 1
        mid = (lo[active] + hi[active]) // 2
        reject = audit.pvalues(d, h[active], m[active], mid, binary) <= cutoff
        hi[active] = np.where(reject, mid, hi[active])
        lo[active] = np.where(reject, lo[active], mid)
    result = math.fsum(mass * hypergeom.sf(hi - 1, decisive, wins, m))
    bound = cutoff if 2 * wins <= decisive else 1.
    if not 0 <= result <= bound + 1e-9:
        raise ArithmeticError("Invalid probability or failed null control")
    return min(1., result)


def replay(pred, y, ids, slot):
    """Use only the sampled outcomes to recover all Union choices and tests."""
    diff = pred[1:] != pred[0]
    d = diff.sum(1)
    h = diff[:, ids].sum(2).T
    hits = y[ids, pred[:, ids]].astype(np.int8)
    delta = hits[1:] - hits[0]
    m = np.count_nonzero(delta, axis=2).T
    k = (delta > 0).sum(2).T
    p = audit.pvalues(d, h, m, k, y.shape[1] == 2)
    passed = audit.holm(p)
    chosen = ext.choose(d * (2 * k - m) / np.maximum(1, h), passed)
    j = slot - 1
    nominal, bonf = p[:, j] <= audit.LEVEL, p[:, j] <= BONF
    holm, selected = passed[:, j], chosen == slot
    if (bonf & ~holm | holm & ~nominal | selected & ~holm).any():
        raise ArithmeticError("Non-nested decisions")
    paths = dict(nominal=nominal, bonf=bonf, holm=holm, selected=selected,
                 relief=holm & ~bonf, rank_loss=holm & ~selected)
    return chosen, paths


def references(paths, group, method=None):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["budget"]) != BUDGET or row.get("method") != method:
                    continue
                key = (row["target"], int(row["seed"]))
                if key in rows or row["group"] != group:
                    raise ValueError(f"Duplicate or misplaced entry in {path}")
                rows[key] = row
    return rows


def decompose(group):
    files = "rolling" if group == "refreshed" else group
    order = [1, 0, 2, 3, 4, 5] if group == "refreshed" else list(range(ext.BASE))
    action = single.ACTION[group]
    slot = order.index(action)
    items = ext.inventory(files)
    single_ref = references([ext.ROOT / "single" / f"{group}.csv"], group)
    union_ref = references((ext.ROOT / "scores" / group).glob("*.csv"), group, "union")
    expected = {(target, seed) for target, seed, _ in items}
    if not slot or set(single_ref) != expected or set(union_ref) != expected:
        raise ValueError(f"Invalid nomination or reference inventory for {group}")
    for target, seed, path in items:
        pred, y = ext.load_inputs(files, target, path)
        pred = pred[order]
        union = np.flatnonzero((pred[1:] != pred[0]).any(0))
        salt = f"{files}|{target}_{seed}|extension|1227".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(salt).digest()[:8], "little"))
        ids = audit.orders(rng, union, audit.REPS, max(ext.BUDGETS))[:, :BUDGET]
        chosen, paths = replay(pred, y, ids, slot)
        score = union_ref[target, seed]
        picks = [int(score[f"pick_{i}"]) for i in range(ext.BASE)]
        if not np.array_equal(np.bincount(chosen, minlength=ext.BASE), picks):
            raise ValueError(f"Union replay differs for {group} {path}")
        d = int(np.count_nonzero(pred[slot] != pred[0]))
        correct = y[np.arange(len(y)), pred]
        delta = correct[slot] - correct[0]
        decisive, wins = int(np.count_nonzero(delta)), int((delta > 0).sum())
        args = d, decisive, wins, BUDGET, y.shape[1] == 2
        focus = integrate(d, *args, audit.LEVEL)
        stats = dict(action=action, d=d, decisive=decisive, wins=wins)
        ref = single_ref[target, seed]
        if (any(value != int(ref[key]) for key, value in stats.items())
                or not math.isclose(focus, float(ref["cover"]), abs_tol=1e-10)):
            raise ValueError(f"Single replay differs for {group} {path}")
        u = len(union)
        nominal = integrate(u, *args, audit.LEVEL)
        bonf = integrate(u, *args, BONF)
        if bonf > nominal + 1e-10:
            raise ArithmeticError("Smaller cutoff increased probability")
        row = dict(group=group, target=target, seed=seed, incumbent=order[0], **stats,
                   u=u, budget=BUDGET, draws=len(ids), focus=focus,
                   union_nominal=nominal, union_bonf=bonf)
        for name, outcomes in paths.items():
            row[f"{name}_count"] = int(outcomes.sum())
            row[f"{name}_mc"] = outcomes.mean()
            row[f"{name}_se"] = ext.mcse(outcomes)
        yield row


def summarize(group, rows):
    """Independent random streams across menus within a setting."""
    summary = dict(group=group, menus=len(rows), draws=sum(r["draws"] for r in rows))
    for key in rows[0]:
        if key in ("focus", "union_nominal", "union_bonf") or key.endswith("_mc"):
            summary[key] = math.fsum(r[key] for r in rows) / len(rows)
        elif key.endswith("_se"):
            summary[key] = math.sqrt(math.fsum(r[key] ** 2 for r in rows)) / len(rows)
    return summary


def main():
    menus, summaries = [], []
    for group in single.ACTION:
        rows = list(decompose(group))
        summaries.append(summarize(group, rows))
        menus.extend(rows)
        print(group, len(rows), "Single probabilities and all Union pick counts matched", flush=True)
    if len(menus) != 95:
        raise ValueError("Unexpected number of menus")
    OUT.mkdir(exist_ok=True)
    audit.write_csv(OUT / "decomp.csv", menus)
    audit.write_csv(OUT / "decomp_summary.csv", summaries)


if __name__ == "__main__":
    main()
