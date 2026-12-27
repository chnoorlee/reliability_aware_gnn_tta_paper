"""Post hoc small-change baselines on two Elliptic incumbents."""

import numpy as np
import pandas as pd

from referee import ROOT, menus


def inspect(pred, truth, candidates, cap=64):
    """Form a union without labels, then score only fully covered candidates."""
    changed = pred != pred[:1]
    visited = np.zeros(pred.shape[1], dtype=bool)
    covered = []
    for j in sorted(candidates, key=lambda j: (changed[j].sum(), j)):
        union = visited | changed[j]
        if union.sum() <= cap:
            visited = union
            covered.append(j)
    p = pred[:, visited]
    labels = truth[visited]
    correct = (p == labels).sum(1)
    tp = (p * labels).sum(1)
    winners = [0, 0]
    for j in covered:
        if correct[j] > correct[winners[0]]:
            winners[0] = j
        if correct[j] > correct[winners[1]] and tp[j] >= tp[0]:
            winners[1] = j
    return winners, visited.sum(), len(covered)


def evaluate(group, cap=64):
    pools = [("small", range(1, 6))]
    if group == "elliptic" and cap == 64:
        pools.append(("average", [4]))
    for _, target, seed, pred, y, order, _ in menus(group):
        if group == "elliptic" and order != list(range(6)):
            raise ValueError("Expected the graph incumbent and original ordering")
        truth = y[:, 1].astype(np.int64)
        for name, pool in pools:
            picks, cost, covered = inspect(pred, truth, pool, cap)
            # Score the release only after the choices have been made.
            for method, j in zip((name, name+"_joint"), picks, strict=True):
                gain = int((pred[j] == truth).sum() - (pred[0] == truth).sum())
                tp = int(pred[j] @ truth)
                lost = tp < pred[0] @ truth
                if j and (gain <= 0 or (method.endswith("_joint") and lost)):
                    raise ArithmeticError("Inconsistent census decision")
                total = (pred == truth).sum(1)
                allowed = np.ones(len(pred), dtype=bool)
                if method.endswith("_joint"):
                    allowed = (pred @ truth >= pred[0] @ truth)
                gap = total[allowed].max() - total[j]
                yield dict(group=group, target=int(target), seed=seed, cap=cap,
                           n=len(y), positives=truth.sum(),
                           incumbent=order[0], gap=100*gap/len(y),
                           method=method, candidate=order[j], slot=j, cost=cost, covered=covered,
                           gain=100*gain/len(y), recall=100*tp/truth.sum(),
                           cover=int(j != 0), compromise=int(lost))


def summarize(data, group):
    keys = ["target", "seed"]
    methods = {"small", "small_joint"}
    if group == "elliptic":
        methods.update(["average", "average_joint"])
    scores = pd.read_csv(ROOT/f"scores/{group}.csv")
    single = pd.read_csv(ROOT/f"single/{group}.csv")
    expected = scores[scores.method == "pilot"].set_index(keys).sort_index()
    if len(expected) != 75 or not expected.index.is_unique or set(data.method) != methods:
        raise ValueError("Unexpected inventory")
    for method in methods:
        x = data[data.method == method].set_index(keys).sort_index()
        pd.testing.assert_index_equal(x.index, expected.index)
        for col in ["n", "positives", "incumbent"]:
            np.testing.assert_array_equal(x[col], expected[col])
        if not x.cost.between(0, 64).all():
            raise ValueError("Census over budget")
        if method == "small":
            np.testing.assert_allclose(x.gain+x.gap, expected.oracle, atol=1e-10)
    if group == "elliptic":
        avg = data[data.method == "average"].set_index(keys).sort_index()
        check = single[single.row == 4].set_index(keys).sort_index()
        pd.testing.assert_index_equal(avg.index, check.index)
        feasible = check.d <= 64
        np.testing.assert_array_equal(avg.cost, check.d.where(feasible, 0))
        np.testing.assert_allclose(avg.gain, check.gain.where(feasible, 0))
    joint = pd.read_csv(ROOT/"joint/menus.csv")
    joint = joint[(joint.group == group) & (joint.method == "joint")]
    joint = joint.merge(expected[["n", "positives"]], on=keys, validate="1:1")
    current = scores.prob0.eq(1) & scores.method.str.startswith("fixed")
    base = scores[scores.method.isin(["pilot", "union"]) | current].copy()
    base.loc[base.method.str.startswith("fixed"), "method"] = "retain"
    frames = pd.concat([base, joint, data], ignore_index=True)
    if set(frames.method) != methods | {"pilot", "joint", "retain", "union"}:
        raise ValueError("Missing a comparator")
    for _, x in frames.groupby("method"):
        pd.testing.assert_index_equal(x.set_index(keys).sort_index().index, expected.index)
    rows = []
    for name, subset in [("all", frames), ("omit45_46", frames[~frames.target.isin([45, 46])])]:
        for method, x in subset.groupby("method"):
            if len(x) != (75 if name == "all" else 65):
                raise ValueError("Incomplete comparison")
            rows.append(dict(group=group, subset=name, method=method, cost=x.cost.mean(),
                             misses=(x.gap > 0).sum() if method in methods else None,
                             gain=x.gain.mean(), recall=x.recall.mean(), cover=x.cover.mean(),
                             compromise=x.compromise.mean(),
                             micro_gain=np.average(x.gain, weights=x.n),
                             micro_recall=np.average(x.recall, weights=x.positives)))
    return pd.DataFrame(rows)


GROUPS = ("elliptic", "carried")


def aggregate(data):
    return pd.concat([summarize(data[data.group == g], g) for g in GROUPS], ignore_index=True)


if __name__ == "__main__":
    dest = ROOT/"census"
    dest.mkdir(exist_ok=True)
    pd.DataFrame([r for g in GROUPS for r in evaluate(g)]).to_csv(dest/"menus.csv", index=False, float_format="%.14g")
    summary = aggregate(pd.read_csv(dest/"menus.csv"))
    summary.to_csv(dest/"summary.csv", index=False, float_format="%.14g")
    print(summary.to_string(index=False))
    smaller = pd.DataFrame([r for b in (8, 16, 32) for r in evaluate("elliptic", b)])
    if len(smaller) != 450 or not (smaller.cost <= smaller.cap).all():
        raise ValueError("Check the smaller caps")
    smaller.to_csv(dest/"budgets.csv", index=False, float_format="%.14g")
    print(smaller.groupby(["cap", "method"])[["cost", "gain", "recall", "compromise"]].mean())
