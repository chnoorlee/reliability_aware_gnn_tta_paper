"""Sensitivity analysis of one-at-a-time tests at 64 labels. See NOMINATIONS.md."""
import numpy as np
import pandas as pd

from audit import SEEDS
from extension_report import GROUPS, KEY, check, equal
from extension_score import ROOT, load_inputs
from single import ACTION, adoption


def test_one(group, target, seed, pred, totals, correct, j):
    # j=0 means no review. The other five rows are distinct possible policies.
    d = int(np.count_nonzero(pred[j] != pred[0]))
    k = int(((correct[j] == 1) & (correct[0] == 0)).sum())
    m = int(np.count_nonzero(correct[j] != correct[0]))
    n = pred.shape[1]
    change = int(totals[j] - totals[0])
    check(2*k-m == change, "Changed count")
    p = adoption(d, m, k, min(64, d), group == "pooled_twitch")
    return dict(group=group, target=target, seed=seed, action=j, cost=min(64, d), d=d,
                decisive=m, wins=k, cover=p, fixed_gain=100*change/n, gain=p*100*change/n,
                positive=int(change > 0), false=p*(j != 0 and change <= 0),
                harm=p*(100*change < -n), fixed_harm=int(100*change < -n))


def collect(group):
    base = "rolling" if group == "refreshed" else group
    rows = []
    prior = {}
    for target in GROUPS[group]:
        for seed in SEEDS:
            path = ROOT / "pred" / base / f"{target}_{seed}.npz"
            pred, y = load_inputs(base, target, path)
            if group == "refreshed":
                pred = pred[[1, 0, 2, 3, 4, 5]]
            correct = y[np.arange(len(y)), pred]
            totals = correct.sum(1, dtype=np.int64)
            cases = [test_one(group, target, seed, pred, totals, correct, j) for j in range(6)]
            rows.extend(dict(r, policy=str(r["action"])) for r in cases[1:])
            if base == "rolling":
                if seed in prior:
                    rows.append(dict(cases[prior[seed]], policy="historical"))
                prior[seed] = int(totals.argmax())
    frame = pd.DataFrame(rows)
    original = pd.read_csv(ROOT / "single" / f"{group}.csv", dtype={"target": str})
    original = original[original.budget == 64].set_index(KEY).sort_index()
    nominated = frame[frame.policy == str(ACTION[group])].set_index(KEY).sort_index()
    check(nominated.index.equals(original.index), "Missing nomination")
    for col in ["gain", "fixed_gain", "cover", "cost", "false", "harm"]:
        equal(nominated[col], original[col], col)
    return frame


def main():
    data = pd.concat([collect(g) for g in GROUPS])
    check(len(data) == 515 and not data.duplicated(KEY + ["policy"]).any(), "Inventory")
    counts = data.groupby(["group", "policy"])
    mean = counts[["cost", "cover", "gain", "fixed_gain", "false", "harm", "fixed_harm"]].mean()
    mean["menus"] = counts.size()
    mean["positive"] = counts.positive.sum()
    out = ROOT / "nominations"
    out.mkdir()
    data.to_csv(out / "menus.csv", index=False, float_format="%.12g")
    mean.to_csv(out / "summary.csv", float_format="%.12g")
    print(mean.to_string())


if __name__ == "__main__":
    main()
