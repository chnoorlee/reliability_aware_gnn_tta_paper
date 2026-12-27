"""Use the preceding cohort's winning action type as incumbent. See HISTORY.md."""
import argparse

import numpy as np
import pandas as pd

from audit import REPS, SEEDS
from extension_report import check, equal
from extension_score import BUDGETS, ROOT, load_inputs, score

OUT = ROOT / "history"
METHODS = ("union", "uniform", "emp_union", "emp_all", "binomial", "naive")


def history(seed):
    previous = None
    for t in range(2016, 2021):
        # The incumbent and tie order are determined before loading current labels.
        if previous is not None:
            order = [previous] + [j for j in range(6) if j != previous]
        path = ROOT / "pred" / "rolling" / f"{t}_{seed}.npz"
        pred, y = load_inputs("rolling", str(t), path)
        if previous is not None:
            for row in score("rolling", str(t), seed, pred[order], y):
                if row["method"] in METHODS:
                    row.update(group="history", incumbent=previous)
                    yield row
        correct = y[np.arange(len(y)), pred].sum(1, dtype=np.int64)
        previous = int(correct.argmax())


def summarize():
    data = pd.concat([pd.read_csv(p) for p in sorted((OUT/"parts").glob("*.csv"))])
    key = ["target", "seed", "method", "budget"]
    data = data.sort_values(key)
    expected = {(t, s, m, b) for t in range(2017, 2021) for s in SEEDS
                for m in METHODS for b in BUDGETS}
    check(len(data) == len(expected) and set(data[key].itertuples(index=False, name=None)) == expected,
          "History inventory")
    check((data.group == "history") & (data.draws == REPS), "History metadata")
    raw = pd.concat([pd.read_csv(p) for p in sorted((ROOT/"scores"/"rolling").glob("*.csv"))])
    original = raw.set_index(key)
    check(original.index.is_unique, "Duplicate rolling scores")
    baseline = original.loc[data.set_index(key).index]
    for column in ("n", "cost", "union_fraction"):
        equal(data[column].to_numpy(), baseline[column].to_numpy(), f"Unchanged {column}")
    names = ["source"] + [f"fixed_{j}" for j in range(1, 6)]
    base = raw[raw.budget == 0].pivot(index=["target", "seed"], columns="method", values="accuracy")[names]
    for (t, s), frame in data.groupby(["target", "seed"]):
        prior = int(base.loc[(t-1, s)].to_numpy().argmax())
        equal(frame.incumbent, prior, "Previous winner")
        order = [prior] + [j for j in range(6) if j != prior]
        values = base.loc[(t, s)].to_numpy()[order]
        equal(frame.source_acc, values[0], "Carried policy accuracy")
        equal(frame.oracle, values.max()-values[0], "Headroom")
        counts = frame[[f"pick_{j}" for j in range(6)]].to_numpy()
        check((counts >= 0) & (counts % 1 == 0), "Action counts")
        equal(counts.sum(1), REPS, "Draw count")
        equal(frame.accuracy, counts @ values / REPS, "Selected accuracy")
        equal(frame.gain, frame.accuracy-frame.source_acc, "Gain")
        equal(frame.mcse, np.sqrt((counts*(values-frame.accuracy.to_numpy()[:, None])**2).sum(1)
                                  / (REPS*(REPS-1))), "Gain error")
        net = np.rint((values-values[0])*frame.n.to_numpy()[:, None]/100)
        equal(frame.cover, 1-counts[:, 0]/REPS, "Coverage")
        equal(frame["false"], (counts[:, 1:]*(net[:, 1:] <= 0)).sum(1)/REPS, "NP")
        equal(frame.harm, (counts*(100*net < -frame.n.to_numpy()[:, None])).sum(1)/REPS, "Harm")
    for name, columns in [("summary", ["method", "budget"]), ("years", ["target", "method", "budget"])]:
        grouped = data.groupby(columns)
        out = grouped[["source_acc", "oracle", "cost", "gain", "accuracy", "cover", "false", "harm"]].mean()
        out["mcse"] = grouped.mcse.agg(lambda x: np.linalg.norm(x)/len(x))
        out["menus"] = grouped.size()
        out.to_csv(OUT/f"{name}.csv", float_format="%.12g")
    print("Checked", len(data), "history policy comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.report:
        summarize()
    else:
        if not 0 <= args.part < args.workers <= len(SEEDS):
            parser.error("Worker range")
        (OUT/"parts").mkdir(exist_ok=True, parents=True)
        rows = []
        for s in SEEDS[args.part::args.workers]:
            rows.extend(history(s))
            print(s, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(OUT/"parts"/f"{args.part}.csv", mode="x", index=False)
