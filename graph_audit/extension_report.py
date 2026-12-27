"""Validate the complete extension and report equal-menu averages from CSV only."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit import REPS, SEEDS
from extension_score import BUDGETS, ROOT, TARGETS

GROUPS = {**TARGETS, "refreshed": TARGETS["rolling"]}
FIXED = ["source", *(f"fixed_{i}" for i in range(1, 6)), "oracle"]
SHARED = ["union", "binomial", "emp_union", "naive"]
UNIFORM = ["uniform", "emp_all", "plurality"]
PICKS = [f"pick_{i}" for i in range(6)] + ["pick_constant"]
KEY = ["group", "target", "seed"]
MENU = KEY + ["budget"]
MEAN = ["source_acc", "best_constant", "beats_constant", "oracle", "union_fraction", "reuse",
        "cost", "cover", "false", "harm", "improve", "gain", "accuracy", "union_diff"]
REPORT = ROOT / "report"


def check(ok, message):
    if not np.all(ok):
        raise ValueError(message)


def equal(x, y, message):
    check(np.isclose(x, y, atol=1e-9, rtol=1e-10), message)


def validate():
    parts = []
    expected = set()
    for group, targets in GROUPS.items():
        methods = SHARED + UNIFORM + (["expanded"] if group.startswith("pooled") else [])
        cells = [(0, m) for m in FIXED] + [(b, m) for b in BUDGETS for m in methods]
        parts.extend(pd.read_csv(p, dtype={"target": str})
                     for p in sorted((ROOT / "scores" / group).glob("*.csv")))
        expected.update((group, t, seed, b, m) for t in targets for seed in SEEDS for b, m in cells)
    data = pd.concat(parts, ignore_index=True).sort_values(MENU + ["method"]).reset_index(drop=True)
    check(len(data) == len(expected) == 5635 and set(zip(*(data[k] for k in MENU + ["method"]))) == expected,
          "Missing or duplicated score records")
    check(data.panel == data.target + "_" + data.seed.astype(str), "Menu identifier")
    check(np.isfinite(data.select_dtypes("number").drop(columns=["union_diff", "union_diff_mcse"])),
          "Invalid numerical input")
    check(data.groupby(KEY)[["source_acc", "best_constant", "oracle", "union_fraction", "reuse",
                             "n"]].nunique() == 1, "Inconsistent menu")
    check(data.accuracy.between(-1e-9, 100+1e-9) & data.union_fraction.between(0, 1)
          & data.reuse.between(0, 5) & (data.n > 0) & (data.mcse >= 0), "Domain")
    equal(data.accuracy, data.source_acc + data.gain, "Accuracy")
    check(data.draws == np.where(data.budget > 0, REPS, 1), "Simulation size")
    frame = np.where(data.method.isin(SHARED), np.rint(data.n*data.union_fraction), data.n)
    equal(data.cost, np.minimum(data.budget, frame), "Frame cost")
    counts = data[PICKS + ["replaced", "nonpositive", "harmed", "improved"]]
    check((counts >= 0) & (counts % 1 == 0), "Event counts")
    equal(data[PICKS].sum(axis=1), data.draws, "Selection counts")
    equal(data.pick_0, data.draws - data.replaced, "Incumbent count")
    check((data.harmed <= data.nonpositive) & (data.nonpositive + data.improved <= data.replaced),
          "Incompatible events")
    for rate, event in zip(["cover", "false", "harm", "improve"],
                           ["replaced", "nonpositive", "harmed", "improved"], strict=True):
        equal(data[rate], data[event] / data.draws, rate)
    fixed = data[data.budget == 0].pivot(index=KEY, columns="method", values="gain")[FIXED]
    equal(fixed.source, 0, "Reference")
    equal(fixed.oracle, fixed.iloc[:, :6].max(axis=1), "Best action")
    equal(data.oracle, fixed.oracle.reindex(pd.MultiIndex.from_frame(data[KEY])), "Oracle gain")
    ordinary = data[~data.method.isin(["expanded", "plurality"])]
    check(ordinary.pick_constant == 0, "Unexpected constant")
    effect = fixed.iloc[:, :6].reindex(pd.MultiIndex.from_frame(ordinary[KEY])).to_numpy()
    chosen = ordinary[PICKS[:6]].to_numpy()
    equal(ordinary.gain, (effect * chosen).sum(1) / ordinary.draws, "Action-weighted gain")
    delta = np.rint(effect * ordinary.n.to_numpy()[:, None] / 100).astype(int)
    delta[:, 0] = 0
    equal(ordinary.nonpositive, ((delta[:, 1:] <= 0)*chosen[:, 1:]).sum(1), "NP")
    equal(ordinary.harmed, ((100*delta < -ordinary.n.to_numpy()[:, None])*chosen).sum(1), "Harm")
    equal(ordinary.improved, ((100*delta > ordinary.n.to_numpy()[:, None])*chosen).sum(1), "Improve")
    sim = data[data.budget > 0]
    ref = sim[sim.method == "union"].set_index(MENU).gain
    equal(sim.union_diff, ref.reindex(pd.MultiIndex.from_frame(sim[MENU])).to_numpy() - sim.gain,
          "Paired contrasts")
    check(np.isfinite(sim.union_diff_mcse) & (sim.union_diff_mcse >= 0), "Paired errors")
    annual = data[(data.budget == 0) & data.group.isin(["rolling", "refreshed"])]
    old, new = [annual[annual.group == g].pivot(index=["target", "seed"], columns="method",
                                               values="accuracy") for g in ["rolling", "refreshed"]]
    equal(old[FIXED], new[["fixed_1", "source", *FIXED[2:]]], "Annual swap")
    frame = annual[annual.method == "source"].pivot(index=["target", "seed"], columns="group",
                                                   values="union_fraction")
    equal(frame["rolling"], frame["refreshed"], "Annual union")
    data["beats_constant"] = (data.source_acc > data.best_constant + 1e-9).astype(int)
    return data


def with_single(data):
    single = pd.concat([pd.read_csv(ROOT / "single" / f"{g}.csv", dtype={"target": str})
                        for g in GROUPS], ignore_index=True)
    base = data[data.method == "union"].drop(columns=["cover", "gain", "cost", "false", "harm", "improve"])
    merged = base.merge(single, on=MENU + ["n"], how="outer", validate="1:1", indicator=True)
    check((merged._merge == "both") & (merged.action == np.where(merged.group == "rolling", 1, 3)),
          "Nominated alternative")
    check((merged.d <= merged.n) & (merged.wins >= 0) & (merged.wins <= merged.decisive)
          & (merged.decisive <= merged.d) & merged.cover.between(-1e-10, 1 + 1e-10), "Single counts")
    equal(merged.cost, np.minimum(merged.d, merged.budget), "Single cost")
    equal(merged.fixed_gain, 100*(2*merged.wins - merged.decisive)/merged.n, "Single effect")
    equal(merged.gain, merged.fixed_gain*merged.cover, "Single gain")
    net = 2 * merged.wins - merged.decisive
    equal(merged["false"], merged.cover * (net <= 0), "Single NP")
    equal(merged.harm, merged.cover * (100*net < -merged.n), "Single harm")
    equal(merged.improve, merged.cover * (100*net > merged.n), "Single improvement")
    check(merged["false"] <= .05 + 1e-9, "Single null probability")
    fixed = data[data.method == np.where(data.group == "rolling", "fixed_1", "fixed_3")].set_index(KEY)
    equal(merged.fixed_gain, fixed.gain.reindex(pd.MultiIndex.from_frame(merged[KEY])), "Fixed action")
    merged["accuracy"] = merged.source_acc + merged.gain
    merged["union_diff"] = data[data.method == "union"].set_index(MENU).gain.reindex(pd.MultiIndex.from_frame(merged[MENU])).to_numpy() - merged.gain
    merged["union_diff_mcse"] = merged.mcse
    merged["mcse"] = 0.
    merged["method"] = "single"
    cols = MENU + ["method", *MEAN, "mcse", "union_diff_mcse"]
    return pd.concat([data[cols], merged[cols]], ignore_index=True)


def report(data, keys):
    groups = data.groupby(keys + ["method", "budget"], sort=True)
    means = groups[MEAN].mean()
    means["menus"] = groups.size()
    for field in ["mcse", "union_diff_mcse"]:
        means[field] = groups[field].agg(lambda x: np.linalg.norm(x) / len(x))
    return means.reset_index()


def figure(means):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "fixed", "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(7.0, 4.9))
    titles = ["Pooled Twitch", "Pooled citation networks", "Annual, two-year lag", "Annual, refreshed"]
    styles = [("union", "Union", "#005B70", "o", "-"), ("uniform", "All nodes", "#BA4B21", "s", "--"),
              ("single", "Single", "#664396", "^", "-.")]
    for i, (g, title, ax) in enumerate(zip(GROUPS, titles, grid.flat, strict=True)):
        ax.set_title(f"({chr(97+i)})  {title}", loc="left", fontsize=10)
        ax.grid(axis="y", lw=.5, color=".87")
        ax.axhline(0, color=".55", lw=.65)
        for key, label, color, marker, line in styles:
            sub = means[(means.group == g) & (means.method == key)].sort_values("budget")
            ax.plot(range(len(BUDGETS)), sub.gain, marker=marker, markersize=4, lw=1.6,
                    linestyle=line, color=color, markerfacecolor="white", label=label)
        ax.set_xticks(range(len(BUDGETS)), BUDGETS, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        if i % 2 == 0:
            ax.set_ylabel("Mean gain (pp)")
        if i >= 2:
            ax.set_xlabel("Label cap")
    fig.legend(*grid.flat[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3)
    fig.subplots_adjust(left=.11, bottom=.105, top=.84, right=.98, hspace=.48, wspace=.28)
    fig.savefig(REPORT / "followup.pdf", metadata={"CreationDate": None})
    fig.savefig(REPORT / "followup.svg", metadata={"Date": None})
    plt.close(fig)


def main():
    data = with_single(validate())
    means = report(data, ["group"])
    by_target = report(data, ["group", "target"])
    leave = []
    for g, targets in GROUPS.items():
        for t in targets:
            agg = report(data[(data.group == g) & (data.target != t)], ["group"])
            agg.insert(1, "excluded", t)
            leave.append(agg)
    REPORT.mkdir()
    for name, rows in (("summary", means), ("by_target", by_target), ("leave_one_out", pd.concat(leave))):
        rows.to_csv(REPORT / f"{name}.csv", index=False, float_format="%.12g")
    figure(means)
    print("Validated 5635 score records and 665 single-alternative probabilities.")


if __name__ == "__main__":
    main()
