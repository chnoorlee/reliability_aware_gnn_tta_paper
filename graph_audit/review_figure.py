"""Plot step-level measured results only. Run after review_report.py."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from referee import ROOT


def draw():
    path = ROOT / "report"
    rows = pd.read_csv(path/"targets.csv", dtype={"target": str})
    data = rows[rows.group == "elliptic"].copy()
    data["target"] = data.target.astype(int)
    steps = np.arange(35, 50)
    menus = pd.read_csv(ROOT/"scores/elliptic.csv")
    subset = menus[menus.method == "union"].groupby("target").u
    values = subset.agg(["mean", "min", "max"]).loc[steps]
    steps_csv = pd.read_csv(ROOT/"elliptic/steps.csv").set_index("step").loc[steps]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9.5,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.linewidth": .7, "axes.labelpad": 4,
                         "ytick.major.width": .6, "xtick.major.width": .6})
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.1, 1.1]})
    fig.subplots_adjust(left=.11, right=.985, top=.9, bottom=.123, hspace=.39)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".89", lw=.55)
        ax.set_xticks(steps)
        ax.set_xlim(34.4, 49.6)
    a, b, c = axes
    a.set_title("(a)  Nodes where any candidate disagrees", loc="left", fontsize=10.5)
    a.bar(steps, values["mean"], width=.55, color="#9CBEC8")
    a.vlines(steps, values["min"], values["max"], color="#274756", lw=1.4)
    a.axhline(64, color=".3", lw=1, ls="--")
    a.set_ylabel("Nodes")
    b.set_title("(b)  Change in accuracy", loc="left", fontsize=10.5)
    c.set_title("(c)  Change in illicit-class recall", loc="left", fontsize=10.5)
    for ax in (b, c):
        ax.set_ylabel("Change (pp)")
        ax.axhline(0, color=".5", lw=.7)
    names = [("prior", "Previous winner", "#53565A", "s", ":"),
             ("pilot", "Pilot", "#D55E00", "^", "--"),
             ("union", "Union", "#0072B2", "o", "-")]
    pivot = data.set_index(["method", "target"])
    for name, label, color, marker, style in names:
        panel = pivot.loc[name].loc[steps]
        for ax, y in [(b, panel.gain), (c, panel.recall - pivot.loc["fixed0"].loc[steps].recall)]:
            if not np.isfinite(y).all():
                raise ValueError(name)
            ax.plot(steps, y, lw=1.4, markersize=4.8, marker=marker, color=color,
                    markerfacecolor="white", linestyle=style, label=label)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               handlelength=3, columnspacing=2.8, bbox_to_anchor=(.54, 1))
    c.set_xticks(steps, [f"{t}\n({k})" for t, k in zip(steps, steps_csv.illicit, strict=True)],
                 fontsize=8.5)
    c.set_xlabel("Time step (number of labeled illicit transactions)")
    fig.savefig(path/"elliptic.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(path/"elliptic.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw()
