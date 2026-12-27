"""Validate aggregate decisions and regenerate tables from the third supplement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit
from referee import GROUPS, N, ROOT
from single import adoption

KEYS = ["group", "target", "seed"]
PROBS = [f"prob{j}" for j in range(6)]
MC = {"union", "binomial", "loose", "alpha", "empirical", "pilot", "zero"}


def read(path):
    return pd.read_csv(path, dtype={"target": str})


def read_all(folder):
    return pd.concat([read(ROOT/folder/f"{g}.csv") for g in GROUPS], ignore_index=True)


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=2e-10)


def check_replay(scores):
    for group in GROUPS[:5]:
        path = Path("extension") / ("history/parts" if group == "history" else f"scores/{group}")
        data = pd.concat([read(p) for p in sorted(path.glob("*.csv"))])
        for method, orig in (("union", "union"), ("binomial", "binomial"), ("empirical", "emp_union")):
            new = scores[(scores.group == group) & (scores.method == method)].sort_values(KEYS)
            old = data[(data.budget == 64) & (data.method == orig)].sort_values(KEYS)
            check(new[KEYS].values == old[KEYS].values, "Mismatched identifiers")
            eq(new[PROBS].values*audit.REPS, old[[f"pick_{i}" for i in range(6)]].values)
            eq(new["gain"].values, old["gain"].values)
    print("Union, binomial and empirical choices agree with all 115 earlier menus")


def check_graphs(scores, graphs):
    fixed = scores[scores.group == "elliptic"].pivot(
        index=KEYS, columns="method", values="accuracy")
    ref = scores[(scores.group == "elliptic") & (scores.method == "union")].set_index(KEYS)
    check(len(graphs) == 150 and not graphs.duplicated(KEYS+["weighted"]).any(),
          "Graph contrast inventory")
    for w in (0, 1):
        g = graphs[graphs.weighted == w].set_index(KEYS).sort_index()
        check(g.index.equals(fixed.index), "Missing graph contrast")
        eq(g.n, ref.loc[g.index, "n"])
        check((g.wins >= 0) & (g.wins <= g.d) & (g.d <= g.n), "Graph counts")
        eq(g.frac, g.d/g.n)
        eq(g.gain, fixed[f"fixed{2*w}"]-fixed[f"fixed{2*w+1}"])
        eq(g.gain, 100*(2*g.wins-g.d)/g.n)
        eq(g.cover, [adoption(r.d, r.d, r.wins, min(64, r.d), True) for r in g.itertuples()])
        eq(g.tested, g.gain*g.cover)


def validate(scores, caps, counts):
    manifest = json.loads((ROOT/"elliptic/manifest.json").read_text())
    check(len(manifest["output_sha256"]) == 80, "Prediction inventory")
    eq(read(ROOT/"elliptic/steps.csv").query("step >= 35")[["licit", "illicit"]].sum(), [15587, 1083])
    check(len(read(ROOT/"elliptic/fits.csv")) == 20, "Fit inventory")
    keys = {key: part for key, part in scores.groupby(KEYS)}
    hist = dict(list(read_all("histogram").groupby(KEYS)))
    single = dict(list(read_all("single").groupby(KEYS)))
    check(set(keys) == set(hist) == set(single), "Different menu inventories")
    check([sum(k[0] == g for k in keys) for g in GROUPS] == list(N), "Missing menu")
    check(len(counts) == len(keys) and not counts.duplicated(KEYS).any(), "Count inventory")
    check((caps.cost <= caps.budget).all() and (caps.cost >= 0).all(), "Cap violation")
    check(not caps.duplicated(KEYS+["method", "budget"]).any(), "Duplicate cap")
    check(len(caps) == 115*5 + 150*(6+3*4), "Budget inventory")
    base_caps = {(64, t) for t in ("union", "binomial", "pilot8", "pilot16", "pilot32")}
    extra = {(64, "uniform")} | {(b, m) for b in (8, 16, 32)
                                for m in ("union", "binomial", "uniform", f"pilot{b//4}")}
    by_cap = dict(list(caps.groupby(KEYS)))
    check(set(by_cap) == set(keys), "Budget keys")
    check(not scores.duplicated(KEYS+["method"]).any(), "Duplicate method")
    check((scores.cost.between(0, 64)).all(), "Label cost")
    for key, part in keys.items():
        g, t, s = key
        required = base_caps | extra if g in ("elliptic", "carried") else base_caps
        cap = by_cap[key]
        check(set(zip(cap.budget, cap.method, strict=True)) == required, "Budget methods")
        df = part.set_index("method")
        ref = df.loc["union"]
        base = int(ref.incumbent)
        order = [base]+[j for j in range(6) if j != base]
        fixed = df.loc[[f"fixed{i}" for i in order]]
        expected = set(fixed.index) | MC | {"random"}
        if pd.notna(ref.prior):
            expected.update(("prior", "tested_prior"))
        check(set(df.index) == expected, "Methods")
        p = df[PROBS].values
        check((p >= 0) & (p <= 1), "Invalid probability")
        eq(p.sum(1), 1)
        eq(df.gain, p @ fixed.gain)
        eq(df.accuracy, p @ fixed.accuracy)
        eq(df.cover, 1-p[:, 0])
        eq(df.np, p[:, 1:] @ (fixed.gain.values[1:] <= 0))
        eq(df.harm, p @ (np.rint(fixed.gain.values*ref.n/100)*100 < -ref.n))
        eq(df.oracle, fixed.gain.max())
        if g in ("elliptic", "carried"):
            eq(df.recall, p @ fixed.recall)
            check(ref.positives > 0, "Undefined minority recall")
        sim = df.loc[sorted(MC)]
        eq(sim[PROBS]*audit.REPS, np.rint(sim[PROBS]*audit.REPS))
        variance = np.sum(sim[PROBS].values*(fixed.gain.values-sim.gain.values[:, None])**2, axis=1)
        eq(sim.mcse, np.sqrt(variance/(audit.REPS-1)))
        h = hist[key]
        weights = h["count"].values
        code = np.array([list(map(int, pat[1:])) for pat in h.pattern]).T
        check(code.shape == (5, len(weights)) and not h.pattern.duplicated().any(), "Pattern shape")
        check(np.isin(code, [0, 1, 2, 3]) & (weights > 0), "Invalid histogram")
        eq(weights.sum(), ref.n)
        eq(weights[code.any(0)].sum(), ref.u)
        eq(100*(np.where(code, code-2, 0) @ weights)/ref.n, fixed.gain.values[1:])
        r = single[key].set_index("row").loc[order[1:]]
        eq(r.d, (code > 0) @ weights)
        eq(r.decisive, ((code == 1) | (code == 3)) @ weights)
        eq(r.wins, (code == 3) @ weights)
        eq(r.cost, np.minimum(64, r.d))
        binary = g in ("elliptic", "carried", "pooled_twitch")
        eq(r.cover, [adoption(a.d, a.decisive, a.wins, a.cost, binary) for a in r.itertuples()])
        eq(df.loc["random", PROBS[1:]].values.astype(float), r.cover/5)
        eq(df.loc["random", "cost"], r.cost.mean())
        if pd.notna(ref.prior):
            hist_id = int(ref.prior)
            eq(df.loc["prior", "gain"], df.loc[f"fixed{hist_id}", "gain"])
            eq(df.loc["tested_prior", "gain"], 0 if hist_id == base else r.loc[hist_id, "gain"])
    union = scores[scores.method == "union"].set_index(KEYS).sort_index()
    loose = scores[scores.method == "loose"].set_index(KEYS).sort_index()
    recorded = counts.set_index(KEYS).sort_index()
    check(recorded.index.equals(union.index), "Decision counts")
    eq(recorded.tie_changes, loose.changes)
    check((recorded.tie_changes >= 0) & (recorded.tie_changes <= recorded.tie_tails)
          & (recorded.tie_tails <= recorded.tested), "Tie counts")
    binary = recorded.index.get_level_values("group").isin(["pooled_twitch", "elliptic", "carried"])
    eq(recorded.loc[binary, "tie_tails"], 0)
    rates = scores.pivot(index=KEYS, columns="method", values="cover")
    eq(recorded.corrected_picks, audit.REPS*(rates.pilot-rates.zero))
    eq(recorded.draws, audit.REPS)
    eq(recorded.tested, audit.REPS*5)
    eq(recorded.census, (union.u <= 64).astype(int))
    matched = caps[(caps.budget == 64) & caps.method.isin(("union", "binomial", "pilot16"))].copy()
    matched.method = matched.method.replace({"pilot16": "pilot"})
    ix = KEYS+["method"]
    fields = ["cost", "gain", "mcse", "cover", "np", "changes"]
    eq(matched[fields], scores.set_index(ix).loc[matched.set_index(ix).index, fields])
    print("Verified", len(keys), "menus,", len(scores), "policy rows,", len(caps), "budget rows")


def aggregate(data, keys):
    values = ["cost", "gain", "cover", "np", "changes"]
    values += [x for x in ("base", "oracle", "accuracy", "recall", "harm", "compromise",
                          "residual_loss", "residual_np") if x in data]
    grouped = data.groupby(keys, sort=True)
    result = grouped[values].mean()
    result["menus"] = grouped.size()
    for k in ("mcse", "pair_se"):
        result[k] = grouped[k].agg(lambda v: np.linalg.norm(v)/len(v))
    for k in ("changes", "residual_loss", "residual_np"):
        if k in data:
            result[k] = grouped[k].sum(min_count=1)
    return result.reset_index()


def main(original):
    scores, caps, counts = map(read_all, ("scores", "caps", "counts"))
    validate(scores, caps, counts)
    if original:
        check_replay(scores)
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    temporal = scores[scores.group.isin(("elliptic", "carried"))].copy()
    temporal["room"] = temporal.oracle > 0
    graphs = read(ROOT/"graphs/elliptic.csv")
    check_graphs(scores, graphs)
    results = {
        "summary": aggregate(scores, ["group", "method"]),
        "targets": aggregate(scores, ["group", "target", "method"]),
        "sensitivity": aggregate(caps, ["group", "budget", "method"]),
        "room": aggregate(temporal, ["group", "room", "method"]),
        "changes": counts.groupby("group", as_index=False).sum(numeric_only=True).drop(columns="seed"),
        "graph": graphs.groupby("weighted", as_index=False)[["frac", "gain", "cover", "tested"]].mean(),
    }
    for name, data in results.items():
        data.to_csv(out/f"{name}.csv", index=False, float_format="%.12g")
    print("Wrote", len(results), "summary files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true", help="Also verify against extension/ CSVs")
    main(parser.parse_args().original)
