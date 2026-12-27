"""Retrospective ridge comparisons under directed, historical propagation. See LAG.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from audit import REPS
from extension_report import check, equal
from extension_score import score
from single import adoption
from snapshots import COUNTS

OUT = Path("lagged")
RULES = ("union", "uniform", "emp_union", "emp_all")
CAP = 64


def ridge(x, label, new):
    mean, sd = x.mean(0), x.std(0).clip(min=1e-6)
    a = (x - mean) / sd
    bias = label.mean(0)
    weights = np.linalg.solve(a.T @ a + len(x) * np.eye(a.shape[1]), a.T @ (label - bias))
    return ((new - mean) / sd) @ weights + bias


def predict(old, new, labels, past, links):
    # Inputs contain no current labels or edges between new nodes.
    def normalize(a):
        return sp.diags(1. / np.maximum(a.sum(1).A1, 1)) @ a

    p, q = normalize(past), normalize(links)
    hop = p @ old
    train = np.hstack([old, hop, p @ hop])
    current = np.hstack([new, q @ old, q @ hop])
    votes = links @ labels
    # Separately compute each release row from the list of historical IDs.
    expected = np.zeros_like(current)
    expected[:, :128] = new
    for i in range(len(new)):
        ids = links.indices[links.indptr[i]:links.indptr[i+1]]
        if len(ids):
            expected[i, 128:256] = old[ids].mean(0)
            expected[i, 256:] = hop[ids].mean(0)
    np.testing.assert_allclose(current, expected, atol=1e-12, rtol=1e-12)
    equal(votes.sum(1), np.diff(links.indptr), "Earlier labels")
    g = ridge(train, labels, current)
    f = ridge(old, labels, new)
    local = np.where(votes.sum(1, keepdims=True) > 0, votes, g)
    scores = np.stack([g, f, (g+f)/2, 4*g+votes, local, 4*f+votes])
    check(np.isfinite(scores), "Nonfinite class scores")
    return scores.argmax(2).astype(np.int32)


def generate():
    OUT.mkdir()
    years = np.loadtxt("raw/node_year.csv.gz", dtype=np.int32)
    labels = np.loadtxt("raw/node-label.csv.gz", dtype=np.int32)
    x = np.loadtxt("raw/node-feat.csv.gz", delimiter=",")
    src, dst = np.loadtxt("raw/edge.csv.gz", delimiter=",", dtype=np.int32).T
    check(x.shape == (169343, 128) and len(years) == len(labels) == len(x), "Raw dimensions")
    ok = years[src] > years[dst]
    graph = sp.csr_matrix((np.ones(ok.sum()), (src[ok], dst[ok])), shape=(len(x),)*2)
    graph.data.fill(1.)
    onehot = np.eye(40, dtype=np.int8)[labels]
    rows, details = [], []
    for lag in (1, 2):
        for t, n in COUNTS.items():
            hist, now = np.flatnonzero(years <= t-lag), np.flatnonzero(years == t)
            check(len(now) == n and years[hist].max() == t-lag, "Release inventory")
            past, links = graph[hist][:, hist], graph[now][:, hist]
            i, j = past.nonzero()
            check(years[hist[i]] > years[hist[j]], "Invalid training edges")
            check(years[hist[links.indices]] <= t-lag, "Invalid release edges")
            pred = predict(x[hist], x[now], onehot[hist].astype(float), past, links)
            digest = hashlib.sha256(pred.astype("u1").tobytes()).hexdigest()
            truth = onehot[now]
            hit = truth[np.arange(n), pred]
            delta = hit[3] - hit[0]
            details.append(dict(lag=lag, year=t, training=len(hist), links=links.nnz,
                                empty=int((np.diff(links.indptr) == 0).sum()), digest=digest,
                                d=int((pred[3] != pred[0]).sum()), decisive=int((delta != 0).sum()),
                                wins=int((delta > 0).sum()), counts=hit.sum(1).tolist()))
            for r in score("rolling", str(t), lag, pred, truth):
                if r["budget"] > CAP:
                    break
                if r["budget"] == CAP and r["method"] in RULES:
                    rows.append(dict(lag=lag, year=t, method=r["method"], cost=r["cost"],
                                     gain=r["gain"], mcse=r["mcse"], **{
                                         f"p{k}": r[f"pick_{k}"] for k in range(6)}))
            print(t, lag, digest, flush=True)
    (OUT/"inventory.json").write_text(json.dumps(details, indent=2))
    pd.DataFrame(rows).to_csv(OUT/"draws.csv", index=False)


def report():
    items = json.loads((OUT/"inventory.json").read_text())
    menus = {(d["lag"], d["year"]): d for d in items}
    keys = {(lag, t) for lag in (1, 2) for t in COUNTS}
    check(len(items) == len(keys) and set(menus) == keys, "Menu inventory")
    draws = pd.read_csv(OUT/"draws.csv").set_index(["lag", "year", "method"])
    expected = {(lag, t, m) for lag, t in keys for m in RULES}
    check(len(draws) == len(expected) and set(draws.index) == expected, "Draw inventory")
    rows = []
    for (lag, t), d in sorted(menus.items()):
        n = COUNTS[t]
        counts = np.array(d["counts"])
        check(counts.shape == (6,) and counts.dtype.kind == "i", "Classifiers")
        check((counts >= 0) & (counts <= n), "Accuracy range")
        gains = 100 * (counts-counts[0]) / n
        equal(counts[3]-counts[0], 2*d["wins"]-d["decisive"], "Mixture gain")
        # This nominated action alone supplies at least CAP disagreements
        # in each benchmark cohort, so both sampling frames have full cost.
        check(CAP <= d["d"] <= n, "Check the query cost for a smaller frame")
        prob = adoption(d["d"], d["decisive"], d["wins"], min(CAP, d["d"]), False)
        row = dict(lag=lag, year=t, accuracy=100*counts[0]/n, oracle=gains.max(),
                   single=prob*gains[3], nomination=gains[3], best=int(counts.argmax()))
        if (lag, t-lag) in menus:
            q = int(np.argmax(menus[lag, t-lag]["counts"]))
            row.update(history_choice=q, historical=gains[q])
        for method in RULES:
            draw = draws.loc[(lag, t, method)]
            picks = draw[[f"p{i}" for i in range(6)]].to_numpy()
            check((picks >= 0) & (picks % 1 == 0), "Pick count")
            equal(picks.sum(), REPS, "Draw count")
            equal(draw.cost, CAP, "Query cost")
            mean = picks @ gains / REPS
            se = np.sqrt(picks @ ((gains - mean)**2) / (REPS * (REPS-1)))
            equal([draw.gain, draw.mcse], [mean, se], "Simulation")
            row.update({method: mean, method+"_se": se})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"years.csv", index=False, float_format="%.12g")
    cols = ["accuracy", "oracle", "nomination", "single", *RULES]
    result = table.groupby("lag")[cols].mean()
    for method in RULES:
        name = method + "_se"
        result[name] = table.groupby("lag")[name].agg(lambda x: np.linalg.norm(x)/len(x))
    result.to_csv(OUT/"summary.csv", float_format="%.12g")
    paired = table.dropna(subset=["historical"])
    count = paired.groupby("lag").size()
    check(count.to_dict() == {1: 4, 2: 3}, "History years")
    matched = paired.groupby("lag")[cols + ["historical"]].mean()
    matched.insert(0, "years", count)
    matched.to_csv(OUT/"matched.csv", float_format="%.12g")
    print("Verified", len(items), "menus and", len(draws)*REPS, "simulated decisions")
    print(result.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    if parser.parse_args().report:
        report()
    else:
        generate()
