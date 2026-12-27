"""Build year-filtered ogbn-arxiv snapshots and separate annual label files."""
from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp

ROOT = Path("extension")
COUNTS = {2016: 16339, 2017: 21442, 2018: 29799, 2019: 39711, 2020: 8892}


def prepare():
    data = ROOT / "snapshots"
    labels = ROOT / "year_labels"
    data.mkdir(parents=True)
    labels.mkdir()
    years = np.loadtxt("raw/node_year.csv.gz", dtype=np.int32)
    edges = np.loadtxt("raw/edge.csv.gz", dtype=np.int32, delimiter=",")
    x = np.loadtxt("raw/node-feat.csv.gz", dtype=np.float32, delimiter=",")
    y = np.loadtxt("raw/node-label.csv.gz", dtype=np.int32)
    n = len(years)
    if (n != 169343 or x.shape != (n, 128) or not np.isfinite(x).all()
            or edges.shape != (1166243, 2) or edges.min() < 0 or edges.max() >= n
            or y.shape != years.shape or y.min() != 0 or y.max() != 39 or years.max() != 2020):
        raise ValueError("Unexpected OGB arrays")
    for t in range(2014, 2021):
        ids = np.flatnonzero(years <= t)
        now = years[ids] == t
        if t in COUNTS and now.sum() != COUNTS[t]:
            raise ValueError("Release count")
        keep = (years[edges] <= t).all(axis=1)
        local = np.searchsorted(ids, edges[keep])
        if not np.array_equal(ids[local], edges[keep]):
            raise ValueError("Node order")
        a = sp.csr_matrix((np.ones(len(local), dtype=np.float32), local.T), shape=(len(ids),)*2)
        a = a.maximum(a.T).tocsr()
        a.setdiag(0)
        a.eliminate_zeros()
        a.data.fill(1.)
        p = sp.diags(1 / np.maximum(a.sum(axis=1).A1, 1)) @ a
        base = x[ids]
        hop = p @ base
        features = np.concatenate([base, hop, p @ hop], axis=1)
        if not np.isfinite(features).all():
            raise ValueError("Invalid feature")
        record = dict(year=t, nodes=len(ids), directed_retained=len(local), sym_entries=a.nnz)
        if t < 2020:
            np.save(data / f"train_{t}.npy", features)
            np.save(data / f"history_{t}.npy", y[ids])
        if t in COUNTS:
            hist = np.flatnonzero(years[ids] < t)
            # The product uses only earlier years. No cohort labels enter this file.
            block = a[now][:, hist]
            vote = block @ np.eye(40, dtype=np.float32)[y[ids[hist]]]
            if not np.array_equal(vote.sum(1), np.diff(block.indptr)):
                raise ValueError("History counts")
            np.savez(data / f"release_{t}.npz", x=features[now], vote=vote, ids=ids[now])
            np.savez(labels / f"{t}_y.npz", y=np.eye(40, dtype=np.uint8)[y[ids[now]]])
            record.update(release=int(now.sum()), previous=len(hist),
                          no_history=int((vote.sum(1) == 0).sum()), historical_edges=block.nnz)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    prepare()
