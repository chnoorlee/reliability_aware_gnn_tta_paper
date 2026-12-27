"""Fit the temporal comparison menus in ELLIPTIC.md. No policy evaluation."""
import copy
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "classes": "93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493",
    "edgelist": "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e",
    "features": "fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0",
}
SEEDS = (11, 17, 23, 31, 47)
ROWS = ("graph", "local", "weighted_graph", "weighted_local", "average", "constant")
STEPS = range(34, 50)  # 34 is validation history only.


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inputs():
    paths = {key: Path("elliptic") / f"elliptic_txs_{key}.csv" for key in DIGESTS}
    for key, path in paths.items():
        if sha256(path) != DIGESTS[key]:
            raise ValueError(f"Unexpected input version: {path}")
    features = pd.read_csv(paths["features"], header=None, usecols=range(95), index_col=0)
    classes = pd.read_csv(paths["classes"], index_col="txId")
    edges = pd.read_csv(paths["edgelist"])
    ids = features.index
    if (len(ids) != 203769 or not ids.is_unique or len(classes) != len(ids)
            or not classes.index.is_unique or not ids.isin(classes.index).all()):
        raise ValueError("Each transaction must have exactly one class record")
    labels = classes.loc[ids, "class"].map({"unknown": -1, "2": 0, "1": 1})
    if labels.isna().any():
        raise ValueError("Unexpected class code")
    labels = labels.to_numpy(dtype=np.int64)
    if np.bincount(labels + 1).tolist() != [157205, 42019, 4545]:
        raise ValueError("Unexpected class counts")
    time = features.pop(1).to_numpy()
    if not np.array_equal(np.unique(time), np.arange(1, 50)):
        raise ValueError("Expected all 49 time steps")
    src = ids.get_indexer(edges["txId1"])
    dst = ids.get_indexer(edges["txId2"])
    if len(src) != 234355 or np.any(src < 0) or np.any(dst < 0):
        raise ValueError("Edge count or endpoints invalid")
    if np.any(time[src] != time[dst]):
        raise ValueError("Cross-step edges present")
    adj = csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(ids), len(ids)))
    adj = adj.maximum(adj.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data.fill(1.)
    degree = adj.getnnz(axis=1)
    x = features.to_numpy(dtype=np.float64)
    if x.shape != (len(ids), 93) or not np.isfinite(x).all():
        raise ValueError("Invalid local features")
    train = (time <= 29) & (labels >= 0)
    scale = x[train].std(axis=0)
    x = (x - x[train].mean(axis=0)) / np.where(scale < 1e-8, 1., scale)
    neighbors = (adj @ x) / np.maximum(degree, 1)[:, None]
    known = labels >= 0
    local = torch.from_numpy(x[known].astype(np.float32))
    graph = torch.cat((local, torch.from_numpy(neighbors[known].astype(np.float32))), dim=1)
    counts = []
    for step in range(1, 50):
        in_step = time == step
        freq = np.bincount(labels[in_step] + 1, minlength=3)
        counts.append(dict(step=step, unknown=int(freq[0]), licit=int(freq[1]),
                           illicit=int(freq[2]), isolates=int(np.sum(degree[in_step] == 0)),
                           undirected_edges=int(degree[in_step].sum() // 2)))
    return local, graph, torch.from_numpy(labels[known]), time[known], counts


def fit(x, y, time, seed, weighted):
    train = time <= 29
    valid = (time >= 30) & (time <= 34)
    xt, yt = x[train], y[train]
    xv, yv = x[valid], y[valid]
    weights = yt.bincount(minlength=2).float().reciprocal() if weighted else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=.005, weight_decay=.0005)
    best, epoch_best, state = float("inf"), 0, None
    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xt), yt)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val = criterion(model(xv), yv).item()
        if not np.isfinite([val, loss.item()]).all():
            raise ArithmeticError("Non-finite loss")
        if val < best:
            best, epoch_best, state = val, epoch, copy.deepcopy(model.state_dict())
        if epoch - epoch_best >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        prob = torch.softmax(model(x[time >= 34]), dim=1)
        if not torch.isfinite(prob).all():
            raise ArithmeticError("Non-finite predictions")
    return prob, dict(best_loss=best, best_epoch=epoch_best, epochs=epoch)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path("review/elliptic")
    dest.mkdir(parents=True, exist_ok=False)
    local, graph, y, time, counts = inputs()
    pd.DataFrame(counts).to_csv(dest / "steps.csv", index=False)
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, torch=torch.__version__, cpu_threads=torch.get_num_threads(),
                input_sha256=DIGESTS, protocol_sha256=sha256(HERE / "ELLIPTIC.md"),
                script_sha256=sha256(Path(__file__)), rows=ROWS, seeds=SEEDS, output_sha256={})
    print(json.dumps(meta), flush=True)
    majority = y[time <= 29].bincount().argmax().item()
    selected = time >= 34
    step_ids = time[selected]
    truth = np.eye(2, dtype=np.int8)[y[selected].numpy()]
    details = []
    for seed in SEEDS:
        probs = []
        for i, x in enumerate((graph, local, graph, local)):
            p, info = fit(x, y, time, seed, i >= 2)
            probs.append(p)
            record = dict(seed=seed, model=ROWS[i], **info)
            details.append(record)
            print(json.dumps(record), flush=True)
        probs.append((probs[0] + probs[1]) / 2)
        pred = np.stack([p.argmax(1).numpy() for p in probs]
                        + [np.full(len(step_ids), majority)]).astype(np.int8)
        for step in STEPS:
            idx = step_ids == step
            if not idx.any():
                raise ValueError(f"No known classes at step {step}")
            path = dest / f"{step}_{seed}.npz"
            np.savez_compressed(path, pred=pred[:, idx], y=truth[idx])
            with np.load(path, allow_pickle=False) as check:
                if not (np.array_equal(check["pred"], pred[:, idx])
                        and np.array_equal(check["y"], truth[idx])):
                    raise IOError(f"Array verification failed: {path}")
            meta["output_sha256"][path.name] = sha256(path)
    pd.DataFrame(details).to_csv(dest / "fits.csv", index=False)
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(meta['output_sha256'])} files", flush=True)


if __name__ == "__main__":
    main()
