"""Leave one destination graph out. Each job fits two source-only classifiers."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F

from optimized import Propagate
from train import CACHE, GROUPS, ROOT, SEEDS, csr_tensor
from twitch_io import file_sha256, load_public, write_npz_once


def features(group, name):
    """Return normalized full features and the within-graph neighbor average."""
    if group == "twitch":
        raw, edges = load_public(ROOT / "data", name)
        adjacency = sp.csr_matrix((np.ones(edges.shape[1]), tuple(edges)),
                                  shape=(len(raw), len(raw)))
        width = 3170
    else:
        path = ROOT / "incoming_citation" / f"{name}.mat"
        ref = json.loads(Path("citation_sources.json").read_text())["files"][path.name]
        if file_sha256(path) != ref["sha256"]:
            raise ValueError(f"Unexpected input file {path}")
        mat = loadmat(path, variable_names=["attrb", "network"])
        raw, adjacency = mat["attrb"], mat["network"]
        width = 6775
    x = sp.csr_matrix(raw, dtype=np.float32)
    if x.shape[1] != width or not np.isfinite(x.data).all():
        raise ValueError(f"Invalid features for {name}")
    a = adjacency.maximum(adjacency.T).tocsr().astype(np.float32)
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1
    n = x.shape[0]
    with np.load(CACHE / group / f"{name}.npz") as data:
        if data["x"].shape[0] != n or a.shape != (n, n):
            raise ValueError(f"Inconsistent node counts in {name}")
        prepared = sp.csr_matrix((np.ones(a.nnz), (data["row"], data["col"])), shape=a.shape)
        if (a != prepared).nnz:
            raise ValueError(f"Inconsistent graph in {name}")
    norms = np.sqrt(x.multiply(x).sum(axis=1).A1)
    x = sp.diags(1 / np.maximum(norms, 1e-8)) @ x
    p = sp.diags(1 / np.maximum(a.sum(axis=1).A1, 1)) @ a
    print(json.dumps(dict(graph=name, features=x.shape, nonzero=x.nnz, edges=a.nnz)), flush=True)
    return x, p


def operators(x, p):
    return csr_tensor(x), csr_tensor(x.T), csr_tensor(p), csr_tensor(p.T)


def source_pool(group, target, public):
    names = [name for name in GROUPS[group] if name != target]
    nc = 2 if group == "twitch" else 5
    labels, sizes = [], []
    for name in names:
        n = public[name][0].shape[0]
        with np.load(CACHE / group / f"{name}_y.npz") as data:
            y = data["y"]
        if (y.shape != (n, nc) or not np.isin(y, (0, 1)).all() or not y.any(axis=1).all()
                or (nc == 2 and not (y.sum(axis=1) == 1).all())):
            raise ValueError(f"Invalid source supervision for {name}")
        labels.append(y)
        sizes.append(n)
    y = torch.tensor(np.vstack(labels), dtype=torch.float32)
    y /= y.sum(dim=1, keepdim=True)
    x = sp.vstack([public[name][0] for name in names], format="csr")
    p = sp.block_diag([public[name][1] for name in names], format="csr")
    return operators(x, p), y, sizes


def split(sizes, seed):
    rng = np.random.default_rng(10000 + seed)
    train, valid = [], []
    offset = 0
    for size in sizes:
        order = offset + rng.permutation(size)
        cut = int(0.8 * size)
        train.append(order[:cut])
        valid.append(order[cut:])
        offset += size
    return torch.from_numpy(np.concatenate(train)), torch.from_numpy(np.concatenate(valid))


class Model(nn.Module):
    def __init__(self, width, classes, graph):
        super().__init__()
        self.graph = graph
        self.weight = nn.Parameter(torch.empty(width, 64 if graph else 32))
        nn.init.uniform_(self.weight, -1 / math.sqrt(width), 1 / math.sqrt(width))
        self.bn = nn.BatchNorm1d(32, momentum=1.)
        self.head = nn.Linear(32, classes)

    def hidden(self, data):
        x, xt, p, pt = data
        z = Propagate.apply(x, xt, self.weight)
        if self.graph:
            # X W0 + P (X W1) avoids materializing a wide, less sparse P X.
            z = z[:, :32] + Propagate.apply(p, pt, z[:, 32:].contiguous())
        return F.relu(self.bn(z))


def fit(source, destination, seed, graph):
    ops, y, sizes = source
    tr, va = split(sizes, seed)
    torch.manual_seed(seed)
    model = Model(ops[0].shape[1], y.shape[1], graph)
    opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.0005)
    best, at = float("inf"), 0
    # Only the head input is dropped. Reuse each full-source hidden matrix
    # for dropout-free validation and the next training step.
    h = model.hidden(ops)
    for epoch in range(1, 61):
        opt.zero_grad()
        loss = F.cross_entropy(model.head(F.dropout(h[tr], p=.4)), y[tr])
        loss.backward()
        opt.step()
        h = model.hidden(ops)
        with torch.no_grad():
            value = F.cross_entropy(model.head(h[va]), y[va]).item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite validation loss")
        if value < best:
            best, at, state = value, epoch, copy.deepcopy(model.state_dict())
        if epoch - at >= 10:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        frozen = model.head(model.hidden(destination)).softmax(1)
        model.bn.train()
        adapted = model.head(model.hidden(destination)).softmax(1)
    if not (torch.isfinite(frozen).all() and torch.isfinite(adapted).all()):
        raise FloatingPointError("Nonfinite target output")
    return frozen, adapted, dict(epoch=at, stop=epoch, valid_loss=best, train=len(tr), valid=len(va))


def run(group, target, seeds, public):
    source = source_pool(group, target, public)
    dest = operators(*public[target])
    for seed in seeds:
        start = time.monotonic()
        mlp, mlp_bn, m = fit(source, dest, seed, False)
        graph, graph_bn, g = fit(source, dest, seed, True)
        ensemble = (mlp + graph) / 2
        stats = (mlp_bn + graph_bn) / 2
        smooth = (ensemble + dest[2] @ ensemble) / 2
        scores = torch.stack([ensemble, mlp, graph, stats, smooth, graph_bn])
        path = Path("extension/pred") / f"pooled_{group}" / f"{target}_{seed}.npz"
        write_npz_once(path, pred=scores.argmax(2).numpy().astype(np.uint8))
        print(json.dumps(dict(group=group, target=target, seed=seed, mlp=m, graph=g,
                              shape=list(scores.shape), sha256=file_sha256(path),
                              elapsed_s=time.monotonic() - start)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.part < args.workers:
        parser.error("Expected 0 <= part < workers")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for group, names in GROUPS.items():
        public = {name: features(group, name) for name in names}
        tasks = [(target, seed) for target in names for seed in SEEDS]
        assigned = tasks[args.part::args.workers]
        for target in names:
            seeds = [seed for name, seed in assigned if name == target]
            if seeds:
                run(group, target, seeds, public)


if __name__ == "__main__":
    main()
