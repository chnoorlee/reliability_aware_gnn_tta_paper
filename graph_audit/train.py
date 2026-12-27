"""Train a source at a time. Only the origin label file is opened in fit()."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F
from twitch_io import DOMAINS, file_sha256, load_public

GROUPS = {"twitch": DOMAINS, "citation": ("ACMv9", "Citationv1", "DBLPv7")}
SEEDS = (11, 17, 23, 31, 47)
MODELS = ("gcn", "sage")
ADAPTERS = ("stats", "affine", "proto", "smooth", "full")
ROOT = Path("inputs")
CACHE = Path("prepared")
OUT = Path("predictions")


def csr_tensor(a):
    a = a.tocsr().astype(np.float32)
    a.sort_indices()
    return torch.sparse_csr_tensor(a.indptr.astype(np.int64), a.indices.astype(np.int64),
                                   a.data, size=a.shape)


def prepare(group):
    out = CACHE / group
    out.mkdir(parents=True, exist_ok=True)
    for name in GROUPS[group]:
        if group == "twitch":
            root = ROOT / "data"
            x, edges = load_public(root, name)
            meta = json.loads((root / "manifest.json").read_text())["domains"][name]
            path = root / meta["labels_path"]
            if file_sha256(path) != meta["labels_sha256"]:
                raise ValueError(name)
            y = np.eye(2, dtype=np.uint8)[np.load(path)["labels"]]
            a = sp.csr_matrix((np.ones(edges.shape[1]), tuple(edges)), shape=(len(x), len(x)))
        else:
            raw = loadmat(ROOT / "incoming_citation" / (name + ".mat"))
            x, a, y = raw["attrb"], raw["network"], raw["group"]
        if not (np.isin(y, [0, 1]).all() and (y.sum(1) > 0).all() and len(x) == len(y)):
            raise ValueError("Unexpected target format")
        a = a.maximum(a.T).tocsr().astype(np.float32)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data[:] = 1
        deg = a.sum(1).A1
        # Same deterministic signed feature map in every domain of a collection.
        rng = np.random.default_rng(1227)
        dim = x.shape[1]
        col = rng.integers(256, size=dim)
        sign = rng.choice([-1., 1.], size=dim).astype(np.float32)
        sketch = sp.csr_matrix((sign, (np.arange(dim), col)), shape=(dim, 256))
        x = (sp.csr_matrix(x, dtype=np.float32) @ sketch).toarray()
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        np.savez(out / f"{name}.npz", x=x, row=a.nonzero()[0], col=a.nonzero()[1])
        np.savez(out / f"{name}_y.npz", y=y.astype(np.uint8))
        print(group, name, len(y), a.nnz, int((deg == 0).sum()), int((y.sum(1)>1).sum()), flush=True)


def graph(group, name):
    with np.load(CACHE / group / f"{name}.npz") as data:
        x = torch.from_numpy(data["x"])
        r, c = data["row"], data["col"]
    a = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(x), len(x)))
    avg = sp.diags(1 / np.maximum(1, a.sum(1).A1)) @ a
    loop = a + sp.eye(len(x), dtype=np.float32)
    d = sp.diags(1 / np.sqrt(loop.sum(1).A1))
    return x, csr_tensor(d @ loop @ d), csr_tensor(avg)


class Net(nn.Module):
    def __init__(self, sage, nc):
        super().__init__()
        self.sage = sage
        self.linears = nn.ModuleList(nn.Linear(w * (1 + sage), 32, bias=False) for w in (256, 32))
        self.norms = nn.ModuleList(nn.BatchNorm1d(32) for _ in range(2))
        self.head = nn.Linear(32, nc)

    def forward(self, data):
        x, sym, avg = data
        for lin, bn in zip(self.linears, self.norms):
            if self.sage:
                x = lin(torch.cat((x, avg @ x), dim=1))
            else:
                x = sym @ lin(x)
            x = F.dropout(F.relu(bn(x)), 0.4, training=self.training)
        return self.head(x), x


def entropy(z):
    return -(z.softmax(1) * z.log_softmax(1)).sum(1)


def candidates(source, data):
    source.eval()
    with torch.no_grad():
        z, h = source(data)
        # Fixed-size low-entropy pseudo-support with a unit head-weight anchor.
        ent = entropy(z)
        pred = z.argmax(1)
        weights = []
        for j, prior in enumerate(source.head.weight):
            ids = torch.where(pred == j)[0]
            keep = ids[ent[ids].argsort(stable=True)[:20]]
            support = F.normalize(h[keep], dim=1).sum(0) + F.normalize(prior, dim=0)
            weights.append(F.normalize(support, dim=0))
        proto = h @ torch.stack(weights).T
        smooth = (z + data[2] @ z) / 2
    model = copy.deepcopy(source)
    model.requires_grad_(False)
    for bn in model.norms:
        bn.train()
        bn.requires_grad_(True)
    with torch.no_grad():
        stats = model(data)[0]
    opt = torch.optim.Adam(model.norms.parameters(), lr=0.001)
    for _ in range(10):
        opt.zero_grad()
        entropy(model(data)[0]).mean().backward()
        opt.step()
    with torch.no_grad():
        affine = model(data)[0]
    model = copy.deepcopy(source)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(10):
        opt.zero_grad()
        entropy(model(data)[0]).mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    with torch.no_grad():
        full = model(data)[0]
        out = torch.stack([z, stats, affine, proto, smooth, full])
        if not torch.isfinite(out).all():
            raise FloatingPointError("Non-finite candidate")
        return out.numpy()


def fit(group, origin, backbone, seed, graphs):
    start = time.perf_counter()
    torch.manual_seed(seed)
    y = torch.tensor(np.load(CACHE / group / f"{origin}_y.npz")["y"], dtype=torch.float32)
    y /= y.sum(1, keepdim=True)
    idx = np.random.default_rng(10000 + seed).permutation(len(y))
    tr, va = np.split(idx, [int(.8 * len(y))])
    net = Net(backbone == "sage", y.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=.01, weight_decay=.0005)
    best, epoch_best = float("inf"), 0
    for epoch in range(1, 101):
        net.train()
        optimizer.zero_grad()
        z = net(graphs[origin])[0]
        F.cross_entropy(z[tr], y[tr]).backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            loss = float(F.cross_entropy(net(graphs[origin])[0][va], y[va]))
            if not np.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            if loss < best:
                best, epoch_best, state = loss, epoch, copy.deepcopy(net.state_dict())
            if epoch - epoch_best >= 15:
                break
    net.load_state_dict(state)
    out = OUT / group
    out.mkdir(exist_ok=True, parents=True)
    for dest, data in graphs.items():
        if dest != origin:
            path = out / f"{origin}_{dest}_{backbone}_{seed}.npz"
            logits = candidates(net, data)
            if not all(torch.equal(state[k], v) for k, v in net.state_dict().items()):
                raise AssertionError("Modified source")
            with path.open("xb") as f:
                np.savez_compressed(f, logits=logits)
    print(json.dumps(dict(origin=origin, model=backbone, seed=seed, epochs=epoch,
                          best_epoch=epoch_best, nll=best, seconds=time.perf_counter()-start)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=GROUPS)
    p.add_argument("work", choices=["prepare", "fit"])
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("workers", type=int, nargs="?", default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.work == "prepare":
        prepare(args.group)
    else:
        graphs = {name: graph(args.group, name) for name in GROUPS[args.group]}
        tasks = [(origin, model, seed) for origin in graphs for model in MODELS for seed in SEEDS]
        for task in tasks[args.part::args.workers]:
            fit(args.group, *task, graphs)
