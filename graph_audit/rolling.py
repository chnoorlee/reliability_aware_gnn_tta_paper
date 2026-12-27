"""Predict annual releases using only completed historical snapshots."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit import SEEDS
from snapshots import COUNTS, ROOT
from twitch_io import file_sha256, write_npz_once

DATA = ROOT / "snapshots"


def fit(t, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.load(DATA / f"train_{t}.npy"))
    y = torch.from_numpy(np.load(DATA / f"history_{t}.npy")).long()
    if x.shape != (len(y), 384) or not torch.isfinite(x).all():
        raise ValueError("Snapshot mismatch")
    ids = torch.from_numpy(np.random.default_rng(10000+seed).permutation(len(y)))
    split = int(.9 * len(y))
    tr, va = ids[:split], ids[split:]
    sd, mean = torch.std_mean(x[tr], dim=0, correction=0)
    sd.clamp_(min=1e-6)
    x.sub_(mean).div_(sd)
    net = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(.4), nn.Linear(128, 40))
    opt = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=.0005)
    best, at = float("inf"), 0
    for epoch in range(1, 41):
        net.train()
        for batch in tr[torch.randperm(len(tr))].split(4096):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[batch]), y[batch])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            value = F.cross_entropy(net(x[va]), y[va]).item()
        if not np.isfinite(value):
            raise FloatingPointError("Validation failed")
        if value < best:
            best, at, state = value, epoch, copy.deepcopy(net.state_dict())
        if epoch - at >= 6:
            break
    net.load_state_dict(state)
    print(json.dumps(dict(cutoff=t, seed=seed, train=split, valid=len(va), epoch=at,
                          stop=epoch, loss=best)), flush=True)
    return net, mean, sd


def probs(trained, x):
    net, mean, sd = trained
    if net.training:
        raise ValueError("Dropout active")
    with torch.no_grad():
        return net((x-mean)/sd).softmax(dim=1).numpy()


def release(t, seed, incumbent, refreshed):
    with np.load(DATA / f"release_{t}.npz") as data:
        x, vote, ids = torch.from_numpy(data["x"]), data["vote"], data["ids"]
    if (len(ids) != COUNTS[t] or (np.diff(ids) <= 0).any() or len(x) != len(ids)
            or vote.shape != (len(ids), 40) or (vote < 0).any()):
        raise ValueError("Invalid release")
    old = probs(incumbent, x)
    new = probs(refreshed, x)
    h = vote.sum(1, keepdims=True)
    local = np.where(h > 0, vote / np.maximum(h, 1), new)
    menu = np.stack([old, new, (old+new)/2, (4*new+vote)/(4+h), local, (4*old+vote)/(4+h)])
    if not np.allclose(menu.sum(2), 1., atol=1e-6) or not np.isfinite(menu).all():
        raise ValueError("Bad probabilities")
    path = ROOT / "pred" / "rolling" / f"{t}_{seed}.npz"
    write_npz_once(path, pred=menu.argmax(2).astype(np.uint8))
    print(json.dumps(dict(year=t, seed=seed, release=len(ids), sha256=file_sha256(path))), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, type=int)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.part < args.workers <= len(SEEDS):
        parser.error("Invalid sharding")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS[args.part::args.workers]:
        old = fit(2014, seed)
        for t in range(2016, 2021):
            new = fit(t-1, seed)
            release(t, seed, old, new)
            old = new


if __name__ == "__main__":
    main()
