"""Import the archived deterministic ogbn-arxiv predictions without retraining.

Usage: python temporal.py neurocomputing_multiclass_2026-09-10.zip OUTDIR
The historical outcomes are known. They are checked here for provenance only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import tempfile
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ARCHIVE_SHA = "ce47de6dbbe641d9b4931a010714c500f41a04017d81f8df57431c2516092199"
SEAL_SHA = "e25ae2389cbc92292e830fa03ae5620cc9f71e73565b872aee2c687538fb3515"
EVALUATION_SHA = "5c9c6a3e79af5ce476404209eaa02f05709306a7e93e290bd11997604c783530"
RUN = "revision_2026-09-10_multiclass_deterministic/run/"
WINDOWS = ("2018", "2019plus")
BACKBONES = ("gcn", "sage")
SEEDS = (11, 17, 23, 31, 47)
ADAPTERS = ("t3a", "tent", "full_entropy")
PANELS = tuple(product(WINDOWS, BACKBONES, SEEDS))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked(z: ZipFile, path: str, digest: str) -> bytes:
    payload = z.read(path)
    require(hashlib.sha256(payload).hexdigest() == digest, f"Wrong SHA-256: {path}")
    return payload


def cohorts(z: ZipFile, seal: dict) -> dict:
    """Reconstruct the target order from publication years, then check both vaults."""
    manifest = json.loads(checked(z, RUN + "data/manifest.json", seal["data_manifest_sha256"]))
    freeze = json.loads(checked(z, RUN + "freeze.json", seal["files"]["freeze.json"]))
    payload = checked(z, RUN + "raw/arxiv.zip", freeze["inputs"]["raw/arxiv.zip"])
    with ZipFile(io.BytesIO(payload)) as raw:
        def column(name: str) -> np.ndarray:
            data = gzip.decompress(raw.read(f"arxiv/raw/{name}.csv.gz"))
            values = np.loadtxt(io.BytesIO(data), delimiter=",", comments=None)
            require(values.shape == (manifest["raw_node_count"],)
                    and np.isfinite(values).all() and np.all(values == np.floor(values)),
                    f"Invalid raw {name}")
            return values.astype(np.int64)

        years, labels = column("node_year"), column("node-label")
    require(np.array_equal(np.unique(labels), np.arange(40)), "Wrong arxiv classes")
    output = {}
    for window in WINDOWS:
        ids = np.flatnonzero(years == 2018 if window == "2018" else years >= 2019)
        info = manifest["domains"][window]
        vault = checked(z, RUN + f"data/vault/{window}.npz", info["labels_sha256"])
        with np.load(io.BytesIO(vault), allow_pickle=False) as saved:
            require(len(ids) == info["score_count"] and np.array_equal(saved["node_ids"], ids)
                    and np.array_equal(saved["labels"], labels[ids]), f"Vault mismatch: {window}")
        output[window] = ids, labels[ids]
    return output


def index_events(events: list[dict]) -> dict:
    indexed = {row["id"]: row for row in events}
    expected = {f"{w}_{b}_{s}_{a}" for w, b, s in PANELS for a in ADAPTERS}
    require(len(events) == len(expected) and set(indexed) == expected,
            "Incomplete, unexpected or duplicate temporal events")
    return indexed


def validate_outcome(event: dict, outcome: dict, source: np.ndarray,
                     candidate: np.ndarray, labels: np.ndarray) -> None:
    """Use the original integer numerators before any accuracy rounding."""
    key = event["id"]
    n = len(labels)
    src, alt = source.argmax(1), candidate.argmax(1)
    flips = int(np.count_nonzero(src != alt))
    decisions = event["decisions"]
    require([d["temperature"] for d in decisions] == [0.25, 0.5, 1, 2, 4]
            and all(d["scores"]["n"] == n and d["scores"]["flip_count"] == flips
                    for d in decisions), f"Decision counts changed: {key}")
    counts = [int(np.count_nonzero(p == labels)) for p in (src, alt)]
    for field, count in zip(("source_metrics", "candidate_metrics"), counts):
        metric = outcome[field]
        require(metric["n"] == n and metric["correct"] == count and metric["accuracy"] == count / n,
                f"Wrong {field}: {key}")
    delta = counts[1] - counts[0]
    require(outcome["n"] == n and outcome["gain"] == delta / n
            and outcome["harmful"] == (100 * delta < -n)
            and outcome["beneficial"] == (100 * delta > n), f"Gain or boundary mismatch: {key}")


def read_panel(z: ZipFile, panel: tuple, files: dict, records: dict, outcomes: dict,
               ids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    window, backbone, seed = panel
    source_path = f"sources/{backbone}_{seed}/record.json"
    source_record = json.loads(checked(z, RUN + source_path, files[source_path]))
    require(source_record["backbone"] == backbone and source_record["seed"] == seed
            and source_record["quality"]["passed"], f"Source mismatch: {source_path}")
    arrays = []
    for adapter in ADAPTERS:
        key = f"{window}_{backbone}_{seed}_{adapter}"
        record_path = f"events/{key}/record.json"
        rec = json.loads(checked(z, RUN + record_path, files[record_path]))
        outcome = outcomes[key]
        expected = dict(domain=window, backbone=backbone, seed=seed, adapter=adapter, status="ok")
        require(rec == records[key] and rec["decisions"] == outcome["decisions"]
                and all(rec[k] == outcome[k] == v for k, v in expected.items()),
                f"Wrong event or decision: {key}")
        require(rec["source_record_sha256"] == files[source_path]
                and rec["source_state_sha256"] == source_record["source_state_sha256"]
                and rec["freeze_sha256"] == source_record["freeze_sha256"] == files["freeze.json"],
                f"Source identity changed: {key}")
        path = f"events/{key}/predictions.npz"
        require(files[path] == rec["artifacts"][path], f"Prediction digest mismatch: {key}")
        payload = checked(z, RUN + path, files[path])
        with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
            require(np.array_equal(saved["target_node_ids"], ids), f"Target order changed: {key}")
            src, alt = saved["source_logits"], saved["candidate_logits"]
        for scores in (src, alt):
            require(scores.shape == (len(ids), 40) and scores.dtype.kind == "f"
                    and np.isfinite(scores).all(), f"Invalid logits: {key}")
        if not arrays:
            arrays.append(src)
        require(np.array_equal(arrays[0], src), f"Source logits vary across adapters: {key}")
        validate_outcome(rec, outcome, src, alt, labels)
        arrays.append(alt)
    return np.stack(arrays)


def convert(z: ZipFile, stage: Path) -> None:
    seal = json.loads(checked(z, RUN + "decision_seal.json", SEAL_SHA))
    evaluation = json.loads(checked(z, RUN + "evaluation/evaluation.json", EVALUATION_SHA))
    require(seal["total_attempts"] == evaluation["N"] == evaluation["finite"] == 60
            and seal["target_outcomes_used"] is False
            and evaluation["decision_seal_sha256"] == SEAL_SHA, "Invalid deterministic seal")
    records = index_events(seal["events"])
    outcomes = index_events(evaluation["events"])
    targets = cohorts(z, seal)
    (stage / "labels").mkdir()
    for window, (_, labels) in targets.items():
        np.savez_compressed(stage / "labels" / f"{window}.npz", labels=labels)
    for panel in PANELS:
        logits = read_panel(z, panel, seal["files"], records, outcomes, *targets[panel[0]])
        path = stage / "pre2018_{}_{}_{}.npz".format(*panel)
        np.savez_compressed(path, logits=logits)
        print(f"Validated {path.name} {logits.shape} {logits.dtype}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
        require(digest.hexdigest() == ARCHIVE_SHA, "Unexpected combined archive SHA-256")
        stream.seek(0)
        out = args.outdir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        require(not (out / "labels").is_symlink(), "Refusing redirected labels directory")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            with ZipFile(stream) as z:
                convert(z, stage)
            paths = [(p, out / p.relative_to(stage)) for p in stage.rglob("*.npz")]
            require(all(not os.path.lexists(dst) for _, dst in paths), "Output already exists")
            (out / "labels").mkdir(exist_ok=True)
            for src, dst in paths:
                os.link(src, dst)  # publish only validated data without replacing prior outputs
    print(f"Verified {ARCHIVE_SHA}, 20 panels, 60 exact gains, two target cohorts.")


if __name__ == "__main__":
    main()
