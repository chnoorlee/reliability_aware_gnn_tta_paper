"""Strict Twitch archive preparation and label-free public graph loading."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

import numpy as np


DOMAINS = ("DE", "ENGB", "ES", "FR", "PTBR", "RU")
FEATURE_COUNT = 3170
SOURCE_DOMAIN = "DE"
EDGE_COLUMN_PAIRS = (("from", "to"), ("id_1", "id_2"), ("source", "target"))


def now_utc() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json_once(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_npz_once(path: Path, **arrays: np.ndarray) -> None:
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are not permitted in study artifacts")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())


def _integer(value: object, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{context}: boolean is not a node or feature ID")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and (
            text.isdecimal() or (text.startswith("-") and text[1:].isdecimal())
        ):
            return int(text)
    raise ValueError(f"{context}: expected an integer ID, got {value!r}")


def _csv_rows(payload: bytes, context: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames
    if not fields or len(set(fields)) != len(fields):
        raise ValueError(f"{context}: missing or duplicate CSV column names")
    rows = []
    for number, row in enumerate(reader, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{context}: malformed CSV row {number}")
        rows.append(row)
    return fields, rows


def _parse_labels(payload: bytes, context: str) -> tuple[np.ndarray, dict[str, Any]]:
    fields, rows = _csv_rows(payload, context)
    if not {"mature", "new_id"}.issubset(fields):
        raise ValueError(f"{context}: required columns mature/new_id; found {fields}")
    labels_by_id: dict[int, int] = {}
    duplicate_count = 0
    for row in rows:
        node = _integer(row["new_id"], context)
        mature = row["mature"].strip().lower()
        if mature not in {"true", "false", "1", "0"}:
            raise ValueError(f"{context}: unrecognized mature value {row['mature']!r}")
        label = int(mature in {"true", "1"})
        if node in labels_by_id:
            if labels_by_id[node] != label:
                raise ValueError(
                    f"{context}: conflicting duplicate label for node {node}"
                )
            duplicate_count += 1
        labels_by_id[node] = label
    if not labels_by_id or set(labels_by_id) != set(range(len(labels_by_id))):
        raise ValueError(f"{context}: label node IDs must be contiguous from zero")
    labels = np.asarray(
        [labels_by_id[node] for node in range(len(labels_by_id))], dtype=np.int64
    )
    return labels, {
        "csv_columns": fields,
        "row_count": len(rows),
        "duplicate_rows": duplicate_count,
    }


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _parse_features(
    payload: bytes, node_count: int, context: str
) -> tuple[np.ndarray, dict[str, int]]:
    raw = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique_json_object)
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: expected node-ID-to-feature-list JSON object")
    features_by_id: dict[int, list[Any]] = {}
    for key, values in raw.items():
        node = _integer(key, context)
        if node in features_by_id:
            raise ValueError(f"{context}: duplicate normalized feature node ID {node}")
        if not isinstance(values, list):
            raise ValueError(f"{context}: node {node} features must be a list")
        features_by_id[node] = values
    expected = set(range(node_count))
    actual = set(features_by_id)
    if actual != expected:
        raise ValueError(
            f"{context}: feature node IDs disagree with labels "
            f"(missing={len(expected - actual)}, extra={len(actual - expected)}); "
            "a documented pre-evaluation amendment is required"
        )
    x = np.zeros((node_count, FEATURE_COUNT), dtype=np.float32)
    duplicate_features = 0
    for node, values in features_by_id.items():
        feature_ids = [_integer(value, context) for value in values]
        if any(feature < 0 or feature >= FEATURE_COUNT for feature in feature_ids):
            raise ValueError(
                f"{context}: feature IDs must lie in 0..{FEATURE_COUNT - 1}"
            )
        unique_features = set(feature_ids)
        duplicate_features += len(feature_ids) - len(unique_features)
        if unique_features:
            x[node, list(unique_features)] = 1
    return x, {
        "duplicate_feature_entries": duplicate_features,
        "nonzero_entries": int(np.count_nonzero(x)),
    }


def _parse_edges(
    payload: bytes, node_count: int, context: str
) -> tuple[np.ndarray, dict[str, Any]]:
    fields, rows = _csv_rows(payload, context)
    pairs = [pair for pair in EDGE_COLUMN_PAIRS if set(pair).issubset(fields)]
    if len(pairs) != 1:
        raise ValueError(
            f"{context}: expected one recognized named edge-column pair; found {fields}"
        )
    left, right = pairs[0]
    undirected: set[tuple[int, int]] = set()
    self_loops = 0
    duplicates = 0
    for row in rows:
        source = _integer(row[left], context)
        target = _integer(row[right], context)
        if not (0 <= source < node_count and 0 <= target < node_count):
            raise ValueError(
                f"{context}: edge node ID outside label range 0..{node_count - 1}"
            )
        if source == target:
            self_loops += 1
            continue
        edge = (min(source, target), max(source, target))
        if edge in undirected:
            duplicates += 1
        undirected.add(edge)
    directed = sorted(undirected | {(right, left) for left, right in undirected})
    edge_index = np.asarray(directed, dtype=np.int64).reshape(-1, 2).T.copy()
    return edge_index, {
        "csv_columns": fields,
        "row_count": len(rows),
        "self_loop_rows_removed": self_loops,
        "duplicate_undirected_rows_removed": duplicates,
        "undirected_edge_count": len(undirected),
        "directed_edge_count": len(directed),
    }


def prepare_archive(
    zip_path: Path,
    output_root: Path,
    domains: tuple[str, ...] = DOMAINS,
) -> dict[str, Any]:
    """Prepare once; this acquisition step parses labels but exposes none in public NPZs."""
    zip_path, output_root = Path(zip_path), Path(output_root)
    domains = tuple(domains)
    if (
        not domains
        or len(domains) != len(set(domains))
        or any(domain not in DOMAINS for domain in domains)
    ):
        raise ValueError(f"Domains must be a nonempty unique subset of {DOMAINS}")
    if SOURCE_DOMAIN not in domains:
        raise ValueError("Preparation must include the DE source domain")
    if output_root.exists() and (
        not output_root.is_dir() or any(output_root.iterdir())
    ):
        raise FileExistsError(f"Output root must be absent or empty: {output_root}")
    archive_hash = file_sha256(zip_path)
    prepared = {}
    with ZipFile(zip_path) as archive:
        members = archive.infolist()
        for domain in domains:
            raw = {}
            receipts = {}
            for role, suffix in (
                ("labels", "target.csv"),
                ("features", "features.json"),
                ("edges", "edges.csv"),
            ):
                filename = f"musae_{domain}_{suffix}"
                accepted_names = {filename}
                if domain == "DE" and role == "features":
                    accepted_names.add("musae_DE.json")
                matches = [
                    item
                    for item in members
                    if not item.is_dir()
                    and PurePosixPath(item.filename).name in accepted_names
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Expected exactly one ZIP member in {sorted(accepted_names)}; found {len(matches)}"
                    )
                member = matches[0]
                payload = archive.read(member)
                raw[role] = payload
                receipts[role] = {
                    "member": member.filename,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                }
            labels, label_metadata = _parse_labels(raw["labels"], f"{domain} labels")
            x, feature_metadata = _parse_features(
                raw["features"], len(labels), f"{domain} features"
            )
            edges, edge_metadata = _parse_edges(
                raw["edges"], len(labels), f"{domain} edges"
            )
            prepared[domain] = (
                x,
                edges,
                labels,
                {
                    "node_count": len(labels),
                    "feature_count": FEATURE_COUNT,
                    "members": receipts,
                    "labels": label_metadata,
                    "features": feature_metadata,
                    "edges": edge_metadata,
                },
            )
    if file_sha256(zip_path) != archive_hash:
        raise RuntimeError("Input archive changed during preparation")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": now_utc(),
        "source_domain": SOURCE_DOMAIN,
        "feature_count": FEATURE_COUNT,
        "input": {"archive_name": zip_path.name, "sha256": archive_hash},
        "domains": {},
    }
    for domain, (x, edges, labels, metadata) in prepared.items():
        public_path = f"public/{domain}.npz"
        labels_path = f"{'source' if domain == SOURCE_DOMAIN else 'vault'}/{domain}.npz"
        write_npz_once(output_root / public_path, x=x, edge_index=edges)
        write_npz_once(output_root / labels_path, labels=labels)
        metadata.update(
            {
                "public_path": public_path,
                "public_sha256": file_sha256(output_root / public_path),
                "labels_path": labels_path,
                "labels_sha256": file_sha256(output_root / labels_path),
            }
        )
        manifest["domains"][domain] = metadata
    write_json_once(output_root / "manifest.json", manifest)
    return manifest


def load_public(root: Path, domain: str) -> tuple[np.ndarray, np.ndarray]:
    """Load features and edges only, checking the prepared input receipt."""
    root = Path(root)
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain}")
    manifest = read_json(root / "manifest.json")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("feature_count") != FEATURE_COUNT
    ):
        raise ValueError("Unsupported prepared manifest schema or feature dimension")
    metadata = manifest["domains"][domain]
    if metadata["public_path"] != f"public/{domain}.npz":
        raise ValueError(f"Unexpected public artifact path for {domain}")
    path = root / metadata["public_path"]
    if file_sha256(path) != metadata["public_sha256"]:
        raise ValueError(f"Public artifact hash mismatch: {domain}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"x", "edge_index"}:
            raise ValueError(f"Unexpected public artifact fields: {domain}")
        x, edges = archive["x"], archive["edge_index"]
    if x.dtype != np.float32 or x.shape != (metadata["node_count"], FEATURE_COUNT):
        raise ValueError(f"Public feature shape or dtype mismatch: {domain}")
    if edges.dtype != np.int64 or edges.shape != (
        2,
        metadata["edges"]["directed_edge_count"],
    ):
        raise ValueError(f"Public edge shape or dtype mismatch: {domain}")
    return x, edges


def source_splits(labels: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    labels = np.asarray(labels)
    if (
        labels.ndim != 1
        or labels.dtype.kind not in "biu"
        or set(np.unique(labels)) != {0, 1}
    ):
        raise ValueError(
            "Source labels must be a one-dimensional binary integer array containing both classes"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Split seed must be a nonnegative integer")
    result: dict[str, list[np.ndarray]] = {
        name: [] for name in ("train_idx", "val_idx", "cal_idx", "dev_idx")
    }
    for label in (0, 1):
        members = np.flatnonzero(labels == label)
        members = np.random.default_rng(seed + 1009 * label).permutation(members)
        train_count = len(members) * 50 // 100
        val_count = len(members) * 20 // 100
        cal_count = len(members) * 15 // 100
        if min(train_count, val_count, cal_count) < 1:
            raise ValueError(
                "Each source class needs at least seven nodes for four nonempty labeled roles"
            )
        boundaries = (
            train_count,
            train_count + val_count,
            train_count + val_count + cal_count,
        )
        for name, indices in zip(result, np.split(members, boundaries), strict=True):
            result[name].append(indices)
    return {
        name: np.concatenate(parts).astype(np.int64) for name, parts in result.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    args = parser.parse_args()
    manifest = prepare_archive(args.archive, args.out, tuple(args.domains))
    print(
        json.dumps(
            {
                "manifest": str(args.out / "manifest.json"),
                "domains": list(manifest["domains"]),
            }
        )
    )


if __name__ == "__main__":
    main()
