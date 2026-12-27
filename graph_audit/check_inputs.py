"""Check external inputs against source fingerprints before reproducing the fit."""
import json
from pathlib import Path

from twitch_io import file_sha256, load_public, DOMAINS


def check():
    root = Path('inputs/data')
    receipt = json.loads((root / 'manifest.json').read_text())
    if receipt['input']['sha256'] != '65a6c4c23da23889517734a8c947e522b2f0c7db179559a3904aeb8793d004dc':
        raise ValueError("Unexpected Twitch raw archive")
    for name in DOMAINS:
        load_public(root, name)
        meta = receipt['domains'][name]
        if file_sha256(root/meta['labels_path']) != meta['labels_sha256']:
            raise ValueError(name)
    papers = json.loads(Path('citation_sources.json').read_text())
    for name, meta in papers["files"].items():
        if file_sha256(Path('inputs/incoming_citation') / name) != meta["sha256"]:
            raise ValueError(name)
    print('Twitch and citation source receipts matched')


if __name__ == '__main__':
    check()
