#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p logs
sha256sum PLAN.md train.py twitch_io.py fit.sh inputs/incoming_citation/*.mat inputs/data/manifest.json > logs/design.sha256
for g in twitch citation; do
    python -u train.py "$g" prepare
    ids=()
    for j in 0 1 2 3; do
        python -u train.py "$g" fit "$j" 4 > "logs/$g.$j" 2>&1 &
        ids+=($!)
    done
    for pid in "${ids[@]}"; do wait "$pid"; done
    sha256sum predictions/"$g"/*.npz > "logs/$g.sha256"
done
sha256sum -c logs/design.sha256
echo FIT_COMPLETE
