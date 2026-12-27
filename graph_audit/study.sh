#!/usr/bin/env bash
# Run from an isolated, fresh workspace containing the code and inputs/.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
n=${1:-10}
[[ "$n" =~ ^[1-9][0-9]*$ ]] && (( n <= 30 )) || exit 64
[[ ! -e prepared && ! -e predictions/twitch && ! -e predictions/citation ]] || exit 73
mkdir fitlogs
sha256sum PLAN.md RESERVE.md ENGINEERING.md train.py optimized.py study.sh twitch_io.py audit.py test_audit.py inputs/incoming_citation/*.mat inputs/data/manifest.json > fitlogs/design.sha256
python -u -c 'import torch,numpy,scipy,sys;print(sys.version,torch.__version__,numpy.__version__,scipy.__version__)' > fitlogs/versions.txt
for group in twitch citation; do
  python -u train.py "$group" prepare
done
sha256sum prepared/*/*.npz > fitlogs/prepared.sha256
declare -a pids=()
for (( i=0; i<n; i++ )); do
  python -u optimized.py "$i" "$n" > "fitlogs/part.$i" 2>&1 &
  pids+=($!)
done
rc=0
for id in "${pids[@]}"; do wait "$id" || rc=1; done
(( rc == 0 )) || exit 1
sha256sum -c fitlogs/design.sha256 -c fitlogs/prepared.sha256 --quiet
python -c 'from audit import inventory; print([len(inventory(g)) for g in ("twitch", "citation")])'
sha256sum predictions/{twitch,citation}/*.npz > fitlogs/predictions.sha256
sha256sum --quiet -c fitlogs/predictions.sha256
echo FIT_COMPLETE
