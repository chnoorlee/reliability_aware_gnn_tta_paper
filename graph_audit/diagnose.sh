#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
g=${1:?group}
case "$g" in
 temporal) sha256sum --quiet -c temporal_logs/seal.sha256; n=4 ;;
 twitch|citation) sha256sum --quiet -c fitlogs/predictions.sha256 fitlogs/prepared.sha256; n=6 ;;
 *) exit 64 ;;
esac
sha256sum --quiet -c "$g-replay/tables.sha256" "$g-replay/design.sha256"
[[ ! -e diagnostics/"$g" ]] || exit 73
mkdir -p diagnostics
mkdir "diagnostics/$g"
sha256sum audit.py diagnostics.py diagnose.sh DIAGNOSTICS.md > "diagnostics/$g/design.sha256"
pids=()
for (( i=0; i<n; i++ )); do
  python -u diagnostics.py "$g" "$i" "$n" > "diagnostics/$g/part.$i" 2>&1 &
  pids+=($!)
done
rc=0
for id in "${pids[@]}"; do wait "$id" || rc=1; done
(( rc == 0 )) || exit 1
sha256sum --quiet -c "diagnostics/$g/design.sha256"
sha256sum diagnostics/"$g"/*.csv > "diagnostics/$g/out.sha256"
echo "$g DIAGNOSTICS_COMPLETE"
