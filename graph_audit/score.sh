#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
n=${2:-6}
[[ "$n" =~ ^[1-9][0-9]*$ ]] && (( n <= 20 )) || exit 64
case "$1" in
 temporal)
   [[ ! -e predictions/temporal && ! -e tables/temporal ]] || exit 73
   mkdir temporal_logs
   sha256sum temporal.py audit.py score.sh > temporal_logs/design.sha256
   python -u temporal.py "${3:?supply original archive path}" predictions/temporal
   sha256sum predictions/temporal/{*,labels/*}.npz > temporal_logs/seal.sha256
   sha256sum --quiet -c temporal_logs/seal.sha256
   groups=(temporal)
   ;;
 fresh)
   [[ ! -e tables/citation && ! -e tables/twitch ]] || exit 73
   grep -qx FIT_COMPLETE fit.log
   sha256sum --quiet -c fitlogs/design.sha256 fitlogs/prepared.sha256 fitlogs/predictions.sha256
   groups=(twitch citation)
   ;;
 *) exit 64 ;;
esac
for g in "${groups[@]}"; do
  mkdir "$g-replay"
  sha256sum audit.py score.sh > "$g-replay/design.sha256"
  pids=()
  for (( i=0; i<n; i++ )); do
    python -u audit.py "$g" "$i" "$n" > "$g-replay/part.$i" 2>&1 &
    pids+=($!)
  done
  rc=0
  for id in "${pids[@]}"; do wait "$id" || rc=1; done
  (( rc == 0 )) || exit 1
  sha256sum --quiet -c "$g-replay/design.sha256"
  sha256sum tables/"$g"/*.csv > "$g-replay/tables.sha256"
  echo "$g REPLAY_COMPLETE"
done
