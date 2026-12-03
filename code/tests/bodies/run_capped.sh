#!/bin/bash
# Bodies lane (bodies-dev) capped launcher, per ~/OOM_DIRECTIVE_20261114.md and the handoff hard rules:
#   refuses unless MemAvailable >= max(10 GB, cap + 4 GB); finite MemoryMax, MemorySwapMax=0, CPUQuota=100%, nice 10;
#   never retries (rc 137 = OOM: stop, diagnose, record fix). CPU only.
# usage: tests/bodies/run_capped.sh <MemoryMax e.g. 2G> <est text> <log> -- cmd args...
set -u
CAP=$1; EST=$2; LOG=$3; shift 3
[ "${1:-}" = "--" ] && shift
cap_kb=$(( $(numfmt --from=iec "${CAP}") / 1024 ))
avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
need=$(( cap_kb + 4*1024*1024 )); [ $need -lt $((10*1024*1024)) ] && need=$((10*1024*1024))
mkdir -p "$(dirname "$LOG")"
if [ "$avail_kb" -lt "$need" ]; then
  echo "REFUSED $(date -Is): MemAvailable $((avail_kb/1048576)) GB < need $((need/1048576)) GB" | tee -a "$LOG"; exit 3
fi
echo "== $(date -Is) LAUNCH cap=$CAP avail=$((avail_kb/1048576))GB est=[$EST] cmd: $*" >> "$LOG"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable
systemd-run --user --scope -q --unit="robot-bodies-$(date +%s%N)" -p MemoryMax="$CAP" -p MemorySwapMax=0 -p CPUQuota=${CPUQ:-100%} \
  nice -n 10 /usr/bin/time -v "$@" >> "$LOG" 2>&1
rc=$?
echo "== $(date -Is) EXIT rc=$rc$( [ $rc = 137 ] && echo ' (likely OOM: STOP, diagnose)')" >> "$LOG"
grep -E "Maximum resident" "$LOG" | tail -1 >> "$LOG"
exit $rc
