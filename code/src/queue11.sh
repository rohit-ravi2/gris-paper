#!/bin/bash
cd "$(dirname "$0")"; PY=${PYTHON:-python}
NPROC=12 $PY throw_campaign.py ladder > ../results/phase11/ladder2400.log 2>&1
echo "ladder2400 done $(date)" >> ../results/phase11/queue.log
TARGETS=3,6,9,12 NPROC=12 $PY throw_demand.py > ../results/phase11/throw_demand.log 2>&1
echo "demand done $(date)" >> ../results/phase11/queue.log
# (desktop notification removed)
