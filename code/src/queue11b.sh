#!/bin/bash
cd "$(dirname "$0")"; PY=${PYTHON:-python}
NPROC=14 $PY throw_campaign.py > ../results/phase11/throw_g1_main.log 2>&1
echo "v3 main done $(date)" >> ../results/phase11/queue.log
# (desktop notification removed)
NPROC=14 $PY throw_campaign.py ladder > ../results/phase11/ladder2400.log 2>&1
echo "v3 ladder done $(date)" >> ../results/phase11/queue.log
TARGETS=3,6,9,12 NPROC=14 $PY throw_demand.py > ../results/phase11/throw_demand.log 2>&1
echo "v3 demand done $(date)" >> ../results/phase11/queue.log
# (desktop notification removed)
