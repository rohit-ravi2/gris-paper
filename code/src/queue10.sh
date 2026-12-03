#!/bin/bash
cd "$(dirname "$0")"; PY=${PYTHON:-python}
while [ ! -f ../results/phase10/gate_a10_main.json ]; do sleep 60; done
echo "gate_a10_main done $(date)" >> ../results/phase10/queue.log
NPROC=12 $PY landability10.py > ../results/phase10/landability10.log 2>&1
echo "landability10 done $(date)" >> ../results/phase10/queue.log
