#!/bin/bash
cd "$(dirname "$0")"; PY=${PYTHON:-python}
while ! grep -q "aprior_h1 done" ../results/phase10/queue.log 2>/dev/null; do sleep 60; done
NPROC=12 $PY sens10.py > ../results/phase10/sens10.log 2>&1
echo "sens10 done $(date)" >> ../results/phase10/queue.log
# (desktop notification removed)
