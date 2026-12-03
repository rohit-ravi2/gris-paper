#!/bin/bash
cd "$(dirname "$0")"; PY=${PYTHON:-python}
while ! grep -q "landability10 done" ../results/phase10/queue.log 2>/dev/null; do sleep 60; done
NPROC=12 $PY aprior_h1.py > ../results/phase10/aprior_h1.log 2>&1
echo "aprior_h1 done $(date)" >> ../results/phase10/queue.log
# (desktop notification removed)
