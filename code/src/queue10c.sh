#!/bin/bash
cd /home/rohit/projects/movement-law/run2/src; PY=/home/rohit/venvs/wave2-neuron/bin/python
while ! grep -q "aprior_h1 done" ../results/phase10/queue.log 2>/dev/null; do sleep 60; done
NPROC=12 $PY sens10.py > ../results/phase10/sens10.log 2>&1
echo "sens10 done $(date)" >> ../results/phase10/queue.log
/home/rohit/bin/notify "movement-law: friction/torque/limit sensitivity (re-optimised) done" "movement-law"
