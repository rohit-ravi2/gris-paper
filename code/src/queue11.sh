#!/bin/bash
cd /home/rohit/projects/movement-law/run2/src; PY=/home/rohit/venvs/wave2-neuron/bin/python
NPROC=12 $PY throw_campaign.py ladder > ../results/phase11/ladder2400.log 2>&1
echo "ladder2400 done $(date)" >> ../results/phase11/queue.log
TARGETS=3,6,9,12 NPROC=12 $PY throw_demand.py > ../results/phase11/throw_demand.log 2>&1
echo "demand done $(date)" >> ../results/phase11/queue.log
/home/rohit/bin/notify "movement-law: throw ladder + demand sweep done" "movement-law"
