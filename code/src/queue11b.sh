#!/bin/bash
cd /home/rohit/projects/movement-law/run2/src; PY=/home/rohit/venvs/wave2-neuron/bin/python
NPROC=14 $PY throw_campaign.py > ../results/phase11/throw_g1_main.log 2>&1
echo "v3 main done $(date)" >> ../results/phase11/queue.log
/home/rohit/bin/notify "movement-law: throw v3 main (1 ms) done" "movement-law"
NPROC=14 $PY throw_campaign.py ladder > ../results/phase11/ladder2400.log 2>&1
echo "v3 ladder done $(date)" >> ../results/phase11/queue.log
TARGETS=3,6,9,12 NPROC=14 $PY throw_demand.py > ../results/phase11/throw_demand.log 2>&1
echo "v3 demand done $(date)" >> ../results/phase11/queue.log
/home/rohit/bin/notify "movement-law: throw v3 ladder + demand sweep (1 ms) done" "movement-law"
