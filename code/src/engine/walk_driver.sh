#!/bin/bash
# M5 walking: sequential search driver (detached). Each line: robot v turn_deg iters pop workers seed. Logs/results in results/movements/M5_walking/<robot>/
cd /home/rohit/projects/movement-law/run2/src
PY=~/venvs/wave2-neuron/bin/python
run() {
  echo "$(date +%H:%M) start $*" >> ../results/movements/M5_walking/driver.log
  WALK_TAG=${WALK_TAG:-} nice -n 10 $PY engine/walk.py search $1 $2 $4 $5 $6 $7 $3 >> ../results/movements/M5_walking/$1/search_v$2_turn$3${WALK_TAG:-}.out 2>&1
  echo "$(date +%H:%M) done $* rc=$?" >> ../results/movements/M5_walking/driver.log
  sed -i "s|^- PENDING driver item $1 $2 turn$3 |- DONE driver item $1 $2 turn$3 |" ../RUN_STATE.md
}
while read -r R V TD IT POP WK SD; do
  [ -z "$R" ] && continue
  mkdir -p ../results/movements/M5_walking/$R
  run $R $V $TD $IT $POP $WK $SD
done < "$1"
echo "$(date +%H:%M) driver finished" >> ../results/movements/M5_walking/driver.log
~/bin/notify "M5 walking driver finished all searches" >/dev/null 2>&1
