#!/bin/bash
# M5 walking: sequential search driver (detached). Each queue line: robot v turn_deg iters pop workers seed [warm_json] [ENV=VAL ...]
# Logs/results in results/movements/M5_walking/<robot>/ ; WALK_TAG (env of the driver, or a line ENV) tags the result names.
cd /home/rohit/projects/movement-law/run2/src
PY=~/venvs/wave2-neuron/bin/python
while read -r R V TD IT POP WK SD WARM ENVS; do
  [ -z "$R" ] && continue
  [ "$WARM" = "-" ] && WARM=""
  mkdir -p ../results/movements/M5_walking/$R
  echo "$(date +%H:%M) start $R $V $TD $IT $POP $WK $SD ${WARM:+warm=$WARM} $ENVS" >> ../results/movements/M5_walking/driver.log
  env WALK_TAG=${WALK_TAG:-} $ENVS nice -n 10 $PY engine/walk.py search $R $V $IT $POP $WK $SD $TD $WARM >> ../results/movements/M5_walking/$R/search_v${V}_turn${TD}${WALK_TAG:-}.out 2>&1
  echo "$(date +%H:%M) done $R $V $TD rc=$?" >> ../results/movements/M5_walking/driver.log
done < "$1"
echo "$(date +%H:%M) driver finished $1" >> ../results/movements/M5_walking/driver.log
~/bin/notify "M5 walking driver finished $(basename $1)" >/dev/null 2>&1
