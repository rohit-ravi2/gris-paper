#!/usr/bin/env bash
# 10-minute CPU tour (no GPU, no display). Run from anywhere after `pip install .` (or with PYTHONPATH=src from the checkout).
set -euo pipefail
OUT=${1:-mlaw_quickstart}
mlaw list-bodies
mlaw matrix toy_arm toy_quad toy_quadrotor toy_diffdrive
mlaw run toy_arm pick_place
mlaw run toy_quad stand_push --perturbation push
mlaw run toy_quadrotor fly_to
mlaw run toy_diffdrive drive_to
mlaw certify toy_arm pick_place --out "$OUT/pick_place" --seeds 0,1 --perturbations nominal,offset
mlaw validate-cert "$OUT/pick_place/certificate.json"
mlaw add-body "$(python -c 'from movement_law.spec import load_body; print(load_body("toy_quad").mjcf)')" --out "$OUT/my_robot/body.yaml" --name my_robot
MOVEMENT_LAW_SPEC_PATH="$OUT" mlaw check-body my_robot
echo "done: see $OUT/pick_place/REPORT.md"
