#!/bin/bash
# Reproduce models/menagerie (unedited upstream MuJoCo Menagerie at the pinned commit) and models/menagerie_pinned/<commit>/
# (older upstream folders for models whose HEAD needs MuJoCo > 3.2.7). Never edits model files. Network: github.com only.
set -euo pipefail
cd "$(dirname "$0")"
PIN=$(awk '{print $1}' MENAGERIE_PIN)
# --minimal: fetch only the two humanoids used in the paper (unitree_g1, unitree_h1, with their LICENSE files) by sparse checkout
if [ "${1:-}" = "--minimal" ]; then
  [ -d menagerie/.git ] || git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git menagerie
  git -C menagerie sparse-checkout set unitree_g1 unitree_h1
  git -C menagerie fetch -q origin "$PIN" || true
  git -C menagerie checkout -q "$PIN"
  [ -e mujoco_menagerie ] || ln -s menagerie mujoco_menagerie
  echo "menagerie (sparse: unitree_g1 unitree_h1) at $(git -C menagerie rev-parse HEAD)"; exit 0
fi
[ -d menagerie/.git ] || git clone --filter=blob:none https://github.com/google-deepmind/mujoco_menagerie.git menagerie
git -C menagerie fetch -q origin "$PIN" || true
git -C menagerie checkout -q "$PIN"
# Some code paths (movement_law.spec.registry, referenced/) look for models/mujoco_menagerie; others for models/menagerie.
[ -e mujoco_menagerie ] || ln -s menagerie mujoco_menagerie
# Folders pinned to an older upstream commit (reason: HEAD uses mesh inertia="shell", MuJoCo >= 3.3; repo pins 3.2.7)
OLD=4f896189ae5b83b76c1e43a74c02e6d673018dee   # parent of dcfa5f3 "Changes to inertia inference from meshes" (2025-02-12)
mkdir -p "menagerie_pinned/$OLD"
git -C menagerie archive "$OLD" hello_robot_stretch_3 hello_robot_stretch | tar -x -C "menagerie_pinned/$OLD"
echo "menagerie at $(git -C menagerie rev-parse HEAD); pinned folders at $OLD"
