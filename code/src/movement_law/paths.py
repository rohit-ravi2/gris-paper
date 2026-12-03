"""Filesystem anchors for the unified repo. Everything is derived from this file's location.

REPO    the git worktree root (unified, or any clone of it)
SRC     REPO/src
RESULTS REPO/results
MODELS  stock robot models (MuJoCo Menagerie, menagerie_hands). Default: the folder `models`
        beside the worktree (~/projects/movement-law/models). Override: MOVEMENT_LAW_MODELS.
BASELINE the legacy human-baseline folder beside the worktree. Override: MOVEMENT_LAW_BASELINE.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
RESULTS = REPO / "results"
MODELS = Path(os.environ.get("MOVEMENT_LAW_MODELS", REPO.parent / "models"))
MENAGERIE = MODELS / "mujoco_menagerie"
MENAGERIE_HANDS = MODELS / "menagerie_hands"
BASELINE = Path(os.environ.get("MOVEMENT_LAW_BASELINE", REPO.parent / "baseline"))

# string forms for the many f-string call sites
REPO_S, SRC_S, MODELS_S, BASELINE_S = str(REPO), str(SRC), str(MODELS), str(BASELINE)
