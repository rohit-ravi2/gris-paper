"""Filesystem anchors for the unified repo. Everything is derived from this file's location.

REPO    the git worktree root (unified, or any clone of it)
SRC     REPO/src
RESULTS REPO/results
MODELS  stock robot models (MuJoCo Menagerie, menagerie_hands). Default: code/models
        (run models/fetch_menagerie.sh once to fill it). Override: MOVEMENT_LAW_MODELS.
BASELINE the legacy human-baseline folder beside the worktree. Override: MOVEMENT_LAW_BASELINE.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
RESULTS = REPO / "results"
MODELS = Path(os.environ.get("MOVEMENT_LAW_MODELS", REPO / "models"))  # public checkout: code/models, filled by models/fetch_menagerie.sh
# fetch_menagerie.sh clones to MODELS/menagerie and links MODELS/mujoco_menagerie to it; accept either name
MENAGERIE = MODELS / "mujoco_menagerie" if (MODELS / "mujoco_menagerie").exists() else MODELS / "menagerie"
MENAGERIE_HANDS = MODELS / "menagerie_hands"
BASELINE = Path(os.environ.get("MOVEMENT_LAW_BASELINE", REPO.parent / "baseline"))

# string forms for the many f-string call sites
REPO_S, SRC_S, MODELS_S, BASELINE_S = str(REPO), str(SRC), str(MODELS), str(BASELINE)
