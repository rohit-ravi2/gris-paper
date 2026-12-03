# Constructing Robot Movement from the Body Specification

Rohit Ravi, Center for Data Science, Courant Institute of Mathematical Sciences, New York University.

This repository holds the paper, the code behind it, and the files the paper cites. Everything is a **MuJoCo simulation** study of the Unitree G1 and H1 humanoid models (one result is replicated in Drake). No hardware experiments were run.

## Repository layout

| Path | Contents |
|---|---|
| `manuscript/` | IEEE one-column LaTeX source (`main.tex`, `sec/`, `refs.bib`, `fig/`), the built `main.pdf`, and the equation and claim maps `EQUATION_SOURCES.md`, `CLAIM_LOCK.md` |
| `referenced/` | Files the manuscript names: the G1 body specification (`spec/g1.yaml`), the analytic-bound and search scripts (`src/`), result ledgers (`results/`), claim registry |
| `code/` | The implementation: Python package `movement_law` (`src/`), body specifications (`spec/`), model fetch script (`models/`), tests, tools, examples |

## What you need to install

- Linux x86-64 (the results were produced on Linux), Python 3.10 or newer (3.12 used), `git`, and network access to github.com
- LaTeX (TeX Live with `latexmk`, `IEEEtran`) only if you want to rebuild the PDF
- Python packages, pinned in `code/requirements-research-lock.txt` (minimal research environment) and `code/requirements-v1.txt` (full pip freeze of the environment used):
  - `mujoco==3.2.7` (other versions are untested; the package accepts `>=3.2.7,<3.3`)
  - `numpy`, `scipy`, `PyYAML`
  - `cma==4.5.0` (used by all the search scripts)
  - `matplotlib`, `imageio`, `imageio-ffmpeg` (plots and rendering only)
  - `pytest` (tests)
- Optional: `drake` (`pydrake`), only for the second-simulator replication scripts; `torch`, only for the learned-baseline scripts in `code/src/baselines/`

## Setup

```bash
git clone https://github.com/rohit-ravi2/gris-paper.git
cd gris-paper

python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements-research-lock.txt   # pinned versions
pip install -e code              # installs the movement_law package; cma is now a declared dependency
# optional: pip install -e "code[drake]"   or   pip install -e "code[baselines]"

bash code/models/fetch_menagerie.sh --minimal   # G1 and H1 only (~80 MB); omit --minimal for every Menagerie robot
```

## Robot models (G1 and H1)

The repository does not contain robot meshes. The body specifications point at [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Google DeepMind, each robot folder carries its own upstream license, summarised in `code/models/LICENSES.md`). `code/models/fetch_menagerie.sh`:

1. clones Menagerie into `code/models/menagerie`,
2. checks out the exact commit in `code/models/MENAGERIE_PIN` (`370c43965323c0944b433b202aac5058b5f907a9`),
3. creates the link `code/models/mujoco_menagerie -> menagerie` (the spec registry and the research scripts use that name),
4. adds the older Menagerie folders some bodies need under `code/models/menagerie_pinned/`.

`--minimal` fetches only `unitree_g1` and `unitree_h1` (with their LICENSE files) by sparse checkout at the same commit, about 80 MB; this is all the paper needs. Without `--minimal` the script fetches every robot, which the cross-body demonstrations in `code/` use. Model files are never edited. The full fetched folder is about 2.5 GB with git history (2.0 GB of files; G1 is 38 MB and H1 17 MB) and is git-ignored. After the script, these exist:

- `code/models/menagerie/unitree_g1/scene_mjx.xml` (G1, used by `referenced/spec/g1.yaml`; 29 actuated joints in the file, 36 coordinates)
- `code/models/menagerie/unitree_h1/scene.xml` (H1)

`movement_law.paths.MODELS` defaults to `code/models`. To keep the models elsewhere set `MOVEMENT_LAW_MODELS=/path/to/models` (it must contain `mujoco_menagerie`), or `MOVEMENT_LAW_MENAGERIE=/path/to/mujoco_menagerie`.

Check it worked:

```bash
python - <<'PY'
import mujoco
from movement_law.spec.registry import resolve_path
for p in ["<menagerie>/unitree_g1/scene_mjx.xml", "<menagerie>/unitree_h1/scene.xml"]:
    print(resolve_path(p), mujoco.MjModel.from_xml_path(resolve_path(p)).nq)
PY
pytest -q code/tests/test_unified_layout.py
python code/tests/g1_identity_regression.py --tree code --case plant_G1     # builds the G1 plant, prints digests
```

## Reproducing the work

Scripts add their own source directory to `sys.path`; run them from the directory shown, with the venv active. Searches are long (hours for the large ones, run with several workers), stochastic and seeded; seeds are in the scripts and result files. Timesteps are 1 ms, with 0.5 ms as the consistency check. Run heavy jobs with a memory cap, for example `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 python ...`.

Each main result, the code that produces it, and the recorded output in this repository:

| Result in the paper | Code | Recorded output here | Status |
|---|---|---|---|
| Actuator envelope, joint-work and takeoff-energy bounds, sampled frontier | `referenced/src/robot_bound.py`, `referenced/src/bound.py` | `referenced/results/phase9/achieved_bound.json`, `analytic_verdict.json`, figure `referenced/results/phase9/figs/` | runnable (no search) |
| Recruitment rises with demand (G1, H1) | `referenced/src/branch_i.py` | `referenced/results/phase9/pr_demand_faithful.json`, `pr_duration_faithful.json` | runnable; long search |
| Unseeded and seeded jumps, budget ladder, capacity placement | `referenced/src/branch_i.py`, `code/src/gate_a*.py`, `code/src/aprior_*.py` | `referenced/results/phase9/*_faithful.json`, `gate_a_ladder.json`, `asym_*_faithful.json`; physics-variant re-optimisation in `referenced/results/phase10/` | runnable; long search |
| Seeded vs unseeded in Drake | `code/src/xsim_export.py`, `xsim_drake.py`, `xsim_drake_score.py` (need `pip install drake`) | `referenced/results/phase10/xsim/drake_results.json` (per-solution MuJoCo and Drake replays, recorded 4 October 2026), `drake_sweep_log.txt`, `armature.json`; summary in `referenced/CLAIM_REGISTRY.md` (CLAIM-NS-04). The stored solution files (`*.pkl`, about 20 MB) are not included | runnable (`python xsim_export.py`, then `python xsim_drake.py` in a venv with `drake`, then `python xsim_drake_score.py`, from `code/src`) |
| Throw, capacity interventions (Table of capacity interventions) | `referenced/src/throw.py`, `code/src/engine/construct.py` | `referenced/results/construct/LEDGER.md`, `referenced/results/construct_full/throw_*.json` | runnable; long search |
| Wind-up throw under the corrected envelope (segment-speed figure) | `code/src/engine/emergence.py` | `referenced/results/mechanism_corrected_throw.json` | runnable |
| Landing and balance (appendix) | `code/src/engine/`, `code/src/balance_law/` | `referenced/results/phase14/*.json` | runnable |
| Backflip, push recovery and other movements (appendix and project page) | `code/src/engine/backflip.py`, `code/src/engine/robust_push.py` (each module docstring gives usage) | not included | runnable; outputs not in repo |

`manuscript/EQUATION_SOURCES.md` maps every numbered equation to the function that implements it, and `manuscript/CLAIM_LOCK.md` maps every quoted number to its line in `referenced/CLAIM_REGISTRY.md` or its addendum.

The package also provides the `mlaw` command (`mlaw list-skills`); see `code/docs/framework/README_PACKAGE.md`.

## Rebuilding the paper

```bash
cd manuscript
latexmk -pdf main.tex
```

The document class is `IEEEtran` in one-column journal mode.

## Known limits of this repository

- The G1 and H1 robot models come from Menagerie (the fetch step above). Unitree's manufacturer URDFs, named in the `urdf:` fields of the specs as the recorded source of torque and speed limits, are not included.
- Some JSON records under `code/tests/` had home-directory paths of the machine they were produced on; these are shortened to `~/...`. Scratch outputs of test scripts go to `$SCRATCH` (default `/tmp`).
- Some scripts under `code/src/` were written for the research tree and write to or read from `results/...` folders relative to `code/`; those folders are created by running the scripts. The recorded outputs used by the paper are in `referenced/results/` as listed above.
- `code/docs/framework/README_PACKAGE.md` says "License: MIT" while `code/pyproject.toml` says UNRELEASED; no licence has been chosen, and the author will reconcile these.
- Licence: no code licence has been chosen for this repository yet. `code/pyproject.toml` still says "UNRELEASED". Third-party model licences are in `code/models/LICENSES.md`.

Nothing here has been submitted to any venue.
