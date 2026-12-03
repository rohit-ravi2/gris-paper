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

bash code/models/fetch_menagerie.sh   # robot models, see next section
```

## Robot models (G1 and H1)

The repository does not contain robot meshes. The body specifications point at [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Google DeepMind, each robot folder carries its own upstream license, summarised in `code/models/LICENSES.md`). `code/models/fetch_menagerie.sh`:

1. clones Menagerie into `code/models/menagerie`,
2. checks out the exact commit in `code/models/MENAGERIE_PIN` (`370c43965323c0944b433b202aac5058b5f907a9`),
3. creates the link `code/models/mujoco_menagerie -> menagerie` (the spec registry and the research scripts use that name),
4. adds the older Menagerie folders some bodies need under `code/models/menagerie_pinned/`.

Model files are never edited. The fetched folder is about 2.5 GB with git history (2.0 GB of files; G1 is 38 MB and H1 17 MB) and is git-ignored. Fetching only what you need is possible with a sparse checkout, but the script clones everything. After the script, these exist:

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

Scripts add their own source directory to `sys.path`; run them from the directory shown, with the venv active.

- **Analytic bounds** (actuator envelope, joint-work bound, takeoff-energy bound; paper sections on the derived mathematics): `referenced/src/robot_bound.py`, `referenced/src/bound.py` (planar human reference). They need only the body specification and the model file; no search.
- **Jump search** on G1 and H1 (joint-group recruitment against demanded takeoff speed): `referenced/src/branch_i.py`.
- **Throw** (hand speed, leg and arm capacity interventions): `referenced/src/throw.py`.
- **Backflip, push recovery, box jump, and other movements**: `code/src/engine/` (for example `cd code/src && python -m engine.backflip probe`, `python -m engine.robust_push search ...`; each module's docstring gives its usage).
- **Result ledgers the paper's numbers are read from**: `referenced/results/` (for example `referenced/results/construct/LEDGER.md`). `manuscript/EQUATION_SOURCES.md` and `manuscript/CLAIM_LOCK.md` map every equation and claim to its source file.
- Searches are long (hours per run for the large ones, run in parallel with several workers), stochastic, and seeded; the seeds are in the scripts and ledgers. Simulation timesteps are 1 ms, with 0.5 ms as the consistency check. Run heavy jobs with a memory cap, for example `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 python ...`.

The package also provides the `mlaw` command (`mlaw list-skills`); see `code/docs/framework/README_PACKAGE.md`.

## Rebuilding the paper

```bash
cd manuscript
latexmk -pdf main.tex
```

The document class is `IEEEtran` in one-column journal mode.

## Known limits of this repository

- The G1 and H1 robot models come from Menagerie (the fetch step above). Unitree's manufacturer URDFs, named in the `urdf:` fields of the specs as the recorded source of torque and speed limits, are not included.
- Some run logs and result files under `code/tests/` and `code/spec/` record the absolute paths of the machine they were produced on. They are records and are not read by the code.
- Some scripts under `code/src/` were written for the research tree and may expect result folders (`results/...`) that this repository does not contain; the ledgers in `referenced/results/` are the recorded outputs.
- Licence: no code licence has been chosen for this repository yet. `code/pyproject.toml` still says "UNRELEASED". Third-party model licences are in `code/models/LICENSES.md`.

Nothing here has been submitted to any venue.
