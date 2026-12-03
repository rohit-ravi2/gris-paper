#!/usr/bin/env python3
"""Build a clean local public export of movement-law (no remote, no publish).

Copies an allowlist of tracked files from this worktree, scrubs absolute home paths,
adds MIT LICENSE + NOTICE/THIRD_PARTY, a top-level README, a MATRIX-1 pilot status
note, and tools/scrub_gate.py. Optionally initialises a new git repo with no remotes.

Usage:
  python tools/export_public.py DEST
  python tools/export_public.py DEST --git

If DEST already exists it is moved to DEST_attic_<utc>, never deleted.
"""
from __future__ import annotations
import argparse, datetime, os, re, shutil, stat, subprocess, sys
from pathlib import Path

ALLOW_DIRS = [
    "src/movement_law", "src/bodyspec", "spec/bodies",
    "models/tools", "docs/framework", "examples/framework",
    "tools/matrix1", "results/matrix1",
]
ALLOW_FILES = [
    "models/fetch_menagerie.sh", "models/MENAGERIE_PIN", "models/LICENSES.md",
    "models/licenses.json", "models/speed_citations.json",
    "pyproject.toml", ".github/workflows/framework-ci.yml",
    "tools/export_catalog_json.py", "tools/render_dramatic.py",
]
TEST_GLOBS = ["tests/test_mlaw*.py", "tests/test_wbc*.py", "tests/conftest.py"]
# never ship this, even if it later appears under an allowlisted tree
EXCLUDE_NAMES = {"three_jumps.html", "MUJOCO_LOG.TXT"}
EXCLUDE_DIR_NAMES = {"__pycache__", "cells", ".git"}

HOME = re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)>]+)?")
MARKERS = ("/spec/bodies/", "/src/", "/models/", "/results/", "/docs/", "/tools/", "/tests/", "/examples/", "/.github/")

README = r'''# movement-law

A body-general framework for constructed robot controllers in simulation: give it a robot (MJCF + a short YAML spec) and a physical effect ("the object ends here, at rest", "the base holds stance under a push"), and it derives the plant from the model, builds a controller, rolls it out in MuJoCo, and can emit a machine-checkable certificate.

This checkout is a **local, unpublished export** (no remote). The release scope is **100 verified distinct behaviours** (dev evidence: one nominal episode passes and every null controller fails); this tree is the package being prepared for that release, not an announced version.

## Status (please read)

- **License:** MIT, Copyright (c) 2026 Rohit Ravi. Third-party robot models are not bundled; they keep their own licenses (see `NOTICE` and `THIRD_PARTY.md`).
- **Two counts, always together** (skill-counting rules are not settled; neither number is a "skill count"):
  - (a) catalog cells `(effect, contact mode, form)`
  - (b) distinct behaviours `(effect, contact mode)` with form variants (`*_legged`, `*_dual`, `mm_*`) collapsed
- Current: (a) 140 implemented / 131 verified of 189 cells; (b) 109 implemented / **100 verified** of 136 behaviours (52 verified under the strict distinctness rule, see docs/framework/DISTINCTNESS_AUDIT_20261127.md).
- Run `mlaw catalog` or see [docs/framework/SKILL_CATALOG.md](docs/framework/SKILL_CATALOG.md) for the current numbers.
- **MATRIX-1** (`tools/matrix1`, `results/matrix1`) is a pre-registered body×skill **pilot / dress rehearsal** only. It is **not** the certification of record. A cell that passed under that run is a **MATRIX-1 pilot pass**, not certified.
- **MATRIX-2** is the first official certification round (prereg draft only; not yet run). It is written to fix the MATRIX-1 caveats (reserved held-out flag, grader NOT-COVERED reporting, required `repeat_equal`, non-vacuous goals plus a full null screen as a gate, stronger perturbations that defeat open-loop replay, no bar changes after drafting, fresh held-out seeds).
- A `certificate.json` produced by `mlaw certify` is a statement about this simulator, this model file and this grid. It is not a hardware claim.

## Install (CPU, Python >= 3.10)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
mlaw list-bodies
bash examples/framework/quickstart.sh /tmp/mlaw_qs
```

Bundled toy bodies ship with the package (arms, hands, quadrupeds, a quadrotor, wheeled bases, a mobile manipulator). Third-party [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) models are fetched, unedited, at the pinned commit:

```bash
models/fetch_menagerie.sh
```

Then `spec/bodies/<id>/body.yaml` is enough for `mlaw list-bodies` / `mlaw run`. The pin and license survey are in `models/MENAGERIE_PIN` and `models/LICENSES.md`. This repo pins MuJoCo 3.2.x; a few upstream models require MuJoCo >= 3.3 (see the pending-decision list below).

## CLI

```bash
mlaw catalog                  # both counts; also --markdown
mlaw run toy_arm pick_place
mlaw certify toy_arm pick_place --out cert/ --seeds 0,1 --perturbations nominal,offset
mlaw validate-cert cert/certificate.json
mlaw vacuity toy_arm pick_place
```

```bash
mlaw render franka_emika_panda throw_object --out throw.mp4        # offscreen engineering render (MUJOCO_GL=egl)
python tools/render_dramatic.py select throw_object franka_emika_panda pick.json   # most active passing dev variant
python tools/render_dramatic.py render pick.json throw.mp4         # tracking camera, dead time trimmed
python tools/export_catalog_json.py catalog.json --clips clips/    # catalog JSON for a web explorer
```

A render is engineering media, never evidence or a certificate. Known open failures and body limits are listed in [docs/framework/LIMITATIONS.md](docs/framework/LIMITATIONS.md).

Docs: [docs/framework/README_PACKAGE.md](docs/framework/README_PACKAGE.md) · [QUICKSTART](docs/framework/QUICKSTART.md) · [BRING_YOUR_OWN_ROBOT](docs/framework/BRING_YOUR_OWN_ROBOT.md) · [ADD_A_SKILL](docs/framework/ADD_A_SKILL.md) · [CERTIFICATE](docs/framework/CERTIFICATE.md) · [LIMITATIONS](docs/framework/LIMITATIONS.md).

## Third-party models — pending redistribution decisions

These Menagerie folders are listed **pending a decision** (ship or exclude) before any public release. They are not bundled here; `fetch_menagerie.sh` would still pull them with upstream. Vendor names are used nominatively.

| folder | issue |
|---|---|
| `skydio_x2` | LICENSE copyright line names Shadow Robot Company Ltd (possible upstream copy-paste). Confirm the holder. |
| `apptronik_apollo` | LICENSE header is the template `Copyright [2024] [Apptronik]`. |
| `hello_robot_stretch` / `hello_robot_stretch_3` | Stretch 2 is BSD-3-Clause-Clear (no patent grant). Both need MuJoCo >= 3.3; this repo pins 3.2.x. |
| `kuka_iiwa_14` | BSD-3-Clause text is inherited from Drake (Robot Locomotion Group @ CSAIL), not from KUKA. **The Drake notice is kept** in `THIRD_PARTY.md`. |

## Hygiene

`python tools/scrub_gate.py` must pass on this tree (no home paths, no internal bot/tool names, no secret-like patterns).
'''

STATUS = '''# MATRIX-1 records — pilot / dress rehearsal only

The files in this directory (prereg, addenda, held-out summaries, certificates, stage-2–4 records) are the records of a **pre-registered pilot / dress rehearsal**.

They are **not** the certification of record. Rohit declined to accept MATRIX-1 as official (2026-11-26). A cell that passed under that run is a **MATRIX-1 pilot pass**, not certified.

The historical documents may use the word "certified" in the pilot's own wording; that wording does not change the status above. Do not copy these results into a claim registry as certified-of-record.

The first official certification round is **MATRIX-2** (prereg draft only; not yet run).
'''

NOTICE = '''This repository's original source is licensed under the MIT License (see LICENSE).
Copyright (c) 2026 Rohit Ravi.

This is a local, unpublished export. Bundled toy robot models under src/movement_law/bodies/ are original work, also offered under MIT unless a file in that folder says otherwise.

Third-party robot models from MuJoCo Menagerie (https://github.com/google-deepmind/mujoco_menagerie) are NOT vendored in this tree. They are fetched unedited at the commit in models/MENAGERIE_PIN by models/fetch_menagerie.sh, and each model keeps the license in its upstream folder (survey: models/LICENSES.md). See THIRD_PARTY.md.

Four Menagerie folders are pending a redistribution decision and are listed in README.md and THIRD_PARTY.md: skydio_x2, apptronik_apollo, hello_robot_stretch / hello_robot_stretch_3, and kuka_iiwa_14 (Drake notice kept).
'''

GITIGNORE = '''.venv/
venv/
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.pytest_cache/
.mypy_cache/
models/menagerie/
models/menagerie_pinned/
MUJOCO_LOG.TXT
*.mp4
*.gif
'''


def src_root() -> Path:
    return Path(__file__).resolve().parents[1]


def tracked(root: Path) -> set[str]:
    out = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    return {p for p in out.decode().split("\0") if p}


def wanted(root: Path, tracked_files: set[str]) -> list[str]:
    files = set()
    for d in ALLOW_DIRS:
        prefix = d.rstrip("/") + "/"
        for rel in tracked_files:
            if rel == d or rel.startswith(prefix):
                files.add(rel)
    for f in ALLOW_FILES:
        if f in tracked_files:
            files.add(f)
    for g in TEST_GLOBS:
        for p in root.glob(g):
            rel = str(p.relative_to(root))
            if rel in tracked_files:
                files.add(rel)
    # always take the scrub gate from this worktree (may be untracked until committed)
    files = {rel for rel in files if Path(rel).name not in EXCLUDE_NAMES}
    files = {rel for rel in files if not any(part in EXCLUDE_DIR_NAMES for part in Path(rel).parts)}
    return sorted(files)


def scrub_home(text: str) -> str:
    def repl(m: re.Match) -> str:
        p = m.group(0)
        for marker in MARKERS:
            i = p.find(marker)
            if i >= 0:
                return p[i + 1 :]  # path relative to repo root
        return "<checkout>"
    return HOME.sub(repl, text)


def copy_file(src: Path, dest: Path, scrub: bool):
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    if b"\0" in raw[:4096]:
        dest.write_bytes(raw)
        shutil.copymode(src, dest)
        return "binary"
    try:
        text = raw.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
        enc = "latin-1"
    if scrub:
        text = scrub_home(text)
    dest.write_bytes(text.encode(enc))
    shutil.copymode(src, dest)
    return "text"


def patch_pyproject(text: str) -> str:
    text = text.replace(
        'license = { text = "UNRELEASED - license to be chosen before any public release" }',
        'license = { text = "MIT" }',
    )
    text = text.replace(
        'include = ["movement_law", "movement_law.*", "bodyspec"]',
        'include = ["movement_law", "movement_law.*", "bodyspec", "bodyspec.*"]',
    )
    text = text.replace('classifiers = ["Private :: Do Not Upload"]\n\n', "")
    return text


def patch_paths(text: str) -> str:
    old = 'MODELS = Path(os.environ.get("MOVEMENT_LAW_MODELS", REPO.parent / "models"))'
    new = 'MODELS = Path(os.environ.get("MOVEMENT_LAW_MODELS", REPO / "models"))  # public checkout: models/ is in-repo'
    if old not in text:
        raise SystemExit("paths.py MODELS assignment not found; export aborted")
    return text.replace(old, new, 1)


def attic_if_exists(dest: Path):
    if not dest.exists():
        return None
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attic = dest.parent / f"{dest.name}_attic_{ts}"
    dest.rename(attic)
    return attic


def drake_notice(root: Path) -> str:
    cand = root / "models" / "menagerie" / "kuka_iiwa_14" / "LICENSE"
    if cand.is_file():
        body = cand.read_text(errors="replace")
        return (
            "## kuka_iiwa_14 — Drake BSD-3-Clause notice (kept)\n\n"
            "The Menagerie `kuka_iiwa_14` license text is inherited from Drake "
            "(Robot Locomotion Group @ CSAIL), not from KUKA. The upstream LICENSE is reproduced below.\n\n"
            "----\n\n" + body.strip() + "\n"
        )
    return (
        "## kuka_iiwa_14 — Drake BSD-3-Clause notice (kept)\n\n"
        "The Menagerie `kuka_iiwa_14` license text is inherited from Drake "
        "(Robot Locomotion Group @ CSAIL), not from KUKA. Fetch the model with "
        "`models/fetch_menagerie.sh` and keep the LICENSE in that folder.\n\n"
        "Copyright 2012-2022 Robot Locomotion Group @ CSAIL. BSD 3-Clause.\n"
    )


def third_party(root: Path) -> str:
    return (
        "# Third-party notices\n\n"
        "Original source in this repository is MIT (see LICENSE, NOTICE).\n\n"
        "## MuJoCo Menagerie\n\n"
        "Robot models are fetched unedited from https://github.com/google-deepmind/mujoco_menagerie "
        "at the commit in `models/MENAGERIE_PIN`. Each model keeps its upstream license. "
        "A survey of those licenses is in `models/LICENSES.md` (and `models/licenses.json`). "
        "Menagerie itself is Apache-2.0. Vendor names are used nominatively only.\n\n"
        "## Pending redistribution decisions\n\n"
        "These folders are **pending a decision** (ship or exclude) before any public release:\n\n"
        "1. **skydio_x2** — Apache-2.0 license text, but the copyright line names Shadow Robot Company Ltd "
        "for a Skydio X2 model (possible upstream copy-paste). Confirm the holder.\n"
        "2. **apptronik_apollo** — LICENSE header is the template `Copyright [2024] [Apptronik]`.\n"
        "3. **hello_robot_stretch** (BSD-3-Clause-Clear, no patent grant) and **hello_robot_stretch_3** "
        "(Apache-2.0). Both need MuJoCo >= 3.3; this repository pins MuJoCo 3.2.x.\n"
        "4. **kuka_iiwa_14** — see the Drake notice below. Decision pending on whether to ship the model; "
        "the Drake notice is kept either way.\n\n"
        + drake_notice(root)
    )


LICENSE = """\
MIT License

Copyright (c) 2026 Rohit Ravi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def write_new(dest: Path, rel: str, text: str, mode=0o644):
    p = dest / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    p.chmod(mode)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    ap.add_argument("--git", action="store_true", help="git init + commit in DEST; never adds a remote")
    args = ap.parse_args(argv)
    root = src_root()
    dest = args.dest.expanduser().resolve()
    attic = attic_if_exists(dest)
    dest.mkdir(parents=True)
    files = wanted(root, tracked(root))
    n_scrub = 0
    for rel in files:
        src = root / rel
        kind = copy_file(src, dest / rel, scrub=True)
        if kind == "text":
            n_scrub += 1
    # scrub gate (from this worktree, even if not yet committed)
    gate = root / "tools" / "scrub_gate.py"
    if gate.is_file():
        copy_file(gate, dest / "tools" / "scrub_gate.py", scrub=True)
        (dest / "tools" / "scrub_gate.py").chmod(0o755)
    # patches
    py = dest / "pyproject.toml"
    py.write_text(patch_pyproject(py.read_text()))
    paths = dest / "src" / "movement_law" / "paths.py"
    paths.write_text(patch_paths(paths.read_text()))
    write_new(dest, "LICENSE", LICENSE)
    write_new(dest, "NOTICE", NOTICE)
    write_new(dest, "THIRD_PARTY.md", third_party(root))
    write_new(dest, "README.md", README)
    write_new(dest, "results/matrix1/STATUS.md", STATUS)
    write_new(dest, ".gitignore", GITIGNORE)
    write_new(dest, "tools/scrub_gate.py", (dest / "tools" / "scrub_gate.py").read_text() if (dest / "tools" / "scrub_gate.py").exists() else "", 0o755)
    # if scrub_gate wasn't in dest yet
    if not (dest / "tools" / "scrub_gate.py").read_text().strip():
        raise SystemExit("tools/scrub_gate.py missing after export")
    print(f"exported {len(files)} tracked files to {dest} (text files home-path-scrubbed)")
    if attic:
        print(f"previous dest moved to {attic} (not deleted)")
    if args.git:
        subprocess.check_call(["git", "init", "-q", str(dest)])
        # never add a remote
        rem = subprocess.check_output(["git", "-C", str(dest), "remote"]).decode().strip()
        if rem:
            raise SystemExit(f"refusing: git init produced remotes: {rem!r}")
        subprocess.check_call(["git", "-C", str(dest), "add", "-A"])
        env = os.environ.copy()
        subprocess.check_call(
            ["git", "-C", str(dest), "commit", "-q", "-m",
             "Initial local public export of movement-law (MIT, no remote).\n\n"
             "Allowlisted sources, home paths scrubbed, MATRIX-1 kept as a pilot / dress rehearsal only."],
            env=env,
        )
        rem = subprocess.check_output(["git", "-C", str(dest), "remote"]).decode().strip()
        if rem:
            raise SystemExit(f"refusing: remotes appeared after commit: {rem!r}")
        sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"]).decode().strip()
        print(f"git repo at {dest} HEAD {sha} remotes=none")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
