#!/bin/bash
# Unified venv: layers on run2's .venv (mujoco 3.2.7, numpy, scipy, pytest) via a .pth file,
# so the shared venv is never modified. src/ is importable (movement_law, engine, balance_law, ...).
set -e
cd "$(dirname "$0")/.."
/usr/bin/python3 -m venv .venv
SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
R2=$(../run2/.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
printf "%s\n%s\n" "$PWD/src" "$R2" > "$SP/movement_law_unified.pth"
.venv/bin/pip install -q qpsolvers==4.13.0 osqp==1.1.3
