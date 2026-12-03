"""Enumerate MATRIX-1 cells: every (body, skill) with skill.backend == movement_law whose capability requirements the body meets.
Population: bundled toy bodies + reviewed specs under spec/bodies. The five legacy v0 research specs (G1, G1H, H1, T1, Apollo)
are excluded (they serve the v1 research harness; LIMITATIONS BODY-02); the same robots enter through their spec/bodies entries.
usage: cells.py <out.json>"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "disable")
from movement_law.spec import list_specs, load_body
from movement_law import skills as S
LEGACY_V0 = {"G1", "G1H", "H1", "T1", "Apollo"}
cells = []; errors = {}; bodies = []
for name, path in list_specs():
    if name in LEGACY_V0: continue
    try:
        b = load_body(name); caps = b.capabilities()
    except Exception as ex:
        errors[name] = f"{type(ex).__name__}: {ex}"[:300]; continue
    bodies.append(name)
    for sk in S.list_skills():
        if sk.backend != "movement_law": continue
        if sk.can_run(b, caps)[0]: cells.append([name, sk.name])
json.dump(dict(cells=cells, bodies=bodies, load_errors=errors, n_skills=len({c[1] for c in cells})), open(sys.argv[1], "w"), indent=0)
print(len(cells), "cells", len(bodies), "bodies", len({c[1] for c in cells}), "skills", "load errors:", errors)
