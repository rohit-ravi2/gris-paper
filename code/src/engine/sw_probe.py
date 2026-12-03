"""Shared-world probe: run one catch / wrap / throw executor in the table world and print the world audit.
usage: python -m engine.sw_probe <catch|wrap|throw> [dt]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import shared_world as SW, task_compiler as TC
which = sys.argv[1]; dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
dy = 0.35 if which == "wrap" else 0.0
SW.WORLD = dict(table_dy=dy, boxes=[dict(name="a", half=[0.015]*3, pos=[0.30, -0.24 + dy, 0.655], mass=0.06), dict(name="base", half=[0.02]*3, pos=[0.31, -0.12 + dy, 0.66], mass=0.12)])
cfg = dict(catch=dict(family="catch", k=0, p0=[3.0, 0.0, 0.2], T=0.75), wrap=dict(family="wrap", k=0, r=0.014, L=1.2, g=0.15, mass=0.45),
           throw=dict(family="throw", k=0, dist=6.0, az_deg=0.0))[which]
r = TC.run_cfg(cfg, dt); print("SWPROBE", which, dt, json.dumps({k: v for k, v in r.items() if k not in ("z", "trace", "cfg")}, default=float))
