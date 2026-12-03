"""Momentum-capacity probe: flat ground, no push, borrow-then-repay pitch momentum pulses (L̇_y = +A then −A, 0.2 s
each) on the WBC momentum task. Measures realised peak L, ∫L and torso tilt. Usage: PYTHONPATH=src python -m ubal.momentum_capacity_probe 10 25 50 100 200"""
import sys
import numpy as np, mujoco
from wbc.run import rollout


class Pulse:
    """Borrow-then-repay pitch momentum pulse: L̇_y = +A for 0.2 s from t=0.5, then −A for 0.2 s."""
    def __init__(self, ctl, S, facts, A):
        self.ctl, self.A, self.m = ctl, A, S["m"]
        ctl.w_L = 10.0
        ctl.w["ori"] = 3.0
        self.n_steps, self.kinds, self.events, self.decision = 0, {}, [], None
        self.Lpk, self.Th, self.up_min, self.torso = 0.0, 0.0, 1.0, facts["torso"]
    def update(self, d, t):
        a = self.A if 0.5 <= t < 0.7 else (-self.A if 0.7 <= t < 0.9 else 0.0)
        self.ctl.Ldot_ff_plan = np.array([0.0, a, 0.0])
        mujoco.mj_subtreeVel(self.m, d)
        L = d.subtree_angmom[1][1]
        self.Lpk = max(self.Lpk, abs(L)); self.Th += L * 1e-3
        self.up_min = min(self.up_min, float(d.xmat[self.torso].reshape(3, 3)[2, 2]))

for A in [float(x) for x in sys.argv[1:]]:
    box = {}
    def mk(c, S, f, A=A):
        box["p"] = Pulse(c, S, f, A); return box["p"]
    r = rollout("G1", dt=1e-3, T=2.5, stepper=mk)
    p = box["p"]
    print(f"A {A:6.0f} N·m  ok {r['ok']} {r['reason']}  peak|L_y| {p.Lpk:6.2f}  ∫L_y {p.Th:+.3f}  min torso up {p.up_min:.3f}", flush=True)
