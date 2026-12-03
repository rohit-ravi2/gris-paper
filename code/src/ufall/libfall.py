"""Library fall: a searched whole-body fall (ufall.traj k2 family: two keyframes, contact-switched, near/far mirrored by
the lateral fall side at commit, three stiffness scales) used as the fall mode after the balance controller commits.
The library is results/unified/fall/traj/<id>_opt.json (per-state optima found offline from the old commit states).
Cross-evaluation on the promoted controller's own commit states (results/unified/cycle3/l2_cross.py) is the selection
test: a library entry is nominated on the dev rows and verified on the held rows at both timesteps.
Usage in the harness: fall_trial(..., mode="lib:D011")."""
import json

import numpy as np

from movement_law.paths import RESULTS
from ufall.traj import Traj

LIB = RESULTS / "unified" / "fall" / "traj"
_X = {}


def best_x(rid):
    if rid not in _X:
        _X[rid] = np.asarray(json.loads((LIB / f"{rid}_opt.json").read_text())["best_x"], float)
    return _X[rid]


class LibFall(Traj):
    """ufall.traj controller under the harness interface (touched() without arguments)."""
    def __init__(self, rid, m, d, R, torso):
        super().__init__(best_x(rid), m, d, R, torso)
        self.rid = rid
        self._t = 0.0

    def torque(self, d, t):
        self._t = t
        return super().torque(d, t)

    def touched(self, *a):
        super().touched(self._t)


def factory(rid):
    return lambda R, d, t, ctx: LibFall(rid, ctx["S"]["m"], d, R, ctx["facts"]["torso"])
