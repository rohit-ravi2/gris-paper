"""Hand geometry derived from a body spec: finger chains (palm -> distal joints) and fingertip points.

The fingertip of a finger is the farthest point of its distal link's collision geometry along the declared tip axis
(end_effectors.<hand>.tip_axis.<finger>, e.g. '-y'); with no declared axis, along the direction from the distal joint anchor to the
centroid of the link's collision geometry (the link points away from its joint)."""
import numpy as np


def _mj():
    import mujoco; return mujoco


_AX = {"x": 0, "y": 1, "z": 2}


def _axis(s):
    v = np.zeros(3); v[_AX[s[-1]]] = -1.0 if s.startswith("-") else 1.0; return v


def _geom_points_local(m, d, bid):
    """corner points of the collidable geoms of body bid, in the body frame (geom AABBs in their own frames)."""
    pts = []; R = d.xmat[bid].reshape(3, 3); p = d.xpos[bid]
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != bid or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
        c = m.geom_aabb[g][:3]; h = m.geom_aabb[g][3:]; Rg = d.geom_xmat[g].reshape(3, 3); pg = d.geom_xpos[g]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    w = pg + Rg @ (c + np.array([sx, sy, sz]) * h); pts.append(R.T @ (w - p))
    return np.array(pts)


class Hand:
    def __init__(self, body, m, d=None, name=None):
        mj = _mj()
        if d is None: d = mj.MjData(m); mj.mj_forward(m, d)
        names = [n for n, e in body.end_effectors.items() if e.get("kind") == "dex_hand"]
        if not names: raise RuntimeError(f"{body.name} declares no dex_hand effector")
        self.name = name or names[0]; e = body.end_effectors[self.name]; self.m = m
        self.palm = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, e["body"]); axes = e.get("tip_axis") or {}
        self.fingers = {}
        for f, bn in (e.get("distal") or {}).items():
            b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bn)
            if b < 0: continue
            js = []; x = b
            while x > 0 and x != self.palm:
                js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == x and int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))] + js
                x = int(m.body_parentid[x])
            if x != self.palm or not js: continue
            P = _geom_points_local(m, d, b)
            if len(P) == 0: continue
            if f in axes: a = _axis(axes[f]); src = "declared"
            else:
                jl = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b]
                anc = (d.xmat[b].reshape(3, 3).T @ (d.xanchor[jl[0]] - d.xpos[b])) if jl else np.zeros(3)
                a = P.mean(axis=0) - anc; a /= max(1e-9, np.linalg.norm(a)); src = "derived"
            k = int(np.argmax(P @ a)); tip = P[k].copy()
            # centre the tip on the axis: average the points within 2 mm of the extreme extent
            near = P[(P @ a) >= (P @ a).max() - 0.002]; tip = near.mean(axis=0)
            self.fingers[f] = dict(distal=b, joints=js, tip_local=tip, axis_src=src)
        if not self.fingers: raise RuntimeError("no finger chain resolves from palm to a distal link")

    def tip(self, d, f):
        F = self.fingers[f]; b = F["distal"]; return np.array(d.xpos[b]) + d.xmat[b].reshape(3, 3) @ F["tip_local"]

    def qadr(self, f): return [int(self.m.jnt_qposadr[j]) for j in self.fingers[f]["joints"]]
