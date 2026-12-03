"""Wheeled bodies: differential-drive kinematics derived from the wheel geoms (radius, lateral offset, spin direction) and a
go-to-goal controller. Any number of driven wheels on a common axle direction; steered/omni wheels are not supported (the
spec's support.wheels lists the driven wheel joints): wheels whose spin axes are not parallel are refused at construction."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def _surface_points(m, d, g, n=32):
    """World points whose convex hull is geom g (rim/corner/vertex samples), and the radius to add around them."""
    c = np.array(d.geom_xpos[g]); R = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]; t = int(m.geom_type[g])
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False); ring = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    if t == 2: return c[None], float(sz[0])                                                    # sphere
    if t == 3: return np.stack([c + R[:, 2] * sz[1], c - R[:, 2] * sz[1]]), float(sz[0])       # capsule: segment ends + radius
    if t == 5:                                                                                # cylinder: both rims
        loc = np.concatenate([ring * sz[0] + [0, 0, sz[1]], ring * sz[0] - [0, 0, sz[1]]]); return c + loc @ R.T, 0.0
    if t == 6:                                                                                # box: corners
        loc = np.array([[a, b, z] for a in (-1, 1) for b in (-1, 1) for z in (-1, 1)]) * sz[:3]; return c + loc @ R.T, 0.0
    if t == 4:                                                                                # ellipsoid: surface samples
        ph = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
        loc = np.array([[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)] for a in th for b in ph]) * sz[:3]; return c + loc @ R.T, 0.0
    if t == 7 and m.geom_dataid[g] >= 0:                                                      # mesh: vertices
        mid = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return c + v @ R.T, 0.0
    return c[None], float(m.geom_rbound[g])


def wheel_radius(m, d, j):
    """Rolling radius of the wheel on hinge joint j: the largest distance from the spin axis to the surface of the wheel body's
    collidable geoms (all its geoms when none collides). geom_size[0] is the radius only for a coaxial cylinder or sphere."""
    b = int(m.jnt_bodyid[j]); gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
    col = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g]]
    a = np.array(d.xaxis[j]); a /= np.linalg.norm(a); o = np.array(d.xanchor[j]); r = 0.0
    for g in (col or gs):
        pts, pad = _surface_points(m, d, g); rel = pts - o; perp = rel - np.outer(rel @ a, a)
        r = max(r, float(np.linalg.norm(perp, axis=1).max()) + pad)
    return r


class DiffDrive:
    def __init__(self, body, m, d):
        mj = _mj(); mj.mj_forward(m, d)
        self.root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        Rc = d.xmat[self.root].reshape(3, 3); pc = d.xpos[self.root]
        rows = {r.target: r for r in body.actuators(m) if r.transmission == "joint"}
        self.wheels = []
        for wn in body.wheels:
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, wn); b = int(m.jnt_bodyid[j])
            radius = wheel_radius(m, d, j)
            ax_c = Rc.T @ (d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]); pos_c = Rc.T @ (d.xpos[b] - pc)
            s = float(np.cross(ax_c, np.array([0, 0, radius]))[0])           # forward ground speed per unit spin (rolling: v = w a x r z)
            r = rows.get(wn)
            if r is None: raise ValueError(f"wheel {wn} has no actuator")
            gear = float(m.actuator_gear[r.index][0])                        # a velocity servo tracks ctrl = gear * joint speed
            self.wheels.append(dict(joint=j, dof=int(m.jnt_dofadr[j]), act=r.index, type=r.type, s=s, y=float(pos_c[1]), gear=gear, axis=ax_c,
                                    lo=r.ctrlrange[0] if r.ctrlrange else -np.inf, hi=r.ctrlrange[1] if r.ctrlrange else np.inf, kv=r.kv))
        for w in self.wheels[1:]:                                            # differential drive needs one common axle direction
            if np.linalg.norm(np.cross(w["axis"], self.wheels[0]["axis"])) > 0.05:
                raise ValueError(f"wheels {body.wheels} do not share a spin-axis direction (omni/steered base): differential drive not supported")
        self.vmax = min(abs(w["s"]) * min(abs(w["lo"]), abs(w["hi"])) / (abs(w["gear"]) if w["type"] == "velocity" else 1.0)
                        for w in self.wheels) if self.wheels else 0.0
        jf = [k for k in range(m.njnt) if int(m.jnt_bodyid[k]) == self.root and int(m.jnt_type[k]) == int(mj.mjtJoint.mjJNT_FREE)][0]
        self.qv = int(m.jnt_dofadr[jf])

    def pose(self, d):
        R = d.xmat[self.root].reshape(3, 3); p = d.xpos[self.root]
        return np.array(p[:2]), float(np.arctan2(R[1, 0], R[0, 0]))

    def command(self, m, d, v, w):
        for wh in self.wheels:
            spin = (v - w * wh["y"]) / wh["s"]
            if wh["type"] == "velocity": d.ctrl[wh["act"]] = float(np.clip(spin * wh["gear"], wh["lo"], wh["hi"]))
            else: d.ctrl[wh["act"]] = float(np.clip(0.5 * (spin - d.qvel[wh["dof"]]), wh["lo"], wh["hi"]))


class GoTo:
    """Drive to a 2-D goal, then stop. Speed scales with distance (k_v) and heading error (k_w); limits from the wheels."""
    def __init__(self, body, m, d, goal, tol=0.02, k_v=1.2, k_w=3.0, frac=0.6):
        self.dd = DiffDrive(body, m, d); self.goal = np.asarray(goal, float)[:2]; self.tol = tol
        self.k_v, self.k_w = k_v, k_w; self.vmax = frac * self.dd.vmax

    def __call__(self, m, d):
        p, yaw = self.dd.pose(d); e = self.goal - p; dist = float(np.linalg.norm(e))
        if dist < self.tol: self.dd.command(m, d, 0.0, 0.0); return
        a = float(np.arctan2(e[1], e[0]) - yaw); a = (a + np.pi) % (2 * np.pi) - np.pi
        v = np.clip(self.k_v * dist * max(np.cos(a), 0.0), -self.vmax, self.vmax)
        w = self.k_w * a
        self.dd.command(m, d, float(v), float(w))
