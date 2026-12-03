"""Object specs derived from an object's own compiled MuJoCo model, the way bodyspec derives a robot from its MJCF. MIT licence.

    from movement_law.objects import extract
    s = extract(m, "hammer")                 # mass, COM, inertia, geometry, friction, grasp segments, affordances
    s.affordances["strike"]                  # {"source": "derived", "why": {...}} or {"source": "declared", ...}

DERIVED from the compiled model (nothing typed in): mass (body_mass), centre of mass (body_ipos), inertia tensor about the COM
(body_inertia rotated by body_iquat), every collision geom's type / size / pose / friction / condim, the joint that holds the body
(free, hinge, slide: axis, damping, frictionloss), the volume centroid (uniform-density centroid of the geoms), grasp segments and
heads (geometry rules in parts()), and affordance tags (rules in affordances.py, every rule's inputs recorded).
DECLARED: rule thresholds (constants below and in affordances.py, part of this module's version) and any explicit tags passed as
`declared=` (fallback; recorded with source "declared" and never silently mixed with derived tags)."""
import copy
from dataclasses import dataclass, field
import numpy as np

OBJECTS_VERSION = "4"
GEOM_TYPES = {0: "plane", 1: "hfield", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh", 8: "sdf"}
# declared geometry rule constants (part of OBJECTS_VERSION)
GRASP_HALF_MAX = 0.02    # m: a segment is graspable when both of its cross-section half-extents are <= this (fits a ~4 cm jaw)
HANDLE_ASPECT = 2.5      # a graspable segment is a handle when its long half-extent >= HANDLE_ASPECT x its larger cross half-extent
THIN_RATIO = 0.2         # a geom is a plate when its smallest half-extent <= THIN_RATIO x its middle one


def _mj():
    import mujoco
    return mujoco


def _quat2mat(q):
    mj = _mj(); R = np.zeros(9); mj.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def geom_half(t, size, aabb=None):
    """Half-extents along the geom's own axes."""
    r = float(size[0])
    if t == 2: return np.array([r, r, r])
    if t == 3: return np.array([r, r, float(size[1]) + r])
    if t == 5: return np.array([r, r, float(size[1])])
    if t in (4, 6): return np.array(size[:3], float)
    return np.array(aabb[3:6], float) if aabb is not None else np.zeros(3)


def geom_volume(t, size, aabb=None):
    r = float(size[0])
    if t == 2: return 4 / 3 * np.pi * r ** 3
    if t == 3: return np.pi * r * r * 2 * float(size[1]) + 4 / 3 * np.pi * r ** 3
    if t == 5: return np.pi * r * r * 2 * float(size[1])
    if t == 4: return 4 / 3 * np.pi * float(np.prod(size[:3]))
    if t == 6: return 8.0 * float(np.prod(size[:3]))
    return 8.0 * float(np.prod(aabb[3:6])) * 0.5 if aabb is not None else 0.0   # mesh: half its bounding box (declared rough fill)


@dataclass
class ObjectSpec:
    name: str
    body_id: int
    mass: float
    com: np.ndarray                     # body frame
    inertia: np.ndarray                 # 3x3 about the COM, body frame
    principal: np.ndarray               # principal moments (ascending)
    axes: np.ndarray                    # principal axes (columns, body frame)
    geoms: list                         # [{name, id, type, centre, R, half, volume, friction, condim}] body frame
    joint: dict                         # {"type": free|hinge|slide|none, ...}
    volume: float
    centroid: np.ndarray                # uniform-density centroid of the geoms (body frame): what geometry alone suggests
    long_axis: np.ndarray               # body frame unit vector of the largest extent
    length: float                       # extent along long_axis
    handle: dict = None                 # graspable elongated segment {geom, p0, p1, axis, half_cross} (body frame)
    head: dict = None                   # mass-bearing part at one end of the handle {geom, centre, face_normal, side}
    radius: float = None                # spheres / cylinders: rolling radius
    kappa: float = None                 # I_spin / (m r^2): 0.4 solid sphere, 0.667 thin shell, 0.5 solid cylinder
    affordances: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    # --------------------------------------------------------------- world-frame helpers (state d)
    def pose(self, d):
        return np.array(d.xpos[self.body_id]), np.array(d.xmat[self.body_id]).reshape(3, 3)

    def world(self, d, p_local):
        x, R = self.pose(d); return x + R @ np.asarray(p_local, float)

    def com_world(self, d): return self.world(d, self.com)

    def along(self, s):
        """Body-frame point at arc length s (m) along the handle axis from the handle's p0 end."""
        h = self.handle; return h["p0"] + h["axis"] * float(s)

    def handle_s(self, p_local):
        """Arc length of the projection of a body-frame point on the handle axis (from p0)."""
        h = self.handle; return float((np.asarray(p_local, float) - h["p0"]) @ h["axis"])

    # --------------------------------------------------------------- what an observer WITHOUT this layer would assume
    def unaware(self):
        """The object-blind spec used by the discriminator: same geometry (it can see where handle and head are, so it can aim),
        NO mass properties: a massless tool (mass 0, COM at the volume centroid, zero inertia). A controller fed this spec picks
        the grasp as if weight distribution did not matter and adds no load feed-forward."""
        u = copy.deepcopy(self); u.mass = 0.0; u.com = self.centroid.copy(); u.inertia = np.zeros((3, 3)); u.principal = np.zeros(3)
        u.provenance = dict(self.provenance, variant="unaware (massless tool, geometry only)"); return u

    def loaded(self, mass, point_local):
        """The spec of this object carrying a point load `mass` at body-frame `point_local` (e.g. material on a blade): combined
        mass, COM and inertia about the new COM (parallel axis). Geometry and affordances unchanged."""
        if mass <= 0: return copy.deepcopy(self)
        u = copy.deepcopy(self); p = np.asarray(point_local, float); M = self.mass + float(mass)
        c = (self.mass * self.com + float(mass) * p) / M
        def pa(mm, r): return mm * (float(r @ r) * np.eye(3) - np.outer(r, r))
        u.inertia = self.inertia + pa(self.mass, self.com - c) + pa(float(mass), p - c); u.mass = M; u.com = c
        u.principal = np.linalg.eigvalsh(u.inertia); u.provenance = dict(self.provenance, variant=f"loaded +{mass:.3f} kg at {np.round(p, 3).tolist()}")
        return u

    def summary(self):
        r = lambda x: np.round(np.asarray(x, float), 4).tolist()
        return dict(name=self.name, mass=round(self.mass, 4), com=r(self.com), centroid=r(self.centroid), principal=r(self.principal),
                    length=round(self.length, 4), joint=self.joint.get("type"), radius=self.radius, kappa=None if self.kappa is None else round(self.kappa, 3),
                    handle=None if self.handle is None else dict(geom=self.handle["geom"], length=round(self.handle["length"], 4)),
                    head=None if self.head is None else dict(geom=self.head["geom"], side=self.head["side"]),
                    affordances={k: v["source"] for k, v in self.affordances.items()})


def _body_id(m, body):
    if isinstance(body, (int, np.integer)): return int(body)
    mj = _mj(); b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
    if b < 0: raise KeyError(f"no body {body!r}")
    return b


def _joint(m, b):
    mj = _mj(); js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b]
    if not js: return dict(type="none")
    names = {int(mj.mjtJoint.mjJNT_FREE): "free", int(mj.mjtJoint.mjJNT_HINGE): "hinge", int(mj.mjtJoint.mjJNT_SLIDE): "slide", int(mj.mjtJoint.mjJNT_BALL): "ball"}
    out = []
    for j in js:
        d = int(m.jnt_dofadr[j])
        out.append(dict(type=names.get(int(m.jnt_type[j]), "other"), id=j, name=mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j), axis=np.array(m.jnt_axis[j], float),
                        pos=np.array(m.jnt_pos[j], float), damping=float(m.dof_damping[d]), frictionloss=float(m.dof_frictionloss[d]),
                        range=tuple(m.jnt_range[j]) if m.jnt_limited[j] else None))
    j0 = dict(out[0]); j0["all"] = out
    if len(out) > 1: j0["type"] = "+".join(o["type"] for o in out)
    return j0


def extract(m, body, d=None, declared=None):
    """ObjectSpec of one body of a compiled model. declared: optional {tag: note} explicit affordance tags (fallback)."""
    from .affordances import derive
    mj = _mj(); b = _body_id(m, body)
    R_i = _quat2mat(m.body_iquat[b]); I = R_i @ np.diag(m.body_inertia[b]) @ R_i.T
    w, V = np.linalg.eigh(I)
    geoms = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != b: continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]): continue          # visual-only geoms are not the object's shape
        t = int(m.geom_type[g]); half = geom_half(t, m.geom_size[g], m.geom_aabb[g])
        geoms.append(dict(name=mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g), id=g, type=GEOM_TYPES.get(t, str(t)), t=t, centre=np.array(m.geom_pos[g], float),
                          R=_quat2mat(m.geom_quat[g]), half=half, volume=geom_volume(t, m.geom_size[g], m.geom_aabb[g]),
                          friction=np.array(m.geom_friction[g], float), condim=int(m.geom_condim[g])))
    vol = sum(gg["volume"] for gg in geoms)
    cen = sum(gg["volume"] * gg["centre"] for gg in geoms) / vol if vol > 0 else np.array(m.body_ipos[b], float)
    # body-frame AABB of the geoms -> long axis (box corners rotated)
    pts = []
    for gg in geoms:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1): pts.append(gg["centre"] + gg["R"] @ (gg["half"] * np.array([sx, sy, sz])))
    pts = np.array(pts) if pts else np.zeros((1, 3))
    if len(pts) > 1:
        C = np.cov((pts - pts.mean(0)).T); ew, ev = np.linalg.eigh(C); ax = ev[:, -1]
    else: ax = np.array([1.0, 0, 0])
    ax = ax / np.linalg.norm(ax); proj = pts @ ax; L = float(proj.max() - proj.min())
    s = ObjectSpec(name=mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b), body_id=b, mass=float(m.body_mass[b]), com=np.array(m.body_ipos[b], float), inertia=I,
                   principal=w, axes=V, geoms=geoms, joint=_joint(m, b), volume=float(vol), centroid=np.asarray(cen, float), long_axis=ax, length=L,
                   provenance=dict(source="compiled MuJoCo model", objects_version=OBJECTS_VERSION, mass="body_mass", com="body_ipos",
                                   inertia="body_inertia + body_iquat", geometry="collision geoms"))
    parts(s)
    s.affordances = derive(s, declared=declared)
    return s


def parts(s):
    """Grasp segment (handle), head and rolling radius from the geometry (rules: GRASP_HALF_MAX, HANDLE_ASPECT, THIN_RATIO)."""
    best = None
    for gg in s.geoms:
        h = gg["half"]; k = int(np.argmax(h)); cross = np.delete(h, k)
        if gg["t"] in (2,): continue
        if max(cross) <= GRASP_HALF_MAX and h[k] >= HANDLE_ASPECT * max(cross) and (best is None or h[k] > best[1][best[2]]):
            best = (gg, h, k)
    if best is not None:
        gg, h, k = best; a = gg["R"][:, k]; c = gg["centre"]
        # orient the axis AWAY from the mass-bearing end so p0 is the free (grip) end when the object has a head
        others = [o for o in s.geoms if o is not gg]
        far = sum(o["volume"] * o["centre"] for o in others) / max(sum(o["volume"] for o in others), 1e-12) if others else c
        if others and (far - c) @ a < 0: a = -a
        p0, p1 = c - a * h[k], c + a * h[k]
        s.handle = dict(geom=gg["name"], id=gg["id"], p0=p0, p1=p1, axis=a, length=float(2 * h[k]), half_cross=np.delete(h, k).tolist())
        # head: the other geom whose centre projects at/beyond the p1 end with the largest cross-section perpendicular to the axis
        cand = [(float((o["centre"] - p0) @ a), o) for o in others]
        cand = [c_ for c_ in cand if c_[0] >= 0.75 * s.handle["length"]]
        if cand:
            sproj, o = max(cand, key=lambda c_: c_[1]["volume"])
            # striking face: the head's axis most perpendicular to the handle, the face on the side the head extends further
            dots = [abs(o["R"][:, i] @ a) for i in range(3)]; ex = [o["half"][i] * (1 - dots[i]) for i in range(3)]; i = int(np.argmax(ex))
            n = o["R"][:, i]
            s.head = dict(geom=o["name"], id=o["id"], centre=o["centre"], axis=n, half_along=float(o["half"][i]), side="p1", s=sproj)
    for gg in s.geoms:
        if gg["t"] == 2 and gg["volume"] >= 0.8 * s.volume:
            r = float(gg["half"][0]); s.radius = r; s.kappa = float(np.mean(s.principal)) / max(s.mass * r * r, 1e-12)
        elif gg["t"] == 5 and gg["volume"] >= 0.8 * s.volume:
            r = float(gg["half"][0]); s.radius = r; a = gg["R"][:, 2]; s.kappa = float(a @ s.inertia @ a) / max(s.mass * r * r, 1e-12)
    return s
