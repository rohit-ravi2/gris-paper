"""SHARED TABLE WORLD (2026-11-15 night, B3): one world for every executor. The table and every object resting on it are put into the
catch, wrap and throw scenes (they had their own open-floor scenes), at the robot's current stance, as FREE bodies, so the executor
can collide with them and a disturbance is measured, not assumed away.
WORLD = dict(table_dy=<m, table shift along y in the robot frame>, boxes=[dict(name, half=[hx,hy,hz], pos=[x,y,z] robot frame, mass)])
Set by task_ir.run_ir before a non-place step (SHARED=1); None = the old open-floor scenes (every stored result keeps its scene)."""
import json, hashlib
import numpy as np, mujoco

WORLD = None
TABLE_POS0 = (0.45, -0.15)        # precision_pinch table centre at TABLE_DY = 0
TABLE_HALF = (0.20, 0.30, 0.02)


def tag():
    """Short hash of the world for scene file names (empty when no shared world)."""
    if WORLD is None: return ""
    return "_sw" + hashlib.sha256(json.dumps(WORLD, sort_keys=True, default=float).encode()).hexdigest()[:8]


def add(spec, top):
    """Add the table and the boxes to an MjSpec (before keys are finalised). Returns the number of free bodies added (each needs 7 key
    qpos / 6 qvel appended, in order: use key_tail())."""
    if WORLD is None: return 0
    from engine import precision_pinch as PP
    hy = WORLD.get("table_hy", TABLE_HALF[1]); cy = WORLD.get("table_cy", 0.0)      # wide world (engine.task_wide); absent = the v1 table
    b = spec.worldbody.add_body(name="sw_table", pos=[TABLE_POS0[0] + WORLD.get("table_dx", 0.0), TABLE_POS0[1] + WORLD["table_dy"] + cy, top - TABLE_HALF[2]])
    g = b.add_geom(name="sw_table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TABLE_HALF[0], hy, TABLE_HALF[2]], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
    g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    for o in WORLD["boxes"]:
        ob = spec.worldbody.add_body(name=f"sw_{o['name']}", pos=list(o["pos"]), quat=_quat(o)); ob.add_freejoint(name=f"sw_{o['name']}_free")
        if o.get("kind", "box") == "cylinder": gg = ob.add_geom(name=f"sw_{o['name']}_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=list(o["size"]), mass=o["mass"], rgba=[0.3, 0.5, 0.85, 1])
        else: gg = ob.add_geom(name=f"sw_{o['name']}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(o["half"]), mass=o["mass"], rgba=[0.3, 0.5, 0.85, 1])
        gg.condim = PP.CONTACT["condim"]; gg.friction = list(PP.CONTACT["friction"]); gg.solref = list(PP.CONTACT["solref"]); gg.solimp = list(PP.CONTACT["solimp"])
    return len(WORLD["boxes"])


def _quat(o):
    """Box orientation: identity unless the box carries a yaw (rad; wide world)."""
    if not o.get("yaw"): return [1.0, 0.0, 0.0, 0.0]
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], float(o["yaw"])); return q.tolist()


def key_tail():
    q, v = [], []
    if WORLD is None: return q, v
    for o in WORLD["boxes"]: q += list(o["pos"]) + _quat(o); v += [0.0]*6
    return q, v


class Audit:
    """Robot-world contact (table or boxes) and box displacement over a rollout. Call step(m, d) every few steps, report(m, d) at the end."""
    def __init__(self, m, robot_bodies=None):
        self.on = WORLD is not None
        if not self.on: return
        self.tg = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("sw_")}
        self.robot = set(robot_bodies) if robot_bodies is not None else {b for b in range(1, m.nbody) if not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(("sw_", "obj", "ball"))}
        self.qa = {o["name"]: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"sw_{o['name']}_free")]) for o in WORLD["boxes"]}
        self.p0 = {o["name"]: np.asarray(o["pos"], float) for o in WORLD["boxes"]}; self.peak = 0.0; self.who = None
    def step(self, m, d):
        if not self.on: return
        for ci in range(d.ncon):
            c = d.contact[ci]
            a, b = c.geom1, c.geom2
            if (a in self.tg and int(m.geom_bodyid[b]) in self.robot) or (b in self.tg and int(m.geom_bodyid[a]) in self.robot):
                fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv)
                if fv[0] > self.peak:
                    self.peak = float(fv[0]); rb = int(m.geom_bodyid[b if a in self.tg else a])
                    self.who = f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a if a in self.tg else b)}<-{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb)}@{d.time:.2f}s"
    def report(self, m, d):
        if not self.on: return None
        disp = {k: round(1000*float(np.linalg.norm(d.qpos[qa:qa + 3] - self.p0[k])), 1) for k, qa in self.qa.items()}
        reasons = (["WORLD_CONTACT"] if self.peak > 5.0 else []) + (["WORLD_DISTURBED"] if any(v > 10.0 for v in disp.values()) else [])
        return dict(contact_peak_n=round(self.peak, 1), contact_with=self.who, displaced_mm=disp, reasons=reasons)
