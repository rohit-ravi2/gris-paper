"""push_to_pose: move a flat rigid object to a target pose (x, y, yaw) by contact sequencing (a planar SE(2) push).

Effect-level and body-general: nothing here names a body. What the body supplies is (a) which pusher positions are reachable top-down
(an IK reachability map, derived from the model) and (b) the effector working point. The push sequence is planned by rolling out
the real contact physics (MuJoCo) on a scratch scene of the object and a kinematic pusher, beam-searching over contact-point x
push-direction x push-length primitives. The plan is then executed by the body's own IK. No demo data enters here: a demo only
supplies start and target poses (movement_law.humanize).
Declared constants (part of the version): object geometry/mass/friction, pusher radius, push speed, search widths."""
import numpy as np

TEE = dict(bar_w=0.117, bar_h=0.029, stem_w=0.029, stem_h=0.088)      # the Push-T block, metres at scale 1 (declared)
HZ = 0.02                                                              # object half-height
MASS, MU_OBJ = 0.15, 0.6
R_PUSH = 0.012                                                         # planning pusher radius (declared)
V_PUSH = 0.08                                                          # push speed m/s (quasi-static: friction stops the block within < 1 mm)
CLEAR = 0.006                                                          # pusher-to-object gap at the start of a push


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def tee_boxes(scale=1.0):
    """[(cx, cy, hx, hy)] of the two boxes of the T in its own frame (origin = bottom-centre of the bar)."""
    t = {k: v * scale for k, v in TEE.items()}
    return [(0.0, t["bar_h"] / 2, t["bar_w"] / 2, t["bar_h"] / 2), (0.0, t["bar_h"] + t["stem_h"] / 2, t["stem_w"] / 2, t["stem_h"] / 2)]


def tee_polygon(scale=1.0):
    t = {k: v * scale for k, v in TEE.items()}; bw, bh, sw, sh = t["bar_w"], t["bar_h"], t["stem_w"], t["stem_h"]
    return np.array([(-bw / 2, 0), (bw / 2, 0), (bw / 2, bh), (sw / 2, bh), (sw / 2, bh + sh), (-sw / 2, bh + sh), (-sw / 2, bh), (-bw / 2, bh)])


def _rot(th): c, s = np.cos(th), np.sin(th); return np.array([[c, -s], [s, c]])


def perimeter(scale=1.0, spacing=0.02):
    """[(point, inward normal)] sampled along the T outline (local frame)."""
    P = tee_polygon(scale); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; e = b - a; L = float(np.linalg.norm(e)); u = e / L; n_in = np.array([-u[1], u[0]])   # CCW polygon: interior on the left
        k = max(1, int(round(L / spacing)))
        for j in range(k): out.append((a + u * (L * (j + 0.5) / k), n_in))
    return out


def dist_to_polygon(pt, poly):
    d = 1e9
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]; e = b - a; t = np.clip(np.dot(pt - a, e) / np.dot(e, e), 0, 1); d = min(d, float(np.linalg.norm(pt - (a + t * e))))
    return d


def inside_polygon(pt, poly):
    x, y = pt; c = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c


class PushSim:
    """Scratch scene: floor + the object + a kinematic (mocap) cylinder pusher. Same contact solver as the real episode."""
    def __init__(self, scale=1.0, dt=0.002, mu_floor=1.0, mu_pusher=1.0, foot=None, opt_from=None):
        import mujoco as mj; self.mj = mj; self.scale = scale; self.foot = tuple(foot) if foot is not None else (0.0, 0.0, R_PUSH, R_PUSH)   # (cx, cy, hx, hy) of the closed effector in world axes, about the working point
        s = mj.MjSpec(); s.option.timestep = dt
        s.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], friction=[mu_floor, 0.005, 0.0001])
        b = s.worldbody.add_body(name="T", pos=[0, 0, HZ]); b.add_freejoint(name="Tfree")
        boxes = tee_boxes(scale); area = sum(4 * hx * hy for _, _, hx, hy in boxes)
        from movement_law.scene import prism_inertial
        M, com, I = prism_inertial(boxes, HZ, MASS)
        for i, (cx, cy, hx, hy) in enumerate(boxes):
            b.add_geom(name=f"T{i}", type=mj.mjtGeom.mjGEOM_BOX, size=[hx, hy, HZ], pos=[cx, cy, 0], mass=MASS * 4 * hx * hy / area, friction=[MU_OBJ, 0.005, 0.0001])
        b.explicitinertial = True; b.mass = M; b.ipos = [float(com[0]), float(com[1]), 0.0]; b.inertia = [float(x) for x in I]
        p = s.worldbody.add_body(name="pusher", pos=[0, 0, HZ], mocap=True)
        p.add_geom(name="pusher", type=mj.mjtGeom.mjGEOM_BOX, size=[self.foot[2], self.foot[3], HZ], pos=[self.foot[0], self.foot[1], 0], friction=[mu_pusher, 0.005, 0.0001], rgba=[0.2, 0.2, 0.9, 1])
        self.m = s.compile()
        if opt_from is not None:                                   # same contact options as the real scene (cone, impratio, noslip, solver defaults)
            o = opt_from.opt; self.m.opt.cone = o.cone; self.m.opt.impratio = o.impratio; self.m.opt.noslip_iterations = o.noslip_iterations; self.m.opt.noslip_tolerance = o.noslip_tolerance
            self.m.opt.o_solref[:] = o.o_solref; self.m.opt.o_solimp[:] = o.o_solimp; self.m.opt.o_margin = o.o_margin; self.m.opt.integrator = o.integrator
        self.d = mj.MjData(self.m); self.poly = tee_polygon(scale)
        hx, hy = self.foot[2], self.foot[3]; ts = np.linspace(-1, 1, 5)
        self._foot_pts = [(sx * hx, sy * hy) for sx in ts for sy in ts if max(abs(sx), abs(sy)) == 1.0]

    def set_pose(self, pose):
        d = self.d; d.qpos[:] = 0; d.qvel[:] = 0; d.qpos[0:2] = pose[:2]; d.qpos[2] = HZ; d.qpos[3] = np.cos(pose[2] / 2); d.qpos[6] = np.sin(pose[2] / 2)
        self.mj.mj_forward(self.m, d)

    def pose(self):
        q = self.d.qpos; return np.array([q[0], q[1], 2 * np.arctan2(q[6], q[3])])

    def push(self, pose, p0, p1, v=V_PUSH, settle=0.25):
        """Final pose after the pusher goes p0 -> p1 at speed v (starting from `pose`), then rests `settle` s."""
        mj = self.mj; m, d = self.m, self.d; self.set_pose(pose); L = float(np.linalg.norm(p1 - p0)); n = max(1, int(L / v / m.opt.timestep))
        for i in range(n + 1):
            f = min(1.0, i / n); d.mocap_pos[0, :2] = p0 + (p1 - p0) * f; d.mocap_pos[0, 2] = HZ; mj.mj_step(m, d)
        for _ in range(int(settle / m.opt.timestep)): mj.mj_step(m, d)
        return self.pose()


def pose_cost(pose, target, w_rot=0.05):
    return float(np.linalg.norm(pose[:2] - target[:2]) + w_rot * abs(wrap(pose[2] - target[2])))


def _foot_clear(sim, p, pose_xy, R, gap):
    """True when the pusher footprint centred on working point p keeps `gap` from the object outline (boundary samples of the rectangle)."""
    cx, cy, hx, hy = sim.foot; c = p + np.array([cx, cy]); loc = (R.T @ (c - pose_xy))        # rectangle centre in the object frame
    for sx, sy in sim._foot_pts:
        q = c + np.array([sx, sy])                                                             # world sample
        ql = R.T @ (q - pose_xy)
        if inside_polygon(ql, sim.poly) or dist_to_polygon(ql, sim.poly) < gap: return False
    return True


def primitives(sim, pose, in_region, alphas=(-0.5, 0.0, 0.5), lengths=(0.03, 0.06, 0.10), spacing=0.02):
    """Candidate pushes from `pose`: (p0, p1) pusher segments. The footprint is backed off along the outward normal until it clears the object,
    so the push starts touching the outline at the chosen point; both ends must lie in the reachable region."""
    R = _rot(pose[2]); out = []
    for pt, nin in perimeter(sim.scale, spacing):
        pw = pose[:2] + R @ pt; nw = R @ nin; p0 = None
        for back in np.arange(0.0, 0.12, 0.003):
            q = pw - nw * back
            if _foot_clear(sim, q, pose[:2], R, CLEAR * 0.5): p0 = q - nw * CLEAR * 0.5; break
        if p0 is None or not in_region(p0): continue
        for al in alphas:
            dirv = _rot(al) @ nw
            for ln in lengths:
                p1 = p0 + dirv * ln
                if in_region(p1): out.append((p0, p1))
    return out


def plan_pushes(sim, start, target, in_region, tol=(0.008, 0.08), beam=3, depth=10, w_rot=0.05, deadline_s=60.0, max_expand=None, rng=None, prim_kw=None):
    """Beam search over pushes on the real contact physics. Returns (pushes or None, predicted final pose, cost, best partial pushes): pushes is None when no sequence reaches the tolerance."""
    import time
    t0 = time.time(); start = np.asarray(start, float); target = np.asarray(target, float)
    def done(p): return float(np.linalg.norm(p[:2] - target[:2])) <= tol[0] and abs(wrap(p[2] - target[2])) <= tol[1]
    front = [(pose_cost(start, target, w_rot), start, [])]; best = front[0]
    if done(start): return [], start, best[0], []
    for _ in range(depth):
        cand = []
        for J, pose, seq in front:
            pr = primitives(sim, pose, in_region, **(prim_kw or {}))
            if max_expand and len(pr) > max_expand and rng is not None: pr = [pr[i] for i in rng.choice(len(pr), max_expand, replace=False)]
            for p0, p1 in pr:
                if time.time() - t0 > deadline_s: break
                npz = sim.push(pose, p0, p1)
                if not np.all(np.isfinite(npz)) or np.linalg.norm(npz[:2] - pose[:2]) < 1e-3 and abs(wrap(npz[2] - pose[2])) < 1e-3: continue
                cand.append((pose_cost(npz, target, w_rot), npz, seq + [(p0, p1)]))
        if not cand: break
        cand.sort(key=lambda c: c[0]); front = []; seen = []
        for c in cand:
            if any(np.linalg.norm(c[1][:2] - s[:2]) < 0.004 and abs(wrap(c[1][2] - s[2])) < 0.04 for s in seen): continue
            front.append(c); seen.append(c[1])
            if len(front) >= beam: break
        if front[0][0] < best[0]: best = front[0]
        for c in front:
            if done(c[1]): return c[2], c[1], c[0], c[2]
        if time.time() - t0 > deadline_s: break
    return None, best[1], best[0], best[2]


JAW_DIR = (1.0, 0.0, 0.0)          # the jaw axis is held along world x for every push, so the closed-hand footprint is a fixed rectangle in world axes
_FOOT = {}


def closed_footprint(mp, m, d, zrel, seed_xy=(0.3, 0.0)):
    """(cx, cy, hx, hy): extents in world axes, about the working point, of the effector's collision geometry with the fingers CLOSED, top-down,
    jaw axis along JAW_DIR, over the object's height band. Measured on the model (arm posed by IK, fingers closed by their actuators)."""
    import mujoco as mj
    from movement_law.spec.derive import subtree
    key = mp.body.name
    if key in _FOOT: return _FOOT[key]
    b = mp.base_xy(d); qc = mp.chain_q(d); q = None
    for r in (0.35, 0.45, 0.3, 0.55, 0.25):
        for an in (0.0, 0.4, -0.4):
            t = np.array([b[0] + r * np.cos(an), b[1] + r * np.sin(an), zrel]); qq, ep, ea = mp.solve_robust(qc, t, grip_dir=JAW_DIR)
            if ep <= 2e-3 and ea <= 2e-2: q = qq; break
        if q is not None: break
    if q is None: raise RuntimeError("no top-down pose with the jaw axis fixed")
    d2 = mj.MjData(m); d2.qpos[:] = d.qpos; ids = [m.jnt_qposadr[j] for j in mp.joints]; dofs = [m.jnt_dofadr[j] for j in mp.joints]
    for a, v in zip(ids, q): d2.qpos[a] = v
    mj.mj_forward(m, d2)
    for k in range(int(0.6 / m.opt.timestep)):
        for i, v in mp.close_cmd.items(): d2.ctrl[i] = v
        for a, v in zip(ids, q): d2.qpos[a] = v
        d2.qvel[dofs] = 0; mj.mj_step(m, d2)
    mj.mj_forward(m, d2); pw = mp.point_pos(d2); sub = subtree(m, mp.eb); P = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g]):
            R = d2.geom_xmat[g].reshape(3, 3); t = int(m.geom_type[g])
            if t == int(mj.mjtGeom.mjGEOM_MESH):
                k = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; pts = d2.geom_xpos[g] + v @ R.T
            else:
                c = np.asarray(m.geom_aabb[g][:3]); h = np.asarray(m.geom_aabb[g][3:]); s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
                pts = d2.geom_xpos[g] + (c + s * h) @ R.T
            zs = pts[:, 2] - (pw[2] - mp.tip)
            P += [x for x in pts[(zs > 0.0) & (zs < 2 * HZ)]]
    if not P: raise RuntimeError("effector has no geometry in the object's height band")
    P = np.array(P) - pw; lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    _FOOT[key] = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (hi[0] - lo[0]) / 2 + 0.002, (hi[1] - lo[1]) / 2 + 0.002); return _FOOT[key]


# ------------------------------------------------------------------ the skill: place the task in the body's reachable region, plan, execute with the body's own IK
from movement_law.scene import Scene                                    # noqa: E402
from movement_law import goals as G                                     # noqa: E402
from .base import Skill, Episode, Lazy, register                        # noqa: E402
from .manip import Manip                                                # noqa: E402
from .task_frame import reach_cells, choose_task_frame, make_region     # noqa: E402

PUSH_DEFAULTS = dict(start=(0.0, 0.0, 0.0), target=(0.07, 0.03, 0.7), scale=1.0, tol_xy=0.02, tol_yaw=0.2, offset_m=0.01, noise_rad=0.01, mass_frac=0.3,
                     plan_s=25.0, beam=3, depth=10, dwell_s=0.5)


def _world_pose(p, c, phi, C):
    """task-frame pose -> world pose: rotate the demo layout by phi about its centre c, then centre it at C."""
    return np.array([*(C + _rot(phi) @ (np.asarray(p[:2], float) - c)), wrap(p[2] + phi)])


_PLAN_CACHE = {}


def build_push_to_pose(body, p, dt, seed, pert):
    from .library import perturb, _probe_manip, make_init, PlanRunner, _ik_plan, work_surface, add_pedestals
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); sc_ = p.get("scale", 1.0)
    s_task = np.asarray(p["start"], float); t_task = np.asarray(p["target"], float); c = (s_task[:2] + t_task[:2]) / 2
    need = float(np.linalg.norm(s_task[:2] - t_task[:2])) / 2 + 0.13 * sc_ + 0.04      # the pusher must reach this far from the layout centre
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(HZ, 0.004 + mp0.tip) + 0.002; foot = closed_footprint(mp0, m0, d0, zrel); KW = dict(grip_dir=JAW_DIR)
    key = (body.name, tuple(np.round(s_task, 5)), tuple(np.round(t_task, 5)), sc_, p["beam"], p["depth"], p["tol_xy"], p["tol_yaw"])
    tried = []; plan_pushes_ = _PLAN_CACHE.get(key)
    for z0 in ((0.0, 0.05, 0.10, 0.15, 0.20) if plan_pushes_ is None else ()):      # MOB-01: the floor first, then the lowest pedestal that works
        cells = reach_cells(mp0, d0, z0 + zrel, KW); choices = choose_task_frame(cells, mp0.base_xy(d0), need, s_task, t_task, c, n_max=2)
        for C, phi, cover in choices:
            region = make_region(cells, C, need + 0.06)
            sim = PushSim(scale=sc_, foot=foot)
            sw = _world_pose(s_task, c, phi, C); tw = _world_pose(t_task, c, phi, C)
            if not (region(sw[:2]) and region(tw[:2])): continue
            seq, pred, J, _ = plan_pushes(sim, sw, tw, region, tol=(0.45 * p["tol_xy"], 0.45 * p["tol_yaw"]), beam=p["beam"], depth=p["depth"], deadline_s=p["plan_s"])
            tried.append((z0, np.round(C, 3).tolist(), round(float(phi), 2), None if seq is None else len(seq), round(J, 3)))
            if seq is not None: plan_pushes_ = (z0, C, phi, sw, tw, seq, cover); break
        if plan_pushes_ is not None: break
    if plan_pushes_ is not None: _PLAN_CACHE[key] = plan_pushes_
    if plan_pushes_ is None: raise RuntimeError(f"no reachable push plan (tried {tried[:6]})")
    z0, C, phi, sw, tw, seq, cover = plan_pushes_; sw = sw.copy()
    sw[:2] += p["_dxy"]                                                                 # the 'offset' perturbation moves the object, not the plan
    half = need + 0.08
    def scene():
        sc = Scene(body)
        if z0 > 0: sc.add_table("work0", (C[0], C[1], 0.0), top=z0, half=(half, half))
        return sc.add_prism("T", (sw[0], sw[1], z0 + HZ), tee_boxes(sc_), HZ, mass=MASS * p["_mass_scale"], friction=(MU_OBJ, 0.005, 0.0001), yaw=float(sw[2]))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + zrel; up = p.get("lift_m", 0.08)
    sim_c = PushSim(scale=sc_, foot=foot, dt=0.002, opt_from=m1)                       # the replanning model uses the real scene's contact options
    region = make_region(reach_cells(mp0, d0, z0 + zrel, KW), C, need + 0.06)
    def wps_for(seq, first):
        w = []
        for p0, p1 in seq:
            L = float(np.linalg.norm(p1 - p0))
            w += [(1.2 if first else 0.9, (p0[0], p0[1], zc + up), "close", "above", KW), (0.7, (p0[0], p0[1], zc), "close", "lower", KW), (p["dwell_s"], (p0[0], p0[1], zc), "close", "dwell", KW),
                  (max(0.8, L / V_PUSH), (p1[0], p1[1], zc), "close", "push", KW), (0.3, (p1[0], p1[1], zc), "close", "settle", KW), (0.4, (p1[0], p1[1], zc + up), "close", "lift", KW)]
            first = False
        return w
    plan0, worst = _ik_plan(mp1, d1, wps_for(seq[:1], True))
    if worst > 0.01: raise RuntimeError(f"push plan not reachable by IK (worst error {worst:.3f} m)")
    rounds = p.get("rounds", len(seq) + 2)
    def ctl(m, d): return _PushLoop(body, m, d, mp1, m1, d1, plan0, sim_c, region, tw, p, wps_for, _ik_plan, rounds)
    goal = G.ObjectPoseAt(obj="T", target=(tw[0], tw[1], tw[2]), tol_xy=p["tol_xy"], tol_yaw=p["tol_yaw"])
    horizon = rounds * 4.6 + 1.0
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, horizon, objects=("T",),
                   info=dict(center=np.asarray(C).tolist(), phi=float(phi), n_pushes_planned=len(seq), surface_z=z0, ik_err=worst, start=sw.tolist(), target=tw.tolist(), tried=tried[:4]))


class _PushLoop:
    """Closed-loop pusher: execute one planned push, then observe the object's pose (an assumed perception of the object, as for every
    goal-driven skill here), replan from the observed pose on the contact physics, and push again until the pose is within tolerance."""
    def __init__(self, body, m, d, mp1, m1, d1, plan0, sim, region, target, p, wps_for, ik_plan, rounds):
        import mujoco as mj
        self.mj = mj; self.mp = Manip(body, m, d); self.plan = plan0; self.t0 = 0.0; self.mp1, self.m1, self.d1 = mp1, m1, d1; self.sim = sim; self.region = region
        self.tw = np.asarray(target, float); self.p = p; self.wps_for = wps_for; self.ik_plan = ik_plan; self.rounds = rounds; self.n = 1; self.done = False
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "T_free"); self.a = int(m.jnt_qposadr[j]); self.log = []

    def pose(self, d):
        q = d.qpos; return np.array([q[self.a], q[self.a + 1], 2 * np.arctan2(q[self.a + 6], q[self.a + 3])])

    def __call__(self, m, d):
        if not self.done and d.time - self.t0 >= self.plan.duration + 0.4: self.replan(m, d)
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        if self.mp.fingers: self.mp.grip(d, g or "close")

    def replan(self, m, d):
        mj = self.mj; pose = self.pose(d); tol = (0.45 * self.p["tol_xy"], 0.45 * self.p["tol_yaw"])
        if self.n >= self.rounds or (np.linalg.norm(pose[:2] - self.tw[:2]) <= tol[0] and abs(wrap(pose[2] - self.tw[2])) <= tol[1]):
            self.done = True; self.log.append(("stop", pose.tolist())); return
        seq, pred, J, best = plan_pushes(self.sim, pose, self.tw, self.region, tol=tol, beam=2, depth=6, deadline_s=20.0, prim_kw=dict(lengths=(0.04, 0.08), spacing=0.03))
        use = seq if seq else best
        if not use or J >= pose_cost(pose, self.tw) - 1e-3 and seq is None: self.done = True; self.log.append(("no-plan", pose.tolist())); return
        for jt, v in zip(self.mp1.joints, self.mp.chain_q(d)): self.d1.qpos[self.m1.jnt_qposadr[jt]] = v
        mj.mj_forward(self.m1, self.d1)
        plan, worst = self.ik_plan(self.mp1, self.d1, self.wps_for(use[:1], False))
        plan.grip0 = "close"
        if worst > 0.02: self.done = True; self.log.append(("ik-fail", pose.tolist())); return
        self.plan = plan; self.t0 = float(d.time); self.n += 1; self.log.append(("push", pose.tolist(), None if seq is None else len(seq)))


register(Skill("push_to_pose", "relocate:object:pose", "push", frozenset({"arm", "stable_base"}), build_push_to_pose,
               "push a flat object (a T) to a target position AND yaw by a planned sequence of pushes", "re-orienting and positioning flat parts without grasping them",
               defaults=dict(PUSH_DEFAULTS), perturbations=("nominal", "offset", "init_noise", "mass")))
