"""NEWTON (VBD) CLOTH PROBE (laundry program; docs/LAUNDRY_SPEC.md "Decisions recorded 2026-10-27").

The cloth substrate battery (results/cloth_substrate/PREREG.md: trap, wrap, enclosure, hook; seeds 0-3 x 0.20 / 0.40 kg/m^2 x
dt 1 / 0.5 ms; Dex3 distal collision meshes; tip forces at the declared ratings; 0.45 m lift; 3 s hold) re-run in NVIDIA
Newton's VBD cloth solver at realistic friction. Pre-registration: results/cloth_newton/PREREG.md.

Runs only under the project-local Newton venv (.venv-newton). Nothing in the existing modules is edited: the battery draws,
finger poses and the pre-formed fold are imported from cloth_substrate / laundry_world.

usage: PYTHONPATH=src .venv-newton/bin/python src/engine/cloth_newton.py smoke [grasp] [dt]
       ... batch <config> <dt>                 one (config, dt) batch of the battery (all grasps, all cells) as Newton worlds
       ... battery <config>                    both dt
       ... summary
       ... robot                               port-feasibility check: load G1 + Dex3 MJCF once, report memory
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, glob, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_newton")
G1_MJCF = f"{_MODELS}/mujoco_menagerie/unitree_g1/g1_with_hands.xml"

from engine import cloth_substrate as CS, laundry_world as L     # draws, finger poses, fold, Wilson (imported, unchanged)

P = CS.P
GRASPS, DENSITIES, SEEDS, DTS = CS.GRASPS, CS.DENSITIES, CS.SEEDS, CS.DTS
TOP = P["top"]

# ------------------------------------------------------------------------------------------------ declared parameters
# Towel matched to the MuJoCo one (laundry_world.GARMENT with the towel's size): 0.40 x 0.30 m at 2 cm, radius 3 mm,
# bending rigidity B, membrane modulus E t = young_membrane * thickness_bend (the codebase's declared value), poisson 0.3.
CLOTH = dict(L=0.40, W=0.30, spacing=0.02, radius=L.GARMENT["radius"], B=L.GARMENT["bend_B"],
             Et=L.GARMENT["young_membrane"]*L.GARMENT["thickness_bend"], nu=L.GARMENT["poisson"])
NX, NY = int(round(CLOTH["W"]/CLOTH["spacing"])) + 1, int(round(CLOTH["L"]/CLOTH["spacing"])) + 1   # 16 (x) x 21 (y)
NPART = NX*NY
CONTACT = dict(ke=1.0e4, kd=1.0)                      # penalty stiffness [N/m] and damping [N s/m], both sides
SELF = dict(margin=2*CLOTH["radius"], gap=CLOTH["radius"])
ITERATIONS = 10
SERVO = dict(kp=3000.0, kv=21.0)                      # MuJoCo position actuator kp 3000, kv 20, + slide-joint damping 1
TIP_MASS = CS.TIP_MASS
CONFIGS = {"P": dict(mu=0.8, eps=1e-2), "S06": dict(mu=0.6, eps=1e-2), "S10": dict(mu=1.0, eps=1e-2), "E3": dict(mu=0.8, eps=1e-3),
           "M": dict(mu=0.8, eps=1e-2, Et=2.0e4)}
RULE = dict(CS.RULE)
SUSTAIN_N = 10                                        # consecutive 10 ms samples (>= 0.1 s) for sustained strain
CONTACT_TOL = 5e-4                                    # a sample is "in contact" at d < r + 0.5 mm
BLOWUP_V, BLOWUP_BOX = 50.0, 3.0
BOX_PAD = 0.004                                       # sample prefilter: hull bounding box + 4 mm (> r + CONTACT_TOL)


def lame(Et=CLOTH["Et"], nu=CLOTH["nu"]):
    """2D Lame parameters of a membrane of modulus E t (plane stress): (mu, lambda)."""
    return Et/(2*(1 + nu)), Et*nu/(1 - nu*nu)


def cloth_spec(density):
    """Particle mass and totals of the towel at an areal density (MuJoCo flexcomp: total mass spread evenly)."""
    total = density*CLOTH["L"]*CLOTH["W"]
    return dict(nx=NX, ny=NY, n=NPART, particle_mass=total/NPART, total_mass=total,
                size_x=(NX - 1)*CLOTH["spacing"], size_y=(NY - 1)*CLOTH["spacing"])


def bending_ke(X, edge_indices, B=CLOTH["B"]):
    """Per-edge VBD hinge stiffness for plate rigidity B: VBD energy 0.5 ke |e| theta^2 = discrete-shell 0.5 B theta^2
    3 |e|^2 / (A1 + A2)  ->  ke = 3 B |e| / (A1 + A2). Boundary edges (one triangle) get 0."""
    ke = np.zeros(len(edge_indices))
    for k, (o0, o1, v0, v1) in enumerate(edge_indices):
        if o0 < 0 or o1 < 0: continue
        e = X[v1] - X[v0]; A1 = 0.5*np.linalg.norm(np.cross(e, X[o0] - X[v0])); A2 = 0.5*np.linalg.norm(np.cross(e, X[o1] - X[v0]))
        ke[k] = 3*B*np.linalg.norm(e)/(A1 + A2)
    return ke


# ------------------------------------------------------------------------------------------------ pass rule (amended)
def sustained_runs(over):
    """over: (T, E) boolean, edge strain > limit at each sample. Longest run of consecutive samples, per edge, max over edges."""
    over = np.asarray(over, bool)
    if over.size == 0: return 0
    run = np.zeros(over.shape[1], int); best = 0
    for row in over:
        run = np.where(row, run + 1, 0); best = max(best, int(run.max()))
    return best


def verdict(r, rule=RULE):
    """PREREG pass rule. Substrate rule with the 2026-10-27 amendments: (1) hook fails only on drop / slip-off (blow-up,
    contact lost, not clear) or penetration / sustained strain, slip and extrusion are reported only; (2) edge strain > 10 %
    fails only if sustained >= 0.1 s. Returns (holds, failed components)."""
    f = []
    hook = r.get("grasp") == "hook"
    if r.get("blowup_t") is not None: f.append("blowup")
    if not r.get("held_contact"): f.append("contact_lost")
    if not r.get("clear"): f.append("not_clear")
    if not hook:
        for k in ("slip_hold_mm", "extrusion_mm"):
            v = r.get(k)
            if v is None or not v < rule[k]: f.append(k)
    if r.get("pen_p95_mm") is None or r["pen_p95_mm"] > rule["pen_p95_mm"]: f.append("pen_p95")
    if r.get("pen_max_mm") is None or r["pen_max_mm"] > rule["pen_max_mm"]: f.append("pen_max")
    if r.get("strain_sustained_n") is None or r["strain_sustained_n"] >= SUSTAIN_N: f.append("strain_sustained")
    return (len(f) == 0, f)


# ------------------------------------------------------------------------------------------------ finger hulls
_HULLS = {}


def hull(tip):
    """Convex hull of a Dex3 distal STL (what MuJoCo collides): vertices, triangles (outward), unique planes (n, off)."""
    if tip in _HULLS: return _HULLS[tip]
    import trimesh
    from scipy.spatial import ConvexHull
    m = trimesh.load(os.path.join(CS.MESHDIR, CS.TIPS[tip]["mesh"] + ".STL"), force="mesh")
    V = np.asarray(m.vertices, float); h = ConvexHull(V); hv = V[h.vertices]; idx = {int(v): i for i, v in enumerate(h.vertices)}
    tri = np.array([[idx[int(a)] for a in s] for s in h.simplices], np.int32)
    c = hv.mean(0)
    for k, (a, b, cc) in enumerate(tri):           # outward winding
        n = np.cross(hv[b] - hv[a], hv[cc] - hv[a])
        if np.dot(n, hv[a] - c) < 0: tri[k] = (a, cc, b)
    eq = np.unique(np.round(h.equations, 9), axis=0)   # n . x + off <= 0 inside
    _HULLS[tip] = dict(v=hv, tri=tri, n=np.ascontiguousarray(eq[:, :3]), off=eq[:, 3].copy(), center=c, rad=float(np.linalg.norm(hv - c, axis=1).max()),
                       lo=hv.min(0), hi=hv.max(0))
    return _HULLS[tip]


def hull_sd(Y, H):
    """Signed distance bound of points Y (finger-local) to hull H: max over planes of (n . y + off). Exact inside (-depth);
    outside a lower bound of the true distance."""
    return (Y @ H["n"].T + H["off"]).max(1)


# ------------------------------------------------------------------------------------------------ one cell's scene
def cell_geometry(grasp, seed, density, override=None):
    """The substrate probe's geometry for one cell (same formulas as cloth_substrate.probe), in world coordinates.
    Returns the hand pivot p, crest x_c, the closing frame (u, cdir), and the finger list."""
    D = dict(CS.draw(seed), **(override or {})); cx, cy = P["center"]; r = CLOTH["radius"]
    W = CLOTH["W"]; xmin = cx - W/2; rows = xmin + CLOTH["spacing"]*np.arange(NX)
    hook = grasp == "hook"; fold_h = P["hook_h"] if hook else P["fold_h"]
    x_c = float(rows[np.argmin(np.abs(rows - (xmin + D["fold_x"])))]); yaw = D["yaw"]
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0]); cdir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pz = TOP + 2*r + D["clr"] + (CS.TIP_LEN - CS.TIP_PAD_LONG)
    p = np.array([x_c, cy + D["along"], pz]); fingers = []
    if grasp in ("trap", "wrap"):
        Fp = min(CS.TIPS["thumb"]["F"], CS.TIPS["index"]["F"])
        spec = [("fT", "thumb", +1, 0.0, P["gap0"] + P["past"], Fp), ("fI", "index", -1, 0.0, P["gap0"] + P["past"], Fp)]
    elif grasp == "enclosure":
        h = CS.FINGER_SPACING/2
        spec = [("fT", "thumb", +1, 0.0, P["gap0"] + P["enc_past"], CS.TIPS["thumb"]["F"]), ("fI", "index", -1, -h, P["gap0"], CS.TIPS["index"]["F"]),
                ("fM", "middle", -1, +h, P["gap0"], CS.TIPS["middle"]["F"])]
    else:
        spec = []
    for fn, tip, sgn, off, trav, F in spec:
        uu = -sgn*u; R = CS._rot_finger(tip, uu)
        pad_local = np.zeros(3); pad_local[CS.TIPS[tip]["long"]] = CS.TIP_PAD_LONG; pad_local[CS.TIPS[tip]["palm"]] = CS.TIP_PAD_PALM
        origin = p + off*cdir + sgn*P["gap0"]*u - R @ pad_local
        fingers.append(dict(name=fn, tip=tip, R=R, origin=origin, axis=uu, travel=trav, F=F, servo=True))
    if hook:
        R = CS._rot_hook(u, cdir); mid_local = np.array([CS.TIP_LEN/2 - 0.0035, 0.0, 0.0]); zc = TOP + 0.003 + CS.TIP_HALF_W
        origin = np.array([x_c, cy + D["along"], zc]) - R @ mid_local; p = np.array([x_c, cy + D["along"], zc])
        fingers.append(dict(name="fH", tip="index", R=R, origin=origin, axis=u, travel=0.0, F=0.0, servo=False))
    wrap = grasp == "wrap"
    T1 = P["T_settle"] + P["T_close"]; T2 = T1 + P["T_sq"]
    T_pre_end = T2 + (P["T_pre"] if wrap else 0.0); T_roll_end = T_pre_end + (P["T_roll"] if wrap else 0.0)
    T3 = T_roll_end + P["T_lift"]; T4 = T3 + P["T_hold"]
    sched = dict(T2=T2, T_pre_end=T_pre_end, T_roll_end=T_roll_end, T3=T3, T4=T4, pre=P["pre_lift"] if wrap else 0.0, wrap=wrap)
    return dict(grasp=grasp, seed=seed, density=density, draw=D, x_c=x_c, fold_h=fold_h, hook=hook, u=u, cdir=cdir, p=p,
                fingers=fingers, sched=sched)


def _quat_xyzw(R):
    """Rotation matrix -> warp quaternion (x, y, z, w)."""
    import warp as wp
    return wp.quat_from_matrix(wp.mat33(*np.asarray(R, float).reshape(9)))


def build_cell(b, G, cfg):
    """Add one cell (towel, table, kinematic hand, fingers) to builder b (one Newton world). Returns local indices."""
    import warp as wp, newton
    r = CLOTH["radius"]; cs = cloth_spec(G["density"]); cx, cy = P["center"]; mu_, ke, kd = cfg["mu"], CONTACT["ke"], CONTACT["kd"]
    tri_ke, tri_ka = lame(cfg.get("Et", CLOTH["Et"]))
    p0 = b.particle_count
    b.add_cloth_grid(pos=wp.vec3(cx - CLOTH["W"]/2, cy - CLOTH["L"]/2, TOP + r + 0.0005), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0),
                     dim_x=NX - 1, dim_y=NY - 1, cell_x=CLOTH["spacing"], cell_y=CLOTH["spacing"], mass=cs["particle_mass"],
                     tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=0.0, edge_ke=0.0, edge_kd=0.0, particle_radius=r)
    surf = newton.ModelBuilder.ShapeConfig(ke=ke, kd=kd, mu=mu_, margin=0.0, density=0.0)
    b.add_shape_box(-1, xform=wp.transform(wp.vec3(cx, cy, TOP - 0.02), wp.quat_identity()), hx=0.30, hy=0.40, hz=0.02, cfg=surf, label="table")
    # kinematic hand at the pivot p (world-aligned at rest); fingers on prismatic joints along their closing axis
    hand = b.add_link(xform=wp.transform(wp.vec3(*G["p"]), wp.quat_identity()), mass=0.0, is_kinematic=True, label="hand")
    joints = [b.add_joint_free(hand)]
    fbodies = []
    for f in G["fingers"]:
        H = hull(f["tip"]); fcfg = newton.ModelBuilder.ShapeConfig(ke=ke, kd=kd, mu=mu_, margin=0.0, density=0.0)
        fcfg.configure_sdf(force_sdf=True)
        mesh = newton.Mesh(H["v"].astype(np.float32), H["tri"].reshape(-1).astype(np.int32))
        q = _quat_xyzw(f["R"]); o_local = f["origin"] - G["p"]
        if f["servo"]:
            ext = np.ptp(H["v"], 0); I = TIP_MASS/12*np.array([ext[1]**2 + ext[2]**2, ext[0]**2 + ext[2]**2, ext[0]**2 + ext[1]**2])
            body = b.add_link(xform=wp.transform(wp.vec3(*f["origin"]), q), mass=TIP_MASS, com=wp.vec3(*H["center"]),
                              inertia=wp.mat33(*np.diag(I).reshape(9)), label=f["name"])
            b.add_shape_convex_hull(body, mesh=mesh, cfg=fcfg, label="g_" + f["name"])
            axis_j = f["R"].T @ f["axis"]                  # closing axis in the joint (= finger) frame
            joints.append(b.add_joint_prismatic(hand, body, parent_xform=wp.transform(wp.vec3(*o_local), q), child_xform=wp.transform_identity(),
                                                axis=wp.vec3(*axis_j), label="j_" + f["name"]))
            fbodies.append(body)
        else:                                               # hook: the index link rigidly on the hand
            b.add_shape_convex_hull(hand, xform=wp.transform(wp.vec3(*o_local), q), mesh=mesh, cfg=fcfg, label="g_" + f["name"])
            fbodies.append(hand)
    b.add_articulation(joints)
    return dict(p0=p0, hand=hand, fbodies=fbodies)


# ------------------------------------------------------------------------------------------------ GPU kernels
def _kernels():
    import warp as wp

    @wp.func
    def mj(x: float):
        x = wp.clamp(x, 0.0, 1.0)
        return x*x*x*(10.0 - 15.0*x + 6.0*x*x)

    @wp.kernel
    def drive_hands(step: wp.array(dtype=int), dt: float, hand: wp.array(dtype=int), pivot: wp.array(dtype=wp.vec3), cdir: wp.array(dtype=wp.vec3),
                    sched: wp.array(dtype=wp.vec4), pre: wp.array(dtype=float), lift_total: float, T_pre: float, T_roll: float, T_lift: float,
                    body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector)):
        # hand pose at the END of this step (VBD holds a kinematic body at state_in.body_q for the step and takes its velocity
        # from the previous pose); sched = (T2, T_pre_end, T_roll_end, wrap)
        i = wp.tid(); t = float(step[0] + 1)*dt; s = sched[i]
        T2 = s[0]; Tpe = s[1]; Tre = s[2]; wrap = s[3]
        lift = float(0.0)
        if t >= T2 and t < Tpe:
            lift = pre[i]*mj((t - T2)/T_pre)
        elif t >= Tpe and t < Tre:
            lift = pre[i]
        elif t >= Tre:
            lift = pre[i] + (lift_total - pre[i])*mj((t - Tre)/T_lift)
        th = float(0.0)
        if wrap > 0.5 and t >= Tpe:
            th = 3.14159265358979*mj((t - Tpe)/T_roll)
        q = wp.quat_from_axis_angle(cdir[i], th)
        body_q[hand[i]] = wp.transform(pivot[i] + wp.vec3(0.0, 0.0, lift), q)

    @wp.kernel
    def finger_servo(step: wp.array(dtype=int), dt: float, fb: wp.array(dtype=int), hb: wp.array(dtype=int), o_loc: wp.array(dtype=wp.vec3),
                     ax_loc: wp.array(dtype=wp.vec3), trav: wp.array(dtype=float), fmax: wp.array(dtype=float), T_settle: float, T_close: float,
                     kp: float, kv: float, body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                     body_com: wp.array(dtype=wp.vec3), body_f: wp.array(dtype=wp.spatial_vector), f_out: wp.array(dtype=float)):
        # MuJoCo position actuator with forcerange: F = clip(kp (target - s) - kv s_dot, +-F_max), along the closing axis,
        # evaluated at the start of the step (ctrl is set before mj_step in the substrate probe)
        i = wp.tid(); t = float(step[0])*dt
        Xh = body_q[hb[i]]; Xf = body_q[fb[i]]
        a_w = wp.quat_rotate(wp.transform_get_rotation(Xh), ax_loc[i])
        rel = wp.transform_get_translation(Xf) - wp.transform_point(Xh, o_loc[i])
        s = wp.dot(rel, a_w)
        # finger COM velocity relative to the hand's material point at the same place (hand velocity from its last motion)
        vf = wp.spatial_top(body_qd[fb[i]])
        xf = wp.transform_point(Xf, body_com[fb[i]])
        vh = wp.spatial_top(body_qd[hb[i]]) + wp.cross(wp.spatial_bottom(body_qd[hb[i]]), xf - wp.transform_get_translation(Xh))
        sd = wp.dot(vf - vh, a_w)
        target = trav[i]*wp.clamp((t - T_settle)/T_close, 0.0, 1.0)
        F = wp.clamp(kp*(target - s) - kv*sd, -fmax[i], fmax[i])
        body_f[fb[i]] = wp.spatial_vector(a_w*F, wp.vec3(0.0, 0.0, 0.0))
        f_out[i] = F

    @wp.kernel
    def tick(step: wp.array(dtype=int)):
        step[0] = step[0] + 1

    return drive_hands, finger_servo, tick


# ------------------------------------------------------------------------------------------------ batch runner
def gpu_mem_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            if int(pid) == os.getpid(): return float(mem)
    except Exception:
        pass
    return None


def run_batch(cells, dt, cfg, verbose=False, T_end=None, tag="", debug=False):
    """Simulate a list of cells (dicts: grasp, seed, density[, override]) as independent Newton worlds in one model, at one dt
    and one contact config. Returns (list of per-cell metric dicts, batch info)."""
    import warp as wp, newton
    wp.config.quiet = True
    t_build = time.time()
    Gs = [cell_geometry(c["grasp"], c["seed"], c["density"], c.get("override")) for c in cells]
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    idx = []
    for G in Gs:
        wb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        loc = build_cell(wb, G, cfg)
        pb, bb = scene.particle_count, scene.body_count
        scene.add_world(wb)
        idx.append(dict(p0=pb + loc["p0"], hand=bb + loc["hand"], fbodies=[bb + x for x in loc["fbodies"]]))
    gcfg = newton.ModelBuilder.ShapeConfig(ke=CONTACT["ke"], kd=CONTACT["kd"], mu=cfg["mu"], margin=0.0, density=0.0)
    scene.add_ground_plane(cfg=gcfg)
    scene.color()
    model = scene.finalize()
    model.soft_contact_ke = CONTACT["ke"]; model.soft_contact_kd = CONTACT["kd"]; model.soft_contact_mu = cfg["mu"]
    X0 = model.particle_q.numpy(); E = model.edge_indices.numpy()
    bp = model.edge_bending_properties.numpy(); bp[:, 0] = bending_ke(X0, E); bp[:, 1] = 0.0
    model.edge_bending_properties.assign(bp); model.edge_rest_angle.zero_()
    pipe = newton.CollisionPipeline(model, soft_contact_gap=0.005, enable_rigid_soft_full_surface_contact=True)
    contacts = pipe.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=ITERATIONS, friction_epsilon=cfg["eps"], rigid_compliant_alm=True,
                                      particle_enable_self_contact=True, particle_self_contact_margin=SELF["margin"],
                                      particle_self_contact_gap=SELF["gap"],
                                      rigid_body_contact_buffer_size=256, rigid_body_particle_contact_buffer_size=1024)
    s0, s1 = model.state(), model.state(); ctrl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    drive_hands, finger_servo, tick = _kernels()
    dev = model.device; nW = len(Gs)
    step = wp.zeros(1, dtype=int, device=dev)
    hand = wp.array([x["hand"] for x in idx], dtype=int, device=dev)
    pivot = wp.array([G["p"] for G in Gs], dtype=wp.vec3, device=dev)
    cdir = wp.array([G["cdir"] for G in Gs], dtype=wp.vec3, device=dev)
    sched = wp.array([(G["sched"]["T2"], G["sched"]["T_pre_end"], G["sched"]["T_roll_end"], float(G["sched"]["wrap"])) for G in Gs], dtype=wp.vec4, device=dev)
    pre = wp.array([G["sched"]["pre"] for G in Gs], dtype=float, device=dev)
    F_list = [(k, j, f) for k, G in enumerate(Gs) for j, f in enumerate(G["fingers"]) if f["servo"]]
    nF = len(F_list)
    fb = wp.array([idx[k]["fbodies"][j] for k, j, f in F_list] or [0], dtype=int, device=dev)
    hb = wp.array([idx[k]["hand"] for k, j, f in F_list] or [0], dtype=int, device=dev)
    o_loc = wp.array([f["origin"] - Gs[k]["p"] for k, j, f in F_list] or [np.zeros(3)], dtype=wp.vec3, device=dev)
    ax_loc = wp.array([f["axis"] for k, j, f in F_list] or [np.zeros(3)], dtype=wp.vec3, device=dev)
    trav = wp.array([f["travel"] for k, j, f in F_list] or [0.0], dtype=float, device=dev)
    fmax = wp.array([f["F"] for k, j, f in F_list] or [0.0], dtype=float, device=dev)
    f_out = wp.zeros(max(nF, 1), dtype=float, device=dev)
    every = int(round(P["sample"]/dt))
    states = [s0, s1]

    def one_step(si, so):
        wp.launch(drive_hands, dim=nW, inputs=[step, dt, hand, pivot, cdir, sched, pre, P["lift"], P["T_pre"], P["T_roll"], P["T_lift"], si.body_q, si.body_qd], device=dev)
        si.clear_forces()
        if nF:
            wp.launch(finger_servo, dim=nF, inputs=[step, dt, fb, hb, o_loc, ax_loc, trav, fmax, P["T_settle"], P["T_close"], SERVO["kp"], SERVO["kv"],
                                                     si.body_q, si.body_qd, model.body_com, si.body_f, f_out], device=dev)
        pipe.collide(si, contacts)
        solver.step(si, so, ctrl, contacts, dt)
        wp.launch(tick, dim=1, inputs=[step], device=dev)

    def chunk():                                        # `every` steps (even), states return to their roles
        for k in range(every):
            one_step(states[k % 2], states[(k + 1) % 2])
    assert every % 2 == 0
    # ---- per-world measurement setup (host)
    tri = model.tri_indices.numpy(); wid_p = model.particle_world.numpy()
    tri_loc = tri[wid_p[tri[:, 0]] == 0] - idx[0]["p0"]          # every world has the identical grid topology
    edges_u = np.unique(np.sort(np.concatenate([tri_loc[:, [0, 1]], tri_loc[:, [1, 2]], tri_loc[:, [0, 2]]]), 1), axis=0)
    l0 = np.linalg.norm(X0[idx[0]["p0"] + edges_u[:, 1]] - X0[idx[0]["p0"] + edges_u[:, 0]], axis=1)
    def samples(X): return np.concatenate([X, 0.5*(X[edges_u[:, 0]] + X[edges_u[:, 1]]), X[tri_loc].mean(1)])
    SMP_V = [(i,) for i in range(NPART)] + [tuple(e) for e in edges_u.tolist()] + [tuple(t_) for t_ in tri_loc.tolist()]   # vertices of each sample's element
    Hs = [[hull(f["tip"]) for f in G["fingers"]] for G in Gs]
    Xrest = X0[idx[0]["p0"]:idx[0]["p0"] + NPART].copy()          # rest (material) coordinates of the grid
    T4 = [G["sched"]["T4"] for G in Gs]; T_all = max(T4) if T_end is None else T_end
    nchunks = int(round(T_all/P["sample"]))
    st = [dict(started=False, lost=False, ref_set=None, ref_loc=None, hold_set=None, hold_loc=None, pens_hold=[], pen_run_max=0.0, strain_max=0.0,
               over_run=np.zeros(len(edges_u), int), sustained_n=0, clear=True, zmin_hold=None, bad=None, fn_sq=None, trace=[], prefolded=False)
          for _ in Gs]
    build_s = time.time() - t_build
    # the first chunk runs uncaptured (lazy allocations); later chunks replay a CUDA graph when capture works. Deterministic
    # VBD allocates scratch inside its launches, which graph capture refuses: then every chunk runs uncaptured (same physics)
    graph = None; try_graph = dev.is_cuda and os.environ.get("CN_GRAPH", "1") == "1"
    t0 = time.time(); sim_wall = 0.0; meas_wall = 0.0; mem_peak = gpu_mem_mb()
    for c in range(nchunks):
        tw = time.time()
        if c == 1 and try_graph:
            try:
                with wp.ScopedCapture(device=dev) as cap: chunk()
                graph = cap.graph
            except Exception as e:
                graph = None; try_graph = False; print("graph capture unavailable:", str(e).splitlines()[-1][:120], flush=True)
        if graph is not None: wp.capture_launch(graph)
        else: chunk()
        wp.synchronize_device(dev); sim_wall += time.time() - tw
        tm = time.time(); t = (c + 1)*P["sample"]
        Xall = s0.particle_q.numpy(); Vall = s0.particle_qd.numpy(); BQ = s0.body_q.numpy(); Fo = f_out.numpy()
        refold = False
        for k, G in enumerate(Gs):
            S = st[k]
            if S["bad"] is not None or t > T4[k] + 1e-9: continue
            sl = slice(idx[k]["p0"], idx[k]["p0"] + NPART); X = Xall[sl]
            if not S["prefolded"] and t >= 0.05 - 1e-9:
                base = P["hook_base"] if G["hook"] else None
                Xf, _ = L.fin_positions(X.astype(float), x_c=G["x_c"], h=G["fold_h"], spacing=CLOTH["spacing"], base=base, r=CLOTH["radius"])
                Xall[sl] = Xf; Vall[sl] = 0.0; S["prefolded"] = True; refold = True; X = Xall[sl]
            if not np.all(np.isfinite(X)) or np.abs(Vall[sl]).max() > BLOWUP_V or np.abs(X).max() > BLOWUP_BOX:
                S["bad"] = round(t, 3); continue
            S["X_last"] = X.copy()
            Hq = BQ[idx[k]["hand"]]; Rh = _R(Hq[3:]); ph = Hq[:3]
            rise = float(ph[2] - G["p"][2])
            Ysmp = samples(X); dmin_all = []; pen = 0.0; vin = set()
            for j, f in enumerate(G["fingers"]):
                bq = BQ[idx[k]["fbodies"][j]]; Rf = _R(bq[3:]); pf = bq[:3]
                if not f["servo"]:                    # hook shape on the hand body: shape frame = hand * (o_local, R)
                    Rf = Rh @ f["R"]; pf = ph + Rh @ (f["origin"] - G["p"])
                Y = (Ysmp - pf) @ Rf; H = Hs[k][j]
                near = np.all((Y > H["lo"] - BOX_PAD) & (Y < H["hi"] + BOX_PAD), axis=1)   # outside the box+4 mm: no contact possible
                if not near.any(): continue
                d = np.full(len(Y), np.inf); d[near] = hull_sd(Y[near], H)
                pen = max(pen, float(max(0.0, -d.min())))
                hit = np.nonzero(d < CLOTH["radius"] + CONTACT_TOL)[0]          # element vertices (as MuJoCo's flex contacts)
                vin |= set(v for a_ in hit for v in SMP_V[a_])
                dmin_all.append(float(d.min()))
                if debug and k == 0 and abs(t/0.05 - round(t/0.05)) < 1e-6:
                    a = int(np.argmin(d)); s_ = float(np.dot(pf - (ph + Rh @ (f["origin"] - G["p"])), Rh @ f["axis"]))
                    print(f"  t {t:.2f} {f['name']} travel {1000*s_:.1f} mm  dmin {1000*d.min():.1f} mm at sample {a} ({'vert' if a < NPART else 'edge/tri'}) "
                          f"Y {np.round(1000*Y[a], 1)} pf {np.round(pf, 4)}", flush=True)
            hc = bool(dmin_all) and min(dmin_all) < CLOTH["radius"] + CONTACT_TOL
            vin = sorted(vin); sc = G["sched"]
            S["pen_run_max"] = max(S["pen_run_max"], pen)
            fsum = float(sum(abs(Fo[i]) for i, (kk, j, f) in enumerate(F_list) if kk == k))
            if t >= sc["T2"] - 1e-9 and S["fn_sq"] is None: S["fn_sq"] = round(fsum, 2); S["n_vin_sq"] = len(vin)
            start_contact = (rise >= P["ref_rise"]) if G["hook"] else (t >= sc["T2"] - 1e-9)
            if start_contact: S["started"] = True
            if S["started"] and not hc: S["lost"] = True
            hl = lambda Z: (Z - ph) @ Rh
            if S["ref_set"] is None and rise >= P["ref_rise"] and vin: S["ref_set"] = vin; S["ref_loc"] = hl(X[vin]); S["ref_mat"] = Xrest[vin].mean(0)
            if t >= sc["T2"] - 1e-9:
                strain = np.abs(np.linalg.norm(X[edges_u[:, 1]] - X[edges_u[:, 0]], axis=1)/l0 - 1)
                S["strain_max"] = max(S["strain_max"], float(strain.max()))
                S["over_run"] = np.where(strain > RULE["strain"], S["over_run"] + 1, 0); S["sustained_n"] = max(S["sustained_n"], int(S["over_run"].max()))
            if t >= sc["T3"] - 1e-9:
                if S["hold_set"] is None and vin: S["hold_set"] = vin; S["hold_loc"] = hl(X[vin]); S["hold_mat"] = Xrest[vin].mean(0)
                z = float(X[:, 2].min() - TOP); S["zmin_hold"] = z if S["zmin_hold"] is None else min(S["zmin_hold"], z)
                if z < RULE["clear_mm"]/1000: S["clear"] = False
                S["pens_hold"].append(pen)
            if abs(t/0.1 - round(t/0.1)) < 1e-6:
                S["trace"].append((round(t, 2), int(hc), round(fsum, 2), len(vin), round(1000*float(X[:, 2].min() - TOP), 1), round(1000*rise, 1), round(1000*pen, 2)))
                if verbose and k == 0: print(G["grasp"], S["trace"][-1], flush=True)
            if abs(t - T4[k]) < 1e-6:           # end of this world's run
                S["X_end"] = X.copy(); S["hl_end"] = (ph.copy(), Rh.copy()); S["BQ_end"] = BQ.copy(); S["mat_end"] = Xrest[vin].mean(0) if vin else None
        if refold:
            s0.particle_q.assign(Xall); s0.particle_qd.assign(Vall)
        meas_wall += time.time() - tm
        if c % 50 == 0:
            m_ = gpu_mem_mb(); mem_peak = max(mem_peak or 0, m_ or 0)
    wall = time.time() - t0
    out = []
    for k, G in enumerate(Gs):
        S = st[k]; full = T_all >= T4[k] - 1e-9
        X = S.get("X_end"); ph, Rh = S.get("hl_end", (None, None))
        hl = (lambda Z: (Z - ph) @ Rh) if ph is not None else None
        slip = None if S["hold_set"] is None or S["bad"] or X is None else float(np.linalg.norm(hl(X[S["hold_set"]]) - S["hold_loc"], axis=1).mean())
        extr = None if S["ref_set"] is None or S["bad"] or X is None else float(np.linalg.norm(hl(X[S["ref_set"]]) - S["ref_loc"], axis=1).mean())
        met = None
        if X is not None and len(G["fingers"]) > 1:
            BQe = S["BQ_end"]; met = False
            for a in range(len(G["fingers"])):
                for bb in range(len(G["fingers"])):
                    if a == bb: continue
                    qa = BQe[idx[k]["fbodies"][a]]; qb = BQe[idx[k]["fbodies"][bb]]
                    Va = Hs[k][a]["v"] @ _R(qa[3:]).T + qa[:3]; Yb = (Va - qb[:3]) @ _R(qb[3:])
                    if hull_sd(Yb, Hs[k][bb]).min() < 1e-3: met = True
        r = dict(grasp=G["grasp"], seed=G["seed"], density=G["density"], dt=dt, mu=cfg["mu"], friction_epsilon=cfg["eps"], draw=G["draw"],
                 override=cells[k].get("override"), newton=newton.__version__, warp=wp.__version__, nvert=NPART,
                 garment_mass_kg=round(float(model.particle_mass.numpy()[idx[k]["p0"]:idx[k]["p0"] + NPART].sum()), 5), T=min(T_all, T4[k]),
                 blowup_t=S["bad"], held_contact=bool(full and S["started"] and not S["lost"] and S["bad"] is None),
                 clear=bool(full and S["clear"] and S["zmin_hold"] is not None and S["bad"] is None),
                 zmin_hold_mm=None if S["zmin_hold"] is None else round(1000*S["zmin_hold"], 1),
                 slip_hold_mm=None if slip is None else round(1000*slip, 2), extrusion_mm=None if extr is None else round(1000*extr, 2),
                 pen_max_mm=round(1000*max(S["pens_hold"]), 2) if S["pens_hold"] else None,
                 pen_p95_mm=round(1000*float(np.percentile(S["pens_hold"], 95)), 2) if S["pens_hold"] else None,
                 pen_run_max_mm=round(1000*S["pen_run_max"], 2), strain_max=round(S["strain_max"], 4), strain_sustained_n=S["sustained_n"],
                 strain_sustained=S["sustained_n"] >= SUSTAIN_N, pads_met_end=met, fn_squeeze=S["fn_sq"],
                 n_ref=None if S["ref_set"] is None else len(S["ref_set"]),
                 X_last=S["X_last"].round(6).tolist() if S.get("X_last") is not None else None,
                 slip_hold_material_mm=_mat(S, "hold_mat"), extrusion_material_mm=_mat(S, "ref_mat"), trace=S["trace"])
        r["holds"], r["fail"] = verdict(r)
        out.append(r)
    info = dict(n_worlds=nW, dt=dt, config=cfg, T_sim=T_all, wall_s=round(wall, 1), sim_wall_s=round(sim_wall, 1), meas_wall_s=round(meas_wall, 1),
                build_s=round(build_s, 1), wall_per_sim_s=round(wall/T_all, 2), sim_wall_per_sim_s=round(sim_wall/T_all, 2),
                wall_per_sim_s_per_world=round(wall/T_all/nW, 3), gpu_mem_peak_mb=mem_peak, graph=graph is not None,
                mempool_high_mb=_mempool_high(dev), particles=model.particle_count, bodies=model.body_count, shapes=model.shape_count)
    for r in out: r["batch"] = info
    return out, info


def _mat(S, key):
    """DIAGNOSTIC (reported, not ruled on): shift of the in-contact elements' centroid in the cloth's rest (material)
    coordinates, from `key` (hold start / 30 mm of rise) to run end: cloth drawn through the contact, insensitive to the
    garment swinging about the grasp."""
    if S.get(key) is None or S.get("mat_end") is None or S["bad"]: return None
    return round(1000*float(np.linalg.norm(S["mat_end"] - S[key])), 2)


def _mempool_high(dev):
    try:
        import warp as wp
        return round(wp.get_mempool_used_mem_high(dev)/2**20, 1)
    except Exception:
        return None


def _R(q):
    """Warp quaternion (x, y, z, w) -> rotation matrix."""
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


# ------------------------------------------------------------------------------------------------ battery
def battery_cells(config):
    cells = [dict(grasp=g, seed=s, density=rho) for g in GRASPS for rho in DENSITIES for s in SEEDS]
    if config == "P":   # positive control (not in the verdict): the balanced mid-line hook
        cells += [dict(grasp="hook", seed=s, density=rho, override=dict(fold_x=0.15)) for rho in DENSITIES for s in SEEDS]
    return cells


def _fn(config, r):
    tag = "control_midhook" if r.get("override") else config
    return os.path.join(RES, tag, f"{r['grasp']}_s{r['seed']}_rho{r['density']:.2f}_dt{r['dt']}.json")


def run_config_dt(config, dt):
    cells = battery_cells(config)
    done = [c for c in cells if os.path.exists(_fn(config, dict(c, dt=dt)))]
    if len(done) == len(cells): print("done already", config, dt); return
    out, info = run_batch(cells, dt, CONFIGS[config], verbose=True)
    for r in out:
        fn = _fn(config, r); os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
    os.makedirs(os.path.join(RES, "batches"), exist_ok=True)
    json.dump(info, open(os.path.join(RES, "batches", f"{config}_dt{dt}.json"), "w"), indent=1, default=float)
    print(config, dt, info, flush=True)
    for r in out: print(r["grasp"], r["seed"], r["density"], "HOLDS" if r["holds"] else r["fail"], flush=True)


def summarize(config):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, config, "*.json")))]
    rows = []
    for gr in GRASPS:
        for dt in DTS:
            S = [r for r in R if r.get("grasp") == gr and r.get("dt") == dt]
            if not S: continue
            k = sum(bool(r.get("holds")) for r in S); nn = len(S)
            vals = lambda key: [r.get(key) for r in S if r.get(key) is not None]
            rng = lambda key: (round(min(vals(key)), 2), round(max(vals(key)), 2)) if vals(key) else None
            fails = {}
            for r in S:
                for f in r.get("fail", []): fails[f] = fails.get(f, 0) + 1
            rows.append(dict(config=config, grasp=gr, dt=dt, n=nn, holds=k, wilson=CS.wilson(k, nn),
                             contact_kept=sum(bool(r.get("held_contact")) for r in S), clear=sum(bool(r.get("clear")) for r in S),
                             slip_hold_mm=rng("slip_hold_mm"), extrusion_mm=rng("extrusion_mm"), pen_p95_mm=rng("pen_p95_mm"), pen_max_mm=rng("pen_max_mm"),
                             pen_run_max_mm=rng("pen_run_max_mm"), strain_max=rng("strain_max"), sustained=sum(bool(r.get("strain_sustained")) for r in S),
                             fn_squeeze=rng("fn_squeeze"), pads_met=sum(bool(r.get("pads_met_end")) for r in S),
                             wall_per_sim_s_per_world=S[0]["batch"]["wall_per_sim_s_per_world"], fails=fails))
    passes = {gr: CS.grasp_passes([x for x in rows if x["grasp"] == gr]) for gr in GRASPS}
    return dict(config=config, rows=rows, grasp_passes=passes, config_passes=any(passes.values()), n_runs=len(R))


def table_md(S):
    L_ = [f"### {S['config']} ({S['n_runs']} runs)", "",
          "| grasp | dt | holds | Wilson 95% | contact kept | clear | slip hold mm | extrusion mm | pen p95 mm (hold) | pen max mm (hold) | pen max mm (run) | strain spike max | sustained >10% | squeeze N | failures |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['grasp']} | {x['dt']*1000:g} ms | {x['holds']}/{x['n']} | {x['wilson']} | {x['contact_kept']} | {x['clear']} | {x['slip_hold_mm']} | "
                  f"{x['extrusion_mm']} | {x['pen_p95_mm']} | {x['pen_max_mm']} | {x['pen_run_max_mm']} | {x['strain_max']} | {x['sustained']} | {x['fn_squeeze']} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(x['fails'].items()))} |")
    L_ += ["", f"grasp passes (8/8 at both dt): {S['grasp_passes']}; config passes: {S['config_passes']}", ""]
    return "\n".join(L_)


# ------------------------------------------------------------------------------------------------ robot port feasibility
def robot_check(n_steps=200, warm=20):
    """Load the menagerie G1 + Dex3 MJCF once into Newton (GPU) with one towel (the battery's, 0.20 kg/m^2) beside it, build
    SolverMuJoCo (MuJoCo Warp; robot) and SolverVBD (cloth, one-way coupled as Newton's cloth_franka example); report load
    status, counts, warnings, memory, and the steady-state cost of uncontrolled steps after a warm-up. No robot rollouts."""
    import warnings, warp as wp, newton
    out = dict(mjcf=G1_MJCF)
    with warnings.catch_warnings(record=True) as W_:
        warnings.simplefilter("always")
        t0 = time.time()
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.add_mjcf(G1_MJCF, floating=True)
        out.update(robot_bodies=b.body_count, robot_joints=b.joint_count, robot_shapes=b.shape_count, robot_dofs=b.joint_dof_count)
        tri_ke, tri_ka = lame(); cs = cloth_spec(0.20)
        b.add_cloth_grid(pos=wp.vec3(0.35, -0.2, 0.75), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=NX - 1, dim_y=NY - 1,
                         cell_x=CLOTH["spacing"], cell_y=CLOTH["spacing"], mass=cs["particle_mass"], tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=0.0,
                         edge_ke=0.0, edge_kd=0.0, particle_radius=CLOTH["radius"])
        b.add_ground_plane(); b.color()
        model = b.finalize(); out["load_s"] = round(time.time() - t0, 1)
        out.update(particles=model.particle_count, bodies=model.body_count, shapes=model.shape_count)
        s0, s1 = model.state(), model.state(); ctrl = model.control()
        t1 = time.time()
        rsolver = newton.solvers.SolverMuJoCo(model, nconmax=600, njmax=600)
        pipe = newton.CollisionPipeline(model, soft_contact_gap=0.005); contacts = pipe.contacts()
        csolver = newton.solvers.SolverVBD(model, iterations=ITERATIONS, integrate_with_external_rigid_solver=True)
        out["solver_build_s"] = round(time.time() - t1, 1)
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        dt = 0.001
        def step():
            nonlocal s0, s1
            s0.clear_forces(); rsolver.step(s0, s1, ctrl, None, dt)          # robot (MuJoCo Warp); writes the rigid part of s1
            pipe.collide(s0, contacts); csolver.step(s0, s1, ctrl, contacts, dt)   # cloth (VBD), rigid bodies prescribed
            s0, s1 = s1, s0
        t2 = time.time()
        for _ in range(warm): step()
        wp.synchronize(); out["warmup_steps"] = warm; out["warmup_wall_s"] = round(time.time() - t2, 1)
        t3 = time.time()
        for _ in range(n_steps): step()
        wp.synchronize(); w = time.time() - t3
        out["steady_steps"] = n_steps; out["steady_wall_s"] = round(w, 2); out["wall_per_sim_s_uncaptured"] = round(w/(n_steps*dt), 1)
        out["finite"] = bool(np.all(np.isfinite(s0.body_q.numpy())) and np.all(np.isfinite(s0.particle_q.numpy())))
        out["pelvis_z_after"] = round(float(s0.body_q.numpy()[0, 2]), 4)
        out["gpu_mem_mb_process"] = gpu_mem_mb(); out["mempool_high_mb"] = _mempool_high(model.device)
    out["warnings"] = sorted({str(w.message)[:200] for w in W_})[:20]
    return out


def robot_profile(soft_only):
    """Per-step cost split for G1 + Dex3 + one towel: MuJoCo Warp robot step, Newton collision pipeline, VBD cloth step
    (uncaptured), then the robot step and the full robot+cloth step under CUDA graph capture. soft_only: the pipeline gets
    no rigid shape pairs (robot-robot contacts stay in MuJoCo Warp; only cloth-robot / cloth-ground soft contacts)."""
    import warp as wp, newton
    wp.config.quiet = True
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81)); newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(G1_MJCF, floating=True)
    tri_ke, tri_ka = lame(); cs = cloth_spec(0.20)
    b.add_cloth_grid(pos=wp.vec3(0.35, -0.2, 0.75), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=NX - 1, dim_y=NY - 1,
                     cell_x=CLOTH["spacing"], cell_y=CLOTH["spacing"], mass=cs["particle_mass"], tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=0.0,
                     edge_ke=0.0, edge_kd=0.0, particle_radius=CLOTH["radius"])
    b.add_ground_plane(); b.color(); model = b.finalize()
    s0, s1 = model.state(), model.state(); ctrl = model.control()
    rs = newton.solvers.SolverMuJoCo(model, nconmax=600, njmax=600)
    if soft_only:
        pipe = newton.CollisionPipeline(model, soft_contact_gap=0.005, broad_phase="explicit", shape_pairs_filtered=wp.zeros(0, dtype=wp.vec2i, device=model.device))
    else:
        pipe = newton.CollisionPipeline(model, soft_contact_gap=0.005)
    contacts = pipe.contacts()
    vs = newton.solvers.SolverVBD(model, iterations=ITERATIONS, integrate_with_external_rigid_solver=True)
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0); dt = 0.001
    def tm(f, n=20):
        f(); wp.synchronize(); t = time.time()
        for _ in range(n): f()
        wp.synchronize(); return (time.time() - t)/n*1000
    out = dict(pipeline="soft contacts only (explicit, no rigid pairs)" if soft_only else "default (all shape pairs)", dt=dt)
    out["mujoco_warp_step_ms"] = tm(lambda: rs.step(s0, s1, ctrl, None, dt))
    out["collide_ms"] = tm(lambda: pipe.collide(s0, contacts))
    out["vbd_cloth_step_ms"] = tm(lambda: vs.step(s0, s1, ctrl, contacts, dt))
    with wp.ScopedCapture() as cap:
        rs.step(s0, s1, ctrl, None, dt); rs.step(s1, s0, ctrl, None, dt)
    g = cap.graph; out["mujoco_warp_step_graph_ms"] = tm(lambda: wp.capture_launch(g))/2
    def full2():
        for a_, b_ in ((s0, s1), (s1, s0)):
            rs.step(a_, b_, ctrl, None, dt); pipe.collide(a_, contacts); vs.step(a_, b_, ctrl, contacts, dt)
    with wp.ScopedCapture() as cap2: full2()
    g2 = cap2.graph; out["robot_plus_cloth_step_graph_ms"] = tm(lambda: wp.capture_launch(g2))/2
    out["robot_plus_cloth_wall_per_sim_s"] = out["robot_plus_cloth_step_graph_ms"]/1000/dt
    out["finite"] = bool(np.all(np.isfinite(s0.body_q.numpy())) and np.all(np.isfinite(s0.particle_q.numpy())))
    out["gpu_mem_mb_process"] = gpu_mem_mb(); out["mempool_high_mb"] = _mempool_high(model.device)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def main(a):
    if a[0] == "smoke":
        grasp = a[1] if len(a) > 1 else "trap"; dt = float(a[2]) if len(a) > 2 else 0.001; T_end = float(a[3]) if len(a) > 3 else None
        out, info = run_batch([dict(grasp=grasp, seed=99, density=0.20)], dt, CONFIGS["P"], verbose=True, T_end=T_end, debug=os.environ.get("CN_DEBUG") == "1")
        os.makedirs(os.path.join(RES, "smoke"), exist_ok=True)
        json.dump(out, open(os.path.join(RES, "smoke", f"{grasp}_s99_dt{dt}.json"), "w"), indent=1, default=float)
        print({k: v for k, v in out[0].items() if k not in ("trace", "batch")}); print(info)
    elif a[0] == "smokebatch":       # seed 99 (outside the battery): every grasp x both densities as one batch
        dt = float(a[1]) if len(a) > 1 else 0.001
        out, info = run_batch([dict(grasp=g, seed=99, density=rho) for g in GRASPS for rho in DENSITIES], dt, CONFIGS["P"], verbose=False)
        os.makedirs(os.path.join(RES, "smoke"), exist_ok=True)
        json.dump(out, open(os.path.join(RES, "smoke", f"batch_s99_dt{dt}.json"), "w"), indent=1, default=float)
        for r in out: print({k: v for k, v in r.items() if k not in ("trace", "batch", "draw")})
        print(info)
    elif a[0] == "iso":              # determinism / isolation (seed 99): one cell alone twice, and inside the 8-world batch
        T = float(a[1]) if len(a) > 1 else 3.0; c0 = dict(grasp="trap", seed=99, density=0.20); res = {}
        for name, cells in (("alone1", [c0]), ("alone2", [c0]), ("batch", [dict(grasp=g, seed=99, density=rho) for g in GRASPS for rho in DENSITIES])):
            out, info = run_batch(cells, 0.001, CONFIGS["P"], T_end=T); res[name] = np.array(out[0]["X_last"]); print(name, info["sim_wall_per_sim_s"], flush=True)
        d = {f"{a_}-{b_}": float(np.abs(res[a_] - res[b_]).max()) for a_, b_ in (("alone1", "alone2"), ("alone1", "batch"))}
        print("max |dX| m:", d); os.makedirs(os.path.join(RES, "smoke"), exist_ok=True)
        json.dump(d, open(os.path.join(RES, "smoke", "isolation.json"), "w"), indent=1)
    elif a[0] == "batch":
        run_config_dt(a[1], float(a[2]))
    elif a[0] == "battery":
        for dt in sorted(DTS): run_config_dt(a[1], dt)
    elif a[0] == "summary":
        md = []; allS = {}
        for cfg in list(CONFIGS) + ["control_midhook"]:
            if glob.glob(os.path.join(RES, cfg, "*.json")):
                S = summarize(cfg); allS[cfg] = S; md.append(table_md(S))
        json.dump(allS, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
        open(os.path.join(RES, "summary.md"), "w").write("\n".join(md)); print("\n".join(md))
    elif a[0] == "robotprof":
        r = dict(soft_only=robot_profile(True), default=robot_profile(False)); print(r)
        json.dump(r, open(os.path.join(RES, "robot_profile.json"), "w"), indent=1, default=float)
    elif a[0] == "robot":
        r = robot_check(); print(r); os.makedirs(RES, exist_ok=True); json.dump(r, open(os.path.join(RES, "robot_load.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])
