"""CLOTH SUBSTRATE DECISION (laundry program, docs/LAUNDRY_SPEC.md OPEN blocker; 2026-10-27).

Question: which available option lets a robot hand hold a FULLY LIFTED garment (laundry_world towel, 0.40 x 0.30 m, at 0.20
and 0.40 kg/m^2) for 3 s, at dt 1 ms and 0.5 ms, without the cloth extruding through the contact and without unphysical
penetration? Pre-registration: results/cloth_substrate/PREREG.md (battery and pass rule fixed before any run).

The probe is cloth_acquire2.pad_probe (A5) generalized: the same table + cloth-only twins + pre-formed fold, but the pads are
the Dex3 distal collision meshes (thumb_2, index_1, middle_1 STL) with tip force limits at the declared joint ratings, four
grasps (trap, wrap, enclosure, hook), a lift that clears the table, and the measurements of PREREG.md. Nothing in the existing
modules is edited; everything is imported. The module runs under any MuJoCo >= 3.2.7 (option 3 uses a separate venv); version
specific cloth-model changes are confined to `garment_xml_for_version`.

usage: PYTHONPATH=src <python> src/engine/cloth_substrate.py one <grasp> <seed> <density> <dt> [cone] [tag]
       ... battery <option> [workers]       option in {o1, o2, o3}
       ... drops [workers]                   option-3 stability check (newer MuJoCo)
       ... summary"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_substrate")
MESHDIR = f"{_MODELS}/mujoco_menagerie/unitree_g1/assets"
MJV = mujoco.__version__

# Dex3 distal links (link frames = STL frames; the menagerie geoms carry no pos/quat). long: the axis running from the joint
# to the tip (0 .. 52 mm); palm: the palmar-dorsal axis (+-8.8 mm; the tip region is +-7.1 mm and nearly symmetric).
# Tip force along the closing direction with every joint at its declared rating (H2's Jacobian analysis,
# results/hands/H2_precision_pinch/prediction.json: thumb limited by thumb_1, index by index_0, middle (tripod) 17.3 N).
TIPS = {"thumb": dict(mesh="right_hand_thumb_2_link", long=1, palm=0, F=18.6),
        "index": dict(mesh="right_hand_index_1_link", long=0, palm=1, F=22.7),
        "middle": dict(mesh="right_hand_middle_1_link", long=0, palm=1, F=17.3)}
TIP_LEN, TIP_PAD_LONG, TIP_PAD_PALM, TIP_HALF_W = 0.052, 0.045, 0.0071, 0.013
FINGER_SPACING = 0.058           # index-middle centre distance of the closed Dex3 (world.FINGER_CLOSE comment: z = +-0.029)
TIP_MASS = 0.05

P = dict(center=(0.45, -0.10), top=0.64, lift=0.45, T_settle=0.1, T_close=0.7, T_sq=0.3, T_pre=0.4, pre_lift=0.025, T_roll=0.6,
         T_lift=2.0, T_hold=3.0, fold_h=0.04, hook_h=0.06, hook_base=0.06, gap0=0.018, past=0.04, enc_past=0.02, sample=0.01,
         ref_rise=0.03)
GRASPS = ("trap", "wrap", "enclosure", "hook")
DENSITIES = (0.20, 0.40)
SEEDS = (0, 1, 2, 3)
DTS = (0.001, 0.0005)
RULE = dict(slip_hold_mm=5.0, extrusion_mm=15.0, pen_p95_mm=3.0, pen_max_mm=6.0, strain=0.10, clear_mm=20.0)


# ------------------------------------------------------------------------------------------------ battery draws
def draw(seed):
    """The battery geometry of a seed (PREREG.md), identical for every grasp and option."""
    r = np.random.default_rng(seed)
    return dict(fold_x=float(r.uniform(0.05, 0.12)), along=float(r.uniform(-0.08, 0.08)), yaw=float(r.uniform(-0.15, 0.15)),
                clr=float(r.uniform(0.001, 0.003)))


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(float(max(0.0, c - h)), 3), round(float(min(1.0, c + h)), 3))


def verdict(r, rule=RULE):
    """PREREG pass rule on one run's metrics. Returns (holds, list of failed components)."""
    f = []
    if r.get("blowup_t") is not None: f.append("blowup")
    if not r.get("held_contact"): f.append("contact_lost")
    if not r.get("clear"): f.append("not_clear")
    for k, lim in (("slip_hold_mm", rule["slip_hold_mm"]), ("extrusion_mm", rule["extrusion_mm"])):
        v = r.get(k)
        if v is None or not v < lim: f.append(k)
    if r.get("pen_p95_mm") is None or r["pen_p95_mm"] > rule["pen_p95_mm"]: f.append("pen_p95")
    if r.get("pen_max_mm") is None or r["pen_max_mm"] > rule["pen_max_mm"]: f.append("pen_max")
    if r.get("strain_max") is None or r["strain_max"] > rule["strain"]: f.append("strain")
    return (len(f) == 0, f)


# ------------------------------------------------------------------------------------------------ geometry helpers
def _rot_finger(name, u):
    """Rotation (3x3) of a distal link: its long axis points down (-z), its palmar axis along u (unit, horizontal)."""
    t = TIPS[name]; ez = np.array([0, 0, 1.0]); R = np.zeros((3, 3))
    R[:, t["long"]] = -ez; R[:, t["palm"]] = u
    k = 3 - t["long"] - t["palm"]; a, b = (k + 1) % 3, (k + 2) % 3     # right-handed completion: e_k = e_a x e_b
    R[:, k] = np.cross(R[:, a], R[:, b]); return R


def _rot_hook(u, c):
    """Index distal link lying horizontal along the crest c: its palmar axis along u (18 mm across the tent), its width
    (26 mm) vertical."""
    t = TIPS["index"]; R = np.zeros((3, 3)); R[:, t["long"]] = c; R[:, t["palm"]] = u; R[:, 2] = np.cross(R[:, 0], R[:, 1]); return R


def _quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q


def _f(v): return " ".join(f"{float(x):.6g}" for x in v)


def _finger_xml(fname, tip, R, origin, u, rg, travel_axis=True):
    """A slide body (axis u, world-aligned parent) carrying the distal mesh at rotation R with its link origin at `origin`."""
    pc = (f'contype="1" conaffinity="1" priority="0" condim="3" friction="{_f(rg["friction"])}" solref="{_f(rg["solref"])}" '
          f'solimp="{_f(rg["solimp"])}"')
    j = f'<joint name="j_{fname}" type="slide" axis="{_f(u)}" damping="1" armature="0.01"/>' if travel_axis else ""
    return (f'<body name="s_{fname}" pos="0 0 0">{j}<body name="{fname}" pos="{_f(origin)}" quat="{_f(_quat(R))}">'
            f'<geom name="g_{fname}" type="mesh" mesh="{TIPS[tip]["mesh"]}" mass="{TIP_MASS}" {pc}/></body></body>')


NEW_MJ = tuple(int(x) for x in MJV.split(".")[:2]) >= (3, 4)
EXT_FOR_VERSION = "" if NEW_MJ else '<extension><plugin plugin="mujoco.elasticity.shell"/></extension>'


def garment_xml_for_version(name, g, pos, euler, c):
    """The towel as laundry_world builds it (via cloth_acquire2.masked_garment_xml: ct 2 ca 3). MuJoCo 3.3.3 removed the shell
    plugin ("now supported by flexcomp ... depending on the elastic2d attribute"), so on a newer MuJoCo the plugin element is
    replaced by the native <elasticity elastic2d="bend"> with the SAME young / poisson / thickness (the plugin's discrete-shell
    bending moved into the engine). Stretch stays edge-equality constraints. Returns (xml, notes)."""
    from engine import cloth_acquire2 as C2, laundry_world as L
    x = C2.masked_garment_xml(name, g, pos, euler, c)
    if not NEW_MJ: return x, []
    i = x.find('<plugin plugin="mujoco.elasticity.shell">'); j = x.find("</plugin>", i) + len("</plugin>")
    notes = []
    if i >= 0:
        el = (f'<elasticity young="{L.bend_young(g):.6g}" poisson="{g["poisson"]}" thickness="{g["thickness_bend"]}" elastic2d="bend"/>')
        x = x[:i] + x[j:]; k = x.find("<contact "); x = x[:k] + el + x[k:]
        notes.append(f"shell plugin -> native elasticity elastic2d=bend (young {L.bend_young(g):.6g}, poisson {g['poisson']}, thickness {g['thickness_bend']})")
    return x, notes


# ------------------------------------------------------------------------------------------------ the probe
def probe(grasp, seed, density, dt, cone="pyramidal", softness="default", T_end=None, verbose=False, record=False, integrator=None, bend=True, override=None):
    """One battery cell (override: exploratory changes to the seed draw, never used by the battery). Returns the PREREG metrics (and a coarse trace)."""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, laundry_world as L
    assert grasp in GRASPS
    D = dict(draw(seed), **(override or {})); TOP = P["top"]; cx, cy = P["center"]
    g = dict(L.GARMENT, **dict(CA.GARMENT_S2, spacing=0.02, areal_density=density))
    if not bend: g["bend_B"] = 0.0
    integrator = integrator or ("discrete" if NEW_MJ and bend else "implicitfast"); c = C2.cloth_contact(softness); r = g["radius"]
    gx, model_notes = garment_xml_for_version("cloth", g, (cx, cy, TOP + r + 0.0005), (0, 0, np.pi/2), c)
    half = (0.30, 0.40, 0.02); rg = C2.ROBOT_GEOM
    # crest row (snapped), grasp point, hand frame (u: closing direction, c: crest direction)
    W = 0.30; xmin = cx - W/2; nrow = int(round(W/0.02)) + 1; rows = xmin + 0.02*np.arange(nrow)
    hook = grasp == "hook"; fold_h = P["hook_h"] if hook else P["fold_h"]
    x_c = float(rows[np.argmin(np.abs(rows - (xmin + D["fold_x"])))]); yaw = D["yaw"]
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0]); cdir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pz = TOP + 2*r + D["clr"] + (TIP_LEN - TIP_PAD_LONG)          # pad centre height (tips' lowest point clr above the flat cloth)
    p = np.array([x_c, cy + D["along"], pz])
    fingers = []                                                    # (name, tip, side sign, offset along c, target travel)
    if grasp in ("trap", "wrap"):
        fingers = [("fT", "thumb", +1, 0.0, P["gap0"] + P["past"]), ("fI", "index", -1, 0.0, P["gap0"] + P["past"])]
    elif grasp == "enclosure":
        h = FINGER_SPACING/2
        fingers = [("fT", "thumb", +1, 0.0, P["gap0"] + P["enc_past"]), ("fI", "index", -1, -h, P["gap0"]), ("fM", "middle", -1, +h, P["gap0"])]
    body = ""
    for fn, tip, sgn, off, _ in fingers:
        uu = -sgn*u                                                  # closing direction of this finger (toward the crest)
        R = _rot_finger(tip, uu)
        pad_local = np.zeros(3); pad_local[TIPS[tip]["long"]] = TIP_PAD_LONG; pad_local[TIPS[tip]["palm"]] = TIP_PAD_PALM
        pad_world0 = p + off*cdir + sgn*P["gap0"]*u                  # palmar pad surface point at the start
        origin = pad_world0 - R @ pad_local
        body += _finger_xml(fn, tip, R, origin, uu, rg)
    if hook:
        fn = "fH"; R = _rot_hook(u, cdir)
        # finger section centred on the crest line, its bottom 3 mm above the table, its middle at the grasp point along c
        mid_local = np.array([TIP_LEN/2 - 0.0035, 0.0, 0.0])        # middle of the link along its long axis (0..52 mm)
        zc = TOP + 0.003 + TIP_HALF_W
        origin = np.array([x_c, cy + D["along"], zc]) - R @ mid_local
        body += _finger_xml(fn, "index", R, origin, u, rg, travel_axis=False)
        fingers = [(fn, "index", 0, 0.0, 0.0)]
        p = np.array([x_c, cy + D["along"], zc])
    assets = "<asset>" + "".join(f'<mesh name="{TIPS[t]["mesh"]}" file="{MESHDIR}/{TIPS[t]["mesh"]}.STL"/>' for t in TIPS) + "</asset>"
    world = ('<geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1"/>'
             f'<body name="tbl"><geom name="table_top" type="box" pos="{cx} {cy} {TOP - 0.02}" size="{half[0]} {half[1]} 0.02" contype="0" conaffinity="1"/></body>'
             + C2.floor_twin_xml(c, softness) + C2.box_twin_xml("table_cloth", (cx, cy), half, TOP, c, softness)
             + f'<body name="wrist" pos="0 0 0"><joint name="lift" type="slide" axis="0 0 1" damping="5"/>'
             f'<geom type="sphere" size="0.01" pos="{_f(p + [0, 0, 0.25])}" mass="1" contype="0" conaffinity="0"/>'
             f'<body name="roll" pos="{_f(p)}"><joint name="roll" type="hinge" axis="{_f(cdir)}" damping="0.5" armature="0.005"/>'
             f'<geom type="sphere" size="0.005" mass="0.5" contype="0" conaffinity="0"/>'
             f'<body name="hand" pos="{_f(-p)}">{body}</body></body></body>' + gx)
    act = '<actuator><position name="a_lift" joint="lift" kp="20000" kv="400"/><position name="a_roll" joint="roll" kp="20" kv="2"/>'
    for fn, tip, sgn, off, trav in fingers:
        if hook: break
        # trap / wrap: a two-tip pinch's normal force is the weaker side's (internal force balance; unequal limits made the
        # pair drift toward the thumb in smoke); enclosure: the thumb pushes at its rating, the fingers hold position up to theirs
        F = min(TIPS["thumb"]["F"], TIPS["index"]["F"]) if grasp in ("trap", "wrap") else TIPS[tip]["F"]; act += f'<position name="a_{fn}" joint="j_{fn}" kp="3000" kv="20" forcerange="{-F} {F}" forcelimited="true"/>'
    act += "</actuator>"
    xml = (f'<mujoco><compiler angle="radian"/>{EXT_FOR_VERSION if bend else ""}{assets}<option timestep="{dt}" integrator="{integrator}" gravity="0 0 -9.81"/>'
           f'<worldbody>{world}</worldbody>{act}</mujoco>')
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; m.opt.noslip_iterations = 10
    if integrator == "discrete": m.opt.noslip_iterations = 0; model_notes = model_notes + ["noslip 0 (discrete integrator: 'PGS and noslip not yet supported with flex')"]
    if not NEW_MJ: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    m.opt.cone = {"pyramidal": 0, "elliptic": 1}[cone]
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    fid = 0; vadr = int(m.flex_vertadr[fid]); nv_ = int(m.flex_vertnum[fid]); e0 = L._edge_lengths(m, d, fid)
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    fg = {gid("g_" + f[0]) for f in fingers}; twins = {gid("table_cloth"), gid(C2.FLOOR_TWIN)}
    jl = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")])
    bh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "roll")
    aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    a_lift, a_roll = aid("a_lift"), aid("a_roll"); a_f = [(aid("a_" + f[0]), f[4]) for f in fingers] if not hook else []
    # timeline
    T1 = P["T_settle"] + P["T_close"]; T2 = T1 + P["T_sq"]; wrap = grasp == "wrap"
    T_pre_end = T2 + (P["T_pre"] if wrap else 0.0); T_roll_end = T_pre_end + (P["T_roll"] if wrap else 0.0)
    T3 = T_roll_end + P["T_lift"]; T4 = T3 + P["T_hold"]; T_end = T4 if T_end is None else min(T_end, T4)
    pre = P["pre_lift"] if wrap else 0.0
    def mj(x): x = float(np.clip(x, 0, 1)); return x**3*(10 - 15*x + 6*x*x)
    def lift_ref(t):
        if t < T2: return 0.0
        if t < T_pre_end: return pre*mj((t - T2)/P["T_pre"])
        if t < T_roll_end: return pre
        return pre + (P["lift"] - pre)*mj((t - T_roll_end)/P["T_lift"])
    def roll_ref(t): return np.pi*mj((t - T_pre_end)/P["T_roll"]) if wrap and t >= T_pre_end else 0.0
    n = int(round(T_end/dt)); every = max(1, int(round(P["sample"]/dt)))
    out = dict(grasp=grasp, seed=seed, density=density, dt=dt, cone=cone, softness=softness, mujoco=MJV, integrator=integrator, bend=bend, draw=D, nvert=nv_,
               garment_mass_kg=round(float(m.body_mass[m.flex_vertbodyid[vadr:vadr + nv_]].sum()), 4), model_notes=model_notes, T=T_end)
    prefolded = False; bad = None; lost = False; started = False; ref_set = None; ref_loc = None; hold_set = None; hold_loc = None
    pens_hold = []; strain_max = 0.0; clear = True; zmin_hold = None; trace = []; t0w = time.time(); fn_sq = None; pads_met_end = None
    def hand_local(X):
        R = d.xmat[bh].reshape(3, 3); return (X - d.xpos[bh]) @ R
    for k in range(n):
        t = k*dt
        if not prefolded and t >= 0.05:
            X0 = d.flexvert_xpos[vadr:vadr + nv_].copy()
            if hook: Xf, _ = L.fin_positions(X0, x_c=x_c, h=fold_h, spacing=0.02, base=P["hook_base"], r=r)
            else: Xf, _ = L.fin_positions(X0, x_c=x_c, h=fold_h, spacing=0.02, r=r)
            C2._set_vertices_q(m, d, vadr, nv_, Xf); prefolded = True
        for a, trav in a_f:
            d.ctrl[a] = trav*min(1.0, max(0.0, (t - P["T_settle"])/P["T_close"]))      # ramped target: slow approach, then force-limited
        d.ctrl[a_lift] = lift_ref(t); d.ctrl[a_roll] = roll_ref(t)
        mujoco.mj_step(m, d)
        if (k + 1) % every: continue
        t = (k + 1)*dt
        if L.blew_up(m, d, k + 1): bad = round(t, 4); break
        hc, tc = L._flex_hand_contacts(m, d, fid, fg, other=twins)
        X = d.flexvert_xpos[vadr:vadr + nv_]; rise = float(d.qpos[jl])
        vin = sorted({v for c_ in hc for v in c_[1]}); fsum = sum(c_[2] for c_ in hc)
        pen = max([-c_[3] - r for c_ in hc], default=0.0)
        if t >= T2 - 1e-9 and fn_sq is None: fn_sq = round(fsum, 2); out["n_vin_sq"] = len(vin)
        start_contact = (rise >= P["ref_rise"]) if hook else (t >= T2 - 1e-9)
        if start_contact: started = True
        if started and not hc: lost = True
        if ref_set is None and rise >= P["ref_rise"] and vin: ref_set = vin; ref_loc = hand_local(X[ref_set])
        if t >= T2: strain_max = max(strain_max, float(np.max(np.abs(L._edge_lengths(m, d, fid)/e0 - 1))))
        if t >= T3 - 1e-9:
            if hold_set is None and vin: hold_set = vin; hold_loc = hand_local(X[hold_set])
            z = float(X[:, 2].min() - TOP); zmin_hold = z if zmin_hold is None else min(zmin_hold, z)
            if z < RULE["clear_mm"]/1000: clear = False
            if any(c_[0] in twins for c_ in tc): clear = False
            pens_hold.append(max(0.0, pen))
        if (k + 1) % (10*every) == 0:
            trace.append((round(t, 2), len(hc), round(fsum, 2), len(vin), round(1000*float(X[:, 2].min() - TOP), 1), round(1000*rise, 1),
                          round(1000*pen, 2)))
            if verbose: print(trace[-1], flush=True)
    wall = time.time() - t0w; X = d.flexvert_xpos[vadr:vadr + nv_]
    # finger-finger contact at the end (trap signature)
    met = 0
    for i in range(d.ncon):
        g1, g2 = int(d.contact.geom[i][0]), int(d.contact.geom[i][1])
        if g1 in fg and g2 in fg: met += 1
    slip_hold = None if hold_set is None or bad else float(np.linalg.norm(hand_local(X[hold_set]) - hold_loc, axis=1).mean())
    extr = None if ref_set is None or bad else float(np.linalg.norm(hand_local(X[ref_set]) - ref_loc, axis=1).mean())
    full = T_end >= T4 - 1e-9
    out.update(blowup_t=bad, held_contact=bool(full and started and not lost and bad is None), clear=bool(full and clear and zmin_hold is not None and bad is None),
               zmin_hold_mm=None if zmin_hold is None else round(1000*zmin_hold, 1),
               slip_hold_mm=None if slip_hold is None else round(1000*slip_hold, 2), extrusion_mm=None if extr is None else round(1000*extr, 2),
               pen_max_mm=round(1000*max(pens_hold), 2) if pens_hold else None, pen_p95_mm=round(1000*float(np.percentile(pens_hold, 95)), 2) if pens_hold else None,
               strain_max=round(strain_max, 4), pads_met_end=met > 0, fn_squeeze=fn_sq, n_ref=None if ref_set is None else len(ref_set),
               wall_s=round(wall, 1), wall_per_sim_s=round(wall/max(T_end, 1e-9), 2), trace=trace)
    out["holds"], out["fail"] = verdict(out)
    if record: out["X_end"] = X.round(4).tolist()
    return out


def state_hash(m, d):
    import hashlib
    return hashlib.sha256(np.concatenate([d.qpos, d.qvel]).tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ battery
OPTIONS = {"o1": dict(cone="pyramidal"), "o2": dict(cone="elliptic"), "o3": dict(cone="pyramidal")}


def _fn(option, grasp, seed, density, dt):
    return os.path.join(RES, option, f"{grasp}_s{seed}_rho{density:.2f}_dt{dt}.json")


def _job(a):
    option, grasp, seed, density, dt = a; fn = _fn(*a)
    if os.path.exists(fn): return json.load(open(fn))
    try: r = probe(grasp, seed, density, dt, cone=OPTIONS[option]["cone"])
    except Exception:
        import traceback; r = dict(grasp=grasp, seed=seed, density=density, dt=dt, error=traceback.format_exc(), holds=False, fail=["error"])
    r["option"] = option
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
    print(option, grasp, seed, density, dt, "HOLDS" if r.get("holds") else r.get("fail"), r.get("wall_s"), flush=True); return r


def _explore_job(a):
    """EXPLORATORY (post hoc, after all three batteries; not part of the pre-registered verdict): the hook at the garment's
    mid-line (fold_x 0.15 m: a balanced drape), every other draw as the battery's."""
    cone, grasp, seed, density, dt = a; fn = os.path.join(RES, "explore_midhook", f"{cone}_{grasp}_s{seed}_rho{density:.2f}_dt{dt}.json")
    if os.path.exists(fn): return json.load(open(fn))
    r = probe(grasp, seed, density, dt, cone=cone, override=dict(fold_x=0.15)); r["exploratory"] = "fold_x 0.15 (mid-line)"
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
    print(cone, grasp, seed, density, dt, "HOLDS" if r["holds"] else r["fail"], flush=True); return r


def battery_jobs(option):
    # 0.5 ms first (longest) so the pool tail is short
    return [(option, gr, s, rho, dt) for dt in sorted(DTS) for gr in GRASPS for rho in DENSITIES for s in SEEDS]


def pool_map(fn, jobs, workers=4):
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool: return list(pool.imap_unordered(fn, jobs))


def grasp_passes(rows):
    """PREREG: a grasp passes iff it holds 8/8 at every dt of the battery (one row per dt)."""
    return sorted(x["dt"] for x in rows) == sorted(DTS) and all(x["holds"] == x["n"] == len(SEEDS)*len(DENSITIES) for x in rows)


def drop(seed, density, dt, T=1.5, integrator=None):
    """Stability check (option 3; also run on 3.2.7 for reference): the towel, tilted and yawed by the seed, dropped from 0.12 m
    onto the table (cloth-only twins, default softness). Stable = no blow-up; reports peak and final edge strain, the deepest
    cloth mid-surface penetration into the table twin, and wall s per simulated s."""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, laundry_world as L
    rng = np.random.default_rng(1000 + seed); TOP = P["top"]; cx, cy = P["center"]
    g = dict(L.GARMENT, **dict(CA.GARMENT_S2, spacing=0.02, areal_density=density)); c = C2.cloth_contact("default"); r = g["radius"]
    integrator = integrator or ("discrete" if NEW_MJ else "implicitfast")
    gx, notes = garment_xml_for_version("cloth", g, (cx + rng.uniform(-0.03, 0.03), cy, TOP + 0.12), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), np.pi/2 + rng.uniform(-0.5, 0.5)), c)
    half = (0.30, 0.40, 0.02)
    world = ('<geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1"/>'
             f'<body name="tbl"><geom name="table_top" type="box" pos="{cx} {cy} {TOP - 0.02}" size="{half[0]} {half[1]} 0.02" contype="0" conaffinity="1"/></body>'
             + C2.floor_twin_xml(c, "default") + C2.box_twin_xml("table_cloth", (cx, cy), half, TOP, c, "default") + gx)
    xml = (f'<mujoco><compiler angle="radian"/>{EXT_FOR_VERSION}<option timestep="{dt}" integrator="{integrator}" gravity="0 0 -9.81"/>'
           f'<worldbody>{world}</worldbody></mujoco>')
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS
    m.opt.noslip_iterations = 0 if integrator == "discrete" else 10
    if not NEW_MJ: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); e0 = L._edge_lengths(m, d, 0); tw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_cloth")
    n = int(round(T/dt)); every = max(1, int(round(0.01/dt))); bad = None; smax = 0.0; pen = 0.0; t0 = time.time()
    for k in range(n):
        mujoco.mj_step(m, d)
        if (k + 1) % every: continue
        if L.blew_up(m, d, k + 1): bad = round((k + 1)*dt, 4); break
        smax = max(smax, float(np.max(np.abs(L._edge_lengths(m, d, 0)/e0 - 1))))
        _, tc = L._flex_hand_contacts(m, d, 0, set(), other={tw})
        pen = max([pen] + [-c_[3] - r for c_ in tc])
    wall = time.time() - t0
    va = int(m.flex_vertadr[0]); X = d.flexvert_xpos[va:va + int(m.flex_vertnum[0])]
    return dict(seed=seed, density=density, dt=dt, mujoco=MJV, integrator=integrator, notes=notes, stable=bad is None, blowup_t=bad,
                strain_peak=round(smax, 4), strain_final=None if bad else round(float(np.max(np.abs(L._edge_lengths(m, d, 0)/e0 - 1))), 4),
                pen_table_max_mm=round(1000*pen, 2), zmin_end_mm=None if bad else round(1000*float(X[:, 2].min() - TOP), 2),
                vmax_end=None if bad else round(float(np.max(np.abs(d.qvel))), 4), wall_per_sim_s=round(wall/T, 2))


def _drop_job(a):
    seed, rho, dt = a; tag = "o3" if NEW_MJ else "o1"; fn = os.path.join(RES, "drops", f"{tag}_s{seed}_rho{rho:.2f}_dt{dt}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: r = drop(seed, rho, dt)
    except Exception:
        import traceback; r = dict(seed=seed, density=rho, dt=dt, error=traceback.format_exc(), stable=False)
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float); print(fn, r.get("stable"), flush=True); return r


def summarize(option):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, option, "*.json")))]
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
            rows.append(dict(option=option, grasp=gr, dt=dt, n=nn, holds=k, wilson=wilson(k, nn),
                             contact_kept=sum(bool(r.get("held_contact")) for r in S), clear=sum(bool(r.get("clear")) for r in S),
                             slip_hold_mm=rng("slip_hold_mm"), extrusion_mm=rng("extrusion_mm"), pen_p95_mm=rng("pen_p95_mm"),
                             pen_max_mm=rng("pen_max_mm"), strain_max=rng("strain_max"), pads_met=sum(bool(r.get("pads_met_end")) for r in S),
                             wall_per_sim_s=round(float(np.mean(vals("wall_per_sim_s"))), 1) if vals("wall_per_sim_s") else None, fails=fails))
    passes = {gr: grasp_passes([x for x in rows if x["grasp"] == gr]) for gr in GRASPS}
    return dict(option=option, rows=rows, grasp_passes=passes, option_passes=any(passes.values()), n_runs=len(R))


def table_md(S):
    L_ = [f"### {S['option']} ({S['n_runs']} runs)", "",
          "| grasp | dt | holds | Wilson 95% | contact kept | clear | slip hold mm | extrusion mm | pen p95 mm | pen max mm | edge strain max | pads met | wall s / sim s | failures |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['grasp']} | {x['dt']*1000:g} ms | {x['holds']}/{x['n']} | {x['wilson']} | {x['contact_kept']} | {x['clear']} | {x['slip_hold_mm']} | "
                  f"{x['extrusion_mm']} | {x['pen_p95_mm']} | {x['pen_max_mm']} | {x['strain_max']} | {x['pads_met']} | {x['wall_per_sim_s']} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(x['fails'].items()))} |")
    L_ += ["", f"grasp passes (8/8 at both dt): {S['grasp_passes']}; option passes robustly: {S['option_passes']}", ""]
    return "\n".join(L_)


def main(a):
    if a[0] == "one":
        gr, s, rho, dt = a[1], int(a[2]), float(a[3]), float(a[4]); cone = a[5] if len(a) > 5 else "pyramidal"; tag = a[6] if len(a) > 6 else "smoke"
        r = probe(gr, s, rho, dt, cone=cone, verbose=True); r["mujoco"] = MJV
        os.makedirs(os.path.join(RES, tag), exist_ok=True)
        json.dump(r, open(os.path.join(RES, tag, f"{gr}_s{s}_rho{rho:.2f}_dt{dt}_{cone}.json"), "w"), indent=1, default=float)
        print({k: v for k, v in r.items() if k != "trace"})
    elif a[0] == "battery":
        opt = a[1]; w = int(a[2]) if len(a) > 2 else 4
        pool_map(_job, battery_jobs(opt), w); S = summarize(opt); print(table_md(S))
        json.dump(S, open(os.path.join(RES, f"summary_{opt}.json"), "w"), indent=1, default=float)
    elif a[0] == "explore":
        w = int(a[1]) if len(a) > 1 else 4
        pool_map(_explore_job, [(cone, "hook", s, rho, dt) for dt in sorted(DTS) for cone in ("pyramidal", "elliptic") for rho in DENSITIES for s in SEEDS], w)
    elif a[0] == "drops":
        w = int(a[1]) if len(a) > 1 else 4
        R = pool_map(_drop_job, [(s, rho, dt) for dt in sorted(DTS) for rho in DENSITIES for s in (0, 1, 2)], w)
        for r in sorted(R, key=lambda r: (r["dt"], r["density"], r["seed"])): print({k: v for k, v in r.items() if k != "notes"})
    elif a[0] == "summary":
        md = []
        for opt in OPTIONS:
            if glob.glob(os.path.join(RES, opt, "*.json")):
                S = summarize(opt); md.append(table_md(S)); json.dump(S, open(os.path.join(RES, f"summary_{opt}.json"), "w"), indent=1, default=float)
        open(os.path.join(RES, "summary.md"), "w").write("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
