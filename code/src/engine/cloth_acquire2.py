"""S2 v2 CLOTH ACQUISITION (laundry program, docs/LAUNDRY_SPEC.md stage S2, table height; 2026-10-27).

v1 (engine/cloth_acquire.py, frozen) failed 0/10 dev and 0/20 sealed at both dt: arm-only reach found no reachable two-wall
fold, and captured folds slipped out during the lift (1-2 mesh cells above the pad line, against ~35 mm in the pre-formed
fold that holds). This module adds two things and imports everything else (v1's detector, heightfield, crumple generator,
variant resolver; laundry_world's plant and garment; wholebody's S1 solver and its execution machinery).

STEP A: cloth contact softness, per material. MuJoCo resolves a contact's parameters from its two sides: the higher
`priority` side's solref / solimp / friction / condim win; equal priorities mix solref and solimp by solmix and take the max
friction. A flex (the garment) has its own priority and solimp. So the cloth (priority 2) imposes its own solimp on every
robot geom (priority 0 or 1), and a surface whose geom has priority 3 imposes its own solimp on the cloth. The floor is
shared with the robot's feet (priority 1, friction 0.6), so giving the floor itself priority 3 would change the feet's
contact; instead each surface the cloth may touch gets a coincident cloth-only TWIN geom (priority 3, the cloth's own
condim / friction / solref, the surface solimp), and the original surface is masked from the cloth by contype bits:
  robot geoms ct 1 ca 1 (stock, untouched)   floor and table ct 0 ca 1 (still collide with every robot geom)
  cloth flex  ct 2 ca 3                       twins ct 2 ca 2 (collide with the cloth only)
Every robot contact (feet on the floor, hand on the table) is therefore generated exactly as before (a unit test checks the
standing plant bit for bit), and the realised parameters of every contact are read back from MjData.contact (audit).
Softness settings (cloth-on-robot solimp / cloth-on-surface solimp):
  default : (0.9, 0.95) / (0.9, 0.95)    MuJoCo's default; the laundry world and v1
  mixed   : (0.99, 0.999) / (0.9, 0.95)  the stiff contract on skin, the default on surfaces
  stiff   : (0.99, 0.999) / (0.99, 0.999) the contract everywhere (feasibility's 14/14 holds)
Battery (pre-registered in results/cloth_acquire2/PREREG.md): cloth-only drops onto the table, the floor and a robot-
parameter limb (cloth contact as on the robot), both dt, blow-ups detected by the simulation clock; the H2 pre-formed-fold
hold (laundry_world.pinch_rollout, unchanged, with the twins injected) at both dt.

STEP B: see the second half of this file (strategy, executor, protocol).

usage (PYTHONPATH=src .venv/bin/python src/engine/cloth_acquire2.py ...): see main() at the end."""
import sys, os, json, time, hashlib, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_acquire2")

# ------------------------------------------------------------------------------------------------ Step A: softness
SOLIMP_DEFAULT = (0.9, 0.95, 0.001, 0.5, 2.0)
SOLIMP_STIFF = (0.99, 0.999, 0.001, 0.5, 2.0)
SOFTNESS = {"default": dict(robot=SOLIMP_DEFAULT, surface=SOLIMP_DEFAULT),
            "mixed": dict(robot=SOLIMP_STIFF, surface=SOLIMP_DEFAULT),
            "stiff": dict(robot=SOLIMP_STIFF, surface=SOLIMP_STIFF)}
CT_CLOTH, CA_CLOTH, CT_TWIN, CA_TWIN = 2, 3, 2, 2
TWIN_PRIORITY = 3
FLOOR_TWIN = "floor_cloth"


def cloth_contact(softness, base=None):
    """The garment's own <contact> parameters under a softness setting: base (condim 3, mu, solref, priority 2: v1's
    CONTACT_S2 or a randomized copy of it) with the cloth-on-robot solimp. The flex carries this solimp; every robot geom
    (priority 0 / 1) takes it."""
    from engine import cloth_acquire as CA
    c = dict(CA.CONTACT_S2 if base is None else base); c["solimp"] = tuple(SOFTNESS[softness]["robot"]); return c


def masked_garment_xml(name, g, pos, euler, c, rgba=(0.3, 0.5, 0.85, 1)):
    """laundry_world.garment_xml with the cloth collision bits (ct 2, ca 3) inserted into its <contact> element."""
    from engine import laundry_world as L
    x = L.garment_xml(name, g, pos=pos, euler=euler, contact=c, rgba=rgba)
    assert x.count("<contact condim=") == 1
    return x.replace("<contact condim=", f'<contact contype="{CT_CLOTH}" conaffinity="{CA_CLOTH}" condim=')


def _fmt(v): return " ".join(f"{float(x):.6g}" for x in v)


def twin_geom_xml(name, gtype, pos, size, c, softness):
    """A cloth-only twin of a static surface: same shape and place, priority 3, the cloth's condim / friction / solref and the
    surface solimp of the softness setting; ct 2 ca 2 (touches the cloth only). In its own jointless body (appended after the
    robot, so the plant transplant is unaffected)."""
    si = SOFTNESS[softness]["surface"]
    return (f'<body name="{name}_body" pos="0 0 0"><geom name="{name}" type="{gtype}" pos="{_fmt(pos)}" size="{_fmt(size)}" mass="0" '
            f'contype="{CT_TWIN}" conaffinity="{CA_TWIN}" priority="{TWIN_PRIORITY}" condim="{int(c["condim"])}" friction="{_fmt(c["friction"])}" '
            f'solref="{_fmt(c["solref"])}" solimp="{_fmt(si)}" rgba="0 0 0 0"/></body>')


def floor_twin_xml(c, softness):
    return twin_geom_xml(FLOOR_TWIN, "plane", (0, 0, 0), (0, 0, 0.05), c, softness)


def box_twin_xml(name, center, half, top, c, softness):
    """Twin of a box table whose top is at `top` (center xy, half extents incl. half thickness)."""
    return twin_geom_xml(name, "box", (center[0], center[1], top - half[2]), half, c, softness)


def mask_surfaces(m, names):
    """The original surfaces stop touching the cloth: contype 0 (conaffinity 1 keeps every robot contact). Returns ids."""
    ids = []
    for n in names:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n); assert g >= 0, n
        m.geom_contype[g] = 0; m.geom_conaffinity[g] = 1; ids.append(g)
    return ids


class ContactAudit:
    """Realised per-contact parameters, read from MjData.contact (what the solver actually used), grouped by category:
    cloth-hand, cloth-robot (other robot geoms), cloth-<twin>, cloth-<masked surface> (must stay empty), robot-<twin> (must
    stay empty), robot-floor, hand-table. Each category keeps the set of distinct (dim, friction0, solref, solimp0..1)
    values, a count, and the deepest penetration."""
    def __init__(self, m, robot_geoms=(), hand_geoms=(), named=None):
        self.robot = set(int(g) for g in robot_geoms); self.hand = set(int(g) for g in hand_geoms)
        self.named = {}
        for cat, nm in (named or {}).items():
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            if g >= 0: self.named[g] = cat
        self.cats = {}

    def _cat(self, c):
        fl = c.flex; g1, g2 = int(c.geom[0]), int(c.geom[1])
        if fl[0] >= 0 and fl[1] >= 0: return "cloth-cloth"
        if fl[0] >= 0 or fl[1] >= 0:
            g = g2 if fl[0] >= 0 else g1
            if g in self.hand: return "cloth-hand"
            if g in self.robot: return "cloth-robot"
            return "cloth-" + self.named.get(g, f"geom{g}")
        a, b = (g1, g2)
        if a in self.robot and b in self.robot: return "robot-robot"
        for x, y in ((a, b), (b, a)):
            if x in self.robot and y not in self.robot:
                pre = "hand" if x in self.hand else "robot"
                return f"{pre}-" + self.named.get(y, f"geom{y}")
        return f"{self.named.get(a, a)}-{self.named.get(b, b)}"

    def update(self, m, d):
        for i in range(d.ncon):
            c = d.contact[i]; k = self._cat(c)
            if k == "robot-robot": continue
            key = (int(c.dim), round(float(c.friction[0]), 4), round(float(c.solref[0]), 5), round(float(c.solref[1]), 3),
                   round(float(c.solimp[0]), 4), round(float(c.solimp[1]), 4))
            e = self.cats.setdefault(k, dict(n=0, params=set(), min_dist=0.0))
            e["n"] += 1; e["params"].add(key); e["min_dist"] = min(e["min_dist"], float(c.dist))

    def summary(self):
        return {k: dict(n=v["n"], min_dist_mm=round(1000*v["min_dist"], 3),
                        params=[dict(dim=p[0], mu=p[1], solref=[p[2], p[3]], solimp=[p[4], p[5]]) for p in sorted(v["params"])])
                for k, v in sorted(self.cats.items())}


# ---- drop battery (cloth only): table, floor, robot-parameter limb
DROP_A = dict(T=2.0, h=(0.25, 0.60), tilt=1.2, v_amp=1.0, limb=dict(x=-0.60, y=0.0, z=0.85, r=0.035, half=0.20),
              limb_h=(0.10, 0.30), n_seeds=6, n_nominal=3, draw_seed=20261028)
ROBOT_GEOM = dict(priority=0, solref=(0.02, 1.0), solimp=SOLIMP_DEFAULT, friction=(1.0, 0.005, 0.0001), condim=3)   # every non-foot robot geom (probed)


def drop_variant(seed):
    """Seeds 0..n_nominal-1: the v1 towel. Later seeds: one draw from the sealed adversarial ranges (size, density, bending,
    friction, solref, radius; not doubled), fixed by DROP_A['draw_seed']."""
    if seed < DROP_A["n_nominal"]: return {}
    rng = np.random.default_rng([DROP_A["draw_seed"], int(seed)])
    return dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), friction=round(float(rng.uniform(0.6, 1.0)), 3),
                solref=round(float(rng.uniform(0.8, 1.25)), 3), radius=round(float(rng.uniform(0.75, 1.25)), 3))


def drop_scene_xml(softness, target, seed, dt):
    """Cloth-only scene: robot-like floor (masked from the cloth) + its twin, the S2 table (v1's table geometry and contact,
    masked) + its twin, a horizontal limb capsule with the robot's geom contact (ct 1 ca 1: the cloth's own parameters apply,
    as on the robot), and one garment dropped onto `target` (table | floor | limb) with a seeded pose and velocity field."""
    from engine import cloth_acquire as CA, laundry_world as L
    v = drop_variant(seed); g, cbase, _ = CA.resolve_variant(v); c = cloth_contact(softness, cbase)
    rng = np.random.default_rng([DROP_A["draw_seed"], int(seed), {"table": 1, "floor": 2, "limb": 3}[target]])
    if target == "table": xy = (CA.TABLE["center"][0] + 0.10, CA.TABLE["center"][1]); z0 = CA.TABLE["top"] + rng.uniform(*DROP_A["h"])
    elif target == "floor": xy = (-0.6, -0.8); z0 = rng.uniform(*DROP_A["h"])
    else: Lb = DROP_A["limb"]; xy = (Lb["x"], Lb["y"]); z0 = Lb["z"] + rng.uniform(*DROP_A["limb_h"])
    eul = (float(rng.uniform(-DROP_A["tilt"], DROP_A["tilt"])), float(rng.uniform(-DROP_A["tilt"], DROP_A["tilt"])), float(rng.uniform(-np.pi, np.pi)))
    vel = dict(k=rng.uniform(2.0, 8.0, size=(3, 2)).tolist(), ph=rng.uniform(0, 2*np.pi, size=(3, 2)).tolist(), amp=DROP_A["v_amp"])
    T = CA.TABLE; half = (T["half"][0], T["half"][1], 0.02); Lb = DROP_A["limb"]; rg = ROBOT_GEOM
    limb = (f'<body name="limb_body" pos="{Lb["x"]} {Lb["y"]} {Lb["z"]}"><geom name="limb" type="capsule" fromto="0 {-Lb["half"]} 0 0 {Lb["half"]} 0" size="{Lb["r"]}" '
            f'mass="0" contype="1" conaffinity="1" priority="{rg["priority"]}" condim="{rg["condim"]}" friction="{_fmt(rg["friction"])}" '
            f'solref="{_fmt(rg["solref"])}" solimp="{_fmt(rg["solimp"])}"/></body>')
    world = ('<geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1"/>'
             + CA.table_xml().replace('name="table_top"', 'name="table_top" contype="0" conaffinity="1"')
             + floor_twin_xml(c, softness) + box_twin_xml("table_cloth", T["center"], half, T["top"], c, softness) + limb
             + masked_garment_xml("cloth", g, (xy[0], xy[1], z0), eul, c))
    xml = f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="{dt}" integrator="implicitfast"/><worldbody>{world}</worldbody></mujoco>'
    return xml, dict(variant=v, garment={k: g[k] for k in ("L", "W", "areal_density", "radius", "bend_B")}, contact=c, pos=(xy[0], xy[1], z0), euler=eul, vel=vel)


def drop_trial(softness, target, seed, dt, T=None):
    """One drop; returns flat numbers: stable (no blow-up by the simulation clock), when it blew up, realised parameters per
    contact category, deepest penetration per category, max edge strain, final max vertex speed, how much cloth lies below
    its support (fell through)."""
    from engine import laundry_world as L
    T = T or DROP_A["T"]; xml, meta = drop_scene_xml(softness, target, seed, dt)
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    L.init_garment_velocities(m, d, dict(garments=[dict(name="cloth", vel=meta["vel"])]))
    aud = ContactAudit(m, robot_geoms=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "limb")],
                       named=dict(floor="floor", table="table_top", floor_twin=FLOOR_TWIN, table_twin="table_cloth"))
    n = int(round(T/dt)); e0 = L._edge_lengths(m, d, 0); strain = 0.0; t_strain = None; bad_t = None; t0 = time.time(); every = max(1, int(round(0.005/dt)))
    for s in range(n):
        mujoco.mj_step(m, d)
        if s % every == every - 1:
            if L.blew_up(m, d, s + 1): bad_t = round((s + 1)*dt, 4); break
            aud.update(m, d); sn = float(np.max(np.abs(L._edge_lengths(m, d, 0)/e0 - 1)))
            if sn > strain: strain = sn; t_strain = round((s + 1)*dt, 3)
    X = d.flexvert_xpos[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]; r = float(m.flex_radius[0])
    below = int(np.sum(X[:, 2] < -0.002)) if bad_t is None else -1
    out = dict(softness=softness, target=target, seed=seed, dt=dt, stable=bad_t is None, blowup_t=bad_t, T=T,
               max_edge_strain=round(strain, 4), t_max_strain=t_strain, vmax_end=None if bad_t else round(float(np.abs(d.qvel).max()), 4),
               verts_below_floor=below, z_min_mm=None if bad_t else round(1000*float(X[:, 2].min()), 2),
               wall_s=round(time.time() - t0, 1), audit=aud.summary(), meta=meta)
    if bad_t is None:     # end state: residual stretch, cloth inside the limb, cloth sunk into the table top
        from engine import cloth_acquire as CA
        Lb = DROP_A["limb"]; T_ = CA.TABLE; lo_t = np.array(T_["center"]) - T_["half"]; hi_t = np.array(T_["center"]) + T_["half"]
        dl = np.hypot(X[:, 0] - Lb["x"], X[:, 2] - Lb["z"]); on_bar = np.abs(X[:, 1] - Lb["y"]) <= Lb["half"]
        in_tbl = np.all((X[:, :2] >= lo_t) & (X[:, :2] <= hi_t), axis=1)
        out.update(final_edge_strain=round(float(np.max(np.abs(L._edge_lengths(m, d, 0)/e0 - 1))), 4),
                   verts_inside_limb=int(np.sum(on_bar & (dl < Lb["r"]))), verts_sunk_table=int(np.sum(in_tbl & (X[:, 2] < T_["top"] - 0.001) & (X[:, 2] > T_["top"] - 0.04))))
    return out


def world_drop_A3(softness, seed, dt, T=1.5, condim=None):
    """A3: laundry_world's full world (build_world: garments, furniture, machines, basket), dropped for T s, CG 300, under
    `default` (the world's own contact) or `stiff` (garment solimp 0.99/0.999, priority 2: it wins every world contact).
    Own loop (laundry_world.world_drop appends to a laundry results file). Blow-ups by the clock every 5 ms."""
    from engine import laundry_world as L
    assert softness in ("default", "stiff")
    con = dict(solimp=tuple(SOFTNESS[softness]["robot"]))
    if condim is not None: con["condim"] = int(condim)
    m, info = L.build_world(seed, contact=con, selfcollide="none"); W_ = info["spec"]
    m.opt.timestep = dt; m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS
    d = mujoco.MjData(m); L.init_garment_velocities(m, d, W_); LC = L.LatchController(m)
    aud = ContactAudit(m); e0 = {g["name"]: L._edge_lengths(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, g["name"])) for g in W_["garments"]}
    n = int(round(T/dt)); every = max(1, int(round(0.005/dt))); bad_t = None; strain = 0.0; t0 = time.time()
    for s in range(n):
        mujoco.mj_step(m, d); LC.step(m, d)
        if s % every == every - 1:
            if L.blew_up(m, d, s + 1): bad_t = round((s + 1)*dt, 4); break
            aud.update(m, d)
            for g in W_["garments"]:
                f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, g["name"]); strain = max(strain, float(np.max(np.abs(L._edge_lengths(m, d, f)/e0[g["name"]] - 1))))
    return dict(softness=softness, seed=seed, dt=dt, T=T, condim=int(m.flex_condim[0]), stable=bad_t is None, blowup_t=bad_t, n_garments=len(W_["garments"]),
                nflexvert=int(m.nflexvert), max_edge_strain=round(strain, 4), wall_s=round(time.time() - t0, 1),
                wall_per_sim_s=round((time.time() - t0)/((s + 1)*dt), 1), audit=aud.summary())


# ---- H2 pre-formed-fold hold under a softness setting (laundry_world.pinch_rollout, unchanged; twins injected)
H2_TABLE = dict(center=(0.45, -0.15), half=(0.20, 0.30, 0.02))


def h2_hold(dt, softness, seed=None, tag=None, out_dir=None, cone=None):
    """laundry_world.pinch_rollout(prefold h 4 cm, CG, condim 3) with the softness setting: the garment's solimp = the
    cloth-on-robot value; the H2 table and the floor get cloth-only twins (surface solimp) and are masked from the cloth.
    Injection: laundry_world.transplant and laundry_world.blew_up are wrapped for the duration of the call (the wrapper on
    blew_up audits the realised contact parameters every time the rollout checks stability). Nothing is edited."""
    from engine import laundry_world as L, precision_pinch as PP
    c = dict(L.CLOTH_CONTACT, condim=3, solimp=tuple(SOFTNESS[softness]["robot"]))
    orig_t, orig_b = L.transplant, L.blew_up; box = {}
    def tr(S, world_xml, top_xml="", solver=None):
        assert world_xml.count("<contact condim=") == 1
        wx = world_xml.replace("<contact condim=", f'<contact contype="{CT_CLOTH}" conaffinity="{CA_CLOTH}" condim=')
        wx += floor_twin_xml(c, softness) + box_twin_xml("table_cloth", H2_TABLE["center"], H2_TABLE["half"], PP.TOP, c, softness)
        mc, Sc, rep = orig_t(S, wx, top_xml, solver)
        mask_surfaces(mc, ["floor", "table_top"])
        if cone is not None: mc.opt.cone = {"pyramidal": 0, "elliptic": 1}[cone]
        hb = {b for b in range(mc.nbody) if (mujoco.mj_id2name(mc, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand")
              or mujoco.mj_id2name(mc, mujoco.mjtObj.mjOBJ_BODY, b) == "right_wrist_yaw_link"}
        box["aud"] = ContactAudit(mc, robot_geoms=Sc["robot_geoms"], hand_geoms=[g for g in Sc["robot_geoms"] if int(mc.geom_bodyid[g]) in hb],
                                  named=dict(floor="floor", table="table_top", floor_twin=FLOOR_TWIN, table_twin="table_cloth"))
        return mc, Sc, rep
    def bu(m, d, steps_done, t0=0.0):
        if "aud" in box: box["aud"].update(m, d)
        return orig_b(m, d, steps_done, t0)
    L.transplant, L.blew_up = tr, bu
    try:
        r = L.pinch_rollout(dt, contact=c, solver="CG", prefold={"h": 0.04}, seed=seed, tag="", verbose=False)
    finally:
        L.transplant, L.blew_up = orig_t, orig_b
    sn = r["snaps"]; aud = box["aud"].summary() if "aud" in box else {}
    out = dict(softness=softness, dt=dt, seed=seed, cone=cone or "pyramidal", held=bool(r["held"]), nan=bool(r["nan"]), slip_mean_mm=r["slip_mean_mm"], slip_max_mm=r["slip_max_mm"],
               pen_hand_min_mm=r["pen_hand_min_mm"], pen_table_min_mm=r["pen_table_min_mm"], max_hand_contacts=r["max_hand_contacts"],
               fn_closed=sn.get("closed", {}).get("fn_hand"), fn_lift_end=sn.get("lift_end", {}).get("fn_hand"), fn_hold_end=sn.get("hold_end", {}).get("fn_hand"),
               n_hand_hold_end=sn.get("hold_end", {}).get("n_hand"), zmax_hold_end_mm=sn.get("hold_end", {}).get("zmax_mm"),
               balanced=bool(r["balanced"]), upright_min=r["upright_min"], wall_s=r["wall_s"], audit=aud, transplant_ok=r["transplant"]["ok"])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(out, trace=r["trace"], snaps=sn), open(os.path.join(out_dir, f"{tag or f'H2_{softness}_dt{dt}_s{seed}'}.json"), "w"), indent=1, default=float)
    return out


def _world_job(a):
    softness, seed, dt = a[:3]; c3 = len(a) > 3 and a[3]
    fn = os.path.join(RES, "stepA", "world_c3" if c3 else "world", f"{softness}_s{seed}_dt{dt}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: r = world_drop_A3(softness, seed, dt, T=1.0, condim=3) if c3 else world_drop_A3(softness, seed, dt)
    except Exception:
        import traceback; r = dict(softness=softness, seed=seed, dt=dt, stable=None, error=traceback.format_exc())
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float); return r


DROP_DIR = "drops_v2"


def h2_full_lift(dt, softness, lift=0.35, seed=None, out_dir=None, cone=None):
    """Diagnostic positive control: H2 (pre-formed 4 cm fold) with the lift raised from 10 cm to `lift` so that the whole
    garment leaves the table and hangs from the pinch (H2 itself never bears the full garment). laundry_world.PINCH['lift']
    is set for the duration of the call; HELD as laundry_world defines it (zmax >= 0.8 lift)."""
    from engine import laundry_world as L
    old = L.PINCH["lift"]; L.PINCH["lift"] = lift
    try: r = h2_hold(dt, softness, seed, tag=f"H2L{int(round(100*lift))}_{softness}_dt{dt}_s{seed}" + (f"_{cone}" if cone else ""), out_dir=out_dir, cone=cone)
    finally: L.PINCH["lift"] = old
    return r


PROBE = dict(center=(0.45, -0.10), pad_half=(0.006, 0.009, 0.009), squeeze=20.0, lift=0.35, T_close=0.7, T_sq=0.3, T_hold=3.0, fold_h=0.04)


def pad_probe(softness="mixed", pads="box", spacing=0.02, T_lift=1.5, dt=0.001, squeeze=None, lift=None, verbose=False, cone="pyramidal"):
    """Diagnostic (no robot). Can a two-pad pinch hold a FULLY LIFTED garment in this simulator? A towel lies flat on a table
    (twins as in Step A); 50 ms after the start it is re-posed into H2's pre-formed 4 cm fold (laundry_world.fin_positions);
    two pads (box 12 x 18 x 18 mm, or capsules r 9 mm: rounded like fingertips; 0.5 kg each, damped so they close at about
    0.2 m/s and cannot tunnel through the 6 mm cloth) on slide joints straddle it 1 mm above the
    flat cloth, close under a force limit `squeeze` N (position servos aimed past the centre), then a wrist slide lifts them
    by `lift` over T_lift (min-jerk) and holds 3 s. Pads carry the robot's geom contact (priority 0), so the cloth's own
    parameters apply to them as to the Dex3. Returns held, the time of loss, slip of the pinched vertices, squeeze."""
    from engine import cloth_acquire as CA, laundry_world as L
    P = dict(PROBE); squeeze = P["squeeze"] if squeeze is None else squeeze; lift = P["lift"] if lift is None else lift
    g = dict(L.GARMENT, **CA.GARMENT_S2, spacing=spacing); c = cloth_contact(softness); TOP = 0.64; r = g["radius"]
    cx, cy = P["center"]; hx, hy, hz = P["pad_half"]
    pg = (f'type="box" size="{hx} {hy} {hz}"' if pads == "box" else f'type="capsule" size="{hy}" fromto="0 {-hy} 0 0 {hy} 0"')
    rg = ROBOT_GEOM; pc = f'contype="1" conaffinity="1" priority="0" condim="3" friction="{_fmt(rg["friction"])}" solref="{_fmt(rg["solref"])}" solimp="{_fmt(rg["solimp"])}"'
    gx = masked_garment_xml("cloth", g, (cx, cy, TOP + r + 0.0005), (0, 0, np.pi/2), c)
    half = (0.30, 0.40, 0.02)
    world = ('<geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1"/>'
             f'<body name="tbl"><geom name="table_top" type="box" pos="{cx} {cy} {TOP - 0.02}" size="{half[0]} {half[1]} 0.02" contype="0" conaffinity="1"/></body>'
             + floor_twin_xml(c, softness) + box_twin_xml("table_cloth", (cx, cy), half, TOP, c, softness)
             + f'<body name="wrist" pos="0 0 0"><joint name="lift" type="slide" axis="0 0 1" damping="5"/><geom type="sphere" size="0.01" pos="{cx} {cy} 0.9" mass="1" contype="0" conaffinity="0"/>'
             f'<body name="padA" pos="0 0 0"><joint name="pa" type="slide" axis="1 0 0" damping="2"/><geom name="padA" {pg} mass="0.5" {pc}/></body>'
             f'<body name="padB" pos="0 0 0"><joint name="pb" type="slide" axis="1 0 0" damping="2"/><geom name="padB" {pg} mass="0.5" {pc}/></body></body>' + gx)
    act = ('<actuator><position name="a_lift" joint="lift" kp="20000" kv="400"/>'
           f'<position name="a_pa" joint="pa" kp="3000" kv="100" forcerange="{-squeeze} {squeeze}" forcelimited="true"/>'
           f'<position name="a_pb" joint="pb" kp="3000" kv="100" forcerange="{-squeeze} {squeeze}" forcelimited="true"/></actuator>')
    xml = f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81"/><worldbody>{world}</worldbody>{act}</mujoco>'
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; m.opt.noslip_iterations = 10
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    m.opt.cone = {"pyramidal": 0, "elliptic": 1}[cone]
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); vadr = int(m.flex_vertadr[0]); nv_ = int(m.flex_vertnum[0])
    X0 = d.flexvert_xpos[vadr:vadr + nv_].copy(); rows = np.unique(np.round(X0[:, 0], 4))
    x_c = float(rows[np.argmin(np.abs(rows - (rows.min() + P["fold_h"] + 0.02)))])
    Xf, Hf = L.fin_positions(X0, x_c=x_c, h=P["fold_h"], spacing=spacing, r=r); _set_vertices_q(m, d, vadr, nv_, Xf)
    jl, ja, jb = (int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ("lift", "pa", "pb"))
    # pads: geoms at the body origin; place bodies so the pads straddle the fold, bottoms 1 mm above the flat cloth
    pad_r = hx if pads == "box" else hy; z_pad = TOP + 2*r + 0.001 + (hz if pads == "box" else hy)
    gapx = 0.5*0.012 + 0.002 + pad_r        # fold legs' bottoms are 2 layers (12 mm) apart at the base
    bA = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "padA"); bB = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "padB")
    m.body_pos[bA] = [x_c - gapx - 0.010, cy, z_pad]; m.body_pos[bB] = [x_c + gapx + 0.010, cy, z_pad]
    mujoco.mj_forward(m, d)
    aL, aA, aB = 0, 1, 2; T1 = 0.1 + P["T_close"]; T2 = T1 + P["T_sq"]; T3 = T2 + T_lift; T4 = T3 + P["T_hold"]
    n = int(round(T4/dt)); fid = 0; padg = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "padA"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "padB")}
    out = dict(softness=softness, pads=pads, spacing=spacing, T_lift=T_lift, dt=dt, squeeze=squeeze, lift=lift, cone=cone, nvert=nv_, fold_H_mm=round(1000*Hf, 1))
    P_set = None; P0 = None; slip = 0.0; lost_t = None; fn_sq = None; bad = None; t0w = time.time(); trace = []
    for k in range(n):
        t = k*dt
        d.ctrl[aA] = 0.04 if t >= 0.1 else 0.0; d.ctrl[aB] = -0.04 if t >= 0.1 else 0.0     # aimed 4 cm past each other: force-limited squeeze
        x = float(np.clip((t - T2)/T_lift, 0, 1)); d.ctrl[aL] = lift*x**3*(10 - 15*x + 6*x*x)
        mujoco.mj_step(m, d)
        if k % 10: continue
        if L.blew_up(m, d, k + 1): bad = round(t, 4); break
        hc, _ = L._flex_hand_contacts(m, d, fid, padg); vin = sorted({v for c_ in hc for v in c_[1]}); fn = sum(c_[2] for c_ in hc)
        X = d.flexvert_xpos[vadr:vadr + nv_]; pm = 0.5*(d.xpos[bA] + d.xpos[bB])
        if fn_sq is None and t >= T2 - 0.01: fn_sq = round(fn, 2); out["n_vin_sq"] = len(vin)
        if P_set is None and t >= T3 and vin: P_set = vin; P0 = X[P_set] - pm
        if P_set and t >= T3: slip = max(slip, float(np.linalg.norm(X[P_set] - pm - P0, axis=1).mean()))
        if t >= T2 and not hc and lost_t is None: lost_t = round(t, 3)
        if k % 100 == 0:
            trace.append((round(t, 2), len(hc), round(fn, 2), len(vin), round(1000*float(X[:, 2].min() - TOP), 1), round(1000*float(d.qpos[jl]), 1)))
            if verbose: print(trace[-1], flush=True)
    X = d.flexvert_xpos[vadr:vadr + nv_]
    out.update(held=bool(bad is None and lost_t is None), lost_t=lost_t, lost_rise_mm=None if lost_t is None else round(1000*lift*max(0.0, min(1.0, (lost_t - T2)/T_lift)), 1),
               blowup_t=bad, fn_squeeze=fn_sq, slip_mean_mm=round(1000*slip, 2), zmin_end_mm=round(1000*float(X[:, 2].min() - TOP), 1),
               wall_s=round(time.time() - t0w, 1), trace=trace)
    return out


def _set_vertices_q(m, d, vadr, nvert, Xf):
    """Slide-joint displacements that put flex vertex i at Xf[i] (as laundry_world's prefold)."""
    X0 = d.flexvert_xpos[vadr:vadr + nvert].copy()
    for i in range(nvert):
        b = int(m.flex_vertbodyid[vadr + i]); j0 = int(m.body_jntadr[b]); nj = int(m.body_jntnum[b]); Rb = d.xmat[b].reshape(3, 3)
        A = np.stack([Rb @ m.jnt_axis[j0 + k] for k in range(nj)], 1); qv = np.linalg.lstsq(A, Xf[i] - X0[i], rcond=None)[0]
        for k in range(nj): d.qpos[int(m.jnt_qposadr[j0 + k])] += qv[k]
    mujoco.mj_forward(m, d)


def strip_test(solimp=SOLIMP_STIFF[:2], cone="pyramidal", squeeze=10.0, dt=0.001, spacing=0.02, noslip=10, mu=0.8, T=2.0, rows=11, cols=5, density=0.20):
    """Diagnostic (no robot): friction transmission. A vertical cloth strip (towel material, 8 x 20 cm at 2 cm spacing) is
    squeezed near its top edge between two flat box pads (6 x 1.2 x 2.4 cm, 0.5 kg each, force-limited position servos,
    robot geom contact so the cloth's own parameters apply), with gravity off for 0.5 s while they close; then gravity is
    switched on for T s. Reported: mean vertex drop (a strip that holds slides a little and stops; one that does not falls
    out), the squeeze, and the time series."""
    from engine import laundry_world as L
    g = dict(L.GARMENT, L=spacing*(cols - 1), W=spacing*(rows - 1), spacing=spacing, areal_density=density)
    c = dict(condim=3, friction=(mu, 0.003, 0.0001), solref=(0.004, 1.0), solimp=tuple(solimp) + (0.001, 0.5, 2.0), priority=2)
    ztop = 0.30; H_ = spacing*(rows - 1); gx = L.garment_xml("cloth", g, pos=(0, 0, ztop - H_/2), euler=(np.pi/2, 0, 0), contact=c)
    rg = ROBOT_GEOM; pc = f'contype="1" conaffinity="1" priority="0" condim="3" friction="{_fmt(rg["friction"])}" solref="{_fmt(rg["solref"])}" solimp="{_fmt(rg["solimp"])}"'
    xml = (f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="{dt}" integrator="implicitfast" gravity="0 0 0"/><worldbody>'
           f'<body name="pA" pos="0 -0.03 {ztop - 0.012}"><joint name="ja" type="slide" axis="0 1 0" damping="2"/><geom name="pA" type="box" size="0.03 0.006 0.012" mass="0.5" {pc}/></body>'
           f'<body name="pB" pos="0 0.03 {ztop - 0.012}"><joint name="jb" type="slide" axis="0 1 0" damping="2"/><geom name="pB" type="box" size="0.03 0.006 0.012" mass="0.5" {pc}/></body>'
           f'{gx}</worldbody><actuator><position joint="ja" kp="3000" kv="100" forcerange="{-squeeze} {squeeze}" forcelimited="true"/>'
           f'<position joint="jb" kp="3000" kv="100" forcerange="{-squeeze} {squeeze}" forcelimited="true"/></actuator></mujoco>')
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; m.opt.noslip_iterations = noslip
    m.opt.cone = {"pyramidal": 0, "elliptic": 1}[cone]
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); d.ctrl[:] = [0.04, -0.04]; va = int(m.flex_vertadr[0]); nv_ = int(m.flex_vertnum[0])
    n0 = int(round(0.5/dt)); tr = []; z0 = None; bad = None
    for k in range(n0 + int(round(T/dt))):
        if k == n0: m.opt.gravity[:] = [0, 0, -9.81]; z0 = d.flexvert_xpos[va:va + nv_, 2].copy()
        mujoco.mj_step(m, d)
        if L.blew_up(m, d, k + 1): bad = round(k*dt, 4); break
        if k >= n0 and (k - n0) % int(round(0.25/dt)) == 0:
            fn = 0.0
            for i in range(d.ncon):
                cc = d.contact[i]
                if cc.flex[0] >= 0 or cc.flex[1] >= 0:
                    f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f); fn += f[0]
            tr.append((round((k - n0)*dt, 2), round(1000*float((d.flexvert_xpos[va:va + nv_, 2] - z0).mean()), 2), round(fn, 2)))
    drop = None if bad else round(1000*float((d.flexvert_xpos[va:va + nv_, 2] - z0).mean()), 2)
    return dict(solimp=list(solimp), cone=cone, squeeze=squeeze, dt=dt, spacing=spacing, noslip=noslip, density=density, drop_mm=drop, fell=bool(drop is not None and drop < -150),
                blowup_t=bad, mass_g=round(1000*float(m.body_mass[m.flex_vertbodyid[va:va + nv_]].sum()), 1), trace=tr)


def s1_cone_check(cone, dt=0.001, n_per_class=1, seed=101):
    """A7 (plant validity under a friction cone): S1's own targets (wholebody.draw_targets(101, 1): one per class, its dev
    draw) run by wholebody.run_target with the plant's cone set to `cone` (wholebody._plant wrapped for the call)."""
    from engine import wholebody as WB
    orig = WB._plant
    def pl(dt_, scene=None):
        S = orig(dt_, scene); S["m"].opt.cone = {"pyramidal": 0, "elliptic": 1}[cone]; return S
    WB._plant = pl; out = []
    try:
        for t in WB.draw_targets(seed, n_per_class):
            r = WB.run_target(t, dt); out.append({k: v for k, v in r.items() if k not in ("trace", "diag")})
    finally:
        WB._plant = orig
    return out


def _probe_sq_job(a):
    sf, sq = a; fn = os.path.join(RES, "stepA", "pad_probe_squeeze", f"{sf}_capsule_sp0.02_pyramidal_sq{sq}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: r = pad_probe(sf, "capsule", 0.02, 1.5, squeeze=sq)
    except Exception:
        import traceback; r = dict(softness=sf, squeeze=sq, error=traceback.format_exc())
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float); return r


def _probe_job(a):
    sf, pads, sp, cone = a; fn = os.path.join(RES, "stepA", "pad_probe", f"{sf}_{pads}_sp{sp}_{cone}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: r = pad_probe(sf, pads, sp, 1.5, cone=cone)
    except Exception:
        import traceback; r = dict(softness=sf, pads=pads, spacing=sp, T_lift=Tl, error=traceback.format_exc())
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float); return r


def _drop_job(a):
    softness, target, seed, dt = a
    fn = os.path.join(RES, "stepA", DROP_DIR, f"{softness}_{target}_s{seed}_dt{dt}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try:
        r = drop_trial(softness, target, seed, dt)
    except Exception:
        import traceback; r = dict(softness=softness, target=target, seed=seed, dt=dt, stable=None, error=traceback.format_exc())
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float); return r


def _h2_job(a):
    dt, softness, seed = a; od = os.path.join(RES, "stepA", "h2"); tag = f"H2_{softness}_dt{dt}_s{seed}"
    fn = os.path.join(od, tag + ".json")
    if os.path.exists(fn): return json.load(open(fn))
    return h2_hold(dt, softness, seed, tag=tag, out_dir=od)


def pool_map(fn, jobs, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))


def main_stepA(a):
    if a[0] == "drops":
        w = int(a[1]) if len(a) > 1 else 4
        jobs = [(s, t, sd, dt) for s in SOFTNESS for t in ("table", "floor", "limb") for sd in range(DROP_A["n_seeds"]) for dt in (0.001, 0.0005)]
        for r in pool_map(_drop_job, jobs, w): print(r["softness"], r["target"], r["seed"], r["dt"], "stable", r["stable"], r.get("blowup_t"), flush=True)
    elif a[0] in ("world", "world_c3"):
        w = int(a[1]) if len(a) > 1 else 4
        jobs = [(s, sd, dt, a[0] == "world_c3") for s in ("default", "stiff") for sd in range(3) for dt in (0.001, 0.0005)]
        for r in pool_map(_world_job, jobs, w): print(r["softness"], r["seed"], r["dt"], "stable", r["stable"], r.get("blowup_t"), r.get("max_edge_strain"), r.get("wall_s"), flush=True)
    elif a[0] == "h2full":     # h2full <dt> <softness> [lift] [cone]
        r = h2_full_lift(float(a[1]), a[2], float(a[3]) if len(a) > 3 else 0.35, out_dir=os.path.join(RES, "stepA", "h2_full_lift"), cone=a[4] if len(a) > 4 else None)
        print({k: r[k] for k in ("softness", "dt", "held", "slip_mean_mm", "pen_hand_min_mm", "fn_lift_end", "fn_hold_end", "zmax_hold_end_mm", "nan")}, flush=True)
    elif a[0] == "probe1":     # probe1 <softness> <box|capsule> <spacing> <T_lift>
        r = pad_probe(a[1], a[2], float(a[3]), float(a[4]), verbose=True); print({k: v for k, v in r.items() if k != "trace"})
    elif a[0] == "probe":
        w = int(a[1]) if len(a) > 1 else 2
        jobs = [(sf, pd, sp, cn) for sp in (0.02, 0.01) for cn in ("pyramidal", "elliptic") for sf in ("mixed", "default") for pd in ("box", "capsule")]
        for r in pool_map(_probe_job, jobs, w): print({k: r.get(k) for k in ("softness", "pads", "spacing", "cone", "held", "lost_rise_mm", "fn_squeeze", "slip_mean_mm", "blowup_t", "wall_s")}, flush=True)
    elif a[0] == "probe_sq":     # squeeze sweep: capsule pads, 2 cm mesh, pyramidal, both softness, 1-20 N
        w = int(a[1]) if len(a) > 1 else 1
        jobs = [(sf, sq) for sf in ("default", "mixed") for sq in (1.0, 2.5, 5.0, 10.0, 20.0)]
        for r in pool_map(_probe_sq_job, jobs, w): print({k: r.get(k) for k in ("softness", "squeeze", "held", "lost_rise_mm", "fn_squeeze", "slip_mean_mm", "blowup_t")}, flush=True)
    elif a[0] == "strip_load":     # capacity: strip mass x1, x4, x16 (3.2, 12.8, 51 g) at 10 N, 1 ms
        out = []
        for si in ((0.9, 0.95), (0.99, 0.999)):
            for cn in ("pyramidal", "elliptic"):
                for dens in (0.2, 0.8, 3.2):
                    r = strip_test(si, cn, 10.0, 0.001, density=dens); out.append(r); print({k: r[k] for k in ("solimp", "cone", "density", "mass_g", "drop_mm", "fell", "blowup_t")}, [x[2] for x in r["trace"]], flush=True)
        os.makedirs(os.path.join(RES, "stepA"), exist_ok=True); json.dump(out, open(os.path.join(RES, "stepA", "strip_load.json"), "w"), indent=1, default=float)
    elif a[0] == "strip":
        out = []
        for si in ((0.9, 0.95), (0.95, 0.99), (0.99, 0.999)):
            for cn in ("pyramidal", "elliptic"):
                for sq in (10.0, 30.0):
                    for dt in (0.001, 0.0005):
                        r = strip_test(si, cn, sq, dt); out.append(r); print({k: r[k] for k in ("solimp", "cone", "squeeze", "dt", "drop_mm", "fell", "blowup_t")}, flush=True)
        os.makedirs(os.path.join(RES, "stepA"), exist_ok=True); json.dump(out, open(os.path.join(RES, "stepA", "strip_matrix.json"), "w"), indent=1, default=float)
    elif a[0] == "s1cone":     # s1cone <cone> <dt>
        rows = s1_cone_check(a[1], float(a[2])); fn = os.path.join(RES, "stepA", "s1_cone", f"{a[1]}_dt{a[2]}.json")
        os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(rows, open(fn, "w"), indent=1, default=float)
        for r in rows: print(r["id"], r["dt"], "ok", r["ok"], r["reasons"], "hold mm", r["hold_pos_mm"], "deg", r["hold_rot_deg"], "foot", r["foot_travel_mm"], flush=True)
    elif a[0] == "drop1":
        r = drop_trial(a[1], a[2], int(a[3]), float(a[4]), T=float(a[5]) if len(a) > 5 else None); print(json.dumps(r, indent=1, default=float))
    elif a[0] == "h2":
        w = int(a[1]) if len(a) > 1 else 4
        jobs = [(dt, "mixed", s) for dt in (0.001, 0.0005) for s in (None, 1, 2)] + [(dt, "default", 2) for dt in (0.001, 0.0005)]
        for r in pool_map(_h2_job, jobs, w): print({k: r[k] for k in ("softness", "dt", "seed", "held", "slip_mean_mm", "pen_hand_min_mm", "fn_lift_end", "fn_hold_end", "nan")}, flush=True)



# ================================================================================================ STEP B: make a fold
# STRATEGY "gather" (scrunch-pinch at table level; robot-native, surface-assisted). A human picks a towel off a table by
# putting thumb and index ON THE TABLE on either side of a heap and closing along the table: the table is the anvil, the
# closing tips push the raised cloth together, and the heap's own material becomes a tall two-layer fold that stands above
# the pads (the H2 configuration that holds: ~35 mm above the pad line, legs on the table under the tips). v1 instead put the
# pads 2 mm above the cloth on the narrowest tent it could find, which left 1-2 mesh cells above the pad line.
# Rule (same on every garment, from the vertex positions only; privileged perception, declared):
#   1. Heightfield of the cloth's upper envelope (v1 heightfield).
#   2. For every pad centre on raised cloth (10 mm grid), opposition direction (12 over 180 deg), thumb side, approach tilt
#      (0, +-20, +-40 deg about the opposition axis) and open aperture (60, 80, 100 mm): pose the open Dex3 by its own collision
#      mesh with its LOWEST TIP POINT 2 mm above the table. Feasible if every non-tip hand point clears the heightfield by
#      2 mm and every tip point either clears it or lands on bare table / one flat layer (heightfield <= table + 2r + 1.5 mm).
#   3. Gatherable material = arc length of the RAISED part of the cloth profile between the pads (cloth higher than one flat
#      layer + 3 mm; cloth lying flat on the table is held there by the table's friction and does not gather: the H1
#      failure), along three lines across the pad width; predicted fold height h = arc / 2 (two walls).
#   4. Order: min(h, 50 mm) in 5 mm buckets (descending), then smaller aperture, then smaller tilt, then h; NMS 25 mm;
#      need h >= 30 mm. Walk the order; take the first pose the robot reaches (arm-only IK on the standing body first, else
#      the S1 whole-body solver), whose approach (via above the table, pre-grasp 10 cm above, vertical descent) keeps the
#      arm 5 mm off the body and the table, and the hand off the table.
#   5. Close along PP.synth's aperture family with the lowest tip held 2 mm above the table (the tips slide along the table),
#      squeeze 0.4 s, lift 15 cm (S1 plan from the posture as it stands), carry beyond the table's -y edge (v1's grid), hold 3 s.
# Execution is S1's controller (wholebody.run_target's loop, multi-segment): the stand controller tracks a whole-body
# reference built from S1 solves; the right hand runs S1's world-frame loop (body IK every 20 ms + sag integral); gravity
# feed-forward on the arm servos; Dex3 fingers on PP's servo at the rated torque (pinch_v2). The table and the garment are in
# the scene; the solver and every planning check use a cloth-free copy (robot + table).
B = dict(apertures=(0.060, 0.080, 0.100), tip_z=0.002, tip_layer=0.0015, elev=0.003, clr=0.002, h_min=0.030, h_cap=0.050, h_bucket=0.005,
         stride=0.010, n_theta=12, nms=0.025, n_walk=40, n_s1=24, pre_dz=0.10, vias=((0.12, 0.22), (0.12, 0.30), (None, 0.22), (None, 0.30)), open_s=(0.3, 0.7), ik_ok=0.003, via_ok=0.005,
         clear_body=0.005, clear_table_arm=0.010, clear_table_hand=0.0005, clear_table_app=0.010, pad_half_w=0.008,
         hang_clear=0.03, cone="pyramidal", grip_frac=1.0, early_s=0.3, T_PLAN=1.0, T_CLOSE=1.0, T_SQ=0.4, T_DESC_MIN=1.2, T_LIFT_MIN=1.5, T_CARRY_MIN=2.0, T_HOLD=3.0, n_desc=5)
if os.environ.get("CA2_B"): B.update(json.loads(os.environ["CA2_B"]))      # construction switch (smoke only); recorded in every result
STRATEGIES = ("gather",)
FAIL_B = {0: "pass", 1: "no_gather", 2: "no_reachable_gather", 3: "not_captured", 4: "lost_in_lift", 5: "lost_in_carry",
          6: "lost_in_hold", 7: "touches_table_or_floor", 8: "slip", 9: "lift_short", 10: "robot_gate", 11: "nan", 12: "setup", 13: "no_lift_plan"}
_FAM_CACHE = {}


def hand_families(mr):
    """Per open aperture: PP.synth's thumb-index aperture family (9 members, open -> 0; pad depth by PP's scan order), the
    open hand's collision vertices (hand frame) with distal-tip flags, and its footprints for every thumb side x tilt
    (cloth_acquire.hand_footprints). The same construction as v1's run_one, cached per process (the hand is stock)."""
    from engine import cloth_acquire as CA, precision_pinch as PP
    if "fams" in _FAM_CACHE: return _FAM_CACHE["fams"]
    PP.use_construction("pinch_v2"); hand = PP.Hand(mr); h_c = 0.006; H_ = 0.006; FAMS = {}
    for a_open in B["apertures"]:
        cand_ = []
        for e_ in (0.0015, 0.003, 0.005, 0.008):
            q_o, fr_ = PP.synth(hand, "pinch", a_open, e_, h_c, H_); cand_.append((e_, fr_))
            if fr_["cost"] < 1e-3 and fr_["clear_score"] > -1e-4: break
        e_sel, fr_sel = next(((e_, f_) for e_, f_ in cand_ if f_["cost"] < 1e-3 and f_["clear_score"] > -1e-4), None) or \
            next(((e_, f_) for e_, f_ in cand_ if f_["cost"] < 1e-3), cand_[0])
        uh_ = np.asarray(fr_sel["u"], float); dh_ = np.asarray(fr_sel["down"], float); fl_ = []; x_ = fr_sel["x"]
        for w in np.linspace(a_open, 0.0, 9):
            q_w, fw = PP.synth(hand, "pinch", float(w), e_sel, h_c, H_, x0=x_); x_ = fw["x"]; hand.set(q_w); V = hand.verts_hand(stride=1)
            tips = np.vstack([V["right_hand_thumb_2_link"], V["right_hand_index_1_link"]])
            fl_.append(dict(w=float(w), q=np.array([q_w[n] for n in PP.FJ]), c=np.asarray(fw["c"], float), tips=tips,
                            V=np.vstack(list(V.values())) if w == a_open else None,
                            flag=np.concatenate([np.full(len(v_), k_ in ("right_hand_thumb_2_link", "right_hand_index_1_link")) for k_, v_ in V.items()]) if w == a_open else None))
        fps_, fkeys_ = CA.hand_footprints(fl_[0]["V"][::3], fl_[0]["c"], uh_, dh_, fl_[0]["flag"][::3])
        FAMS[a_open] = dict(fam=fl_, e_pad=e_sel, u_h=uh_, down_h=dh_, fps=fps_, fkeys=fkeys_, cost=float(fr_sel["cost"]))
    _FAM_CACHE["fams"] = FAMS; return FAMS


def gather_fit(H, lo, cell, table_z, r, C, thetas, fp, aperture, P=None):
    """Pure. For pad centres C (n, 2), opposition angles thetas (T,) and one open-hand footprint fp (M, 4: s_u, s_t, s_d,
    is_tip) of aperture `aperture`, with the lowest tip point P['tip_z'] above the table: (ok, h_pred, arc, crest), each
    (n, T). ok: every non-tip point clears the heightfield by clr; every tip point clears it or lands on bare table / one flat
    layer. arc: mean over three lines across the pad width (s_t = -w, 0, +w) of the arc length of the cloth profile between
    the pads restricted to its raised part (> table + 2r + elev); h_pred = arc / 2; crest = highest cloth between the pads."""
    from engine import cloth_acquire as CA
    P = dict(B, **(P or {})); fp = np.asarray(fp, float); tip = fp[:, 3] > 0.5
    ft = CA.reduce_footprint(fp[tip]); fn = CA.reduce_footprint(fp[~tip]); dtip = float(fp[tip, 2].max())
    zc = table_z + P["tip_z"] + dtip; flat = table_z + 2*r + P["tip_layer"]; raised = table_z + 2*r + P["elev"]
    su = np.arange(-aperture/2, aperture/2 + 1e-9, 0.002); ds = np.diff(su); sts = (-P["pad_half_w"], 0.0, P["pad_half_w"])
    n = len(C); OK = np.zeros((n, len(thetas)), bool); ARC = np.zeros((n, len(thetas))); CR = np.zeros((n, len(thetas)))
    for k, th in enumerate(thetas):
        u = np.array([np.cos(th), np.sin(th)]); t = np.array([-np.sin(th), np.cos(th)])
        hn = CA.sample_h(H, lo, cell, C[:, None, :] + fn[None, :, 0:1]*u + fn[None, :, 1:2]*t, table_z)
        ok = np.all(hn + P["clr"] <= zc - fn[None, :, 2], axis=1)
        ht = CA.sample_h(H, lo, cell, C[:, None, :] + ft[None, :, 0:1]*u + ft[None, :, 1:2]*t, table_z)
        ok &= np.all((ht <= flat) | (ht + P["clr"] <= zc - ft[None, :, 2]), axis=1)
        arcs = []; crest = np.full(n, table_z)
        for s_t in sts:
            hg = CA.sample_h(H, lo, cell, C[:, None, :] + su[None, :, None]*u + s_t*t, table_z)
            el = hg > raised; seg = el[:, 1:] | el[:, :-1]
            arcs.append(np.sum(seg*np.sqrt(ds[None, :]**2 + np.diff(hg, axis=1)**2), axis=1)); crest = np.maximum(crest, hg.max(1))
        OK[:, k] = ok; ARC[:, k] = np.mean(arcs, axis=0); CR[:, k] = crest
    return OK, 0.5*ARC, ARC, CR


def gather_candidates(X, faces, r, table_z, fams, P=None):
    """Pure (given the hand families). Every feasible (centre, angle, aperture, footprint) with h_pred >= h_min, ordered by the
    rule (bucket of min(h, cap) desc, aperture asc, |tilt| asc, h desc), non-maximum suppressed (nms) over centres.
    Returns a list of flat dicts: x, y, theta, aperture, foot, sign, tilt_deg, h_pred, crest (above the table)."""
    from engine import cloth_acquire as CA
    P = dict(B, **(P or {})); H, lo = CA.heightfield(X, table_z, r, faces); cell = CA.RIDGE["cell"]
    xs = np.arange(lo[0], lo[0] + (H.shape[0] - 1)*cell, P["stride"]); ys = np.arange(lo[1], lo[1] + (H.shape[1] - 1)*cell, P["stride"])
    C = np.array([(x, y) for x in xs for y in ys])
    C = C[CA.sample_h(H, lo, cell, C, table_z) > table_z + 2*r + P["elev"]]
    if not len(C): return [], (H, lo)
    th = np.arange(P["n_theta"])*np.pi/P["n_theta"]; rows = []
    for a in P["apertures"]:
        FA = fams[a]
        for fi, fp in enumerate(FA["fps"]):
            ok, h, arc, cr = gather_fit(H, lo, cell, table_z, r, C, th, fp, a, P)
            sg, tau = FA["fkeys"][fi]
            for i, k in zip(*np.where(ok & (h >= P["h_min"]))):
                tilt = float(np.degrees(tau)); hk = float(h[i, k])
                key = (-int(np.floor(min(hk, P["h_cap"])/P["h_bucket"] + 1e-9)), a, abs(round(tilt)), -hk)
                rows.append((key, dict(x=float(C[i, 0]), y=float(C[i, 1]), theta=float(th[k]), aperture=a, foot=fi, sign=int(sg), tilt_deg=tilt,
                                       h_pred=hk, crest=float(cr[i, k] - table_z))))
    rows.sort(key=lambda q: q[0]); out = []
    for key, rw in rows:      # sites: NMS over centres by the best pose; every suppressed pose joins the site that suppressed it
        site = next((o for o in out if np.hypot(rw["x"] - o["x"], rw["y"] - o["y"]) < P["nms"]), None)
        if site is None: out.append(dict(rw, poses=[rw]))
        else: site["poses"].append(rw)
    return out, (H, lo)


def crumple(seed, variant=None):
    """v1's seeded crumple (cloth_acquire.make_crumple, hang-and-lower in the cloth-only scene, default contact), cached under
    results/cloth_acquire2/crumples (v1's cache directory is redirected for the call, not written)."""
    from engine import cloth_acquire as CA
    old = CA.RES; CA.RES = RES
    try: return CA.make_crumple(seed, variant)
    finally: CA.RES = old


def build_trial(seed, dt, softness, variant=None):
    """Fresh plant at dt (laundry_world.robot_plant, no table) + v1's S2 table + cloth-only twins (table, floor) + the seeded
    crumpled garment under the softness setting; S1's controller set-up (stand controller with S1's gains, all 14 arm joints
    as servos at omega 120, held joints) and the Dex3 right fingers on PP's servo at the rated torque. Also a cloth-free
    planning copy (robot + table) for the S1 solver and every clearance check."""
    import branch_i as BI
    from engine import core, cloth_acquire as CA, laundry_world as L, precision_pinch as PP, wholebody as WB
    PP.use_construction("pinch_v2")
    g, cbase, doubled = CA.resolve_variant(variant); cr = crumple(seed, variant); c = cloth_contact(softness, cbase)
    S = L.robot_plant(dt, with_table=False); mr = S["m"]; T = CA.TABLE; half = (T["half"][0], T["half"][1], 0.02)
    wx = (CA.table_xml() + box_twin_xml("table_cloth", T["center"], half, T["top"], c, softness) + floor_twin_xml(c, softness)
          + masked_garment_xml("cloth", g, cr["pos"], cr["euler"], c))
    mc, Sc, rep = L.transplant(S, wx, "", solver="CG"); assert rep["ok"], rep
    mask_surfaces(mc, ["floor", "table_top"])
    mc.opt.cone = {"pyramidal": 0, "elliptic": 1}[B["cone"]]     # simulator option (global); the plant's own is pyramidal
    mp, Sp, rep2 = L.transplant(S, CA.table_xml()); assert rep2["ok"], rep2
    m = mc; d = mujoco.MjData(m); nq_r = Sc["nq_robot"]; nv_r = Sc["nv_robot"]
    assert m.nq - nq_r == len(cr["qpos"]), (m.nq - nq_r, len(cr["qpos"]))
    d.qpos[:] = Sc["q_settled"]; d.qvel[:] = Sc["v_settled"]; d.qpos[nq_r:] = cr["qpos"]; d.qvel[nv_r:] = 0.0; mujoco.mj_forward(m, d)
    q_st = np.array(Sc["q_settled"]); kin = WB.Kin(mp, q_st[:nq_r])
    ctl = core.landing_controller(Sc, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; ctl._kc = None
    ctl.p["k_cp"] = WB.K_CP; ctl.p["k_trunk"] = WB.K_TRUNK; ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy()
    arm_a = WB._servo_setup(Sc, ctl, kin)
    jid, bid = PP._ids(m); aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(PP.grip_frac(0.0)*B["grip_frac"] if n != "right_hand_thumb_0_joint" else 1.0))
    del Mf
    fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    arm_all = set(arm_a["right"]) | set(arm_a["left"])
    held_body = [h[0] for h in Sc["held"] if h[0] not in fing and h[0] not in arm_all]
    hb = bid("right_wrist_yaw_link")
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    hand_geoms = {gg for gg in range(m.ngeom) if int(m.geom_bodyid[gg]) in hand_bodies}
    ids = dict(tbl=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"), tbl_twin=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_cloth"),
               floor_twin=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_TWIN), floor=Sc["floor"],
               tbl_p=mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_GEOM, "table_top"))
    return dict(m=m, d=d, mr=mr, mp=mp, S=Sc, kin=kin, ctl=ctl, arm_a=arm_a, fa=fa, fq=fq, fing=fing, held_body=held_body, hb=hb,
                hand_geoms=hand_geoms, ids=ids, nq_r=nq_r, nv_r=nv_r, q_st=q_st, cr=cr, g=g, c=c, doubled=doubled, rep=rep, softness=softness, dt=dt)


def hang_length(m, fid, X, pinched):
    """Largest geodesic distance over the flex edge graph (current edge lengths) from the pinched vertices: how far below
    the pinch the garment can hang (Dijkstra, multi-source)."""
    import heapq
    E = m.flex_edge[m.flex_edgeadr[fid]:m.flex_edgeadr[fid] + m.flex_edgenum[fid]]; n = len(X); adj = [[] for _ in range(n)]
    for a, b in E:
        w = float(np.linalg.norm(X[a] - X[b])); adj[int(a)].append((int(b), w)); adj[int(b)].append((int(a), w))
    dist = np.full(n, np.inf); hq = []
    for v in pinched: dist[v] = 0.0; heapq.heappush(hq, (0.0, int(v)))
    while hq:
        dv, v = heapq.heappop(hq)
        if dv > dist[v]: continue
        for u, w in adj[v]:
            if dv + w < dist[u]: dist[u] = dv + w; heapq.heappush(hq, (dist[u], u))
    return float(dist[np.isfinite(dist)].max())


def finger_schedule(qf_rest, qf_open):
    """Fingers along the approach as a function of the path parameter s: rest until B['open_s'][0], open by B['open_s'][1]
    (smoothstep): the hand opens once it has left the body."""
    a, b = B["open_s"]
    def f(s):
        x = float(np.clip((s - a)/(b - a), 0, 1)); x = x*x*(3 - 2*x); return qf_rest + x*(qf_open - qf_rest)
    return f


def _low_of(fam, k, R):
    """Depth of the lowest distal-tip point below the pad centre (world z) for family member k at hand rotation R."""
    return float(-(((fam[k]["tips"] - fam[k]["c"]) @ R.T)[:, 2]).min())


class Planner:
    """Reach and clearance checks for hand poses, on the cloth-free planning model (robot + table)."""
    def __init__(self, T):
        from engine import precision_pinch as PP, wholebody as WB
        self.T = T; self.mp = T["mp"]; self.mr = T["mr"]; self.kin = T["kin"]; self.PP = PP; self.WB = WB
        mp = self.mp; jid = lambda n: mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.arm_q = [int(mp.jnt_qposadr[jid(n)]) for n in PP.ARM]; self.arm_d = [int(mp.jnt_dofadr[jid(n)]) for n in PP.ARM]
        self.fq = [int(mp.jnt_qposadr[jid(n)]) for n in PP.FJ]
        self.lo = np.array([mp.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); self.hi = np.array([mp.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
        self.hb = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"); self.tbl = T["ids"]["tbl_p"]
        bn = lambda g_: mujoco.mj_id2name(mp, mujoco.mjtObj.mjOBJ_BODY, int(mp.geom_bodyid[g_])) or ""
        coll = [g_ for g_ in range(mp.ngeom) if (mp.geom_contype[g_] or mp.geom_conaffinity[g_]) and g_ in T["S"]["robot_geoms"]]
        self.arm_cg = [g_ for g_ in coll if bn(g_).startswith(("right_shoulder_yaw", "right_elbow", "right_wrist", "right_hand"))]
        self.body_cg = [g_ for g_ in coll if not bn(g_).startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand"))]
        self.hand_cg = [g_ for g_ in coll if bn(g_).startswith(("right_wrist_yaw", "right_hand"))]
        self.arm_only_cg = [g_ for g_ in self.arm_cg if g_ not in self.hand_cg]
        self.dk = mujoco.MjData(mp); self.ft = np.zeros(6); self.n_s1 = 0; self.log = []; self.qf_rest = np.array(T["q_st"][self.fq])

    def dq(self, q, qf=None):
        d = mujoco.MjData(self.mp); d.qpos[:] = q
        if qf is not None: d.qpos[self.fq] = qf
        mujoco.mj_forward(self.mp, d); return d

    def clear(self, q, qf):
        """(arm vs rest of the robot, arm (no hand) vs table, hand vs table) minimum distances at posture q, fingers qf."""
        dk = self.dk; dk.qpos[:] = q; dk.qpos[self.fq] = qf; mujoco.mj_kinematics(self.mp, dk); gd = mujoco.mj_geomDistance
        body = min(gd(self.mp, dk, a, b, 0.05, self.ft) for a in self.arm_cg for b in self.body_cg)
        at = min(gd(self.mp, dk, a, self.tbl, 0.05, self.ft) for a in self.arm_only_cg)
        ht = min(gd(self.mp, dk, a, self.tbl, 0.05, self.ft) for a in self.hand_cg)
        return body, at, ht

    def path_clear(self, path, qf, n=3):
        """Minimum (body, arm-table, hand-table) clearance along a path; qf = finger posture, or a function of the path
        parameter (the executor uses the same function of the same parameter)."""
        out = [np.inf, np.inf, np.inf]; P, sv = _clean_path(path); f_ = qf if callable(qf) else (lambda s_: qf)
        if len(P) == 1: return list(self.clear(P[0], f_(1.0)))
        for k in range(len(P) - 1):
            for f in np.linspace(0, 1, n + 1):
                c = self.clear(P[k] + f*(P[k + 1] - P[k]), f_(sv[k] + f*(sv[k + 1] - sv[k]))); out = [min(a, b) for a, b in zip(out, c)]
        return out

    def ik(self, q_seed, qf, point, p, R):
        dk = mujoco.MjData(self.mr); dk.qpos[:] = q_seed[:self.mr.nq]; dk.qpos[self.fq] = qf
        e = self.PP.arm_ik(self.mr, dk, self.arm_q, self.arm_d, self.lo, self.hi, self.hb, point, np.asarray(p, float), R)
        q = np.array(q_seed, float).copy(); q[self.arm_q] = dk.qpos[self.arm_q]; return q, e[0]

    def s1(self, q_start, qf, point, p, R):
        d = self.dq(q_start, qf); self.n_s1 += 1
        return self.WB.solve(self.mp, d, [dict(side="right", pos=np.asarray(p, float), R=R, point=np.asarray(point, float))], kin=self.kin)

    def via_points(self, p_c):
        from engine import cloth_acquire as CA
        return [np.array([p_c[0] if vx is None else vx, p_c[1], CA.TABLE["top"] + vz]) for vx, vz in B["vias"]]

    def lift_rest(self, q0):
        """First via: the rest hand lifted straight up to table top + 0.22 m, rest orientation kept (the fingers hang beside
        the table's near edge at rest; turning them toward the pinch orientation before they clear the table top swept them
        through its edge in S1 plans: smoke seed 50, default)."""
        from engine import cloth_acquire as CA
        d0 = self.dq(q0); R0 = d0.xmat[self.hb].reshape(3, 3).copy(); p0 = d0.xpos[self.hb].copy()
        return np.array([p0[0], p0[1], CA.TABLE["top"] + 0.22]), R0

    def reach(self, q0, fam, R, p_c, allow_s1=True):
        """Approach: rest -> the rest hand lifted straight up (rest orientation) -> a via above the table (v1's via list, first
        clear) -> pre-grasp 10 cm above -> vertical descent to the grasp; the fingers open between 30 % and 70 % of the
        approach (finger_schedule), in the checks and in the execution. Arm-only IK on the standing body first; else S1 whole
        body (grasp solve first as the filter, then the chain; at most B['n_s1'] solves per plan). Plan dict or None."""
        c0 = fam[0]["c"]; qf = fam[0]["q"]; pre = p_c + np.array([0, 0, B["pre_dz"]]); fs = finger_schedule(self.qf_rest, qf)
        p_up, R_up = self.lift_rest(q0); z3 = np.zeros(3)
        # --- arm-only
        q_pre, e2 = self.ik(q0, qf, c0, pre, R); desc = [q_pre]; ed = [0.0]
        if e2 < B["ik_ok"]:
            for f in np.linspace(1, 0, B["n_desc"] + 1)[1:]:
                q_, e_ = self.ik(desc[-1], qf, c0, p_c + np.array([0, 0, f*B["pre_dz"]]), R); desc.append(q_); ed.append(e_)
        if max(e2, max(ed)) < B["ik_ok"]:
            q_up, eu = self.ik(q0, self.qf_rest, z3, p_up, R_up)
            if eu < B["via_ok"]:
                for v in self.via_points(p_c) + [None]:
                    if v is None: app = [q0, q_up, q_pre]
                    else:
                        q_v, ev = self.ik(q_pre, qf, c0, v, R)
                        if ev > B["via_ok"]: continue
                        app = [q0, q_up, q_v, q_pre]
                    res = self._check(dict(mode="arm", approach=app, descent=desc, ik_mm=[round(1000*e2, 2), round(1000*max(ed), 2)]), fs, qf)
                    if res: return res
            else: self.log.append(("arm_up", round(1000*eu, 1)))
        else: self.log.append(("arm_ik", round(1000*e2, 1), round(1000*max(ed), 1)))
        if not allow_s1 or self.n_s1 >= B["n_s1"]: return None
        # --- S1 whole body
        sg = self.s1(q0, qf, c0, p_c, R)
        if not sg["feasible"]: self.log.append(("s1_grasp", round(1000*max(sg["residual_pos"]), 1), sg["binding"][:4])); return None
        su = self.s1(q0, self.qf_rest, z3, p_up, R_up)
        if not su["feasible"]: self.log.append(("s1_up", round(1000*max(su["residual_pos"]), 1), su["binding"][:4])); return None
        for v in self.via_points(p_c):
            if self.n_s1 + 3 > B["n_s1"]: break
            sv_ = self.s1(su["q"], qf, c0, v, R)
            if not sv_["feasible"]: self.log.append(("s1_via", round(1000*max(sv_["residual_pos"]), 1), sv_["binding"][:4])); continue
            sp = self.s1(sv_["q"], qf, c0, pre, R)
            if not sp["feasible"]: self.log.append(("s1_pre", round(1000*max(sp["residual_pos"]), 1), sp["binding"][:4])); continue
            sd = self.s1(sp["q"], qf, c0, p_c, R)
            if not sd["feasible"]: self.log.append(("s1_desc", round(1000*max(sd["residual_pos"]), 1), sd["binding"][:4])); continue
            app = [np.array(x) for x in su["path"]] + [np.array(x) for x in sv_["path"][1:]] + [np.array(x) for x in sp["path"][1:]]
            res = self._check(dict(mode="s1", approach=app, descent=[np.array(x) for x in sd["path"]], s1_binding=sd["binding"], s1_attempt=sd["attempt"]), fs, qf)
            if res: return res
        return None

    def _check(self, plan, fs, qf):
        cb_a, ca_a, ch_a = self.path_clear(plan["approach"], fs)
        cb_d, ca_d, _ = self.path_clear(plan["descent"], qf)
        ch_g = self.clear(plan["descent"][-1], qf)[2]
        ch_d = min(self.clear(q, qf)[2] for q in plan["descent"][:-1])
        plan.update(clear_body_mm=round(1000*min(cb_a, cb_d), 1), clear_arm_table_mm=round(1000*min(ca_a, ca_d), 1),
                    clear_hand_table_app_mm=round(1000*ch_a, 1), clear_hand_table_grasp_mm=round(1000*ch_g, 1))
        ok = (min(cb_a, cb_d) >= B["clear_body"] and min(ca_a, ca_d) >= B["clear_table_arm"] and ch_a >= B["clear_table_app"]
              and ch_g >= B["clear_table_hand"] and ch_d >= B["clear_table_hand"])
        if not ok: self.log.append(("clear", plan["mode"], plan["clear_body_mm"], plan["clear_arm_table_mm"], plan["clear_hand_table_app_mm"], plan["clear_hand_table_grasp_mm"])); return None
        return plan


def _clean_path(path):
    """Drop consecutive duplicate waypoints; path parameter = cumulative joint distance (normalised), strictly increasing."""
    P = [np.asarray(path[0], float)]
    for q in path[1:]:
        q = np.asarray(q, float)
        if np.linalg.norm(q[7:] - P[-1][7:]) + np.linalg.norm(q[:3] - P[-1][:3]) > 1e-7: P.append(q)
    if len(P) == 1: return np.array(P), np.array([0.0])
    dist = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b[7:] - a[7:]) + np.linalg.norm(b[:3] - a[:3]) for a, b in zip(P[:-1], P[1:])])])
    return np.array(P), dist/dist[-1]


class Reference:
    """Whole-body reference timeline: a list of segments, each either a PATH (PCHIP through waypoints in the path parameter,
    minimum-jerk timing; the hand target is the waypoint posture's own hand point) or a HOLD of one posture with an explicit
    hand target function (the close). Fingers: a function of the segment's local time."""
    def __init__(self, mp, kin, feet, q0):
        self.mp, self.kin, self.feet = mp, kin, feet; self.segs = []; self.q0 = np.array(q0, float)
        self.info0 = self._info(self.q0)

    def _info(self, q):
        from engine import wholebody as WB
        x = WB._ref_info(self.mp, self.kin, self.feet, q); return np.concatenate([x["cp_off"], x["tilt"], [x["com_z"]], x["pelvis"]])

    def add_path(self, name, path, T, point, fingers, t0=None):
        from scipy.interpolate import PchipInterpolator
        P, s = _clean_path(path); t0 = self.t_end() if t0 is None else t0
        seg = dict(name=name, kind="path", t0=t0, T=float(T), P=P, s=s, point=np.asarray(point, float), fingers=fingers, q_end=P[-1])
        I = np.array([self._info(q) for q in P])
        if len(P) > 1: seg["fq"] = PchipInterpolator(s, P, axis=0); seg["fi"] = PchipInterpolator(s, I, axis=0)
        else: seg["I0"] = I[0]
        self.segs.append(seg); return seg

    def add_hold(self, name, q, T, hand_fn, fingers, point=None):
        t0 = self.t_end(); seg = dict(name=name, kind="hold", t0=t0, T=float(T), q_end=np.asarray(q, float), hand_fn=hand_fn, fingers=fingers,
                                      point=None if point is None else np.asarray(point, float), I0=self._info(np.asarray(q, float)))
        self.segs.append(seg); return seg

    def t_end(self):
        return self.segs[-1]["t0"] + self.segs[-1]["T"] if self.segs else None

    def at(self, t):
        """(q_ref, info, s, seg, local time). Before the first segment: the start posture; after the last: its end posture."""
        if not self.segs or t < self.segs[0]["t0"]:
            I = self.info0; return self.q0, I, 1.0, None, 0.0
        seg = self.segs[-1]
        for sg in self.segs:
            if sg["t0"] <= t < sg["t0"] + sg["T"]: seg = sg; break
        tl = float(np.clip(t - seg["t0"], 0.0, seg["T"]))
        if seg["kind"] == "hold" or "fq" not in seg:
            q = seg["q_end"]; I = seg.get("I0"); return q, I, 1.0, seg, tl
        tau = tl/seg["T"]; s = tau**3*(10 - 15*tau + 6*tau*tau)
        q = seg["fq"](s); q[3:7] /= np.linalg.norm(q[3:7]); return q, seg["fi"](s), float(s), seg, tl


def run_one(seed, dt, softness="mixed", strategy="gather", variant=None, tag="", out_dir=None, verbose=True, record=False, plan_only=False, dump=None):
    """One acquisition trial (STEP B): crumple (seed, variant) on the S2 table, fresh plant at dt under `softness`, plan at
    T_PLAN from the vertex state (privileged), gather-pinch, lift 15 cm, carry beyond the table, hold 3 s. Flat dict of numbers
    (FAIL_B legend for fail_code)."""
    import branch_i as BI, balance as B_
    from engine import cloth_acquire as CA, laundry_world as L, precision_pinch as PP, wholebody as WB
    assert strategy in STRATEGIES, strategy
    tw0 = time.time(); T = build_trial(seed, dt, softness, variant); m, d, mp, kin, ctl, Sc = T["m"], T["d"], T["mp"], T["kin"], T["ctl"], T["S"]
    nq_r = T["nq_r"]; q_st = T["q_st"]; fa, fq, fing, hb = T["fa"], T["fq"], T["fing"], T["hb"]; arm_a = T["arm_a"]
    fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid]); r = float(m.flex_radius[fid]); TOP = CA.TABLE["top"]
    faces = m.flex_elem[m.flex_elemdataadr[fid]:m.flex_elemdataadr[fid] + 3*m.flex_elemnum[fid]].reshape(-1, 3).copy()
    fams = hand_families(T["mr"]); PL = Planner(T); ids = T["ids"]
    ref = Reference(mp, kin, ctl.feet, q_st[:nq_r]); q_full = q_st.copy()
    left_f = [a for a in fing if a not in fa]; qf_rest = d.qpos[fq].copy()
    arm_q = {s_: kin.arm_q[s_] for s_ in WB.SIDES}; arm_d = {s_: kin.arm_dof[s_] for s_ in WB.SIDES}
    lo_arm = np.array([kin.lo[i] for i in arm_d["right"]]); hi_arm = np.array([kin.hi[i] for i in arm_d["right"]])
    alpha = dt/(WB.LAG + dt); tgt_f = None; tg = None; k_last = None; fz_prev = 1e3; regain_t = -1.0
    qk = q_st[arm_q["right"]].copy(); qref_prev = qk.copy(); sag = np.zeros(7); corr = np.zeros(7)
    dk = mujoco.MjData(mp); dc = mujoco.MjData(mp); every = max(1, int(round(0.005/dt)))
    plan = None; info = dict(fail_code=0); ev = {}; t_end = 60.0; lifted = False
    st = dict(nonfoot=False, upright_min=1.0, nan=False, table_hold=0, floor_hold=0, robot_cloth_hold=0, self_contact=None)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"); pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    foot_b = [int(m.geom_bodyid[next(iter(Sc["feet"][i]))]) for i in (0, 1)]; foot_path = [0.0, 0.0]; foot_prev = None; pel_drift = 0.0
    foot0 = [d.xpos[b][:2].copy() for b in foot_b]; foot_disp = 0.0; tilt_dev = 0.0
    hand_geoms = T["hand_geoms"]; robot_geoms = set(Sc["robot_geoms"]); other_robot = np.array(sorted(robot_geoms - hand_geoms)); feet = Sc["foot_geoms"]; fl = ids["floor"]
    arm_geoms_r = set(kin.arm_geoms["right"]); names = {gg: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gg])) or "").replace("right_hand_", "") for gg in hand_geoms}
    P_set = None; P_rel0 = None; slip_mean = slip_max = 0.0; z_grasp0 = None; rise_min_hold = np.inf; snaps = {}; trace = []; states = {}
    aud = ContactAudit(m, robot_geoms=robot_geoms, hand_geoms=hand_geoms, named=dict(floor="floor", table="table_top", floor_twin=FLOOR_TWIN, table_twin="table_cloth"))
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    thumb_b, index_b = bid("right_hand_thumb_2_link"), bid("right_hand_index_1_link")
    pads = {}; hand_pp = PP.Hand(T["mr"])
    def pad_pts():
        P_ = {fn_: d.xpos[b] + d.xmat[b].reshape(3, 3) @ p_ for fn_, (b, p_) in pads.items()}; return P_["thumb"], P_["index"]
    t_nohand = None; early = None
    t_plan_wall = 0.0; t_lift_wall = 0.0; fam = None; DUMP = dict(t=[], X=[], hand=[], R=[], thumb=[], index=[], vin=[]) if dump else None

    def make_plan():
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); sites, (Hh, lo_h) = gather_candidates(X, faces, r, TOP, fams)
        out = dict(n_sites=len(sites), sites=[{k: v for k, v in s_.items() if k != "poses"} for s_ in sites[:12]], X_plan=X); q0 = d.qpos[:nq_r].copy()
        if not sites: out["fail"] = 1; return out
        tried = 0
        for si, site in enumerate(sites[:B["n_walk"]]):
            for pose in site["poses"][:4]:
                FA = fams[pose["aperture"]]; fm = FA["fam"]; th = pose["theta"]
                ux = pose["sign"]*np.array([np.cos(th), np.sin(th), 0.0]); R = CA.R_pinch(FA["u_h"], FA["down_h"], ux, np.radians(pose["tilt_deg"]))
                p_c = np.array([pose["x"], pose["y"], TOP + B["tip_z"] + _low_of(fm, 0, R)]); tried += 1
                rc = PL.reach(q0, fm, R, p_c)
                if rc:
                    out.update(site_index=si, pose=pose, R=R, p_c=p_c, aperture=pose["aperture"], e_pad=FA["e_pad"], reach=rc, n_tried=tried, n_s1=PL.n_s1)
                    return out
        out.update(fail=2, n_tried=tried, n_s1=PL.n_s1); return out

    def p_c_of(k):
        return np.array([plan["p_c"][0], plan["p_c"][1], TOP + B["tip_z"] + _low_of(fam, k, plan["R"])])

    def fam_at(sv):
        k = sv*(len(fam) - 1); i0 = int(min(np.floor(k), len(fam) - 2)); a_ = k - i0
        return (1 - a_)*fam[i0]["q"] + a_*fam[i0 + 1]["q"], (1 - a_)*fam[i0]["c"] + a_*fam[i0 + 1]["c"], (1 - a_)*p_c_of(i0) + a_*p_c_of(i0 + 1)

    def plan_lift_carry(tnow):
        """LIFT-TO-CLEAR. The garment hangs from the pinch; its hanging length L_h = the largest mesh geodesic (edge-graph)
        distance from the pinched vertices. Lift target: straight up to max(15 cm rise, the height at which the lowest vertex
        clears the table top by B['hang_clear']), S1 (from the reference posture at the end of the squeeze, orientation kept);
        if S1 cannot reach that height, the highest S1-feasible point of the vertical line in 5 cm steps (>= 15 cm), else
        arm-only IK for the 15 cm lift. If the garment would still touch the table there: carry to the first S1-feasible
        point of v1's side grid (beyond the table's -y edge), else v1's position-first arm IK, else stay."""
        q_g = ref.at(tnow)[0].copy(); qf_c = fam[-1]["q"]; c_c = fam[-1]["c"]; out = {}
        dm = mujoco.MjData(mp); dm.qpos[:] = d.qpos[:nq_r]; mujoco.mj_kinematics(mp, dm); p_now = WB.hand_pose(kin, dm, "right", c_c)[0]; R = plan["R"]
        X = d.flexvert_xpos[vadr:vadr + nvert]; hc, _ = L._flex_hand_contacts(m, d, fid, T["hand_geoms"]); Pv = sorted({v for c_ in hc for v in c_[1]})
        L_h = hang_length(m, fid, X, Pv) if Pv else None; z_pin = float(X[Pv, 2].mean()) if Pv else p_now[2]
        z_need = None if L_h is None else TOP + B["hang_clear"] + L_h + (p_now[2] - z_pin)
        out.update(L_h_mm=None if L_h is None else round(1000*L_h, 1), z_need=None if z_need is None else round(z_need, 4), n_pinched_sq=len(Pv))
        z_min = p_now[2] + CA.LIFT; z_top = max(z_min, z_need if z_need is not None else z_min)
        zs = [z_top] + [z for z in np.arange(z_top - 0.05, z_min - 1e-9, -0.05)] + ([z_min] if z_top - z_min > 1e-6 else [])
        lift_path = None
        for z in zs[:5]:
            sl = PL.s1(q_g, qf_c, c_c, np.array([p_now[0], p_now[1], z]), R)
            if sl["feasible"]: lift_path = [np.array(x) for x in sl["path"]]; out.update(lift_mode="s1", lift_z=round(float(z), 4)); break
        if lift_path is None:
            path = [q_g]
            for f in np.linspace(0, 1, 6)[1:]:
                q_, e_ = PL.ik(path[-1], qf_c, c_c, p_now + np.array([0, 0, f*CA.LIFT]), R); path.append(q_)
            lift_path = path; out.update(lift_mode="arm", lift_ik_mm=round(1000*e_, 2), lift_z=round(float(z_min), 4))
        q_l = lift_path[-1]
        if z_need is not None and out["lift_z"] >= z_need - 1e-4:
            out.update(carry_mode="none_needed", carry=None); return lift_path, [q_l], out
        lo_t = np.array(CA.TABLE["center"]) - CA.TABLE["half"]; hi_t = np.array(CA.TABLE["center"]) + CA.TABLE["half"]; G = CA.CARRY_GRID
        pts = []
        for z in sorted(G["z"], reverse=True):
            row = []
            for x in G["x"]:
                for y in G["y"]:
                    clear = float(np.linalg.norm(np.maximum(np.maximum(lo_t - [x, y], [x, y] - hi_t), 0.0)))
                    if clear >= G["edge_clear"]: row.append((clear, (x, y, z)))
            pts += [p for _, p in sorted(row, reverse=True)]
        carry_path = None; ntry = 0
        for p in pts:
            if ntry >= 4: break
            ntry += 1; sc = PL.s1(q_l, qf_c, c_c, p, R)
            if sc["feasible"]: carry_path = [np.array(x) for x in sc["path"]]; out.update(carry_mode="s1", carry=p); break
        if carry_path is None:
            for p in pts:
                dkk = mujoco.MjData(T["mr"]); dkk.qpos[:] = q_l; dkk.qpos[PL.fq] = qf_c
                e_ = CA.arm_ik_w(T["mr"], dkk, PL.arm_q, PL.arm_d, PL.lo, PL.hi, hb, c_c, np.array(p), R, G["w_rot"])
                if e_[0] < G["ik_ok"]:
                    q_c = q_l.copy(); q_c[PL.arm_q] = dkk.qpos[PL.arm_q]
                    if PL.path_clear([q_l, q_c], qf_c)[0] >= B["clear_body"]: carry_path = [q_l, q_c]; out.update(carry_mode="arm", carry=p); break
        if carry_path is None: carry_path = [q_l]; out.update(carry_mode="none", carry=None)
        return lift_path, carry_path, out

    t = 0.0; s_ = 0
    while True:
        t = s_*dt
        if t >= t_end: break
        if plan is None and t >= B["T_PLAN"]:
            tw = time.time(); plan = make_plan(); t_plan_wall = time.time() - tw
            if plan_only or "fail" in plan:
                if "fail" in plan: info["fail_code"] = plan["fail"]
                break
            fam = fams[plan["aperture"]]["fam"]; rc = plan["reach"]; q_open = fam[0]["q"]; c_open = fam[0]["c"]
            for fn_ in ("thumb", "index"):
                b_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_id2name(T["mr"], mujoco.mjtObj.mjOBJ_BODY, hand_pp.prof[fn_]["b"]))
                pads[fn_] = (b_, np.asarray(hand_pp.padf(fn_, plan["e_pad"])[0], float))
            Ta = max(1.0, WB.plan_times(mp, kin, dict(path=rc["approach"])))
            fs_app = finger_schedule(qf_rest, q_open)
            ref.add_path("approach", rc["approach"], Ta, c_open, lambda tl, sv: fs_app(sv), t0=t)
            ref.add_path("descent", rc["descent"], max(B["T_DESC_MIN"], WB.plan_times(mp, kin, dict(path=rc["descent"]))), c_open, lambda tl, sv: q_open)
            q_g = rc["descent"][-1]
            def close_fn(tl):
                sv = 0.5 - 0.5*np.cos(np.pi*np.clip(tl/B["T_CLOSE"], 0, 1)); qf_, c_, p_ = fam_at(sv); return p_, plan["R"], c_
            ref.add_hold("close", q_g, B["T_CLOSE"], close_fn, lambda tl, sv: fam_at(0.5 - 0.5*np.cos(np.pi*np.clip(tl/B["T_CLOSE"], 0, 1)))[0])
            ref.add_hold("squeeze", q_g, B["T_SQ"], lambda tl: (p_c_of(len(fam) - 1), plan["R"], fam[-1]["c"]), lambda tl, sv: fam[-1]["q"])
            ev["t_close0"] = ref.segs[-2]["t0"]; ev["t_sq_end"] = ref.t_end(); t_end = ev["t_sq_end"] + 30.0
            if verbose: print(tag, "PLAN", json.dumps(dict(mode=rc["mode"], pose={k: (round(v, 4) if isinstance(v, float) else v) for k, v in plan["pose"].items()}, p_c=plan["p_c"].round(4).tolist(), n_tried=plan["n_tried"], n_s1=plan["n_s1"], T_app=round(Ta, 2), clear={k: v for k, v in rc.items() if k.startswith("clear")}, wall=round(t_plan_wall, 1))), flush=True)
        if plan is not None and not lifted and t >= ev["t_sq_end"]:
            tw = time.time(); lift_path, carry_path, lc = plan_lift_carry(t); t_lift_wall = time.time() - tw; lifted = True; plan["lift"] = lc
            c_c = fam[-1]["c"]; q_c = fam[-1]["q"]
            ref.add_path("lift", lift_path, max(B["T_LIFT_MIN"], WB.plan_times(mp, kin, dict(path=lift_path))), c_c, lambda tl, sv: q_c, t0=t)
            ev["t_lift_end"] = ref.t_end()
            ref.add_path("carry", carry_path, max(B["T_CARRY_MIN"], WB.plan_times(mp, kin, dict(path=carry_path))), c_c, lambda tl, sv: q_c)
            ev["t_carry_end"] = ref.t_end(); ref.add_hold("hold", ref.segs[-1]["q_end"], B["T_HOLD"], None, lambda tl, sv: q_c, point=c_c)
            t_end = ref.t_end(); ev["t_end"] = t_end
            if verbose: print(tag, "LIFT", json.dumps({k: v for k, v in lc.items()}, default=float), flush=True)
        k_c = int(round(t/WB.CTRL_DT, 6))
        if k_c != k_last:
            k_last = k_c; tc = k_c*WB.CTRL_DT; q_ref, inf, sv, seg, tl = ref.at(tc)
            h_ = WB.CTRL_DT; vref = (ref.at(tc + h_)[1][:2] - ref.at(tc - h_)[1][:2])/(2*h_); w0_ = np.sqrt(WB.G/max(inf[4], 0.2))
            q_full[:nq_r] = q_ref; ctl.q_stand = q_full.copy(); ctl.cp_offset = inf[:2] + vref/w0_; ctl.tilt_ref = inf[2:4]
            if seg is not None and seg["kind"] == "path" and 0.0 < sv < 1.0 and tc - regain_t >= 0.1:
                maps = B_.constrained_maps(mp, q_ref, ctl.feet)
                ctl.g_ap = 1.0/sum(maps[j]["com"][0] for j in ctl.j["ap"]); ctl.g_ar = 1.0/sum(maps[j]["com"][1] for j in ctl.j["ar"])
                ctl.g_hp = 1.0/sum(maps[j]["trunk"][0] for j in ctl.j["hp"]); ctl.g_hr = 1.0/sum(maps[j]["trunk"][1] for j in ctl.j["hr"]); regain_t = tc
            tg = ctl.targets(tc, d, fz_prev > 1.0)
            for a in left_f: tg[a] = q_st[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            qf_t = qf_rest if seg is None else seg["fingers"](tl, sv)
            tg[fa] = qf_t
            for a in T["held_body"]: tg[a] = q_ref[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            if k_c % WB.LOOP_EVERY == 0 and seg is not None:      # S1's world-frame hand loop, right hand
                qa = arm_q["right"]; ad = arm_d["right"]
                if seg["kind"] == "hold" and seg["hand_fn"] is not None: pr, Rr, pt = seg["hand_fn"](tl)
                else:
                    pt = seg["point"]; dk.qpos[:] = q_ref; mujoco.mj_kinematics(mp, dk); pr, Rr = WB.hand_pose(kin, dk, "right", pt)
                qk = qk + (q_ref[qa] - qref_prev); qref_prev = q_ref[qa].copy(); dc.qpos[:] = d.qpos[:nq_r]
                for _ in range(2):
                    dc.qpos[qa] = qk; mujoco.mj_kinematics(mp, dc); mujoco.mj_comPos(mp, dc)
                    p, Rm = WB.hand_pose(kin, dc, "right", pt); ep = pr - p; er = WB.rotvec(Rr @ Rm.T)
                    jp = np.zeros((3, mp.nv)); jr = np.zeros((3, mp.nv)); mujoco.mj_jac(mp, dc, jp, jr, p, kin.hand_body["right"])
                    Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e = np.concatenate([ep, WB.W_ROT*er])
                    dqk = np.linalg.solve(Ja.T @ Ja + WB.LOOP_DAMP**2*np.eye(7), Ja.T @ e + WB.LOOP_DAMP**2*(q_ref[qa] - qk)); qk = np.clip(qk + dqk, lo_arm, hi_arm)
                if sv >= 1.0:
                    dc.qpos[:] = d.qpos[:nq_r]; mujoco.mj_kinematics(mp, dc); mujoco.mj_comPos(mp, dc)
                    p, Rm = WB.hand_pose(kin, dc, "right", pt); ep = pr - p; er = WB.rotvec(Rr @ Rm.T)
                    jp = np.zeros((3, mp.nv)); jr = np.zeros((3, mp.nv)); mujoco.mj_jac(mp, dc, jp, jr, p, kin.hand_body["right"])
                    Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e = np.concatenate([ep, WB.W_ROT*er])
                    sag = np.clip(sag + WB.K_I*(Ja.T @ np.linalg.solve(Ja @ Ja.T + WB.LOOP_DAMP**2*np.eye(6), e)), -WB.CORR_MAX, WB.CORR_MAX)
                corr = qk + sag - q_ref[qa]
            for sd in WB.SIDES:
                cmd = q_ref[arm_q[sd]] + (corr if (sd == "right" and seg is not None) else 0.0)
                tg[arm_a[sd]] = np.clip(cmd, m.actuator_ctrlrange[arm_a[sd], 0], m.actuator_ctrlrange[arm_a[sd], 1])
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        ff = d.qfrc_bias
        for sd in WB.SIDES:
            for a, dof in zip(arm_a[sd], arm_d[sd]): d.ctrl[a] = np.clip(tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
        BI.backemf_brake(m, d, Sc); mujoco.mj_step(m, d); s_ += 1
        if (s_ - 1) % every: continue
        if L.blew_up(m, d, s_): st["nan"] = True; break
        # ---------------- monitors (v1's cloth monitors + S1's robot monitors)
        n = d.ncon; GE = d.contact.geom[:n]; FLX = d.contact.flex[:n]; rigid = (FLX[:, 0] < 0) & (FLX[:, 1] < 0); fz = 0.0
        for ci in np.where(rigid & ((GE[:, 0] == fl) | (GE[:, 1] == fl)))[0]:
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]; oth = GE[ci, 1] if GE[ci, 0] == fl else GE[ci, 0]
            if oth not in feet and oth in robot_geoms: st["nonfoot"] = True
        for ci in np.where(rigid)[0]:
            g1, g2 = int(GE[ci, 0]), int(GE[ci, 1])
            if g1 in robot_geoms and g2 in robot_geoms and (g1 in arm_geoms_r or g2 in arm_geoms_r) and st["self_contact"] is None:
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                if not (b1 in kin.arm_bodies["right"] and b2 in kin.arm_bodies["right"]): st["self_contact"] = (round(t, 3), kin.bname(b1), kin.bname(b2))
        fz_prev = fz; st["upright_min"] = min(st["upright_min"], float(d.xmat[tb][8]))
        if s_ % max(1, int(round(0.05/dt))) < every:
            fxy = [d.xpos[b][:2].copy() for b in foot_b]
            if foot_prev is not None: foot_path = [foot_path[i] + float(np.linalg.norm(fxy[i] - foot_prev[i])) for i in (0, 1)]
            foot_prev = fxy; qr_ = ref.at(t)[0]; dk.qpos[:] = qr_; mujoco.mj_kinematics(mp, dk)
            pel_drift = max(pel_drift, float(np.linalg.norm(d.xpos[pel][:2] - dk.xpos[pel][:2])))
            foot_disp = max(foot_disp, max(float(np.linalg.norm(fxy[i] - foot0[i])) for i in (0, 1)))
            tilt_dev = max(tilt_dev, float(np.arccos(np.clip(d.xmat[tb].reshape(3, 3)[:, 2] @ dk.xmat[tb].reshape(3, 3)[:, 2], -1, 1))))
        if s_ % max(1, int(round(0.02/dt))) < every: aud.update(m, d)
        hc, tc_ = L._flex_hand_contacts(m, d, fid, hand_geoms, {ids["tbl_twin"]})
        mine = (FLX[:, 0] == fid) | (FLX[:, 1] == fid); gk = np.where(FLX[:, 0] == fid, GE[:, 1], GE[:, 0])
        n_floor = int(np.sum(mine & (gk == ids["floor_twin"]))); n_tbl = len(tc_); n_body = int(np.sum(mine & np.isin(gk, other_robot)))
        X = d.flexvert_xpos[vadr:vadr + nvert]; Rh_ = d.xmat[hb].reshape(3, 3); ph_ = d.xpos[hb]; vin = sorted({v for c_ in hc for v in c_[1]})
        if plan is not None and "t_sq_end" in ev and z_grasp0 is None and vin and t >= ev["t_sq_end"] - 0.05: z_grasp0 = float(X[vin, 2].mean())
        if "t_carry_end" in ev and t >= ev["t_carry_end"] and P_set is None:
            P_set = sorted(set(vin))
            if P_set: P_rel0 = (X[P_set] - ph_) @ Rh_
        if P_set and t >= ev["t_carry_end"]:
            rel = (X[P_set] - ph_) @ Rh_; dv = np.linalg.norm(rel - P_rel0, axis=1); slip_mean = max(slip_mean, float(dv.mean())); slip_max = max(slip_max, float(dv.max()))
            if z_grasp0 is not None: rise_min_hold = min(rise_min_hold, float(X[P_set, 2].mean()) - z_grasp0)
        if "t_carry_end" in ev and t >= ev["t_carry_end"]:
            st["table_hold"] += n_tbl > 0; st["floor_hold"] += n_floor > 0; st["robot_cloth_hold"] += n_body > 0
        pm = 0.5*(d.xpos[thumb_b] + d.xpos[index_b])
        near = np.linalg.norm(X[:, :2] - pm[:2], axis=1) < 0.03; pad_row = {}
        if pads:
            pt_, pi_ = pad_pts(); pmid = 0.5*(pt_ + pi_); nr = np.linalg.norm(X[:, :2] - pmid[:2], axis=1) < 0.025
            pad_row = dict(pad_gap_mm=round(1000*float(np.linalg.norm(pt_ - pi_)), 1), pad_z_mm=round(1000*float(pmid[2] - TOP), 1),
                           above_pads_mm=round(1000*float(X[nr, 2].max() - pmid[2]), 1) if nr.any() else None,
                           vin_below_pads=int(np.sum(X[vin, 2] < pmid[2])) if vin else 0)
        if DUMP is not None and "t_close0" in ev and t >= ev["t_close0"] - 0.1 and s_ % max(1, int(round(0.025/dt))) < every:
            DUMP["t"].append(t); DUMP["X"].append(X.astype(np.float32).copy()); DUMP["hand"].append(ph_.copy()); DUMP["R"].append(Rh_.copy())
            DUMP["thumb"].append(d.xpos[thumb_b].copy()); DUMP["index"].append(d.xpos[index_b].copy()); DUMP["vin"].append(np.array(vin, int))
        row = dict(t=round(t, 3), n_hand=len(hc), fn_hand=round(sum(c_[2] for c_ in hc), 3), n_vert_hand=len(vin), n_table=n_tbl, n_floor=n_floor, n_body=n_body,
                   zmin_mm=round(1000*float(X[:, 2].min() - TOP), 1), zmax_mm=round(1000*float(X[:, 2].max() - TOP), 1),
                   grasp_rise_mm=round(1000*(float(X[vin, 2].mean()) - z_grasp0), 1) if (vin and z_grasp0 is not None) else None,
                   aperture_mm=round(1000*float(np.linalg.norm(d.xpos[thumb_b] - d.xpos[index_b])), 1), hand=[round(float(v), 3) for v in ph_],
                   slip_mean_mm=round(1000*slip_mean, 2), links=sorted({names[c_[0]] for c_ in hc}),
                   above_tips_mm=round(1000*float(X[near, 2].max() - min(d.xpos[thumb_b][2], d.xpos[index_b][2])), 1) if near.any() else None, **pad_row)
        if s_ % max(1, int(round(0.1/dt))) < every:
            trace.append(row)
            if verbose and s_ % max(1, int(round(0.5/dt))) < every: print(tag, json.dumps(row), flush=True)
        # early stop (declared; the verdict is unchanged): the outcome is decided once the hand has held no cloth for
        # B['early_s'] after the squeeze ended (lost), or the close ended with nothing in the hand (not captured)
        if "t_sq_end" in ev and t >= ev["t_sq_end"]:
            if hc: t_nohand = None
            elif t_nohand is None: t_nohand = t
            if t_nohand is not None and t - t_nohand >= B["early_s"]: early = round(t, 3); break
        if plan is not None and "t_close0" in ev:
            tts = [("pre_close", ev["t_close0"] - 0.01), ("closed", ev["t_sq_end"] - 0.01)]
            if "t_lift_end" in ev: tts += [("lift_end", ev["t_lift_end"] - 0.01), ("carry_end", ev["t_carry_end"] - 0.01), ("hold_end", ev["t_end"] - 2*dt*every)]
            for nm_, tt_ in tts:
                if nm_ not in snaps and t >= tt_:
                    snaps[nm_] = row
                    if record: states[nm_] = d.qpos.copy().round(6).tolist()
    # ---------------- verdict (v1's gates; the pelvis drift is measured from the planned pelvis, since S1 moves it on purpose)
    held_end = snaps.get("hold_end", {}).get("n_hand", 0) > 0; rise_lift = snaps.get("lift_end", {}).get("grasp_rise_mm")
    # support gates for whole-body motion (declared in prediction_addendum_smoke.json): S1's fall gate (torso tilt within
    # 0.35 rad of the PLANNED torso tilt; S1 pitches the torso forward on purpose), each foot's horizontal DISPLACEMENT
    # < 20 mm (v1's threshold; v1's cumulative path also integrates servo jitter over S1's long motions), pelvis drift from
    # the planned pelvis < 50 mm, no non-foot floor contact. v1's raw upright_min and foot path are still recorded.
    robot_ok = (not st["nonfoot"]) and tilt_dev < 0.35 and foot_disp < CA.GATES["foot_path"] and pel_drift < CA.GATES["pelvis_drift"]
    off_table = st["table_hold"] == 0 and st["floor_hold"] == 0
    lift_ok = rise_lift is not None and rise_lift >= 1000*CA.GATES["lift"] - 1e-6 and rise_min_hold >= CA.GATES["lift"] - 1e-6
    slip_ok = bool(P_set) and slip_mean < CA.GATES["slip_mean"]; fc = info["fail_code"]
    if fc == 0 and not plan_only:
        if st["nan"]: fc = 11
        elif plan is None or "t_sq_end" not in ev: fc = 12
        elif snaps.get("closed", {}).get("n_hand", 0) == 0 or snaps.get("closed", {}).get("n_vert_hand", 0) == 0: fc = 3
        elif snaps.get("lift_end", {}).get("n_hand", 0) == 0: fc = 4
        elif snaps.get("carry_end", {}).get("n_hand", 0) == 0: fc = 5
        elif not held_end: fc = 6
        elif not lift_ok: fc = 9
        elif not off_table: fc = 7
        elif not slip_ok: fc = 8
        elif not robot_ok: fc = 10
    pl = plan or {}; pose = pl.get("pose") or {}; rc = pl.get("reach") or {}; lc = pl.get("lift") or {}
    res = dict(seed=seed, dt=dt, softness=softness, strategy=strategy, passed=(fc == 0 and not plan_only), fail_code=fc, n_sites=pl.get("n_sites", 0), site_index=pl.get("site_index", -1),
               pose=dict(x=pose.get("x"), y=pose.get("y"), theta_deg=None if not pose else float(np.degrees(pose["theta"])), aperture_mm=None if not pose else 1000*pose["aperture"],
                         tilt_deg=pose.get("tilt_deg"), sign=pose.get("sign"), h_pred_mm=None if not pose else 1000*pose["h_pred"], crest_mm=None if not pose else 1000*pose["crest"]),
               reach_s1=None if not rc else int(rc["mode"] == "s1"), n_tried=pl.get("n_tried"), n_s1=pl.get("n_s1"),
               clear_body_mm=rc.get("clear_body_mm"), clear_arm_table_mm=rc.get("clear_arm_table_mm"), clear_hand_table_grasp_mm=rc.get("clear_hand_table_grasp_mm"),
               lift_s1=None if not lc else int(lc.get("lift_mode") == "s1"), carry_mode={"none_needed": 3, "s1": 2, "arm": 1, "none": 0}.get(lc.get("carry_mode"), -1),
               lift_z=lc.get("lift_z"), hang_length_mm=lc.get("L_h_mm"), z_need=lc.get("z_need"),
               closed_n_hand=snaps.get("closed", {}).get("n_hand"), closed_fn=snaps.get("closed", {}).get("fn_hand"), closed_aperture_mm=snaps.get("closed", {}).get("aperture_mm"),
               closed_above_tips_mm=snaps.get("closed", {}).get("above_tips_mm"), pre_close_above_tips_mm=snaps.get("pre_close", {}).get("above_tips_mm"),
               closed_above_pads_mm=snaps.get("closed", {}).get("above_pads_mm"), closed_pad_z_mm=snaps.get("closed", {}).get("pad_z_mm"),
               closed_pad_gap_mm=snaps.get("closed", {}).get("pad_gap_mm"), closed_vin_below_pads=snaps.get("closed", {}).get("vin_below_pads"),
               lift_end_n_hand=snaps.get("lift_end", {}).get("n_hand"), lift_end_fn=snaps.get("lift_end", {}).get("fn_hand"),
               grasp_rise_lift_mm=rise_lift, grasp_rise_min_hold_mm=None if not np.isfinite(rise_min_hold) else 1000*rise_min_hold,
               slip_mean_mm=1000*slip_mean, slip_max_mm=1000*slip_max, n_pinched=len(P_set or []), hold_end_n_hand=snaps.get("hold_end", {}).get("n_hand"),
               hold_end_fn=snaps.get("hold_end", {}).get("fn_hand"), hold_end_zmin_mm=snaps.get("hold_end", {}).get("zmin_mm"),
               hold_table_samples=st["table_hold"], hold_floor_samples=st["floor_hold"], hold_robot_body_samples=st["robot_cloth_hold"],
               upright_min=st["upright_min"], nonfoot=st["nonfoot"], foot_path_max_mm=1000*max(foot_path), foot_disp_max_mm=1000*foot_disp, tilt_dev_rad=tilt_dev, pelvis_drift_mm=1000*pel_drift, robot_ok=robot_ok,
               self_contact=st["self_contact"] is not None, nan=st["nan"], nvert=nvert, doubled=T["doubled"], crumple_height_mm=T["cr"]["height_mm"],
               early_stop_t=early, wall_s=time.time() - tw0, plan_wall_s=t_plan_wall, lift_plan_wall_s=t_lift_wall, sim_s=t, peak_rss_gb=L.peak_rss_gb())
    flat = CA.flatten(res)
    if DUMP is not None and DUMP["t"]:
        os.makedirs(os.path.dirname(dump) or ".", exist_ok=True)
        np.savez_compressed(dump, t=np.array(DUMP["t"]), X=np.array(DUMP["X"]), hand=np.array(DUMP["hand"]), R=np.array(DUMP["R"]), thumb=np.array(DUMP["thumb"]),
                            index=np.array(DUMP["index"]), vin=np.array(DUMP["vin"], dtype=object), faces=faces, events=json.dumps(ev))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        full = dict(flat=flat, fail=FAIL_B[fc], variant=variant or {}, tag=tag, B=B, code_hashes=code_hashes(), snaps=snaps, trace=trace, events=ev, audit=aud.summary(),
                    plan_log=[list(map(str, x)) for x in PL.log[:80]], sites=pl.get("sites"), lift=lc, self_contact=st["self_contact"],
                    reach={k: v for k, v in rc.items() if k.startswith(("clear", "mode", "ik", "s1"))}, crumple={k: v for k, v in T["cr"].items() if k not in ("qpos", "X")})
        if record:
            full["states"] = states; full["X_plan"] = np.asarray(pl["X_plan"]).round(4).tolist() if pl.get("X_plan") is not None else None
        json.dump(full, open(os.path.join(out_dir, f"{tag or f's{seed}_dt{dt}_{softness}'}.json"), "w"), indent=1, default=float)
    if verbose: print("RESULT", tag, FAIL_B[fc], json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in flat.items()}), flush=True)
    return flat


# ------------------------------------------------------------------------------------------------ Step A summary
def stepA_summary(write=True):
    """Markdown tables + JSON from results/cloth_acquire2/stepA (A1 drops, A2 holds, A3 world drops, A4 strip, A5 pad probe,
    A6 full lift)."""
    A = os.path.join(RES, "stepA"); L_ = []; J = {}
    def load(pat): return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(A, pat)))]
    for name in ("drops", "drops_v2"):
        rows = load(f"{name}/*.json")
        if not rows: continue
        L_ += [f"### A1 drops ({name})", "", "| setting | target | dt | stable | peak edge strain | final edge strain | deepest element distance mm (cloth-surface twin / cloth-limb) |", "|---|---|---|---|---|---|---|"]
        for sf in SOFTNESS:
            for tg in ("table", "floor", "limb"):
                for dt in (0.001, 0.0005):
                    rr = [r for r in rows if r["softness"] == sf and r["target"] == tg and abs(r["dt"] - dt) < 1e-9]
                    if not rr: continue
                    st = sum(bool(r["stable"]) for r in rr); ps = [r.get("max_edge_strain") for r in rr if r.get("max_edge_strain") is not None]
                    fs = [r.get("final_edge_strain") for r in rr if r.get("final_edge_strain") is not None]
                    tw = [r["audit"].get(f"cloth-{tg}_twin" if tg != "limb" else "cloth-robot", {}).get("min_dist_mm") for r in rr if r.get("audit")]
                    tw = [x for x in tw if x is not None]
                    L_.append(f"| {sf} | {tg} | {dt*1000:g} ms | {st}/{len(rr)} | {min(ps):.2f}-{max(ps):.2f} | {'' if not fs else f'{min(fs):.3f}-{max(fs):.3f}'} | {'' if not tw else f'{min(tw):.1f} .. {max(tw):.1f}'} |")
        L_.append("")
    rows = load("h2/*.json")
    if rows:
        L_ += ["### A2 H2 hold (pre-formed 4 cm fold, lift 10 cm, hold 3 s)", "", "| run | held | squeeze N (lift end / hold end) | hand penetration mm | slip mean / max mm | realised hand-cloth solimp | realised cloth-table solimp |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            a = r["audit"]; hp = a.get("cloth-hand", {}).get("params", [{}])[0].get("solimp"); tp = a.get("cloth-table_twin", {}).get("params", [{}])[0].get("solimp")
            L_.append(f"| {r['softness']} dt {r['dt']*1000:g} ms s{r['seed']} | {r['held']} | {r['fn_lift_end']:.1f} / {r['fn_hold_end']:.1f} | {r['pen_hand_min_mm']} | {r['slip_mean_mm']} / {r['slip_max_mm']} | {hp} | {tp} |")
        L_.append("")
    for name, lab in (("world", "A3 full laundry world drop, garments condim 4 (the world builder's), 1.5 s"), ("world_c3", "A3c3 full laundry world drop, garments condim 3 (the spec), 1.0 s")):
        rows = load(f"{name}/*.json")
        if not rows: continue
        L_ += [f"### {lab}", "", "| setting | seed | dt | garments | stable | blow-up at s | peak edge strain | wall s per sim s |", "|---|---|---|---|---|---|---|---|"]
        for r in rows: L_.append(f"| {r['softness']} | {r['seed']} | {r['dt']*1000:g} ms | {r.get('n_garments')} | {r['stable']} | {r.get('blowup_t') or ''} | {r.get('max_edge_strain')} | {r.get('wall_per_sim_s')} |")
        L_.append("")
    for fn, lab in (("strip_matrix.json", "A4 strip test (10 N / 30 N pads, 3.2 g strip): mean slide in 2 s, mm (falls = out of the pads)"), ("strip_load.json", "A4b strip capacity (10 N pads, 1 ms): mean slide in 2 s by strip mass")):
        f = os.path.join(A, fn)
        if not os.path.exists(f): continue
        rows = json.load(open(f)); L_ += [f"### {lab}", "", "| solimp | cone | squeeze N | dt | strip g | slide mm |", "|---|---|---|---|---|---|"]
        for r in rows: L_.append(f"| {tuple(r['solimp'])} | {r['cone']} | {r['squeeze']} | {r['dt']*1000:g} ms | {r['mass_g']} | {'falls' if r['fell'] else r['drop_mm']} |")
        L_.append("")
    rows = load("pad_probe/*.json") + load("pad_probe_squeeze/*.json")
    if rows:
        L_ += ["### A5 two-pad probe: H2's fold, whole garment lifted 35 cm in 1.5 s, hold 3 s", "", "| setting | pads | mesh | cone | squeeze limit N | cloth force at squeeze N | held | lost at rise mm | slip mm |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if "error" in r and r.get("held") is None: continue
            L_.append(f"| {r['softness']} | {r['pads']} | {r['spacing']*100:g} cm | {r.get('cone', 'pyramidal')} | {r['squeeze']} | {r['fn_squeeze']} | {r['held']} | {r['lost_rise_mm'] or ''} | {r['slip_mean_mm']} |")
        L_.append("")
    rows = load("h2_full_lift/*.json")
    if rows:
        L_ += ["### A6 H2 on the robot with the full garment lifted (35 cm in 1.5 s)", "", "| setting | cone | dt | held | squeeze at close N | hand penetration mm |", "|---|---|---|---|---|---|"]
        for r in rows: L_.append(f"| {r['softness']} | {r.get('cone', 'pyramidal')} | {r['dt']*1000:g} ms | {r['held']} | {r['fn_closed']} | {r['pen_hand_min_mm']} |")
        L_.append("")
    md = "\n".join(L_)
    if write: open(os.path.join(RES, "stepA", "summary_stepA.md"), "w").write(md + "\n")
    return md


# ------------------------------------------------------------------------------------------------ protocol (Step B)
SMOKE_SEEDS = list(range(50, 60)); DEV_SEEDS = list(range(10)); SEALED_SEEDS = list(range(200, 220)); SEALED_DRAW_SEED = 20261029
DTS = (0.001, 0.0005)
ARMS = ("mixed", "default")      # Step A's recommendation (see results/cloth_acquire2/RESULTS.md) and the paired control
CODE_FILES = ("src/engine/cloth_acquire2.py", "src/engine/cloth_acquire.py", "src/engine/laundry_world.py", "src/engine/precision_pinch.py",
              "src/engine/wholebody.py", "src/engine/core.py", "src/balance.py", "src/branch_i.py", "src/throw.py", "src/robot_bound.py")


def code_hashes():
    out = {}
    for f in CODE_FILES:
        fn = os.path.join(ROOT, f)
        if os.path.exists(fn): out[f] = hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16]
    return out


def sealed_draws():
    """Frozen draw (SEALED_DRAW_SEED), one variant per sealed seed: the spec's adversarial garment classes that apply at table
    height (size x0.7-1.3, areal density 0.15-0.40, bending x0.5-2, doubled over on a quarter of the draws) and the simulator
    randomization (cloth friction 0.6-1.0, solref x0.8-1.25, vertex radius x0.75-1.25), jointly."""
    rng = np.random.default_rng(SEALED_DRAW_SEED); out = []
    for s in SEALED_SEEDS:
        out.append(dict(seed=s, variant=dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                                             bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), doubled=bool(rng.uniform() < 0.25),
                                             friction=round(float(rng.uniform(0.6, 1.0)), 3), solref=round(float(rng.uniform(0.8, 1.25)), 3),
                                             radius=round(float(rng.uniform(0.75, 1.25)), 3))))
    return out


def _job(a):
    seed, dt, softness, variant, tag, out_dir = a
    fn = os.path.join(out_dir, f"{tag}.json")
    if os.path.exists(fn): return json.load(open(fn))["flat"]
    try:
        return run_one(seed, dt, softness, variant=variant, tag=tag, out_dir=out_dir, verbose=False, record=True)
    except Exception:
        import traceback
        r = dict(seed=seed, dt=dt, softness=softness, passed=0, fail_code=12); os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(flat=r, fail="setup", error=traceback.format_exc(), variant=variant or {}, tag=tag), open(fn, "w"), indent=1)
        return r


def run_set(jobs, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    for (seed, dt, sf, variant, tag, od) in jobs: crumple(seed, variant)     # crumples first, serially (cached)
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for j, r in zip(jobs, ex.map(_job, jobs)):
            out.append(r); print("DONE", j[4], FAIL_B[int(r["fail_code"])], f"wall {r.get('wall_s', 0):.0f}s", time.strftime("%H:%M:%S"), flush=True)
    return out


def set_jobs(name, seeds_variants, softs=ARMS):
    od = os.path.join(RES, name)
    return [(sd, dt, sf, v, f"s{sd}_dt{dt}_{sf}", od) for sd, v in seeds_variants for sf in softs for dt in DTS]


def _arm(R):
    """The softness arm of a trial record (flatten() drops strings; the tag is s<seed>_dt<dt>_<softness>)."""
    return R["flat"].get("softness") if isinstance(R["flat"].get("softness"), str) else R.get("tag", "").split("_")[-1]


def mechanism(R):
    """Mechanism label of a trial (reporting only; the gate verdict is fail_code). robot_fall: torso tilt > 0.35 rad from
    the plan or non-foot floor contact, with no cloth captured; strong / weak capture: >= 1 N and >= 10 hand contacts at
    the end of the squeeze; then the phase in which the cloth was lost."""
    fl = R["flat"]; f = R.get("fail", "")
    if f in ("no_gather", "no_reachable_gather", "setup", "nan"): return f
    fell = (fl.get("tilt_dev_rad") or 0) > 0.35 or bool(fl.get("nonfoot"))
    strong = (fl.get("closed_fn") or 0) >= 1.0 and (fl.get("closed_n_hand") or 0) >= 10
    if fell and not strong: return "robot_fall_before_grasp"
    if f == "not_captured" or not strong: return "not_captured_or_weak"
    if f == "pass": return "pass"
    return {"lost_in_lift": "strong_capture_lost_in_lift", "lost_in_carry": "strong_capture_lost_in_carry", "lost_in_hold": "strong_capture_lost_in_hold"}.get(f, f)


def summarize_set(name):
    from engine import cloth_acquire as CA
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "s*.json")))]
    for R in rows: R["flat"]["softness"] = _arm(R)
    S = {}
    for sf in sorted({r["flat"].get("softness") for r in rows if "softness" in r["flat"]}):
        for dt in DTS:
            rr = [r for r in rows if r["flat"].get("softness") == sf and abs(r["flat"]["dt"] - dt) < 1e-9]; k = sum(int(r["flat"]["passed"]) for r in rr)
            fails = {}
            for r in rr:
                if not r["flat"]["passed"]: fails[r["fail"]] = fails.get(r["fail"], 0) + 1
            mech = {}
            for r in rr: mech[mechanism(r)] = mech.get(mechanism(r), 0) + 1
            S[f"{sf}_dt{dt}"] = dict(n=len(rr), passed=k, rate=None if not rr else round(k/len(rr), 3), wilson95=CA.wilson(k, len(rr)), fails=fails, mechanisms=mech,
                                     wall_mean_s=None if not rr else round(float(np.mean([r["flat"].get("wall_s", 0) for r in rr])), 1),
                                     wall_sum_s=round(float(np.sum([r["flat"].get("wall_s", 0) for r in rr])), 1))
        both = {}
        for r in rows:
            if r["flat"].get("softness") == sf: both.setdefault(r["flat"]["seed"], []).append(int(r["flat"]["passed"]))
        kb = sum(all(v) and len(v) == len(DTS) for v in both.values()); S[f"{sf}_both_dt"] = dict(n=len(both), passed=kb, wilson95=CA.wilson(kb, len(both)))
    json.dump(S, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1)
    return S


def set_table(name):
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, name, "s*.json"))):
        R = json.load(open(f)); fl = R["flat"]; rows.setdefault(int(fl["seed"]), {})[(_arm(R), fl["dt"])] = (R, fl)
    def g(fl, k, nd=0):
        v = fl.get(k); return "" if v is None or (isinstance(v, float) and v != v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    L_ = ["| seed | variant | mixed 1 ms | mixed 0.5 ms | default 1 ms | default 0.5 ms | aperture / tilt / h_pred mm | reach | cloth above tips at close mm (mixed / default, 1 ms) | squeeze N at close | rise mm at lift end |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sd in sorted(rows):
        by = rows[sd]; any_ = next(iter(by.values()))[0]; v = any_.get("variant", {})
        vs = ", ".join(f"{k} {v[k]}" for k in ("size", "areal_density", "bend", "doubled", "friction", "solref", "radius") if k in v) or "towel"
        cell = lambda sf, dt: by.get((sf, dt), (None, None))[0]["fail"] if (sf, dt) in by else ""
        _, f1 = by.get(("mixed", 0.001), (None, {})); _, f2 = by.get(("default", 0.001), (None, {}))
        L_.append(f"| {sd} | {vs} | {cell('mixed', 0.001)} | {cell('mixed', 0.0005)} | {cell('default', 0.001)} | {cell('default', 0.0005)} | "
                  f"{g(f1, 'pose.aperture_mm')} / {g(f1, 'pose.tilt_deg')} / {g(f1, 'pose.h_pred_mm')} | {'S1' if f1.get('reach_s1') == 1 else ('arm' if f1.get('reach_s1') == 0 else '')} | "
                  f"{g(f1, 'closed_above_tips_mm')} / {g(f2, 'closed_above_tips_mm')} | {g(f1, 'closed_fn', 1)} / {g(f2, 'closed_fn', 1)} | {g(f1, 'grasp_rise_lift_mm')} / {g(f2, 'grasp_rise_lift_mm')} |")
    return "\n".join(L_)


PREDICTION = dict(
    strategy=("gather (scrunch-pinch at table level). Perception privileged: garment vertex positions at t = 1.0 s. Heightfield = v1's "
              "upper envelope. For every pad centre on raised cloth (10 mm grid), 12 opposition angles, thumb side, approach tilt "
              "(0, +-20, +-40 deg) and open aperture (60, 80, 100 mm): the open Dex3 (own collision mesh) posed with its lowest tip "
              "point 2 mm above the table; feasible if every non-tip point clears the heightfield by 2 mm and every tip point clears it "
              "or lands on bare table / one flat layer. Gatherable material = arc length of the RAISED cloth profile between the pads "
              "(three lines across the pad width); predicted fold height h = arc / 2. Sites: NMS 25 mm over centres, ordered by "
              "min(h, 50 mm) in 5 mm buckets, then smaller aperture, smaller tilt, larger h; h >= 30 mm. Walk sites (4 poses each); "
              "take the first the robot reaches (arm-only IK on the standing body, else S1 whole body; v1's via list above the table; "
              "pre-grasp 10 cm up; vertical descent) with arm-body >= 5 mm, arm-table >= 10 mm, hand-table >= 10 mm on the approach "
              "and >= 0.5 mm at the grasp. Close along PP.synth's family over 1 s with the lowest tip held 2 mm above the table, "
              "squeeze 0.4 s. LIFT-TO-CLEAR: straight up to max(15 cm, the height where the garment's hanging length (mesh "
              "geodesic from the pinched vertices) clears the table top by 3 cm), S1; if unreachable, v1's side carry grid. Hold 3 s."),
    execution="S1 controller (wholebody.run_target's loop, multi-segment), Dex3 fingers PP servo at rated torque, CG 300, fresh plant per dt",
    arms=dict(mixed="Step A's candidate recommendation (stiff skin contact, default surfaces), A3 pending at the time of writing; the tie-break "
                    "in PREREG.md (Change A-1) picks mixed over stiff whenever both are admissible", default="paired control (MuJoCo default everywhere; v1, laundry world)"),
    perception="privileged: simulated vertex positions at planning time (t = 1.0 s) and, for the hanging length, the pinched vertices at the end of the squeeze",
    gates="v1's: grasp-point rise >= 15 cm at lift end and through the hold; no cloth-table and no cloth-floor contact during the hold; hand still holding at hold end; mean grasp-point slip < 5 mm over the 3 s hold; robot: no non-foot floor contact, torso upright > 0.85, each foot's path < 20 mm, pelvis drift < 50 mm from the PLANNED pelvis (S1 moves it on purpose). Both dt, fresh plants.",
    expected=dict(
        dev=dict(mixed=dict(dt1=0.25, dt05=0.25, range=(0.0, 0.6)), default=dict(dt1=0.15, dt05=0.15, range=(0.0, 0.5))),
        sealed=dict(mixed=dict(dt1=0.15, dt05=0.15, range=(0.0, 0.45)), default=dict(dt1=0.10, dt05=0.10, range=(0.0, 0.4))),
        reasoning=("Factors (guessed, before any rollout; one plan-only check on smoke seed 50 found an arm-only gather plan, aperture 60, h 50 mm): "
                   "a reachable gather plan 0.8; capture (the tips sweep the raised cloth together along the table without riding over it "
                   "or pushing the heap out along the pad axis) 0.65; held through the lift-to-clear 0.7 under mixed (an H2-like fold under "
                   "the contact that holds H2 with 27-42 N) and 0.5 under default (v1's losses were under default); lift height / carry "
                   "reachable and no table contact 0.8; slip < 5 mm 0.7 under mixed (H2 mixed slipped 0.6-4.7 mm) and 0.85 under default "
                   "(0.8-0.9 mm); robot gates 0.9. Product ~0.2 mixed, ~0.15 default. No systematic dt effect. Sealed lower: doubled "
                   "garments (wide flat crumples), size x1.3 garments need more lift height, light / small-radius garments."),
        softness_effect="mixed - default ~ +0.1 in pass rate, through fewer lost_in_lift; offset partly by more slip"),
    seeds=dict(smoke=SMOKE_SEEDS, dev=DEV_SEEDS, sealed=SEALED_SEEDS, sealed_draw_seed=SEALED_DRAW_SEED),
    note="Smoke seeds 50-59 are for construction only. An addendum is written after smoke and before dev; dev and sealed seeds are never used to develop.")


def mech_table(name):
    """Reporting only (added after the sealed run; the rollout path is unchanged): one row per garment, the mechanism label
    per arm x dt (LIFT = strong capture lost in the lift, weak = weak or no capture, FALL = robot fall before the grasp,
    noplan = no reachable gather), with the capture numbers under each arm at 1 ms."""
    man = os.path.join(RES, name, "manifest.json"); V = {d["seed"]: d["variant"] for d in json.load(open(man))["draws"]} if os.path.exists(man) else {}
    by = {}
    for f in glob.glob(os.path.join(RES, name, "s*.json")):
        R = json.load(open(f)); by.setdefault(int(R["flat"]["seed"]), {})[(_arm(R), R["flat"]["dt"])] = R
    ab = {"strong_capture_lost_in_lift": "LIFT", "not_captured_or_weak": "weak", "robot_fall_before_grasp": "FALL", "no_reachable_gather": "noplan"}
    L_ = ["| seed | garment | mixed 1 ms | mixed 0.5 ms | default 1 ms | default 0.5 ms | reach | aperture mm | squeeze at close N (mixed / default) | cloth above pads mm (mixed / default) | max grasp rise mm (mixed / default) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    def rise(R):
        v = [x["grasp_rise_mm"] for x in R["trace"] if x.get("grasp_rise_mm") is not None] if R else []
        return "" if not v else f"{max(v):.0f}"
    def g(R, k, nd=0):
        v = None if R is None else R["flat"].get(k); return "" if v is None or (isinstance(v, float) and v != v) else f"{v:.{nd}f}"
    for sd in sorted(by):
        c = by[sd]; v = V.get(sd, {}); gs = "towel" if not v else f"x{v['size']:.2f}, {v['areal_density']:.2f} kg/m2, bend x{v['bend']:.2f}{', doubled' if v['doubled'] else ''}, mu {v['friction']:.2f}, solref x{v['solref']:.2f}, r x{v['radius']:.2f}"
        cells = [ab.get(mechanism(c[k]), mechanism(c[k])) if k in c else "" for k in (("mixed", 0.001), ("mixed", 0.0005), ("default", 0.001), ("default", 0.0005))]
        m1, d1 = c.get(("mixed", 0.001)), c.get(("default", 0.001)); rs = None if m1 is None else m1["flat"].get("reach_s1")
        L_.append(f"| {sd} | {gs} | " + " | ".join(cells) + f" | {'S1' if rs == 1 else ('arm' if rs == 0 else '')} | {g(m1, 'pose.aperture_mm')} | {g(m1, 'closed_fn', 1)} / {g(d1, 'closed_fn', 1)} | "
                  f"{g(m1, 'closed_above_pads_mm')} / {g(d1, 'closed_above_pads_mm')} | {rise(m1)} / {rise(d1)} |")
    md = "\n".join(L_); open(os.path.join(RES, f"mechanisms_{name}.md"), "w").write(md + "\n"); return md


def main(a):
    if a and a[0] == "mech": print(mech_table(a[1])); return
    if a and a[0] in ("drops", "drop1", "h2", "world", "world_c3", "h2full", "probe", "probe1", "strip", "s1cone", "probe_sq", "strip_load"): return main_stepA(a)
    if a and a[0] in ("smoke", "dev"):     # smoke|dev [workers] [name] [softness,...]
        w = int(a[1]) if len(a) > 1 else 4; name = a[2] if len(a) > 2 else a[0]; softs = tuple(a[3].split(",")) if len(a) > 3 else ARMS
        seeds = SMOKE_SEEDS if a[0] == "smoke" else DEV_SEEDS
        if a[0] == "dev" and not os.path.exists(os.path.join(RES, "prediction.json")): sys.exit("write prediction.json first")
        run_set(set_jobs(name, [(s, None) for s in seeds], softs), w); print(json.dumps(summarize_set(name), indent=1)); return
    if a and a[0] == "sealed":
        w = int(a[1]) if len(a) > 1 else 4; od = os.path.join(RES, "sealed"); man = os.path.join(od, "manifest.json")
        if os.path.exists(man): sys.exit(f"sealed set already run (manifest {man}); a sealed set is used once")
        if not os.path.exists(os.path.join(RES, "prediction.json")): sys.exit("write prediction.json first")
        os.makedirs(od, exist_ok=True); draws = sealed_draws()
        json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=code_hashes(), draw_seed=SEALED_DRAW_SEED, arms=ARMS, draws=draws, B=B), open(man, "w"), indent=1, default=float)
        run_set(set_jobs("sealed", [(dr["seed"], dr["variant"]) for dr in draws]), w); print(json.dumps(summarize_set("sealed"), indent=1)); return
    if a and a[0] in ("predict", "addendum"):     # predict | addendum <name>: written once each, with the code hashes
        fn = os.path.join(RES, "prediction.json" if a[0] == "predict" else f"prediction_addendum_{a[1]}.json")
        if os.path.exists(fn): sys.exit(f"{fn} exists; a prediction is written once")
        body = PREDICTION if a[0] == "predict" else json.load(open(a[2]))
        json.dump(dict(body, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=code_hashes(), B=B), open(fn, "w"), indent=1, default=float); print(open(fn).read()); return
    if a and a[0] == "summary": print(json.dumps(summarize_set(a[1]), indent=1)); return
    if a and a[0] == "summaryA": print(stepA_summary()); return
    if a and a[0] == "precrumple":      # sealed crumples (v1's frozen generator), so the sealed run does not wait on them serially
        for dr in sealed_draws(): cr = crumple(dr["seed"], dr["variant"]); print(dr["seed"], "attempt", cr["attempt"], flush=True)
        return
    if a and a[0] == "table": print(set_table(a[1])); return
    if a and a[0] == "one":     # one <seed> <dt> <softness> [tag] [json variant] [plan_only]
        v = json.loads(a[5]) if len(a) > 5 and a[5] not in ("-", "") else None; tag = a[4] if len(a) > 4 else f"s{a[1]}_dt{a[2]}_{a[3]}"
        return run_one(int(a[1]), float(a[2]), a[3], variant=v, tag=tag, out_dir=os.path.join(RES, "scratch"), record=True, plan_only=len(a) > 6 and a[6] == "plan",
                       dump=os.path.join(RES, "scratch", tag + "_dump.npz") if len(a) > 6 and a[6] == "dump" else None)
    print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
