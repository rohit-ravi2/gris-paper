"""Mesh A/B: the substrate decision test for the laundry program (2026-10-28). Pre-registration: results/mesh_ab/PREREG.md.

Question: does a 1 cm cloth mesh remove S2's small-welded-patch no_damage failures, so cloth work can stay in MuJoCo?

Arms: the frozen S2 v3 construction (cloth_acquire3.run_one, unchanged) on the S2 towel at 2 cm spacing (all prior work) and at
1 cm spacing, the same physical garment. Changed at 1 cm (inside the worker process only; no file is edited):
  * laundry_world.GARMENT['spacing'] 0.02 -> 0.01. Size, areal density (flexcomp mass = total mass, split equally per vertex, so
    the per-vertex mass falls 336/1271), bending material (shell plugin E, nu, t), edge-constraint softness, cloth contact and
    the CG 300 solver are unchanged. Flex radius (the cloth's contact half-thickness) stays 3 mm: it is a physical thickness, and
    the capture gap (layers x 2 r + 3 mm) must keep its physical value.
  * cloth_attach.ATT['n_slots'] 48 -> 192: the same maximum welded AREAL extent (48 x 4 cm^2 = 192 x 1 cm^2).
  * the crumple pins the same physical material point (the 2 cm protocol's vertex, located on the 1 cm grid, which contains the
    2 cm grid), instead of the index rule floor(pin x nvert), which would pin another point. At 2 cm this is the protocol itself
    (checked against S2 v3's cached crumples by `check`).
Both arms: cloth_acquire3.Monitor replaced (in-process) by MonitorU, whose no_damage zone is the 2026-10-28 UNION (2 cm of a
gripping fingertip, or of the welded patch while welding); graded by cloth_acquire3.grade unchanged.

usage: PYTHONPATH=src .venv/bin/python src/engine/mesh_ab.py one <seed> <dt> <2cm|1cm> [tag]   one table trial (scratch/)
       ... check                       2 cm crumple reproduction + parameter table + cantilever bending check
       ... ab [workers] [n_seeds]      the A/B: dev seeds 0..n-1, both arms, both dt
       ... floor [workers] [n_seeds]   exploratory: 1 cm floor (cloth_acquire4.run_floor), seeds 0..n-1, both dt
       ... summary                     tables + the decision rule -> results/mesh_ab/summary.json, table_ab.md"""
import sys, os, json, time, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "mesh_ab")
SPACING = {"2cm": 0.02, "1cm": 0.01}
BASE_SPACING = 0.02
BASE_SLOTS = 48                       # cloth_attach.ATT['n_slots'] as frozen (2 cm)
DTS = (0.001, 0.0005)
DEV_SEEDS = list(range(10))
FLOOR_SEEDS = list(range(5))
SMOKE_SEED = 50
ARMS = ("2cm", "1cm")
RULE = dict(nd_factor=0.5, both_margin=3)     # PREREG: STAY iff r1 <= 0.5 r2 and k1 >= k2 + 3 (of 10)


def n_slots(sp):
    """Slot pool with the same welded areal cap as the frozen 48 slots at 2 cm."""
    return int(round(BASE_SLOTS*(BASE_SPACING/sp)**2))


# ------------------------------------------------------------------------------------------------ garment at a spacing
def garment(sp, variant=None):
    """(garment dict, contact dict, doubled) of the S2 garment at spacing sp: cloth_acquire.resolve_variant with only the spacing
    changed."""
    from engine import cloth_acquire as CA, laundry_world as L
    old = L.GARMENT["spacing"]; L.GARMENT["spacing"] = sp
    try: return CA.resolve_variant(variant)
    finally: L.GARMENT["spacing"] = old


def compile_garment(sp, pos=(0, 0, 1.0), variant=None):
    from engine import laundry_world as L
    g, c, _ = garment(sp, variant)
    xml = f'<mujoco><compiler angle="radian"/>{L.EXT}<worldbody>{L.garment_xml("cloth", g, pos=pos, contact=c)}</worldbody></mujoco>'
    return L.compile_xml(xml, pad_keys=False), g, c


def capture_thresholds(m, mu=0.8, layers=1):
    """The attachment's capture thresholds read from a compiled model exactly as cloth_attach.Attachment reads them: garment mass
    M (sum of the vertex bodies), N_req = margin M g0 / (2 mu), gap limit layers x 2 r + gap_tol, candidate radius, slack and
    depth (in metres)."""
    from engine import cloth_attach as AT
    P = AT.ATT; va = int(m.flex_vertadr[0]); nv = int(m.flex_vertnum[0]); M = float(m.body_mass[m.flex_vertbodyid[va:va + nv]].sum()); r = float(m.flex_radius[0])
    return dict(M=M, N_req=P["margin"]*M*AT.G0/(2*mu), gap_max=max(layers, 1)*2*r + P["gap_tol"], near=P["near"], slack=P["slack_r"]*r, deep=P["deep_r"]*r,
                F_rated=P["F_rated"], r=r)


# ------------------------------------------------------------------------------------------------ crumple: same physical pin
def pin_vertex(seed, sp, variant=None, attempt=0):
    """The vertex of the sp-grid at the material point the 2 cm protocol pins (cloth_acquire.make_crumple: index floor(pin x nvert)
    on the 2 cm grid). Grids share their centre and extent, so the 2 cm vertex is a vertex of the 1 cm grid."""
    from engine import cloth_acquire as CA
    sp_ = CA.drop_spec(seed, attempt)
    m2, _, _ = compile_garment(BASE_SPACING, variant=variant); d2 = mujoco.MjData(m2); mujoco.mj_forward(m2, d2)
    n2 = int(m2.flex_vertnum[0]); p = d2.flexvert_xpos[int(min(n2 - 1, np.floor(sp_["pin"]*n2)))].copy()
    if sp == BASE_SPACING: return int(min(n2 - 1, np.floor(sp_["pin"]*n2))), 0.0
    m1, _, _ = compile_garment(sp, variant=variant); d1 = mujoco.MjData(m1); mujoco.mj_forward(m1, d1)
    X = d1.flexvert_xpos[:int(m1.flex_vertnum[0])]; i = int(np.argmin(np.linalg.norm(X - p, axis=1))); return i, float(np.linalg.norm(X[i] - p))


def crumple_phys(seed, variant=None, cache=True):
    """cloth_acquire.make_crumple (S2's hang-and-lower crumple, DROP_T), with the pinned vertex at the protocol's physical material
    point (pin_vertex) at the current spacing (laundry_world.GARMENT['spacing']). Every other line is make_crumple's. Cached under
    results/mesh_ab/crumples/sp<mm>/."""
    from engine import cloth_acquire as CA, laundry_world as L
    DROP_T, TABLE = CA.DROP_T, CA.TABLE; sp_now = float(L.GARMENT["spacing"])
    g, c, doubled = CA.resolve_variant(variant); key = hashlib.sha1(json.dumps([seed, variant or {}, DROP_T, sp_now, "physpin"], sort_keys=True).encode()).hexdigest()[:12]
    fn = os.path.join(RES, "crumples", f"sp{int(round(sp_now*1000))}mm", f"seed{seed}_{key}.npz")
    if cache and os.path.exists(fn):
        z = np.load(fn, allow_pickle=True); return json.loads(str(z["meta"])) | dict(qpos=z["qpos"], X=z["X"])
    for att in range(DROP_T["max_attempts"]):
        sp = CA.drop_spec(seed, att); pos = (sp["release_xy"][0] - sp["drift"][0], sp["release_xy"][1] - sp["drift"][1], TABLE["top"] + DROP_T["start_h"])
        euler = (0.0, 0.0, sp["yaw"]); m = L.compile_xml(CA.drop_xml(g, c, pos, euler), pad_keys=False)
        m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        vadr = int(m.flex_vertadr[0]); nvert = int(m.flex_vertnum[0])
        if doubled: CA._set_vertices(m, d, vadr, nvert, CA._fold_half(m, d, vadr, nvert))
        X0 = d.flexvert_xpos[vadr:vadr + nvert].copy(); ip, pin_err = pin_vertex(seed, sp_now, variant, att)
        b_ = int(m.flex_vertbodyid[vadr + ip]); j0 = int(m.body_jntadr[b_]); qa = [int(m.jnt_qposadr[j0 + k]) for k in range(3)]; da = [int(m.jnt_dofadr[j0 + k]) for k in range(3)]
        Rb = d.xmat[b_].reshape(3, 3); A = np.stack([Rb @ m.jnt_axis[j0 + k] for k in range(3)], 1); q_pin0 = d.qpos[qa].copy(); p0 = X0[ip].copy()
        p_rel = np.array([sp["release_xy"][0], sp["release_xy"][1], 0.0]); dt = m.opt.timestep
        z_end = TABLE["top"] + sp["release_h"]
        T_low = (p0[2] - z_end)/DROP_T["v_lower"]; n_pin = int(round((DROP_T["hang_T"] + T_low)/dt))
        def pin_target(t):
            if t < DROP_T["hang_T"]: return p0, np.zeros(3)
            f = min(1.0, (t - DROP_T["hang_T"])/T_low); tgt = p0 + f*(np.array([p_rel[0], p_rel[1], z_end]) - p0)
            return tgt, (np.array([p_rel[0], p_rel[1], z_end]) - p0)/T_low*(f < 1.0)
        n_max = n_pin + int(round(DROP_T["T_max"]/dt)); bad = False; s_ = 0; vmax = np.inf; t0 = time.time()
        for s_ in range(n_max):
            if s_ < n_pin:
                tgt, vel = pin_target(s_*dt); dq = np.linalg.solve(A, tgt - p0)
                d.qpos[qa] = q_pin0 + dq; d.qvel[da] = np.linalg.solve(A, vel)
            mujoco.mj_step(m, d)
            if s_ % 50 == 49:
                if L.blew_up(m, d, s_ + 1): bad = True; break
                if s_ >= n_pin:
                    vmax = float(np.abs(d.qvel).max())
                    if (s_ - n_pin + 1)*dt >= DROP_T["T_min"] and vmax < DROP_T["v_settled"]: break
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); frac = CA.on_table_frac(X)
        meta = dict(seed=seed, variant=variant or {}, attempt=att, pos=pos, euler=euler, spec=sp, pin_vertex=ip, pin_err_m=pin_err, spacing=sp_now, T=round((s_ + 1)*dt, 3),
                    vmax_end=vmax, unstable=bad, on_table=frac, nvert=nvert, wall=round(time.time() - t0, 1),
                    height_mm=round(1000*float(X[:, 2].max() - TABLE["top"]), 1))
        if not bad and frac >= DROP_T["on_table_min"]: break
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn, qpos=d.qpos.copy(), X=X, meta=json.dumps(meta))
    return meta | dict(qpos=d.qpos.copy(), X=X)


# ------------------------------------------------------------------------------------------------ the union-zone monitor
def _mon_base():
    from engine import cloth_acquire3 as C3
    return getattr(C3, "_Monitor_v3", None) or C3.Monitor


def weld_zone(X, E, W, zone=None):
    from engine import cloth_acquire4 as C4
    return C4.weld_zone(X, E, W, zone)


def make_monitor_class():
    """S2 v3's Monitor with no_damage's zone = the UNION (decision 2026-10-28, corrected): edges within 2 cm of a gripping fingertip
    (S2 v3's grasp_zone) OR, while welding, within 2 cm of the welded patch (S2 v4's weld_zone). strain_out / strain_in / n_exempt
    use the union; strain_out_tip and strain_out_patch keep each zone alone (reference); n_weld = welded vertices."""
    from engine import cloth_acquire3 as C3
    base = _mon_base(); C3._Monitor_v3 = base

    class MonitorU(base):
        COLS = base.COLS + ("strain_out_tip", "strain_out_patch", "n_weld", "worst_out_tip_dist_u")
        def sample(self, m, d):
            t = float(d.time)
            if t < self.next - 1e-9: return
            X = d.flexvert_xpos[self.vadr:self.vadr + self.nvert]
            ev = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1)/self.e0 - 1
            grip = self.gripping(); wv = [v for _, v, _ in self.att.weld] if self.att.engaged else []
            tips = [(d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T, d.geom_xpos[g].copy()) for g, V in zip(self.att.pg, self.tipV)] if grip else []
            ez_t = C3.grasp_zone(X, self.E, tips); ez_p = weld_zone(X, self.E, X[wv]) if wv else np.zeros(len(self.E), bool)
            ez = ez_t | ez_p
            o_t = C3.strain_split(ev, ez_t)[0]; o_p = C3.strain_split(ev, ez_p if wv else ez_t)[0]
            out_max, in_max = C3.strain_split(ev, ez); d_tip = -1.0
            if out_max > C3.GATE["strain"] and (~ez).any() and tips:
                e_w = np.where(~ez)[0][int(np.argmax(ev[~ez]))]
                d_tip = float(min(C3.seg_dist(W, X[self.E[e_w, 0]][None], X[self.E[e_w, 1]][None]).min() for W, _ in tips))
            n0 = len(self.rows); base.sample(self, m, d)
            if len(self.rows) == n0: return
            r = list(self.rows[-1]); r[4] = round(out_max, 5); r[5] = round(in_max, 5); r[7] = int(ez.sum())
            self.rows[-1] = tuple(r) + (round(o_t, 5), round(o_p, 5), len(wv), round(d_tip, 4))
    return MonitorU


# ------------------------------------------------------------------------------------------------ process set-up
_SET = {}


def setup_process(arm):
    """In this worker process only: the spacing, the slot pool, the physical-pin crumple and the union monitor (see module doc)."""
    from engine import laundry_world as L, cloth_attach as AT, cloth_acquire2 as C2, cloth_acquire3 as C3
    sp = SPACING[arm]
    if _SET.get("arm") not in (None, arm): raise RuntimeError(f"process already set up for {_SET['arm']}")
    L.GARMENT["spacing"] = sp; AT.ATT["n_slots"] = n_slots(sp)
    C3.setup_process()                      # attachment slot pool (reads ATT['n_slots'] at transplant time), FIX v2, rigid friction
    C2.crumple = crumple_phys
    if "mon" not in _SET: _SET["mon"] = make_monitor_class()
    C3.Monitor = _SET["mon"]; _SET["arm"] = arm
    return sp


# ------------------------------------------------------------------------------------------------ one trial
def weld_stats(R, mon):
    """Lifted flag and welded-vertex numbers from the monitor series (PREREG definitions)."""
    ev = R.get("events") or {}; t = np.asarray(mon["t"], float); eng = np.asarray(mon["engaged"], float); nw = np.asarray(mon["n_weld"], float)
    t0, t1 = ev.get("t_lift0"), ev.get("t_lift_end"); out = dict(lifted=False, n_weld_lift_med=None, n_weld_lift_max=None, n_weld_max=int(nw.max()) if len(nw) else 0)
    if t0 is not None and t1 is not None:
        L_ = (t >= t0 - 1e-9) & (t <= t1 + 1e-9) & (eng > 0)
        if L_.any(): out.update(lifted=True, n_weld_lift_med=float(np.median(nw[L_])), n_weld_lift_max=int(nw[L_].max()))
    return out


def regrade(R, out_dir, tag, arm):
    from engine import cloth_acquire3 as C3, cloth_attach as AT
    z = np.load(os.path.join(out_dir, f"{tag}_mon.npz"), allow_pickle=True); mon = {k: (list(z[k]) if k == "sat" else z[k].tolist()) for k in z.files}
    gu = C3.grade(R["flat"], R.get("events") or {}, mon)
    mt = dict(mon); mt["strain_out"] = mon["strain_out_tip"]; gt = C3.grade(R["flat"], R.get("events") or {}, mt)
    mp = dict(mon); mp["strain_out"] = mon["strain_out_patch"]; gp = C3.grade(R["flat"], R.get("events") or {}, mp)
    sp = SPACING[arm]; ws = weld_stats(R, mon)
    R.update(arm_mesh=arm, spacing=sp, gu=dict(passed=gu[0], fails=gu[1], **gu[2]), g_tip=dict(passed=gt[0], fails=gt[1]), g_patch=dict(passed=gp[0], fails=gp[1]),
             weld=dict(ws, n_slots=AT.ATT["n_slots"], slot_cap_hit=ws["n_weld_max"] >= AT.ATT["n_slots"],
                       patch_area_cm2_lift_med=None if ws["n_weld_lift_med"] is None else round(ws["n_weld_lift_med"]*(100*sp)**2, 1)),
             mesh_ab=dict(spacing=sp, n_slots=AT.ATT["n_slots"], nvert=R["flat"].get("nvert"), rule="union zone (2026-10-28)"),
             declaration=R.get("declaration") or AT.DECLARATION)
    json.dump(R, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=1, default=float)
    return R


def run_trial(arm, seed, dt, tag=None, out_dir=None, verbose=False):
    from engine import cloth_acquire3 as C3
    setup_process(arm); tag = tag or f"{arm}_s{seed}_dt{dt}"; out_dir = out_dir or os.path.join(RES, "scratch")
    R = C3.run_one(seed, dt, None, tag, out_dir, verbose=verbose)
    return regrade(R, out_dir, tag, arm)


def _job(a):
    arm, seed, dt, tag, od = a; fn = os.path.join(od, f"{tag}.json")
    if not os.path.exists(fn):
        try: run_trial(arm, seed, dt, tag, od)
        except Exception:
            import traceback; os.makedirs(od, exist_ok=True)
            json.dump(dict(arm_mesh=arm, flat=dict(seed=seed, dt=dt, passed=0, fail_code=12, wall_s=0), fail="setup", error=traceback.format_exc(), tag=tag,
                           gu=dict(passed=False, fails=["setup"]), weld=dict(lifted=False)), open(fn, "w"), indent=1)
    R = json.load(open(fn))
    print("DONE", tag, R.get("fail"), "PASS" if R["gu"].get("passed") else "fail", R["gu"].get("fails"), (R.get("weld") or {}).get("n_weld_lift_med"),
          round((R.get("flat") or {}).get("wall_s", 0)), time.strftime("%H:%M:%S"), flush=True)
    return tag


def _crumple_job(a):
    arm, seed = a; setup_process(arm); cr = crumple_phys(seed); return arm, seed, cr["height_mm"], cr["on_table"], cr.get("pin_err_m"), cr["wall"]


def pool(fn, jobs, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex: return list(ex.map(fn, jobs))


def run_ab(workers=4, n_seeds=10, name="ab"):
    od = os.path.join(RES, name); seeds = DEV_SEEDS[:n_seeds]
    for x in pool(_crumple_job, [(a, s) for a in ARMS for s in seeds], workers): print("CRUMPLE", x, flush=True)
    jobs = [(a, s, dt, f"{a}_s{s}_dt{dt}", od) for a in ("1cm", "2cm") for dt in DTS for s in seeds]      # slow arm first
    return pool(_job, jobs, workers)


# ------------------------------------------------------------------------------------------------ floor (exploratory)
def _floor_job(a):
    arm, seed, dt, tag, od = a; fn = os.path.join(od, f"{tag}.json")
    if not os.path.exists(fn):
        try:
            from engine import cloth_acquire4 as C4
            setup_process(arm); C4.RES = os.path.join(RES, f"floor_cache_{arm}")     # floor crumples and plans for this mesh
            C4.Monitor4 = _SET["mon"]; os.makedirs(od, exist_ok=True)
            R = C4.run_floor(seed, dt, None, tag, od)
            z = np.load(os.path.join(od, f"{tag}_mon.npz"), allow_pickle=True); mon = {k: z[k].tolist() for k in z.files if k != "sat"}
            ws = weld_stats(R, dict(mon, n_weld=mon.get("n_weld", [0]*len(mon["t"]))))
            R = json.load(open(fn)); R.update(arm_mesh=arm, spacing=SPACING[arm], weld=ws, zone="union (MonitorU replaces Monitor4 in run_floor)")
            json.dump(R, open(fn, "w"), indent=1, default=float)
        except Exception:
            import traceback; os.makedirs(od, exist_ok=True)
            json.dump(dict(arm_mesh=arm, flat=dict(seed=seed, dt=dt), error=traceback.format_exc(), tag=tag, gf=dict(passed=False, fails=["setup"])), open(fn, "w"), indent=1)
    R = json.load(open(fn)); g = R.get("gf") or {}
    print("DONE", tag, "PASS" if g.get("passed") else "fail", g.get("fails"), round((R.get("flat") or {}).get("wall_s", 0) or 0), time.strftime("%H:%M:%S"), flush=True)
    return tag


def run_floor_set(workers=4, n_seeds=5):
    od = os.path.join(RES, "floor_1cm"); seeds = FLOOR_SEEDS[:n_seeds]
    return pool(_floor_job, [("1cm", s, dt, f"1cm_floor_s{s}_dt{dt}", od) for dt in DTS for s in seeds], workers)


# ------------------------------------------------------------------------------------------------ check: crumples, parameters, bending
def cantilever(sp, overhang, T=3.0, dt=0.001):
    """A 10 cm wide strip clamped over its first 2 cm (kinematic clamp of those vertex columns), `overhang` m free, horizontal at t 0,
    under gravity for T s (CG 300). Returns the free tip's drop (m) and tip angle (deg) after settling."""
    from engine import laundry_world as L
    g, c, _ = garment(sp); Lx = 0.02 + overhang; g = dict(g, L=Lx, W=0.10)
    nx = int(round(Lx/sp)) + 1; ny = int(round(0.10/sp)) + 1; clamp = int(round(0.02/sp)) + 1
    gx = L.garment_xml("cloth", g, pos=(Lx/2, 0, 0.5), contact=c)
    m = L.compile_xml(f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="{dt}" integrator="implicitfast"/><worldbody>{gx}</worldbody></mujoco>', pad_keys=False)
    m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    va = int(m.flex_vertadr[0]); nv = int(m.flex_vertnum[0]); X0 = d.flexvert_xpos[va:va + nv].copy()
    cl = [ix*ny + iy for ix in range(clamp) for iy in range(ny)]          # kinematic clamp: these vertices are reset after every step
    qa = []; da = []
    for i in cl:
        b = int(m.flex_vertbodyid[va + i]); j0 = int(m.body_jntadr[b])
        for k in range(int(m.body_jntnum[b])): qa.append(int(m.jnt_qposadr[j0 + k])); da.append(int(m.jnt_dofadr[j0 + k]))
    q0 = d.qpos[qa].copy()
    m.dof_damping[:] = 2e-4*(sp/0.02)**2                  # light damping per vertex, proportional to vertex mass (settling only)
    for _ in range(int(round(T/dt))):
        mujoco.mj_step(m, d); d.qpos[qa] = q0; d.qvel[da] = 0.0
    mujoco.mj_forward(m, d)
    X = d.flexvert_xpos[va:va + nv]; tip = np.where(np.isclose(X0[:, 0], X0[:, 0].max()))[0]; root = np.where(np.isclose(X0[:, 0], X0[:, 0].min() + 0.02))[0]
    dz = float(0.5 - X[tip, 2].mean()); dx = float(X[tip, 0].mean() - X[root, 0].mean())
    nxt = np.where(np.isclose(X0[:, 0], X0[:, 0].max() - sp))[0]; v = X[tip].mean(0) - X[nxt].mean(0)
    return dict(spacing=sp, overhang=overhang, tip_drop_mm=round(1000*dz, 2), tip_reach_mm=round(1000*dx, 2), tip_angle_deg=round(float(np.degrees(np.arctan2(-v[2], v[0]))), 1),
                vmax=round(float(np.abs(d.qvel).max()), 5))


def check():
    from engine import cloth_acquire as CA, laundry_world as L
    out = dict(written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    # (1) parameters per arm, read from compiled models
    rows = []
    for arm, sp in SPACING.items():
        m, g, c = compile_garment(sp); th = capture_thresholds(m)
        va = int(m.flex_vertadr[0]); nv = int(m.flex_vertnum[0]); vb = m.flex_vertbodyid[va:va + nv]
        rows.append(dict(arm=arm, spacing=sp, nvert=nv, nedge=int(m.flex_edgenum[0]), L=g["L"], W=g["W"], areal_density=g["areal_density"], mass=th["M"],
                         vertex_mass=float(m.body_mass[vb[0]]), radius=th["r"], bend_young=L.bend_young(g), bend_thickness=g["thickness_bend"], poisson=g["poisson"],
                         contact=dict(condim=c["condim"], friction=list(c["friction"]), solref=list(c["solref"]), priority=c["priority"]),
                         N_req_mu08=th["N_req"], gap_max_1layer_mm=1000*th["gap_max"], n_slots=n_slots(sp), weld_cap_area_cm2=n_slots(sp)*(100*sp)**2))
    out["params"] = rows
    # (2) the 2 cm physical-pin crumple reproduces S2 v3's cached crumple (dev seed 0)
    old = L.GARMENT["spacing"]; L.GARMENT["spacing"] = 0.02
    try:
        cr = crumple_phys(0)
        key = hashlib.sha1(json.dumps([0, {}, CA.DROP_T], sort_keys=True).encode()).hexdigest()[:12]
        ref = np.load(os.path.join(ROOT, "results", "cloth_acquire3", "crumples", f"seed0_{key}.npz"), allow_pickle=True)
        out["crumple_2cm_reproduces_v3_cache"] = dict(seed=0, max_abs_diff_m=float(np.abs(cr["X"] - ref["X"]).max()), identical=bool(np.allclose(cr["X"], ref["X"], atol=1e-9)))
    finally: L.GARMENT["spacing"] = old
    # (3) cantilever bending check
    out["cantilever"] = [cantilever(sp, oh) for oh in (0.04, 0.08) for sp in (0.02, 0.01)]
    out["bending_length_mm"] = round(1000*(5e-6/(0.20*9.81))**(1/3), 2)
    json.dump(out, open(os.path.join(RES, "check.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
    return out


# ------------------------------------------------------------------------------------------------ summary and the decision rule
def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(float(max(0.0, c - h)), 3), round(float(min(1.0, c + h)), 3))


def mechanism(R):
    from engine import cloth_acquire3 as C3
    R = dict(R); R["g3"] = R.get("gu"); return C3.mechanism(R) if R["g3"] and "setup" not in R["g3"].get("fails", []) else "setup"


def load(name="ab"):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "*_s*_dt*.json")))]


def summarize(name="ab"):
    R = load(name); by = {(r["arm_mesh"], int(r["flat"]["seed"]), float(r["flat"]["dt"])): r for r in R}
    seeds = sorted({k[1] for k in by}); rows = []; arm_stats = {}
    for arm in ARMS:
        S_all = [by[(arm, s, dt)] for dt in DTS for s in seeds if (arm, s, dt) in by]
        lifted = [r for r in S_all if (r.get("weld") or {}).get("lifted")]
        nd = [r for r in lifted if "no_damage" in r["gu"]["fails"]]
        both = [s for s in seeds if all((arm, s, dt) in by and by[(arm, s, dt)]["gu"]["passed"] for dt in DTS)]
        n_both = sum(all((arm, s, dt) in by for dt in DTS) for s in seeds)
        arm_stats[arm] = dict(n_trials=len(S_all), n_lifted=len(lifted), n_no_damage_lifted=len(nd), nd_rate=(len(nd)/len(lifted)) if lifted else None,
                              nd_wilson=wilson(len(nd), len(lifted)), both_pass=len(both), both_n=n_both, both_wilson=wilson(len(both), n_both), both_seeds=both,
                              nd_any=sum("no_damage" in r["gu"]["fails"] for r in S_all),
                              nd_tip_only_lifted=sum("no_damage" in (r.get("g_tip") or {}).get("fails", []) for r in lifted),
                              nd_patch_only_lifted=sum("no_damage" in (r.get("g_patch") or {}).get("fails", []) for r in lifted))
        for dt in DTS:
            S = [by[(arm, s, dt)] for s in seeds if (arm, s, dt) in by]
            if not S: continue
            k = sum(bool(r["gu"]["passed"]) for r in S); lf = [r for r in S if (r.get("weld") or {}).get("lifted")]
            mech = {}
            for r in S: mech[mechanism(r)] = mech.get(mechanism(r), 0) + 1
            wall = [r["flat"].get("wall_s", 0) for r in S]
            rows.append(dict(arm=arm, dt=dt, n=len(S), passes=k, wilson=wilson(k, len(S)), capture=sum(((r.get("attach") or {}).get("n_engage") or 0) > 0 for r in S),
                             lifted=len(lf), nd_lifted=sum("no_damage" in r["gu"]["fails"] for r in lf), wall_med_min=round(float(np.median(wall))/60, 1),
                             wall_max_min=round(float(np.max(wall))/60, 1), wall_sum_h=round(float(np.sum(wall))/3600, 2), mechanisms=mech,
                             n_weld_lift_med=[(r.get("weld") or {}).get("n_weld_lift_med") for r in S]))
    a2, a1 = arm_stats.get("2cm"), arm_stats.get("1cm"); verdict = None
    if a2 and a1:
        r2, r1 = a2["nd_rate"], a1["nd_rate"]; margin = RULE["both_margin"] if len(seeds) == 10 else max(1, round(3*len(seeds)/10))
        cond_a = (r1 is not None) and (r2 is not None) and r1 <= RULE["nd_factor"]*r2 + 1e-12
        cond_b = a1["both_pass"] >= a2["both_pass"] + margin
        verdict = dict(r2=r2, r1=r1, a=bool(cond_a), k2=a2["both_pass"], k1=a1["both_pass"], margin=margin, b=bool(cond_b),
                       decision="STAY in MuJoCo" if (cond_a and cond_b) else "NEWTON PORT (the cloth model is the limit)")
    paired = []
    for dt in DTS + ("both",):
        dts_ = DTS if dt == "both" else (dt,); o2 = o1 = bb = nn = 0
        for s in seeds:
            if not all((a, s, d_) in by for a in ARMS for d_ in dts_): continue
            p2 = all(by[("2cm", s, d_)]["gu"]["passed"] for d_ in dts_); p1 = all(by[("1cm", s, d_)]["gu"]["passed"] for d_ in dts_)
            o2 += p2 and not p1; o1 += p1 and not p2; bb += p1 and p2; nn += (not p1) and (not p2)
        from math import comb
        nd_ = o1 + o2; p = min(1.0, 2*sum(comb(nd_, i) for i in range(min(o1, o2) + 1))/2**nd_) if nd_ else 1.0
        paired.append(dict(dt=dt, only_1cm=o1, only_2cm=o2, both=bb, neither=nn, sign_p=round(p, 3)))
    per = []
    for (arm, s, dt), r in sorted(by.items()):
        fl = r["flat"]; A = r.get("attach") or {}; g = r["gu"]; W = r.get("weld") or {}
        per.append(dict(arm=arm, seed=s, dt=dt, passed=g["passed"], fails=g["fails"], mech=mechanism(r), tip_zone_fails=(r.get("g_tip") or {}).get("fails"),
                        captured=(A.get("n_engage") or 0) > 0, n_attempts=fl.get("n_attempts"), lifted=W.get("lifted"), n_weld_lift_med=W.get("n_weld_lift_med"),
                        n_weld_lift_max=W.get("n_weld_lift_max"), patch_cm2=W.get("patch_area_cm2_lift_med"), slot_cap_hit=W.get("slot_cap_hit"),
                        strain_out=g.get("strain_out_peak"), strain_out_sus=g.get("strain_out_sustained_s"), strain_in=g.get("strain_in_peak"),
                        hold_zmin_mm=g.get("hold_zmin_mm"), slip_mm=fl.get("slip_mean_mm"), foot_mm=g.get("foot_disp_mm"), wall_min=round((fl.get("wall_s") or 0)/60, 1),
                        sim_s=fl.get("sim_s"), crumple_h_mm=fl.get("crumple_height_mm")))
    out = dict(name=name, seeds=seeds, rows=rows, arms=arm_stats, verdict=verdict, paired=paired, per_trial=per, n=len(R),
               written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    json.dump(out, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1, default=float)
    return out


def table_md(S):
    f = lambda x, nd=2: "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
    L_ = [f"### {S['name']} ({S['n']} trials, seeds {S['seeds'][0]}-{S['seeds'][-1]})", "",
          "| arm | dt | pass | Wilson 95% | capture | lifted | no_damage (lifted) | trial wall min (median / max) | wall h | mechanisms |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['arm']} | {1000*x['dt']:g} ms | {x['passes']}/{x['n']} | {x['wilson']} | {x['capture']}/{x['n']} | {x['lifted']} | {x['nd_lifted']}/{x['lifted']} | "
                  f"{x['wall_med_min']} / {x['wall_max_min']} | {x['wall_sum_h']} | " + ", ".join(f"{k} {v}" for k, v in sorted(x["mechanisms"].items(), key=lambda kv: -kv[1])) + " |")
    L_ += ["", "| arm | both-dt pass | Wilson 95% | lifted trials | no_damage among lifted | rate | Wilson 95% | (tip zone alone) | (patch zone alone) |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, a in S["arms"].items():
        L_.append(f"| {arm} | {a['both_pass']}/{a['both_n']} | {a['both_wilson']} | {a['n_lifted']} | {a['n_no_damage_lifted']} | {f(a['nd_rate'])} | {a['nd_wilson']} | {a['nd_tip_only_lifted']} | {a['nd_patch_only_lifted']} |")
    L_ += ["", "Paired (same garment): ", "", "| dt | 1 cm only | 2 cm only | both | neither | sign test p |", "|---|---|---|---|---|---|"]
    for p in S["paired"]: L_.append(f"| {p['dt'] if p['dt'] == 'both' else str(1000*p['dt']) + ' ms'} | {p['only_1cm']} | {p['only_2cm']} | {p['both']} | {p['neither']} | {p['sign_p']} |")
    L_ += ["", "Per trial:", "", "| arm | seed | dt ms | pass | mechanism | captured | lifted | welded verts (median / max in lift) | patch cm^2 | strain out peak | sustained s | wall min |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in S["per_trial"]:
        L_.append(f"| {p['arm']} | {p['seed']} | {1000*p['dt']:g} | {'yes' if p['passed'] else 'no'} | {p['mech']} | {int(bool(p['captured']))} | {int(bool(p['lifted']))} | "
                  f"{f(p['n_weld_lift_med'], 1)} / {f(p['n_weld_lift_max'], 0)} | {f(p['patch_cm2'], 1)} | {f(p['strain_out'], 3)} | {f(p['strain_out_sus'], 2)} | {p['wall_min']} |")
    v = S.get("verdict")
    if v: L_ += ["", f"**Rule:** r2 = {f(v['r2'], 3)}, r1 = {f(v['r1'], 3)}: (a) r1 <= 0.5 r2 is {v['a']}; k2 = {v['k2']}, k1 = {v['k1']}: (b) k1 >= k2 + {v['margin']} is {v['b']}. **{v['decision']}**"]
    return "\n".join(L_) + "\n"


# ------------------------------------------------------------------------------------------------ post-hoc analysis (written after the A/B ran)
def _runs(x, lim):
    """(start, end) index pairs of consecutive samples with x > lim."""
    out = []; s = None
    for i, v in enumerate(np.asarray(x) > lim):
        if v and s is None: s = i
        if s is not None and (not v or i == len(x) - 1): out.append((s, i if not v else i + 1)); s = None
    return out


def _phase(t, ev):
    for k, nm in (("t_close0", "approach"), ("t_sq_end", "close/squeeze"), ("t_lift0", "pre-lift")):
        if t < ev.get(k, 1e9): return nm
    if t <= ev.get("t_lift_end", 1e9): return "lift"
    if t <= ev.get("t_carry_end", 1e9): return "carry"
    return "hold"


def analyze(name="ab"):
    """Over-limit stretch runs by phase (union, fingertip-only and patch-only zones), inside-zone stretch, welded-patch distributions
    in vertices and area, crumple heights and cost, from the trial files and monitor series. -> results/mesh_ab/analysis_<name>.json"""
    from engine import cloth_acquire3 as C3
    lim, sus, dts = C3.GATE["strain"], C3.GATE["strain_sustain"], C3.GATE["sample"]; trials = []
    for f in sorted(glob.glob(os.path.join(RES, name, "*_s*_dt*.json"))):
        R = json.load(open(f)); tag = R["tag"]; mf = f[:-5] + "_mon.npz"; arm = R["arm_mesh"]; ev = R.get("events") or {}; W = R.get("weld") or {}
        row = dict(tag=tag, arm=arm, seed=int(R["flat"]["seed"]), dt=float(R["flat"]["dt"]), passed=R["gu"]["passed"], lifted=bool(W.get("lifted")),
                   n_weld_lift_med=W.get("n_weld_lift_med"), area_cm2=W.get("patch_area_cm2_lift_med"), wall_s=R["flat"].get("wall_s"), sim_s=R["flat"].get("sim_s"),
                   crumple_h_mm=R["flat"].get("crumple_height_mm"), crumple_attempt=(R.get("crumple") or {}).get("attempt"), runs={}, near={})
        if os.path.exists(mf):
            z = np.load(mf, allow_pickle=True); t = z["t"]
            row.update(strain_in_peak=float(z["strain_in"].max()), strain_out_peak=float(z["strain_out"].max()))
            for col in ("strain_out", "strain_out_tip", "strain_out_patch"):
                rr = []; nr = []
                for s, e in _runs(z[col], lim):
                    x = dict(onset=round(float(t[s]), 3), dur=round((e - s)*dts, 3), phase=_phase(float(t[s]), ev), grip=int(z["grip"][s]), n_weld=int(z["n_weld"][s]),
                             peak=round(float(z[col][s:e].max()), 3))
                    if x["dur"] >= sus - 1e-9: rr.append(x)
                    elif x["dur"] >= 0.05 - 1e-9: nr.append(x)
                row["runs"][col] = rr; row["near"][col] = nr
        trials.append(row)
    out = dict(name=name, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), trials=trials, arms={})
    bins = [(0, 20), (20, 40), (40, 80), (80, 1e9)]       # cm^2 = 2 cm-vertex bins < 5, 5-9, 10-19, >= 20 of cloth_acquire4
    for arm in ARMS:
        T_ = [r for r in trials if r["arm"] == arm]; L_ = [r for r in T_ if r["lifted"]]
        nw = [r["n_weld_lift_med"] for r in L_]; ar = [r["area_cm2"] for r in L_]
        fail = lambda r, col: bool(r["runs"].get(col))
        B_ = []
        for lo, hi in bins:
            S = [r for r in L_ if lo <= r["area_cm2"] < hi]
            B_.append(dict(area_cm2=[lo, hi if hi < 1e9 else None], n=len(S), nd_union=sum(fail(r, "strain_out") for r in S), nd_tip=sum(fail(r, "strain_out_tip") for r in S),
                           nd_patch=sum(fail(r, "strain_out_patch") for r in S)))
        ph = {}
        for r in T_:
            for x in r["runs"].get("strain_out", []) + r["near"].get("strain_out", []):
                k = f"{x['phase']}|{'sustained' if x['dur'] >= sus - 1e-9 else 'near (0.05-0.1 s)'}|grip{x['grip']}"; ph[k] = ph.get(k, 0) + 1
        wall = {dt: [r["wall_s"] for r in T_ if r["dt"] == dt and r["wall_s"]] for dt in DTS}
        out["arms"][arm] = dict(n=len(T_), lifted=len(L_), n_weld_lift_med=dict(values=sorted(nw), median=float(np.median(nw)) if nw else None,
                                q25=float(np.percentile(nw, 25)) if nw else None, q75=float(np.percentile(nw, 75)) if nw else None, min=min(nw, default=None), max=max(nw, default=None)),
                                area_cm2=dict(median=float(np.median(ar)) if ar else None, min=min(ar, default=None), max=max(ar, default=None)), area_bins=B_,
                                nd_lifted=dict(union=sum(fail(r, "strain_out") for r in L_), tip=sum(fail(r, "strain_out_tip") for r in L_), patch=sum(fail(r, "strain_out_patch") for r in L_)),
                                over_limit_runs_by_phase=ph, strain_in_peak=dict(median=float(np.median([r["strain_in_peak"] for r in L_])) if L_ else None,
                                                                                max=max((r["strain_in_peak"] for r in L_), default=None)),
                                crumple_h_mm=sorted({(r["seed"], r["crumple_h_mm"]) for r in T_}),
                                cost=dict(cpu_h=round(sum(r["wall_s"] or 0 for r in T_)/3600, 2), **{f"median_min_dt{dt}": round(float(np.median(v))/60, 1) for dt, v in wall.items() if v},
                                          **{f"lifted_median_min_dt{dt}": round(float(np.median([r["wall_s"] for r in L_ if r["dt"] == dt]))/60, 1) for dt in DTS if any(r["dt"] == dt for r in L_)},
                                          sim_rate_lifted=round(float(np.median([r["wall_s"]/r["sim_s"] for r in L_ if r["sim_s"]])), 1) if L_ else None))
    json.dump(out, open(os.path.join(RES, f"analysis_{name}.json"), "w"), indent=1, default=float)
    return out


def main(a):
    if not a: print(__doc__); return
    if a[0] == "analyze": A = analyze(a[1] if len(a) > 1 else "ab"); print(json.dumps(A["arms"], indent=1, default=float)); return
    if a[0] == "one":
        s, dt, arm = int(a[1]), float(a[2]), a[3]; tag = a[4] if len(a) > 4 else f"{arm}_s{s}_dt{dt}"
        R = run_trial(arm, s, dt, tag, os.path.join(RES, "scratch"), verbose=True)
        print(json.dumps(dict(gu=R["gu"], weld=R["weld"], wall_s=R["flat"]["wall_s"], sim_s=R["flat"].get("sim_s"), rss=R["flat"].get("peak_rss_gb")), default=float)); return
    if a[0] == "check": check(); return
    if a[0] == "ab":
        w = int(a[1]) if len(a) > 1 else 4; n = int(a[2]) if len(a) > 2 else 10
        run_ab(w, n); S = summarize("ab"); open(os.path.join(RES, "table_ab.md"), "w").write(table_md(S)); print(table_md(S)); return
    if a[0] == "floor":
        w = int(a[1]) if len(a) > 1 else 4; n = int(a[2]) if len(a) > 2 else 5; run_floor_set(w, n); return
    if a[0] == "summary":
        nm = a[1] if len(a) > 1 else "ab"; S = summarize(nm); open(os.path.join(RES, f"table_{nm}.md"), "w").write(table_md(S)); print(table_md(S)); return
    print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
