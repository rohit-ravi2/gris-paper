"""LAUNDRY SUBSTRATE (2026-10-27): feasibility + simulation substrate for a stock Unitree G1 + Dex3 hands (G1H) doing laundry
end to end in MuJoCo 3.2.7 (CPU). This module is SUBSTRATE ONLY: a garment model, an in-memory laundry world builder, a
DECLARED symbolic wash/dry state machine, and the cloth-hold / pin-and-drag / cost experiments that decide whether the goal
is feasible in this simulator. Results: results/laundry/ (FEASIBILITY.md is the write-up).

Nothing here edits the robot: hardware (masses, ratings, geoms, contact params of robot geoms) is the stock G1H as loaded by
throw.setup. Scenes are built in memory (MjSpec -> compiled robot XML text + flexcomp / furniture XML -> MjSpec.from_string);
nothing is written next to the menagerie robot.

WASHING AND DRYING ARE DECLARED SYMBOLIC STATE CHANGES, NOT PHYSICS: a garment whose vertices lie inside a machine's drum
volume while that machine's door is closed AND latched AND the machine is running accumulates run time; after the declared
cycle time it flips clean (washer: clean + wet) or dry (dryer: dry). No water, soap, heat or moisture is simulated.

usage (PYTHONPATH=src .venv/bin/python src/engine/laundry_world.py ...):
  bench_cloth <variant> [spacing] [selfcollide] [dt] [solver]   cloth-only drape bench (cost, stability, strain)
  hold <dt> <tag> [json kwargs]      THE feasibility test (pinch_rollout): Dex3 thumb-index pinch of cloth on the table, lift
                                     10 cm, hold 3 s. kwargs: solver, contact, garment, table_mu, prefold, seed, T_end
  drag <dt> <tag> [json kwargs]      pin-and-drag (pin_drag_rollout): one fingertip presses the cloth and slides it 10 cm
  costq <robot|garment|world> <tag> <json kwargs>   wall s per simulated s with the robot standing (cost_bench)
  worldq <seed> <tag> <json kwargs>  standalone laundry world: drop + crumple the garments (world_drop)
  summary                            regenerate results/laundry/summary.md from the result files"""
import sys, os, json, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "laundry")

# ------------------------------------------------------------------------------------------------ garment model
# Published fabric properties (ranges; the chosen value is stated next to each):
#  * areal density: cotton single jersey (T-shirt) 0.14-0.20 kg/m^2, woven cotton shirting 0.10-0.15, terry towel 0.30-0.60.
#    Chosen 0.20 kg/m^2 (heavy jersey / light towel; the task's 0.15-0.25 band).
#  * thickness: jersey 0.5-0.8 mm, terry 2-4 mm. Chosen 0.6 mm for the bending law; the CONTACT thickness is the flex radius
#    (below), which is a numerical shell, not the fabric thickness.
#  * bending rigidity (Kawabata KES-FB2, B per unit width): cotton jersey / shirting 0.01-0.10 gf cm^2/cm = 1e-6 .. 1e-5 N m.
#    Chosen B = 5e-6 N m. MuJoCo 3.2.7 bends a dim-2 flex only through the mujoco.elasticity.shell plugin, which takes an
#    isotropic plate (young, poisson, thickness): D = E t^3 / (12 (1 - nu^2)). E_bend = 12 B (1 - nu^2) / t^3 with t 0.6 mm,
#    nu 0.3 -> E_bend = 2.5e5 Pa. That E is ONLY for bending: real fabric bends ~100x softer than a plate of its tensile
#    modulus (yarn slip), and one isotropic plate cannot carry both, so stretch is represented separately (next item).
#  * tensile (membrane) stiffness: woven cotton E*t ~ 1e3-1e4 N/m along the yarns, knit jersey ~ 1e2-1e3 N/m at small strain.
#    MuJoCo options: (a) <edge equality="true"/> = inextensible edges solved as constraints (implicit, stable at any stiffness,
#    costs one constraint row per edge); (b) native flex <elasticity young=...> membrane (passive force, explicit in time:
#    E*t = 200 and 2000 N/m blow up within the first steps at dt 1 ms, bench_cloth); (c) <edge stiffness=...> springs are
#    rejected by the 3.2.7 compiler for dim 2 ("edge stiffness only available for dim=1"). Chosen: (a).
#  * friction: cotton on wood/laminate 0.3-0.5, cotton on cotton 0.4-0.6, skin/elastomer on cotton 0.5-0.9. The rigid-object
#    contact contract (condim 4, mu 0.8, solref 0.004, solimp (0.99, 0.999, 0.001, 0.5, 2)) is used on the cloth unless a
#    trial says otherwise.
# NOT representable in MuJoCo 3.2.7 flex (stated in FEASIBILITY.md): anisotropy (warp/weft/bias differ by 10x in real cloth),
# strain-dependent (non-linear, J-shaped) tensile response, bending hysteresis, separate bending vs stretch moduli in ONE
# material model (worked around: shell plugin for bending + edge constraints for stretch), shear locking control, fabric
# thickness compression, moisture-dependent mass/stiffness (wet cloth is ~2x heavier: not simulated), and yarn-level friction.
GARMENT = dict(L=0.40, W=0.30, spacing=0.02, areal_density=0.20, radius=0.003, thickness_bend=6e-4, bend_B=5e-6, poisson=0.3,
               stretch="equality", young_membrane=2e3/6e-4, edge_stiffness=0.0, damping=0.0, edge_damping=0.0, selfcollide="none")
CLOTH_CONTACT = dict(condim=4, friction=(0.8, 0.003, 0.0001), solref=(0.004, 1.0), solimp=(0.99, 0.999, 0.001, 0.5, 2.0), priority=2)
# Edge (inextensibility) constraints: MuJoCo's default equality softness (solref 0.02, solimp 0.9/0.95) let the edges stretch
# 66% transiently and sag 2.7% at rest in the drape bench (bench_cloth, 2026-10-27); (0.004, 1) / (0.95, 0.99) keeps the
# transient at 6% and rest strain at 0.1% at dt 1 ms; (0.002, 1) is below 4 dt and went unstable at 0.1 s (NaN). Same
# "timeconst >= 4 dt" rule as the contact contract.
FLEX_EQ = dict(solref=(0.004, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0))


def garment_counts(g):
    """Vertex grid (nx, ny) for a garment L x W at the given spacing (vertices on both edges)."""
    return int(round(g["L"]/g["spacing"])) + 1, int(round(g["W"]/g["spacing"])) + 1


def garment_mass(g):
    return g["areal_density"]*g["L"]*g["W"]


def bend_young(g):
    """Plate modulus whose bending rigidity D = E t^3 / 12(1 - nu^2) equals the fabric's B (shell plugin input)."""
    return 12.0*g["bend_B"]*(1.0 - g["poisson"]**2)/g["thickness_bend"]**3


def garment_xml(name, g=None, pos=(0, 0, 1), euler=(0, 0, 0), contact=None, rgba=(0.3, 0.5, 0.85, 1)):
    """flexcomp grid (dim 2) for one garment. Stretch per g['stretch']; bending via the shell plugin when bend_B > 0."""
    g = dict(GARMENT, **(g or {})); c = dict(CLOTH_CONTACT, **(contact or {})); nx, ny = garment_counts(g); sp = g["spacing"]
    fr = " ".join(str(v) for v in c["friction"]); sr = " ".join(str(v) for v in c["solref"]); si = " ".join(str(v) for v in c["solimp"])
    edge = {"equality": '<edge equality="true"/>',
            "springs": f'<edge stiffness="{g["edge_stiffness"]}" damping="{g["edge_damping"]}"/>',
            "membrane": f'<edge damping="{g["edge_damping"]}"/>'}[g["stretch"]]
    elast = (f'<elasticity young="{g["young_membrane"]}" poisson="{g["poisson"]}" thickness="{g["thickness_bend"]}" damping="{g["damping"]}"/>'
             if g["stretch"] == "membrane" else "")
    plug = ""
    if g["bend_B"] > 0:
        plug = (f'<plugin plugin="mujoco.elasticity.shell"><config key="young" value="{bend_young(g):.6g}"/>'
                f'<config key="poisson" value="{g["poisson"]}"/><config key="thickness" value="{g["thickness_bend"]}"/></plugin>')
    return (f'<flexcomp name="{name}" type="grid" count="{nx} {ny} 1" spacing="{sp} {sp} {sp}" pos="{pos[0]} {pos[1]} {pos[2]}" '
            f'euler="{euler[0]} {euler[1]} {euler[2]}" dim="2" radius="{g["radius"]}" mass="{garment_mass(g):.6g}" rgba="{" ".join(str(v) for v in rgba)}">'
            f'{edge}{elast}<contact condim="{c["condim"]}" friction="{fr}" solref="{sr}" solimp="{si}" priority="{c["priority"]}" '
            f'selfcollide="{g["selfcollide"]}"/>{plug}</flexcomp>')


# ------------------------------------------------------------------------------------------------ in-memory scene plumbing
EXT = '<extension><plugin plugin="mujoco.elasticity.shell"/></extension>'


def _robot_xml():
    """The stock G1H scene compiled and written to XML TEXT (in memory), mesh paths made absolute."""
    from engine import world as W
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"])
    if not spec.meshdir.startswith("/"): spec.meshdir = spec.modelfiledir + spec.meshdir
    spec.compile(); return spec.to_xml()


def _insert(xml, world="", top=""):
    """Insert worldbody XML before </worldbody> and top-level XML (extensions, assets) after <mujoco ...>."""
    i = xml.rfind("</worldbody>"); xml = xml[:i] + world + xml[i:]
    if top:
        j = xml.find(">", xml.find("<mujoco")) + 1; xml = xml[:j] + top + xml[j:]
    return xml


def compile_xml(xml, pad_keys=True):
    """MjSpec.from_string -> pad every keyframe with zeros for the added dofs (flex vertex slides, door hinges) -> MjModel."""
    spec = mujoco.MjSpec.from_string(xml)
    for e in spec.equalities:
        if e.type == mujoco.mjtEq.mjEQ_FLEX: e.solref = list(FLEX_EQ["solref"]); e.solimp = list(FLEX_EQ["solimp"])
    if pad_keys and len(spec.keys):
        s0 = spec.copy()
        for k in list(s0.keys): k.delete()
        m0 = s0.compile()
        for k in spec.keys:
            if len(k.qpos) < m0.nq: k.qpos = list(k.qpos) + list(m0.qpos0[len(k.qpos):])
            if len(k.qvel) and len(k.qvel) < m0.nv: k.qvel = list(k.qvel) + [0.0]*(m0.nv - len(k.qvel))
    return spec.compile()


def blew_up(m, d, steps_done, t0=0.0):
    """MuJoCo answers a NaN / huge qacc by printing a warning and RESETTING the data (time back to 0, warning counts
    cleared), so a periodic check can miss it. Detect it by the clock: after n steps d.time must be t0 + n dt."""
    return (abs(d.time - (t0 + steps_done*m.opt.timestep)) > 0.5*m.opt.timestep or not np.all(np.isfinite(d.qpos))
            or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2


# ------------------------------------------------------------------------------------------------ bench: cloth alone
def bench_cloth(variant="equality", spacing=0.02, selfcollide="none", dt=0.001, T=2.0, out=True, solver="CG", contact=None):
    """A garment dropped flat-ish (tilted 0.3 rad) from 0.15 m over a 0.30 m table edge; measures wall s / sim s, stability,
    max edge strain, drape (how far below the table top the overhang hangs) and whether it rests on the table."""
    g = dict(GARMENT, spacing=spacing, selfcollide=selfcollide)
    if variant == "equality": g.update(stretch="equality")
    elif variant == "equality_nobend": g.update(stretch="equality", bend_B=0.0)
    elif variant.startswith("membrane"):     # membrane_<E*t N/m>
        Et = float(variant.split("_")[1]) if "_" in variant else 2e3; g.update(stretch="membrane", young_membrane=Et/g["thickness_bend"])
    elif variant.startswith("springs"):      # springs_<k N/m>
        k = float(variant.split("_")[1]) if "_" in variant else 1e3; g.update(stretch="springs", edge_stiffness=k)
    world = ('<body name="tbl" pos="0 0 0.38"><geom name="tbl_top" type="box" size="0.15 0.3 0.02" rgba="0.6 0.45 0.3 1"/></body>'
             + garment_xml("cloth", g, pos=(0.05, -0.15, 0.55), euler=(0.0, 0.3, 0.0), contact=WORLD_CLOTH_CONTACT if contact is None else contact))
    xml = f'<mujoco><compiler angle="radian"/>{EXT}<option timestep="{dt}" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="2 2 0.1"/>{world}</worldbody></mujoco>'
    m = compile_xml(xml, pad_keys=False); m.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + solver.upper())
    if solver.upper() == "CG": m.opt.iterations = CG_ITERS
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    f = 0; e0 = _edge_lengths(m, d, f); n = int(T/dt); t0 = time.time(); bad = False; maxstrain = 0.0; ncon = 0
    for s in range(n):
        mujoco.mj_step(m, d)
        if s % 50 == 0:
            if blew_up(m, d, s + 1): bad = True; break
            maxstrain = max(maxstrain, float(np.max(np.abs(_edge_lengths(m, d, f)/e0 - 1)))); ncon = max(ncon, d.ncon)
    wall = time.time() - t0; V = d.flexvert_xpos[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]]
    r = dict(variant=variant, spacing=spacing, nvert=int(m.flex_vertnum[f]), nedge=int(m.flex_edgenum[f]), selfcollide=selfcollide, dt=dt, solver=solver,
             contact="world (solimp 0.9/0.95)" if contact is None else contact,
             T=T, wall_per_sim_s=round(wall/(s*dt + dt), 2), stable=not bad, max_edge_strain=round(maxstrain, 4), ncon_max=int(ncon),
             nefc_end=int(d.nefc), z_min=round(float(V[:, 2].min()), 4), z_max=round(float(V[:, 2].max()), 4), table_top=0.40,
             vmax_end=round(float(np.max(np.abs(d.qvel))), 4) if not bad else None, mass=round(float(m.body_mass[m.flex_vertbodyid[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]]].sum()), 5))
    if out:
        os.makedirs(RES, exist_ok=True)
        with open(f"{RES}/bench_cloth.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True); return r


def _edge_lengths(m, d, f):
    e = m.flex_edge[m.flex_edgeadr[f]:m.flex_edgeadr[f] + m.flex_edgenum[f]] + m.flex_vertadr[f]
    X = d.flexvert_xpos; return np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)


# ------------------------------------------------------------------------------------------------ robot plant + world transplant
# The robot plant is made by the project's own path (throw.setup -> settle at dt, the H2 precision-pinch plant options) on the
# stock G1H scene plus the H2 table, built in memory (the wall_push shim). The world (cloth, furniture) is then APPENDED after
# every robot element in a second in-memory model, so robot actuator/joint/dof/geom indices are identical, and the plant's
# runtime parameters (servo gains, force ranges, contact solref, options) are copied across and verified field by field.
TAG = "laundry"
# SOLVER (measured 2026-10-27 on a dumped hand-on-cloth state, scratch repro): the plant's Newton solver converges in ~20
# iterations (0.55 mm hand-cloth penetration) but factorizes a dense nv x nv Hessian: 161 ms/step with one 336-vertex
# garment. CG at the plant's 50-60 iteration cap does NOT converge (4.4 mm penetration, |qacc| 1e3, NaN at t = 3.928 s and a
# MuJoCo segfault after the automatic reset); CG with a 300-iteration budget converges in ~145 iterations to the Newton
# state (0.55 mm, same |qacc|) at 15.6 ms/step. Cloth runs therefore use CG with CG_ITERS; Newton is the cross-check.
CG_ITERS = 300


def _table_spec_xml(top, half=(0.20, 0.30, 0.02), center=(0.45, -0.15), name="table"):
    from engine import precision_pinch as PP
    sr = " ".join(str(v) for v in PP.TABLE_CONTACT["solref"]); si = " ".join(str(v) for v in PP.TABLE_CONTACT["solimp"])
    return (f'<body name="{name}" pos="{center[0]} {center[1]} {top - half[2]}"><geom name="{name}_top" type="box" size="{half[0]} {half[1]} {half[2]}" '
            f'mass="0" rgba="0.6 0.45 0.3 1" solref="{sr}" solimp="{si}"/></body>')


_BASE_XML = {}


def base_xml(with_table=True):
    """Robot scene XML text (+ the H2 pinch table at TOP, the same geometry precision_pinch.scene builds)."""
    from engine import precision_pinch as PP
    if with_table not in _BASE_XML:
        _BASE_XML[with_table] = _insert(_robot_xml(), _table_spec_xml(PP.TOP) if with_table else "", EXT)
    return _BASE_XML[with_table]


def robot_plant(dt, with_table=True, solver=None):
    """Settled G1H plant (H2 pinch plant options: noslip 10, native + multi CCD) on robot (+ table), in memory."""
    import throw as TH, branch_i as BI, robot_bound as RB
    from engine import precision_pinch as PP
    xml = base_xml(with_table)
    class _Shim:
        class MjModel:
            from_xml_path = staticmethod(lambda path: compile_xml(xml))
        def __getattr__(self, k): return getattr(mujoco, k)
    tag = (TAG, with_table)
    for k in [k for k in TH._CACHE if k[-1] == tag]: TH._CACHE.pop(k)
    orig = RB.mujoco; RB.mujoco = _Shim()
    try:
        S = TH.setup("G1H", ball=False, tag=tag)
    finally:
        RB.mujoco = orig
    if BI.ROBOTS["G1H"].get("settle_feedforward"):
        Sb = TH.setup("G1H", ball=False)
        if Sb.get("settle_cert_tau") is not None: S["settle_tau_ff"] = np.asarray(Sb["settle_cert_tau"])
    m = S["m"]; m.opt.noslip_iterations = PP.NOSLIP
    if "native" in PP.CCD: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD)
    if "multi" in PP.CCD: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    if solver: m.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + solver.upper())
    BI.apply_dt(S, dt); BI.settle(S); S["xml"] = xml; return S


_COPY = dict(actuator=None, jnt=("actfrcrange", "actfrclimited", "range", "stiffness", "margin", "solref", "solimp", "limited"),
             dof=("damping", "armature", "frictionloss", "solref", "solimp"),
             geom=("solref", "solimp", "friction", "condim", "priority", "margin", "gap", "contype", "conaffinity", "solmix"),
             body=("mass", "ipos", "inertia", "iquat"))
_OPT = ("timestep", "iterations", "noslip_iterations", "enableflags", "disableflags", "solver", "cone", "integrator", "tolerance",
        "ls_iterations", "ccd_iterations", "impratio")


def transplant(S, world_xml, top_xml="", solver=None):
    """World model = the plant's XML + world_xml appended; the plant's runtime parameters copied over (robot prefix). Returns
    (mc, S_c, report): S_c is S with m = mc and full-length settled state (world dofs at their initial qpos)."""
    mr = S["m"]; mc = compile_xml(_insert(S["xml"], world_xml, top_xml))
    n = dict(actuator=mr.nu, jnt=mr.njnt, dof=mr.nv, geom=mr.ngeom, body=mr.nbody)
    for pre, fields in _COPY.items():
        names = [a for a in dir(mr) if a.startswith(pre + "_")] if fields is None else [f"{pre}_{f}" for f in fields]
        for a in names:
            x = getattr(mr, a)
            if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == n[pre]: getattr(mc, a)[:n[pre]] = x
    for o in _OPT: setattr(mc.opt, o, getattr(mr.opt, o))
    if solver:
        mc.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + solver.upper())
        if solver.upper() == "CG": mc.opt.iterations = CG_ITERS
    rep = verify_transplant(mr, mc)
    S_c = dict(S); S_c["m"] = mc
    qs = mc.qpos0.copy(); qs[:mr.nq] = S["q_settled"]; vs = np.zeros(mc.nv); vs[:mr.nv] = S["v_settled"]
    S_c["q_settled"] = qs; S_c["v_settled"] = vs; S_c["nq_robot"] = mr.nq; S_c["nv_robot"] = mr.nv
    return mc, S_c, rep


def verify_transplant(mr, mc):
    """Every numeric model array whose leading dimension is a robot-side count must agree on the robot prefix."""
    dims = {mr.nu: "nu", mr.njnt: "njnt", mr.nv: "nv", mr.ngeom: "ngeom", mr.nbody: "nbody", mr.nq: "nq"}
    bad = []
    for a in dir(mr):
        if a.startswith(("key_", "name_", "names", "text", "tuple", "numeric", "mesh", "flex", "eq_", "plugin", "sensor", "tex", "mat", "skin")): continue
        x = getattr(mr, a, None)
        if not isinstance(x, np.ndarray) or x.ndim < 1 or x.size == 0 or x.shape[0] not in dims: continue
        y = getattr(mc, a, None)
        if not isinstance(y, np.ndarray) or y.shape[0] < x.shape[0] or y.shape[1:] != x.shape[1:]: continue
        if a.startswith(("body_subtree", "body_weldid", "body_rootid", "body_treeid", "dof_treeid", "body_dofnum", "body_bvhnum", "body_bvhadr", "geom_rbound", "body_sameframe", "geom_sameframe", "body_margin", "dof_Madr", "dof_simplenum", "body_conaffinity", "body_contype")): continue
        if not np.allclose(np.asarray(x, float), np.asarray(y[:x.shape[0]], float), rtol=1e-9, atol=1e-12): bad.append(a)
    return dict(mismatched=bad, ok=not bad)


# ------------------------------------------------------------------------------------------------ THE FEASIBILITY TEST: Dex3 pinch of cloth
# Integration level (stated): a MINIMAL SCRIPTED pinch built from the precision_pinch machinery, not PP.rollout itself.
# PP.rollout is written around a rigid free-jointed "obj" body (pose, slip in the palm frame, clearance against object geoms),
# which a flex has none of. Reused verbatim: the plant (throw.setup + PP plant options), the balance controller in stand
# mode with PP's gains, PP's arm servo (omega 120) and Dex3 finger servo (kp 500, dampratio 1), pinch_v2's rated finger torque
# (GRIP=rated), PP.synth for the thumb-index aperture family and the pad depth scan order {1.5, 3, 5, 8} mm (first feasible),
# PP.arm_ik with the opposition direction chosen among the 4 horizontal axes by IK residual (PP's box scaffold), and
# pinch_v2's body_ik re-solve every 0.2 s of the descent. Not applicable to cloth: the pre-shape clearance rule ("clear":
# there is no obstacle but the table) and the grip reflex (it reads a rigid object's mass).
# Grasp for a FLAT cloth (robot-native, as a person does it): PINCH-GATHER. The open thumb and index tips land on the cloth
# 40 mm apart (1 mm press below the cloth top); closing drags the cloth between them into a fold that the pads squeeze. The
# arm re-solves the hand height along the aperture family so the tips stay at the press height while closing.
PINCH = dict(w_open=0.040, press=0.001, lift=0.10, hold=3.0, site="edge")
SITES = {"edge": (0.33, -0.24), "corner": (0.33, -0.03)}            # gather centre on the table (cloth near edge at x = 0.30)
CLOTH_ON_TABLE = dict(center=(0.45, -0.20), yaw=np.pi/2)           # 0.40 m along world y, 0.30 m along world x


def cloth_on_table_xml(g=None, contact=None, name="cloth"):
    from engine import precision_pinch as PP
    g = dict(GARMENT, **(g or {}))
    return garment_xml(name, g, pos=(CLOTH_ON_TABLE["center"][0], CLOTH_ON_TABLE["center"][1], PP.TOP + g["radius"] + 0.0005),
                       euler=(0, 0, CLOTH_ON_TABLE["yaw"]), contact=contact)


def _flex_hand_contacts(m, d, fid, hand_geoms, other=None):
    """Contacts of flex fid with hand geoms (and with 'other' geoms): lists of (geom, vert ids, normal force, dist)."""
    out = []; tbl = []; n = d.ncon
    if n == 0: return out, tbl
    C = d.contact; FL = C.flex[:n]; GE = C.geom[:n]; mine = np.where((FL[:, 0] == fid) | (FL[:, 1] == fid))[0]
    hg = np.array(sorted(hand_geoms)); og = np.array(sorted(other or ()), dtype=int)
    side = np.where(FL[mine, 0] == fid, 0, 1); gk = GE[mine, 1 - side]
    sel = mine[np.isin(gk, hg) | np.isin(gk, og)]
    for i in sel:
        sd = 0 if FL[i, 0] == fid else 1; g_ = int(GE[i, 1 - sd]); vv = int(C.vert[i, sd]); el = int(C.elem[i, sd])
        if vv >= 0: verts = [vv]
        elif el >= 0:
            k = m.flex_dim[fid] + 1; a0 = m.flex_elemdataadr[fid] + el*k; verts = [int(v) for v in m.flex_elem[a0:a0 + k]]
        else: verts = []
        f = np.zeros(6); mujoco.mj_contactForce(m, d, int(i), f)
        (out if g_ in hand_geoms else tbl).append((g_, verts, float(f[0]), float(C.dist[i])))
    return out, tbl


def fin_positions(X0, axis_x=True, x_c=0.0, h=0.04, spacing=0.02, base=None, r=0.003):
    """Pre-formed fold ('fin'): the flat cloth (vertex positions X0) rearranged, edge lengths preserved, into an inverted V
    standing on the table along a vertex row at x = x_c (crest), legs of n_l = round(h / spacing) edges each, leg bottoms
    2 * (2 r) apart (two cloth layers side by side); rows beyond the legs slide toward the crest."""
    base = 4*r if base is None else base; n_l = max(1, int(round(h/spacing))); Lh = n_l*spacing; H = np.sqrt(Lh**2 - (base/2)**2)
    X = X0.copy(); sx = X0[:, 0] - x_c; z0 = X0[:, 2]
    leg = np.abs(sx) <= Lh + 1e-9; fr = np.abs(sx[leg])/Lh
    X[leg, 0] = x_c + np.sign(sx[leg])*fr*base/2; X[leg, 2] = z0[leg] + (1 - fr)*H
    out = ~leg; X[out, 0] = X0[out, 0] - np.sign(sx[out])*(Lh - base/2)
    return X, H


def pinch_rollout(dt, contact=None, garment=None, site=None, solver=None, record=False, tag="", table_mu=None, verbose=True, T_end=None, prefold=None, seed=None, dump_at=None, dump_path=None):
    """Pinch-gather a flat cloth on the table with the right Dex3 thumb + index, lift 10 cm, hold 3 s. Returns the metrics.
    prefold = dict(h=...): HOLD-ONLY variant (acquisition bypassed, declared): 50 ms before the descent ends the cloth is
    re-posed (edge lengths preserved) into a standing fold under the open pads, the tips stop 1 mm ABOVE the cloth top, and
    the same close / lift / hold follows."""
    import branch_i as BI, balance as B_
    from engine import core, precision_pinch as PP
    PP.use_construction("pinch_v2")
    t_wall0 = time.time(); site = site or PINCH["site"]; g = dict(GARMENT, **(garment or {})); cc = dict(CLOTH_CONTACT, **(contact or {}))
    S = robot_plant(dt); mr = S["m"]      # the plant is built and settled exactly as PP's (Newton); the solver applies to the world model
    if table_mu is not None:     # declared world property (fabric on laminate), table governs its own contacts
        S["xml"] = S["xml"].replace('name="table_top"', f'name="table_top" friction="{table_mu} 0.005 0.0001" priority="3"')
    mc, Sc, rep = transplant(S, cloth_on_table_xml(g, cc), solver=solver)
    if table_mu is not None:
        tg_ = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); mc.geom_friction[tg_] = [table_mu, 0.005, 0.0001]; mc.geom_priority[tg_] = 3
    assert rep["ok"], rep
    m = mc; d = mujoco.MjData(m); d.qpos[:] = Sc["q_settled"]; d.qvel[:] = Sc["v_settled"]
    if seed is not None: d.qpos[0] += 1e-9*(1 + int(seed))      # replicate: 1 nm pelvis offset (PP's replicate convention), plan unchanged
    mujoco.mj_forward(m, d)
    nq_r = Sc["nq_robot"]; fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid])
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); J = Sc["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in PP.ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    # --- balance controller (PP stand mode, same gains), arm servo, Dex3 finger servo at the rated torque (pinch_v2)
    BI._set_capacity_limits(m, Sc, None)
    ctl = core.landing_controller(Sc, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(Sc["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(Sc); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(Sc["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    frac = PP.grip_frac(0.0); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(frac if n != "right_hand_thumb_0_joint" else 1.0))
    for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
        if a_ not in fa: d.ctrl[a_] = Sc["q_settled"][qad]
    # --- grasp plan from the spec (PP.synth; pad depth scan order, first feasible)
    hand = PP.Hand(mr); r = g["radius"]; top_cloth = PP.TOP + 2*r; h_c = 0.006; H = 0.006
    for e in (0.0015, 0.003, 0.005, 0.008):
        q_o, fr = PP.synth(hand, "pinch", PINCH["w_open"], e, h_c, H)
        if fr["cost"] < 1e-3 and fr["clear_score"] > -1e-4: break
    u_h = fr["u"]; down_h = np.asarray(fr["down"], float); third_h = np.cross(down_h, u_h)
    fam = []; x = fr["x"]
    for w in np.linspace(PINCH["w_open"], 0.0, 9):
        q_w, fw = PP.synth(hand, "pinch", float(w), e, h_c, H, x0=x); x = fw["x"]; hand.set(q_w); V = hand.verts_hand(stride=1)
        low = max(float((V[k] @ down_h).max()) for k in ("right_hand_thumb_2_link", "right_hand_index_1_link"))
        fam.append((float(w), np.array([q_w[n] for n in PP.FJ]), np.asarray(fw["c"]), low - float(np.asarray(fw["c"]) @ down_h)))
    def rot(axis, ang):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, axis, ang); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); return Rm.reshape(3, 3)
    def R_of(ux):
        ux = np.array(ux, float); ux /= np.linalg.norm(ux); third_w = np.cross([0, 0, -1.0], ux)
        return np.stack([ux, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T
    lo = np.array([mr.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([mr.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    xy = np.array(SITES[site]); z_tip = top_cloth - PINCH["press"]; fin = None
    if prefold:
        X0c = d.flexvert_xpos[vadr:vadr + nvert].copy(); rows = np.unique(np.round(X0c[:, 0], 4))
        x_c = float(rows[np.argmin(np.abs(rows - (rows.min() + prefold.get("h", 0.04) + 0.02)))])
        Xf, Hf = fin_positions(X0c, x_c=x_c, h=prefold.get("h", 0.04), spacing=g["spacing"], r=r)
        xy = np.array([x_c, xy[1]]); z_tip = top_cloth + 0.001
        dq = np.zeros(m.nv); qadr = []
        for i in range(nvert):    # slide-joint displacements that put vertex i at Xf[i] (axes in world)
            b = int(m.flex_vertbodyid[vadr + i]); j0 = int(m.body_jntadr[b]); nj = int(m.body_jntnum[b]); Rb_ = d.xmat[b].reshape(3, 3)
            A = np.stack([Rb_ @ m.jnt_axis[j0 + k] for k in range(nj)], 1); qv = np.linalg.lstsq(A, Xf[i] - X0c[i], rcond=None)[0]
            qadr.append(([int(m.jnt_qposadr[j0 + k]) for k in range(nj)], [int(m.jnt_dofadr[j0 + k]) for k in range(nj)], qv))
        fin = dict(x_c=x_c, H_mm=round(1000*Hf, 1), qadr=qadr, done=False)
    def p_c_of(k):   # pad-centre world target for family member k: centre over the site, lowest tip at the press height
        return np.array([xy[0], xy[1], z_tip + fam[k][3]])
    def dk_new(qf):
        dk = mujoco.MjData(mr); dk.qpos[:] = d.qpos[:nq_r]
        for qa_, v in zip(fq, qf): dk.qpos[qa_] = v
        return dk
    cands = []
    for ux in (([1, 0, 0], [-1, 0, 0]) if prefold else ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0])):     # a fold along y: opposition across it
        dk = dk_new(fam[0][1]); e1 = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0][2], p_c_of(0) + [0, 0, 0.12], R_of(ux))
        e2 = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0][2], p_c_of(0), R_of(ux)); cands.append((e1[0] + e2[0] + 0.05*(e1[1] + e2[1]), ux))
    R_star = R_of(min(cands, key=lambda c: c[0])[1]); ux_star = min(cands, key=lambda c: c[0])[1]
    dk = dk_new(fam[0][1]); PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0][2], p_c_of(0) + [0, 0, 0.12], R_star); q_pre = dk.qpos[arm_q].copy()
    via = np.array([0.12, xy[1], PP.TOP + 0.22]); PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0][2], via, R_star); q_via = dk.qpos[arm_q].copy()
    def solve_family(q_seed):
        out = []; dk = dk_new(fam[0][1]); dk.qpos[arm_q] = q_seed; res = []
        for k in range(len(fam)):
            for qa_, v in zip(fq, fam[k][1]): dk.qpos[qa_] = v
            res.append(PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[k][2], p_c_of(k), R_star)[0]); out.append(dk.qpos[arm_q].copy())
        return out, res
    q_fam, ik_res = solve_family(q_pre)
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy(); q_open = fam[0][1]
    T_SET, T_VIA, T_PRE, T_DESC, T_CLOSE, T_SQ = 1.0, 1.9, 2.8, 4.0, 5.0, 5.4
    T_LIFT = T_SQ + 1.5; T_END = T_LIFT + PINCH["hold"] if T_end is None else T_end
    def smooth(x_): x_ = float(np.clip(x_, 0, 1)); return x_*x_*(3 - 2*x_)
    def fam_at(sv):   # joint-space interpolation along the aperture family, sv in [0, 1]
        k = sv*(len(fam) - 1); i0 = int(min(np.floor(k), len(fam) - 2)); a_ = k - i0
        return (1 - a_)*fam[i0][1] + a_*fam[i0 + 1][1], (1 - a_)*q_fam[i0] + a_*q_fam[i0 + 1]
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    hand_geoms = {gg for gg in range(m.ngeom) if int(m.geom_bodyid[gg]) in hand_bodies}
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); fl = Sc["floor"]; feet = Sc["foot_geoms"]; tb = bid("torso_link")
    robot_geoms = set(Sc["robot_geoms"]); alpha = dt/(PP.LAG + dt); tg = np.array(d.ctrl); tgt_f = None; fz_prev = 1e3
    nsteps = int(round(T_END/dt)); every = max(1, int(round(0.005/dt))); trace = []; body_ik_done = []
    st = dict(nonfoot=False, upright_min=1.0, pen_hand=0.0, pen_table=0.0, max_hand_contacts=0, nan=False)
    P_set = None; P_rel0 = None; slip_mean = 0.0; slip_max = 0.0; q_lift = None; q_sq = None; recent = []; lift_hand_z0 = None
    names = {gg: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gg])) or "").replace("right_hand_", "") for gg in hand_geoms}
    snaps = {}
    for s_ in range(nsteps):
        t = s_*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if t < T_SET: qa_t = q_arm0; qf_t = qf0
            elif t < T_VIA: x_ = smooth((t - T_SET)/(T_VIA - T_SET)); qa_t = q_arm0 + x_*(q_via - q_arm0); qf_t = qf0 + x_*(q_open - qf0)
            elif t < T_PRE: qa_t = q_via + smooth((t - T_VIA)/(T_PRE - T_VIA))*(q_pre - q_via); qf_t = q_open
            elif t < T_DESC:
                if t >= T_PRE + 0.2*len(body_ik_done) and len(body_ik_done) < 6:     # pinch_v2 body_ik: re-solve on the body as it stands
                    q_fam, ik_res = solve_family(q_fam[0]); body_ik_done.append(round(t, 3))
                qa_t = q_pre + smooth((t - T_PRE)/(T_DESC - T_PRE))*(q_fam[0] - q_pre); qf_t = q_open
            elif t < T_CLOSE: qf_t, qa_t = fam_at(smooth((t - T_DESC)/(T_CLOSE - T_DESC)))
            elif t < T_SQ: qf_t, qa_t = fam_at(1.0)
            else:
                if q_lift is None:     # lift target from the hand as it is now (+ 10 cm), orientation kept
                    q_sq = fam_at(1.0)[1]; dk = dk_new(d.qpos[fq]); dk.qpos[arm_q] = q_sq; mujoco.mj_kinematics(mr, dk)
                    ph = dk.xpos[hb].copy(); Rh = dk.xmat[hb].reshape(3, 3).copy()
                    PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, np.zeros(3), ph + [0, 0, PINCH["lift"]], Rh); q_lift = dk.qpos[arm_q].copy()
                    lift_hand_z0 = float(d.xpos[hb][2])
                qf_t = fam_at(1.0)[0]; qa_t = q_sq + smooth((t - T_SQ)/(T_LIFT - T_SQ))*(q_lift - q_sq)
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
                if a_ not in fa: tg[a_] = Sc["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        if fin is not None and not fin["done"] and t >= T_DESC - 0.05:
            for qa_, da_, qv in fin["qadr"]:
                d.qpos[qa_] = d.qpos[qa_] + qv - (d.qpos[qa_] - Sc["q_settled"][qa_]); d.qvel[da_] = 0.0; d.qacc_warmstart[da_] = 0.0
            fin["done"] = True; fin["t"] = round(t, 4)
        BI.backemf_brake(m, d, Sc)
        if dump_at is not None and t >= dump_at and not snaps.get("_dumped"):   # diagnosis: model + full integration state
            snaps["_dumped"] = True; mujoco.mj_saveModel(m, dump_path + ".mjb", None)
            nst = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION); sv = np.zeros(nst); mujoco.mj_getState(m, d, sv, mujoco.mjtState.mjSTATE_INTEGRATION)
            np.save(dump_path + ".npy", sv)
        mujoco.mj_step(m, d)
        if s_ % every: continue
        if blew_up(m, d, s_ + 1): st["nan"] = True; break
        fz = 0.0; GE = d.contact.geom[:d.ncon]; FLX = d.contact.flex[:d.ncon]; rigid = (FLX[:, 0] < 0) & (FLX[:, 1] < 0)
        for ci in np.where(rigid & ((GE[:, 0] == fl) | (GE[:, 1] == fl)))[0]:
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]; oth = GE[ci, 1] if GE[ci, 0] == fl else GE[ci, 0]
            if oth not in feet and oth in robot_geoms: st["nonfoot"] = True
        fz_prev = fz; st["upright_min"] = min(st["upright_min"], float(d.xmat[tb][8]))
        hc, tc = _flex_hand_contacts(m, d, fid, hand_geoms, {tbl})
        if hc: st["pen_hand"] = min(st["pen_hand"], min(c_[3] for c_ in hc))
        if tc: st["pen_table"] = min(st["pen_table"], min(c_[3] for c_ in tc))
        st["max_hand_contacts"] = max(st["max_hand_contacts"], len(hc))
        X = d.flexvert_xpos[vadr:vadr + nvert]; Rh = d.xmat[hb].reshape(3, 3); ph = d.xpos[hb]
        vin = sorted({v for c_ in hc for v in c_[1]})
        if T_LIFT - 0.1 <= t < T_LIFT: recent.extend(vin)
        if t >= T_LIFT and P_set is None:
            P_set = sorted(set(recent)) or vin
            if P_set: P_rel0 = (X[P_set] - ph) @ Rh
        if P_set and t >= T_LIFT:
            rel = (X[P_set] - ph) @ Rh; dv = np.linalg.norm(rel - P_rel0, axis=1); slip_mean = max(slip_mean, float(dv.mean())); slip_max = max(slip_max, float(dv.max()))
        hgA = np.array(sorted(hand_geoms)); hand_tbl = int(np.sum(rigid & (((GE[:, 0] == tbl) & np.isin(GE[:, 1], hgA)) | ((GE[:, 1] == tbl) & np.isin(GE[:, 0], hgA)))))
        row = dict(t=round(t, 3), n_hand=len(hc), fn_hand=round(sum(c_[2] for c_ in hc), 3), links=sorted({names[c_[0]] for c_ in hc}), n_vert_hand=len(vin),
                   n_table=len(tc), hand_table=hand_tbl, zmax_mm=round(1000*float(X[:, 2].max() - (PP.TOP + r)), 1), n_lifted=int((X[:, 2] > PP.TOP + r + 0.03).sum()),
                   hand_z_mm=round(1000*float(ph[2] - (lift_hand_z0 if lift_hand_z0 is not None else ph[2])), 1),
                   pen_hand_mm=round(1000*min([c_[3] for c_ in hc] or [0.0]), 2), slip_mean_mm=round(1000*slip_mean, 2), slip_max_mm=round(1000*slip_max, 2),
                   aperture_mm=round(1000*float(np.linalg.norm(d.xpos[bid("right_hand_thumb_2_link")] - d.xpos[bid("right_hand_index_1_link")])), 1))
        if s_ % max(1, int(round(0.1/dt))) == 0:
            trace.append(row)
            if verbose and s_ % max(1, int(round(0.5/dt))) == 0: print(tag, json.dumps(row), flush=True)
        for nm_, tt_ in (("pre_close", T_DESC - 0.01), ("closed", T_SQ - 0.01), ("lift_end", T_LIFT), ("hold_end", T_END - 0.01)):
            if nm_ not in snaps and t >= tt_: snaps[nm_] = row
    X = d.flexvert_xpos[vadr:vadr + nvert]; last = trace[-1] if trace else {}
    hold_ok = bool(not st["nan"] and snaps.get("hold_end", {}).get("n_hand", 0) > 0 and snaps.get("hold_end", {}).get("zmax_mm", 0) >= 0.8*1000*PINCH["lift"]
                   and snaps.get("lift_end", {}).get("n_hand", 0) > 0)
    res = dict(tag=tag, dt=dt, site=site, solver=["PGS", "CG", "Newton"][int(m.opt.solver)], contact=cc, garment={k: g[k] for k in ("L", "W", "spacing", "radius", "stretch", "selfcollide", "areal_density")},
               table_mu=table_mu, nvert=nvert, pad_e_mm=1000*e, opp_axis_world=ux_star, family_ik_res_mm=[round(1000*v, 2) for v in ik_res], body_ik_times=body_ik_done,
               held=hold_ok, snaps=snaps, slip_mean_mm=round(1000*slip_mean, 2), slip_max_mm=round(1000*slip_max, 2), pinched_verts=P_set,
               pen_hand_min_mm=round(1000*st["pen_hand"], 2), pen_table_min_mm=round(1000*st["pen_table"], 2), max_hand_contacts=st["max_hand_contacts"],
               balanced=bool(not st["nonfoot"] and st["upright_min"] > 0.85), upright_min=round(st["upright_min"], 3), nan=st["nan"],
               wall_s=round(time.time() - t_wall0, 1), sim_s=T_END, transplant=rep, peak_rss_gb=round(peak_rss_gb(), 2), trace=trace,
               prefold=None if fin is None else dict(prefold, x_c=fin["x_c"], H_mm=fin["H_mm"], t=fin.get("t")))
    snaps.pop("_dumped", None)
    if record: res["final_cloth"] = X.round(4).tolist()
    os.makedirs(RES, exist_ok=True)
    if tag:
        json.dump(res, open(f"{RES}/hold_{tag}.json", "w"), indent=1, default=float)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("trace", "final_cloth")}, default=float), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ laundry world (in memory)
# Layout (robot at the origin facing +x, as every G1H scene): a 3 x 3 m room (x -1.0..2.0, y -1.5..1.5, low walls), the
# folding table in front of the robot (near edge x = 0.25, top 0.64 m: the H2 pinch table's height and near edge, widened),
# washer and dryer against the far wall with their doors facing the robot, a free-standing basket, and 3-5 garments dropped
# on the floor in a seeded, crumpled state.
ROOM = dict(x=(-1.0, 2.0), y=(-1.5, 1.5), wall_h=0.6, wall_t=0.05)
# Static furniture lives in jointless bodies declared AFTER the robot (world-body geoms would be numbered before the robot's
# and break the plant transplant); MuJoCo needs a positive body mass, so each static geom carries 1 g (no dynamics: fixed).
STATIC_GEOM_MASS = 0.001
# Cloth contact in the WORLD (garments dropped, crumpling, landing): the rigid-object contract's solimp (0.99, 0.999) makes
# CG diverge on impact (drape bench: NaN at first contact, 0.17 s, at 1 ms, 0.5 ms and 0.25 ms, with or without bending);
# Newton survives it at 44 s/s for one garment (unaffordable for 5), and MuJoCo's default solimp (0.9, 0.95) is stable
# under CG (2.2 s/s). The world uses the default solimp; the hold / drag trials keep the pre-registered contract.
WORLD_CLOTH_CONTACT = dict(solimp=(0.9, 0.95, 0.001, 0.5, 2.0))
FOLD_TABLE = dict(center=(0.55, -0.15), half=(0.30, 0.45, 0.02), top=0.64)
MACHINE = dict(size=(0.60, 0.60, 0.85), wall=0.02, opening=(0.34, 0.34), open_z=0.45, drum=(0.42, 0.40, 0.40),
               door=dict(half=(0.015, 0.19, 0.19), mass=1.5, damping=0.5, armature=0.01, range=(0.0, 1.92), axis=(0, 0, -1),
                         handle_mass=0.0),
               latch_release_torque=3.0,  # N m about the hinge (~10 N pulled at the 0.34 m handle lever) unlatches; re-latches at < 0.02 rad
               relatch_angle=0.02)
MACHINES = {"washer": dict(center=(1.65, 0.45), cycle_s=5.0), "dryer": dict(center=(1.65, -0.25), cycle_s=5.0)}
BASKET = dict(center=(-0.45, -0.95), half=(0.25, 0.18, 0.14), wall=0.01, mass=0.8)
GARMENT_TYPES = {   # single-layer rectangles; a T-shirt's two layers are represented only by doubling its areal density
    "towel": dict(L=0.40, W=0.30, areal_density=0.20),
    "washcloth": dict(L=0.30, W=0.30, areal_density=0.20),
    "tshirt_proxy": dict(L=0.50, W=0.40, areal_density=0.36),
}
FLOOR_REGION = dict(x=(0.35, 1.0), y=(0.45, 1.15))
DROP = dict(h=(0.25, 0.60), tilt=1.2, v_amp=1.0, T_settle=1.5)


def _box(name, pos, half, rgba=(0.8, 0.8, 0.82, 1), extra=""):
    return (f'<geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
            f'rgba="{" ".join(str(v) for v in rgba)}" {extra}/>')


def machine_xml(name, center, rgba=(0.92, 0.92, 0.95, 1)):
    """Front-loading machine: static cabinet (5 panels + a front panel with a square opening), an open-front drum box behind
    the opening, and a door on a hinge joint at the opening's +y edge (declared axis (0,0,-1): positive angle swings the door
    out toward the robot), joint damping, range, a handle at the free edge, and a latch (equality on the hinge angle, toggled
    by LatchController). Static parts are massless (they are fixed to the world: no dynamics, and the balance controller's
    world-COM reading only sees the door move)."""
    M = MACHINE; sx, sy, sz = M["size"]; w = M["wall"]; cx, cy = center; fx = cx - sx/2; ox, oz = M["opening"][0]/2, M["open_z"]
    oy = M["opening"][1]/2; ex = f'mass="{STATIC_GEOM_MASS}"'; out = [f'<body name="{name}">']
    out += [_box(f"{name}_back", (cx + sx/2 - w/2, cy, sz/2), (w/2, sy/2, sz/2), rgba, ex),
            _box(f"{name}_left", (cx, cy + sy/2 - w/2, sz/2), (sx/2, w/2, sz/2), rgba, ex),
            _box(f"{name}_right", (cx, cy - sy/2 + w/2, sz/2), (sx/2, w/2, sz/2), rgba, ex),
            _box(f"{name}_top", (cx, cy, sz - w/2), (sx/2, sy/2, w/2), rgba, ex),
            _box(f"{name}_bottom", (cx, cy, w/2), (sx/2, sy/2, w/2), rgba, ex)]
    z0, z1 = oz - M["opening"][1]/2, oz + M["opening"][1]/2; y0, y1 = cy - ox, cy + ox
    out += [_box(f"{name}_front_lo", (fx + w/2, cy, z0/2), (w/2, sy/2, z0/2), rgba, ex),
            _box(f"{name}_front_hi", (fx + w/2, cy, (z1 + sz)/2), (w/2, sy/2, (sz - z1)/2), rgba, ex),
            _box(f"{name}_front_l", (fx + w/2, (y1 + cy + sy/2)/2, oz), (w/2, (cy + sy/2 - y1)/2, (z1 - z0)/2), rgba, ex),
            _box(f"{name}_front_r", (fx + w/2, (y0 + cy - sy/2)/2, oz), (w/2, (y0 - cy + sy/2)/2, (z1 - z0)/2), rgba, ex)]
    dx, dy, dz = M["drum"]; dc = (fx + w + dx/2, cy, oz); dr = (0.55, 0.57, 0.62, 1)
    out += [_box(f"{name}_drum_back", (dc[0] + dx/2, cy, oz), (0.005, dy/2, dz/2), dr, ex),
            _box(f"{name}_drum_l", (dc[0], cy + dy/2, oz), (dx/2, 0.005, dz/2), dr, ex),
            _box(f"{name}_drum_r", (dc[0], cy - dy/2, oz), (dx/2, 0.005, dz/2), dr, ex),
            _box(f"{name}_drum_top", (dc[0], cy, oz + dz/2), (dx/2, dy/2, 0.005), dr, ex),
            _box(f"{name}_drum_bot", (dc[0], cy, oz - dz/2), (dx/2, dy/2, 0.005), dr, ex)]
    out.append(f'<site name="{name}_drum" type="box" pos="{dc[0]:.4f} {cy:.4f} {oz:.4f}" size="{dx/2 - 0.005:.4f} {dy/2 - 0.005:.4f} {dz/2 - 0.005:.4f}" rgba="0 1 0 0.1"/>')
    D = M["door"]; hy = cy + D["half"][1]; hx = fx - D["half"][0] - 0.001
    out.append(f'<body name="{name}_door" pos="{hx:.4f} {hy:.4f} {oz:.4f}">'
               f'<joint name="{name}_door_hinge" type="hinge" axis="{D["axis"][0]} {D["axis"][1]} {D["axis"][2]}" range="{D["range"][0]} {D["range"][1]}" '
               f'limited="true" damping="{D["damping"]}" armature="{D["armature"]}"/>'
               f'<geom name="{name}_door_panel" type="box" pos="0 {-D["half"][1]:.4f} 0" size="{D["half"][0]} {D["half"][1]} {D["half"][2]}" mass="{D["mass"]}" rgba="0.6 0.7 0.85 0.6"/>'
               f'<geom name="{name}_door_handle" type="box" pos="{-D["half"][0] - 0.015:.4f} {-2*D["half"][1] + 0.03:.4f} 0" size="0.015 0.01 0.06" mass="0.05" rgba="0.2 0.2 0.2 1"/>'
               f'<site name="{name}_handle" pos="{-D["half"][0] - 0.03:.4f} {-2*D["half"][1] + 0.03:.4f} 0" size="0.01"/></body>')
    out.append("</body>")
    return "".join(out), f'<joint name="{name}_latch" joint1="{name}_door_hinge" polycoef="0 0 0 0 0" active="true" solref="0.004 1"/>'


def world_spec(seed=0, n_garments=None, garment_over=None, contact=WORLD_CLOTH_CONTACT, selfcollide="none"):
    """Seeded, deterministic description of the laundry world: garment types, drop poses, initial velocity fields."""
    rng = np.random.default_rng(seed); n = int(n_garments or rng.integers(3, 6)); kinds = list(GARMENT_TYPES)
    gs = []; placed = []
    for i in range(n):
        kind = kinds[int(rng.integers(len(kinds)))]
        for _ in range(100):
            x = float(rng.uniform(*FLOOR_REGION["x"])); y = float(rng.uniform(*FLOOR_REGION["y"]))
            if all(np.hypot(x - a, y - b) > 0.25 for a, b in placed): break
        placed.append((x, y)); h = float(rng.uniform(*DROP["h"]))
        eul = [float(rng.uniform(-DROP["tilt"], DROP["tilt"])), float(rng.uniform(-DROP["tilt"], DROP["tilt"])), float(rng.uniform(-np.pi, np.pi))]
        vel = dict(k=rng.uniform(2.0, 8.0, size=(3, 2)).tolist(), ph=rng.uniform(0, 2*np.pi, size=(3, 2)).tolist(), amp=float(DROP["v_amp"]))
        g = dict(GARMENT, **GARMENT_TYPES[kind]); g.update(selfcollide=selfcollide, **(garment_over or {}))
        gs.append(dict(name=f"g{i}_{kind}", kind=kind, pos=(x, y, h), euler=eul, garment=g, vel=vel))
    return dict(seed=seed, garments=gs, contact=contact, machines=MACHINES, basket=BASKET, table=FOLD_TABLE, room=ROOM)


def world_xml(W_):
    """(worldbody XML, top-level XML) for the world description (furniture + garments). Appended after the robot."""
    R = ROOM; t = R["wall_t"]; h = R["wall_h"]; sm = f'mass="{STATIC_GEOM_MASS}"'; parts = ['<body name="room">']
    cx, cy = np.mean(R["x"]), np.mean(R["y"]); lx, ly = (R["x"][1] - R["x"][0])/2, (R["y"][1] - R["y"][0])/2; wr = (0.85, 0.83, 0.78, 1)
    parts += [_box("wall_n", (R["x"][1] + t, cy, h/2), (t, ly + 2*t, h/2), wr, sm), _box("wall_s", (R["x"][0] - t, cy, h/2), (t, ly + 2*t, h/2), wr, sm),
              _box("wall_e", (cx, R["y"][1] + t, h/2), (lx, t, h/2), wr, sm), _box("wall_w", (cx, R["y"][0] - t, h/2), (lx, t, h/2), wr, sm), "</body>"]
    T_ = W_["table"]; th = T_["half"]
    parts.append('<body name="fold_table">' + _box("fold_table_top", (T_["center"][0], T_["center"][1], T_["top"] - th[2]), th, (0.6, 0.45, 0.3, 1),
                 sm + ' solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"') + "</body>")
    eqs = []
    for nm, mc_ in W_["machines"].items():
        x_, e_ = machine_xml(nm, mc_["center"]); parts.append(x_); eqs.append(e_)
    B = W_["basket"]; bh = B["half"]; bw = B["wall"]; bx, by = B["center"]
    parts.append(f'<body name="basket" pos="{bx} {by} {bh[2] + 0.001}"><freejoint name="basket_free"/>'
                 + _box("basket_bottom", (0, 0, -bh[2] + bw), (bh[0], bh[1], bw), (0.75, 0.6, 0.4, 1), f'mass="{0.4*B["mass"]}"')
                 + _box("basket_px", (bh[0] - bw, 0, 0), (bw, bh[1], bh[2]), (0.75, 0.6, 0.4, 1), f'mass="{0.15*B["mass"]}"')
                 + _box("basket_nx", (-bh[0] + bw, 0, 0), (bw, bh[1], bh[2]), (0.75, 0.6, 0.4, 1), f'mass="{0.15*B["mass"]}"')
                 + _box("basket_py", (0, bh[1] - bw, 0), (bh[0], bw, bh[2]), (0.75, 0.6, 0.4, 1), f'mass="{0.15*B["mass"]}"')
                 + _box("basket_ny", (0, -bh[1] + bw, 0), (bh[0], bw, bh[2]), (0.75, 0.6, 0.4, 1), f'mass="{0.15*B["mass"]}"') + "</body>")
    cols = [(0.85, 0.3, 0.3, 1), (0.3, 0.6, 0.85, 1), (0.95, 0.8, 0.3, 1), (0.4, 0.8, 0.45, 1), (0.7, 0.45, 0.8, 1)]
    for i, gd in enumerate(W_["garments"]):
        parts.append(garment_xml(gd["name"], gd["garment"], pos=gd["pos"], euler=gd["euler"], contact=W_.get("contact"), rgba=cols[i % len(cols)]))
    return "".join(parts), EXT + "<equality>" + "".join(eqs) + "</equality>"


def build_world(seed=0, with_robot=False, S=None, **kw):
    """Compile the laundry world in memory. with_robot: appended after the plant S (transplant); else a standalone world
    (floor + furniture + garments) for tests and benches. Returns (m, info)."""
    W_ = world_spec(seed, **kw); wx, top = world_xml(W_)
    if S is not None:
        m, S_c, rep = transplant(S, wx, top); return m, dict(spec=W_, S=S_c, transplant=rep)
    if with_robot:
        x = _insert(_robot_xml(), wx, top)
    else:
        x = (f'<mujoco><compiler angle="radian"/><option timestep="0.001" integrator="implicitfast"/>{top}<worldbody>'
             f'<geom name="floor" type="plane" size="0 0 0.05"/>{wx}</worldbody></mujoco>')
    return compile_xml(x), dict(spec=W_)


def init_garment_velocities(m, d, W_):
    """Seeded smooth initial velocity field per garment (crumples it on landing): v_i(p) = amp * sin(k . p_local + phase)."""
    for gi, gd in enumerate(W_["garments"]):
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, gd["name"]); va = int(m.flex_vertadr[f]); nv_ = int(m.flex_vertnum[f])
        X = d.flexvert_xpos[va:va + nv_]; X0 = X - X.mean(0); k = np.array(gd["vel"]["k"]); ph = np.array(gd["vel"]["ph"])
        for i in range(nv_):
            b = int(m.flex_vertbodyid[va + i]); j = int(m.body_jntadr[b]); dof = int(m.jnt_dofadr[j])
            v = gd["vel"]["amp"]*np.sin(k[:, 0]*X0[i, 0] + k[:, 1]*X0[i, 1] + ph[:, 0])*np.cos(ph[:, 1])
            for a_ in range(int(m.body_jntnum[b])): d.qvel[dof + a_] = v[a_]
    mujoco.mj_forward(m, d)


def garment_vertices(m, d, name):
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name); va = int(m.flex_vertadr[f])
    return d.flexvert_xpos[va:va + int(m.flex_vertnum[f])].copy()


def garment_model_mass(m, name):
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name); va = int(m.flex_vertadr[f])
    return float(m.body_mass[m.flex_vertbodyid[va:va + int(m.flex_vertnum[f])]].sum())


def drum_aabb(m, d, machine):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{machine}_drum"); c = d.site_xpos[sid]; h = m.site_size[sid]
    return (c - h).tolist(), (c + h).tolist()


class LatchController:
    """The latch: an equality on the hinge angle (active = latched). It releases when the constraint carries more than the
    declared torque (the handle pulled hard enough), and re-engages when the door is back within relatch_angle of closed
    while closing. Called once per step after mj_step."""
    def __init__(self, m, machines=MACHINES):
        self.eq = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{n}_latch") for n in machines}
        self.j = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_door_hinge") for n in machines}
        self.qa = {n: int(m.jnt_qposadr[j]) for n, j in self.j.items()}; self.da = {n: int(m.jnt_dofadr[j]) for n, j in self.j.items()}
    def torque(self, d, n):
        rows = [i for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i] == self.eq[n]]
        return float(sum(d.efc_force[i] for i in rows))
    def step(self, m, d):
        out = {}
        for n in self.eq:
            ang = float(d.qpos[self.qa[n]]); w = float(d.qvel[self.da[n]])
            if d.eq_active[self.eq[n]]:
                if abs(self.torque(d, n)) > MACHINE["latch_release_torque"]: d.eq_active[self.eq[n]] = 0
            elif ang < MACHINE["relatch_angle"] and w <= 0.0:
                d.eq_active[self.eq[n]] = 1
            out[n] = dict(angle=ang, latched=bool(d.eq_active[self.eq[n]]))
        return out


# ------------------------------------------------------------------------------------------------ DECLARED symbolic wash / dry
class LaundryState:
    """DECLARED SYMBOLIC STATE, NOT PHYSICS. Garments: clean (bool), wet (bool), dry = not wet. Machines: running, elapsed.
    Rules:
      start(machine): allowed only with the door closed (angle < closed_angle) and latched; else refused (returns False).
      update(dt, garment_vertices, doors): while running, if the door is open or unlatched the cycle is ABORTED (no effect);
        otherwise elapsed += dt; each garment with >= inside_frac of its vertices inside the drum volume for the WHOLE cycle
        gets the effect when elapsed >= cycle_s: washer -> clean = True, wet = True; dryer -> wet = False. Then the machine stops.
      A garment that enters or leaves the drum mid-cycle gets no effect."""
    def __init__(self, garments, machines=None, inside_frac=0.9, closed_angle=0.05):
        self.g = {n: dict(clean=False, wet=False) for n in garments}
        self.machines = {n: dict(kind=("washer" if n.startswith("washer") else "dryer"), cycle_s=float(v["cycle_s"]), running=False,
                                 elapsed=0.0, members=None, done=0, aborted=0) for n, v in (machines or MACHINES).items()}
        self.inside_frac = inside_frac; self.closed_angle = closed_angle; self.log = []
    @staticmethod
    def inside(X, aabb):
        lo, hi = np.asarray(aabb[0]), np.asarray(aabb[1]); X = np.asarray(X)
        return float(np.mean(np.all((X >= lo) & (X <= hi), axis=1))) if len(X) else 0.0
    def closed(self, door):
        return door["angle"] < self.closed_angle and door["latched"]
    def start(self, name, door):
        M = self.machines[name]
        if M["running"] or not self.closed(door): self.log.append(("refused", name)); return False
        M.update(running=True, elapsed=0.0, members=None); self.log.append(("start", name)); return True
    def update(self, dt, verts, doors, aabbs):
        """verts: garment -> (N, 3) vertex positions; doors: machine -> dict(angle, latched); aabbs: machine -> (lo, hi)."""
        for n, M in self.machines.items():
            if not M["running"]: continue
            if not self.closed(doors[n]):
                M.update(running=False, elapsed=0.0, members=None); M["aborted"] += 1; self.log.append(("abort", n)); continue
            ins = {gname for gname, X in verts.items() if self.inside(X, aabbs[n]) >= self.inside_frac}
            M["members"] = ins if M["members"] is None else (M["members"] & ins)
            M["elapsed"] += dt
            if M["elapsed"] >= M["cycle_s"] - 1e-12:
                for gname in sorted(M["members"]):
                    if M["kind"] == "washer": self.g[gname].update(clean=True, wet=True)
                    else: self.g[gname].update(wet=False)
                self.log.append(("done", n, sorted(M["members"]))); M.update(running=False, elapsed=0.0, members=None); M["done"] += 1
        return self.g
    def summary(self):
        return {n: dict(v, dry=not v["wet"]) for n, v in self.g.items()}


# ------------------------------------------------------------------------------------------------ pin-and-drag
DRAG = dict(site=(0.31, -0.20), press_start=0.001, F_ref=2.0, k_adm=0.0005, travel=0.10, T_drag=2.0, near=0.02)
POINT_HAND = {"right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.3, "right_hand_thumb_2_joint": -1.0,
              "right_hand_index_0_joint": 0.10, "right_hand_index_1_joint": 0.10,
              "right_hand_middle_0_joint": 1.4, "right_hand_middle_1_joint": 1.6}     # engine.fingertip_pointing's pointing hand


def _trial_setup(dt, contact=None, garment=None, solver=None, table_mu=None, world=None):
    """Plant + cloth-on-table world (or world = (worldbody xml, top xml)) + PP's balance / arm / finger servos."""
    import branch_i as BI, balance as B_
    from engine import core, precision_pinch as PP
    PP.use_construction("pinch_v2")
    g = dict(GARMENT, **(garment or {})); cc = dict(CLOTH_CONTACT, **(contact or {}))
    S = robot_plant(dt); mr = S["m"]
    wx, top = world if world is not None else (cloth_on_table_xml(g, cc), "")
    mc, Sc, rep = transplant(S, wx, top, solver=solver); assert rep["ok"], rep
    if table_mu is not None:
        tg_ = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); mc.geom_friction[tg_] = [table_mu, 0.005, 0.0001]; mc.geom_priority[tg_] = 3
    m = mc; d = mujoco.MjData(m); d.qpos[:] = Sc["q_settled"]; d.qvel[:] = Sc["v_settled"]; mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); J = Sc["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    C = dict(m=m, d=d, mr=mr, S=Sc, g=g, cc=cc, rep=rep, PP=PP, BI=BI, jid=jid, bid=bid, hb=bid("right_wrist_yaw_link"), nq_r=Sc["nq_robot"])
    C["arm_a"] = [aid_of[jid(n)] for n in PP.ARM]; C["arm_q"] = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; C["arm_d"] = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    C["fa"] = [aid_of[jid(n)] for n in PP.FJ]; C["fq"] = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    BI._set_capacity_limits(m, Sc, None)
    ctl = core.landing_controller(Sc, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(Sc["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(Sc); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(Sc["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(C["arm_a"])
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, C["fa"]):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(PP.grip_frac(0.0) if n != "right_hand_thumb_0_joint" else 1.0))
    for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
        if a_ not in C["fa"]: d.ctrl[a_] = Sc["q_settled"][qad]
    C["ctl"] = ctl
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == C["hb"]}
    C["hand_geoms"] = {gg for gg in range(m.ngeom) if int(m.geom_bodyid[gg]) in hand_bodies}
    C["names"] = {gg: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gg])) or "").replace("right_hand_", "") for gg in C["hand_geoms"]}
    C["tbl"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    return C


def pin_drag_rollout(dt, contact=None, garment=None, solver="CG", table_mu=None, tag="", verbose=True):
    """Index fingertip (pointing hand) pressed onto the cloth 10 mm inside its near edge (2 N admittance target), slid 10 cm
    over 2 s along the reachable direction (chosen by path IK residual; +y in practice), held 0.5 s, lifted. Measures how far
    the cloth under the tip moves relative to the tip (drag ratio)."""
    t_wall0 = time.time(); C = _trial_setup(dt, contact, garment, solver, table_mu); m, d, mr, PP, BI = C["m"], C["d"], C["mr"], C["PP"], C["BI"]
    Sc = C["S"]; ctl = C["ctl"]; hb = C["hb"]; arm_q, arm_d, arm_a, fq, fa = C["arm_q"], C["arm_d"], C["arm_a"], C["fq"], C["fa"]; nq_r = C["nq_r"]
    jid, bid = C["jid"], C["bid"]; r = C["g"]["radius"]; top_cloth = PP.TOP + 2*r; fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid])
    qpt = np.array([POINT_HAND[n] for n in PP.FJ]); tipb = bid("right_hand_index_1_link")
    lo = np.array([mr.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([mr.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    def dk_new():
        dk = mujoco.MjData(mr); dk.qpos[:] = d.qpos[:nq_r]
        for qa_, v in zip(fq, qpt): dk.qpos[qa_] = v
        mujoco.mj_kinematics(mr, dk); return dk
    # orientation: a pinch-plan hand frame (fingers down; opposition axis one of the 4 horizontal axes), turned so the index
    # distal axis points straight down; the base axis and the drag direction (+x, +y, -y) are chosen by the arm's reach
    # along the whole 10 cm path (smallest worst IK residual, then smallest sum): PP's scaffold rule applied to a path.
    hand = PP.Hand(mr); q_o, fr = PP.synth(hand, "pinch", 0.04, 0.0015, 0.006, 0.006); u_h = fr["u"]; down_h = np.asarray(fr["down"]); third_h = np.cross(down_h, u_h)
    hand.set(dict(zip(PP.FJ, qpt))); Rb = hand.d.xmat[tipb].reshape(3, 3); Rh = hand.d.xmat[hand.hb].reshape(3, 3)
    gtip = [gg for gg in range(mr.ngeom) if mr.geom_bodyid[gg] == tipb and mr.geom_contype[gg]][0]; mid = mr.geom_dataid[gtip]
    Vl = mr.mesh_vert[mr.mesh_vertadr[mid]:mr.mesh_vertadr[mid] + mr.mesh_vertnum[mid]].astype(float); Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, mr.geom_quat[gtip])
    Vb = Vl @ Rg.reshape(3, 3).T + mr.geom_pos[gtip]; o_h = (hand.d.xpos[tipb] - hand.d.xpos[hand.hb]) @ Rh; Vh = (hand.d.xpos[tipb] + Vb @ Rb.T - hand.d.xpos[hand.hb]) @ Rh
    ax_h = Vh[np.argmax(np.linalg.norm(Vh - o_h, axis=1))] - o_h
    xy0 = np.array(DRAG["site"]); z_cmd = top_cloth - DRAG["press_start"]; best = None
    for ux in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
        ux_ = np.array(ux, float); R0 = np.stack([ux_, [0, 0, -1.0], np.cross([0, 0, -1.0], ux_)], 1) @ np.stack([u_h, down_h, third_h], 1).T
        ax_w = R0 @ (ax_h/np.linalg.norm(ax_h)); v = np.cross(ax_w, [0, 0, -1.0]); sa = np.linalg.norm(v); ca = float(ax_w @ [0, 0, -1.0])
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); Rs = (np.eye(3) if sa < 1e-9 else np.eye(3) + K + K @ K*(1 - ca)/sa**2) @ R0
        p_t = Vh[np.argmax(Vh @ (Rs.T @ np.array([0, 0, -1.0])))]
        for dirn in ([1, 0, 0], [0, 1, 0], [0, -1, 0]):
            dkp = dk_new(); rs = []
            for kx in np.linspace(0, DRAG["travel"], 6):
                rs.append(PP.arm_ik(mr, dkp, arm_q, arm_d, lo, hi, hb, p_t, np.array([xy0[0], xy0[1], z_cmd]) + kx*np.array(dirn, float), Rs)[0])
            key = (round(max(rs), 4), round(sum(rs), 4))
            if best is None or key < best[0]: best = (key, Rs, p_t, np.array(dirn, float), ux)
    _, R_star, p_tip_h, dirv, ux_star = best
    dk = dk_new(); PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, p_tip_h, np.array([xy0[0], xy0[1], z_cmd + 0.10]), R_star); q_pre = dk.qpos[arm_q].copy()
    via = np.array([0.12, xy0[1], PP.TOP + 0.22]); PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, p_tip_h, via, R_star); q_via = dk.qpos[arm_q].copy()
    dk = dk_new(); dk.qpos[arm_q] = q_pre; ik_res = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, p_tip_h, np.array([xy0[0], xy0[1], z_cmd]), R_star); q_touch = dk.qpos[arm_q].copy()
    # the drag path planned once (warm-started chain, no per-tick IK flips): 21 waypoints along the drag direction at the
    # nominal height and at +4 mm; the admittance blends the two levels (linear in joint space, extrapolated below nominal)
    NW = 21; QP = {0: [], 1: []}; path_res = []
    for lev, dz in ((0, 0.0), (1, 0.004)):
        dkp = dk_new(); dkp.qpos[arm_q] = q_touch
        for k in range(NW):
            rr = PP.arm_ik(mr, dkp, arm_q, arm_d, lo, hi, hb, p_tip_h, np.array([xy0[0], xy0[1], z_cmd + dz]) + DRAG["travel"]*k/(NW - 1)*dirv, R_star)
            QP[lev].append(dkp.qpos[arm_q].copy()); path_res.append(rr[0])
    QP = {k: np.array(v) for k, v in QP.items()}; z_nom = z_cmd
    def path_q(sx, zc):
        kf = np.clip(sx/DRAG["travel"], 0, 1)*(NW - 1); i0 = int(min(np.floor(kf), NW - 2)); a_ = kf - i0
        q0_ = (1 - a_)*QP[0][i0] + a_*QP[0][i0 + 1]; q1_ = (1 - a_)*QP[1][i0] + a_*QP[1][i0 + 1]
        return q0_ + ((zc - z_nom)/0.004)*(q1_ - q0_)
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy()
    T_SET, T_VIA, T_PRE, T_DESC, T_PRESS = 1.0, 1.9, 2.8, 4.0, 4.5; T_DR = T_PRESS + DRAG["T_drag"]; T_REST = T_DR + 0.5; T_END = T_REST + 0.8
    def smooth(x_): x_ = float(np.clip(x_, 0, 1)); return x_*x_*(3 - 2*x_)
    alpha = dt/(PP.LAG + dt); tg = np.array(d.ctrl); tgt_f = None; fz_prev = 1e3; every = max(1, int(round(0.005/dt))); nsteps = int(round(T_END/dt))
    fn_f = 0.0; q_cmd = q_touch.copy(); last_adm = -1.0; X0 = None; near = None; trace = []; snaps = {}; tip0 = None; st = dict(nan=False, pen=0.0, maxfn=0.0)
    for s_ in range(nsteps):
        t = s_*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if t < T_SET: qa_t = q_arm0; qf_t = qf0
            elif t < T_VIA: x_ = smooth((t - T_SET)/(T_VIA - T_SET)); qa_t = q_arm0 + x_*(q_via - q_arm0); qf_t = qf0 + x_*(qpt - qf0)
            elif t < T_PRE: qa_t = q_via + smooth((t - T_VIA)/(T_PRE - T_VIA))*(q_pre - q_via); qf_t = qpt
            elif t < T_DESC: qa_t = q_pre + smooth((t - T_PRE)/(T_DESC - T_PRE))*(q_touch - q_pre); qf_t = qpt
            elif t < T_REST:
                if t - last_adm >= 0.02 - 1e-9:       # admittance on the tip-cloth normal force (50 Hz), path along +x
                    last_adm = t; z_cmd = float(np.clip(z_cmd + DRAG["k_adm"]*float(np.clip((fn_f - DRAG["F_ref"])/DRAG["F_ref"], -1, 1)), z_nom - 0.004, z_nom + 0.008))
                    sx = DRAG["travel"]*smooth((t - T_PRESS)/DRAG["T_drag"]) if t >= T_PRESS else 0.0
                    q_cmd = path_q(sx, z_cmd)
                qa_t = q_cmd; qf_t = qpt
            else:
                if "q_up" not in snaps: snaps["q_from"] = q_cmd.copy(); snaps["q_up"] = QP[0][-1] + 11.0*(QP[1][-1] - QP[0][-1])   # ~ +44 mm (joint-space extrapolation; after the measurement)
                qa_t = snaps["q_from"] + smooth((t - T_REST)/0.6)*(snaps["q_up"] - snaps["q_from"]); qf_t = qpt
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
                if a_ not in fa: tg[a_] = Sc["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        BI.backemf_brake(m, d, Sc); mujoco.mj_step(m, d)
        if s_ % every: continue
        if blew_up(m, d, s_ + 1): st["nan"] = True; break
        GE = d.contact.geom[:d.ncon]; FLX = d.contact.flex[:d.ncon]; rigid = (FLX[:, 0] < 0) & (FLX[:, 1] < 0); fz = 0.0; fl = Sc["floor"]
        for ci in np.where(rigid & ((GE[:, 0] == fl) | (GE[:, 1] == fl)))[0]:
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]
        fz_prev = fz
        hc, tc = _flex_hand_contacts(m, d, fid, C["hand_geoms"], {C["tbl"]}); fn = sum(c_[2] for c_ in hc); fn_f += min(1.0, 0.005/0.01)*(fn - fn_f)
        if hc: st["pen"] = min(st["pen"], min(c_[3] for c_ in hc))
        X = d.flexvert_xpos[vadr:vadr + nvert]; Rh_ = d.xmat[hb].reshape(3, 3); tip = d.xpos[hb] + Rh_ @ p_tip_h
        if t >= T_PRESS and X0 is None:
            X0 = X.copy(); tip0 = tip.copy(); near = np.where(np.linalg.norm(X0[:, :2] - tip0[:2], axis=1) < DRAG["near"])[0]
        if T_PRESS <= t < T_REST + 1e-9: st["maxfn"] = max(st["maxfn"], fn)
        if X0 is not None:
            dX = (X - X0) @ dirv; dtip = tip - tip0; s0 = X0 @ dirv
            row = dict(t=round(t, 3), tip_dx_mm=round(1000*float(dtip @ dirv), 1), near_dx_mm=round(1000*float(dX[near].mean()), 1) if len(near) else None,
                       cloth_dx_mm=round(1000*float(dX.mean()), 1), far_edge_dx_mm=round(1000*float(dX[s0 > s0.max() - 0.01].mean()), 1),
                       fn=round(fn, 2), n_hand=len(hc), links=sorted({C["names"][c_[0]] for c_ in hc}), zmax_mm=round(1000*float(X[:, 2].max() - (PP.TOP + r)), 1),
                       tip_z_mm=round(1000*float(tip[2] - top_cloth), 2), z_cmd_mm=round(1000*(z_cmd - z_nom), 2), tip_off_path_mm=round(1000*float(np.linalg.norm(dtip[:2] - (dtip @ dirv)*dirv[:2])), 1))
            if s_ % max(1, int(round(0.1/dt))) == 0:
                trace.append(row)
                if verbose and s_ % max(1, int(round(0.5/dt))) == 0: print(tag, json.dumps(row), flush=True)
            if "drag_end" not in snaps and t >= T_DR: snaps["drag_end"] = row
            if "rest_end" not in snaps and t >= T_REST - 0.01: snaps["rest_end"] = row
        if "touch" not in snaps and t >= T_PRESS - 0.01: snaps["touch"] = dict(fn=round(fn, 2), n_hand=len(hc), links=sorted({C["names"][c_[0]] for c_ in hc}), tip_z_mm=round(1000*float(tip[2] - top_cloth), 2))
    e = snaps.get("rest_end", {}); te = e.get("tip_dx_mm") or 0.0
    res = dict(tag=tag, dt=dt, solver=["PGS", "CG", "Newton"][int(m.opt.solver)], contact=C["cc"], table_mu=table_mu, nvert=nvert, ik_res_mm=round(1000*ik_res[0], 2),
               path_ik_res_max_mm=round(1000*max(path_res), 2), z_cmd_end_mm=round(1000*(z_cmd - z_nom), 2), drag_dir=dirv.tolist(), base_axis=ux_star,
               touch=snaps.get("touch"), drag_end=snaps.get("drag_end"), rest_end=e,
               drag_ratio_near=None if not e or e.get("near_dx_mm") is None or abs(te) < 1 else round(e["near_dx_mm"]/te, 3),
               drag_ratio_whole=None if not e or abs(te) < 1 else round(e["cloth_dx_mm"]/te, 3), maxfn_N=round(st["maxfn"], 2), pen_min_mm=round(1000*st["pen"], 2),
               nan=st["nan"], wall_s=round(time.time() - t_wall0, 1), sim_s=T_END, peak_rss_gb=round(peak_rss_gb(), 2), trace=trace)
    os.makedirs(RES, exist_ok=True)
    if tag: json.dump(res, open(f"{RES}/drag_{tag}.json", "w"), indent=1, default=float)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "trace"}, default=float), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ cost + world drop
def cost_bench(case="robot", selfcollide="none", solver="CG", dt=0.001, T=1.0, seed=0, tag=""):
    """Wall seconds per simulated second at dt with the robot standing under PP's stand controller (arm and fingers held):
    case robot (robot + H2 table), garment (+ one 336-vertex garment on the table), world (+ the full laundry world, seed,
    garments dropping and crumpling on the floor). Peak RSS of the process is reported."""
    world = None; info = {}
    if case == "garment": world = (cloth_on_table_xml(dict(GARMENT, selfcollide=selfcollide)), "")
    elif case == "world":
        W_ = world_spec(seed, n_garments=5, selfcollide=selfcollide); world = world_xml(W_); info["garments"] = [g["name"] for g in W_["garments"]]
    elif case == "robot": world = ("", "")
    t0 = time.time(); C = _trial_setup(dt, solver=solver, world=world); t_build = time.time() - t0; m, d, Sc, ctl, BI = C["m"], C["d"], C["S"], C["ctl"], C["BI"]
    if case == "world": init_garment_velocities(m, d, W_)
    LC = LatchController(m) if case == "world" else None
    alpha = dt/(C["PP"].LAG + dt); tg = np.array(d.ctrl); tgt_f = None; q_hold = d.qpos.copy(); niter = []; ncon = []; nefc = []
    n = int(round(T/dt)); t1 = time.time(); bad = False
    for s_ in range(n):
        t = s_*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, True); tg[C["arm_a"]] = q_hold[C["arm_q"]]; tg[C["fa"]] = q_hold[C["fq"]]
            for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
                if a_ not in C["fa"]: tg[a_] = Sc["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f; BI.backemf_brake(m, d, Sc); mujoco.mj_step(m, d)
        if LC is not None: LC.step(m, d)
        if s_ % 10 == 0:
            niter.append(int(d.solver_niter[0])); ncon.append(d.ncon); nefc.append(d.nefc)
            if blew_up(m, d, s_ + 1): bad = True; break
    wall = time.time() - t1; tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    r = dict(tag=tag, case=case, selfcollide=selfcollide, solver=["PGS", "CG", "Newton"][int(m.opt.solver)], iterations=int(m.opt.iterations), dt=dt, T=T,
             sim_done=round((s_ + 1)*dt, 4), nv=int(m.nv), nflexvert=int(m.nflexvert), wall_per_sim_s=round(wall/((s_ + 1)*dt), 2), build_s=round(t_build, 1),
             niter_mean=round(float(np.mean(niter)), 1), niter_max=int(np.max(niter)), ncon_mean=round(float(np.mean(ncon)), 1), nefc_mean=round(float(np.mean(nefc)), 1),
             unstable=bad, upright_end=round(float(d.xmat[tb][8]), 3), peak_rss_gb=round(peak_rss_gb(), 2), **info)
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/cost.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
    print("RESULT", json.dumps(r), flush=True); return r


def self_metrics(m, d, name):
    """Per garment: self-contacts and interpenetrations (non-neighbour vertex pairs closer than 2 radius minus 1 mm)."""
    from scipy.spatial import cKDTree
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name); va = int(m.flex_vertadr[f]); nv_ = int(m.flex_vertnum[f]); r = float(m.flex_radius[f])
    X = d.flexvert_xpos[va:va + nv_]; E = m.flex_edge[m.flex_edgeadr[f]:m.flex_edgeadr[f] + m.flex_edgenum[f]]; nb = {(int(a), int(b)) for a, b in E} | {(int(b), int(a)) for a, b in E}
    pairs = [(i, j) for i, j in cKDTree(X).query_pairs(2*r - 0.001) if (i, j) not in nb]
    n = d.ncon; FL = d.contact.flex[:n]; selfc = int(np.sum((FL[:, 0] == f) & (FL[:, 1] == f)))
    xy = X[:, :2]; ext = np.ptp(xy, 0); vb = m.flex_vertbodyid[va:va + nv_]
    vmax = max(float(np.linalg.norm(d.qvel[m.body_dofadr[b]:m.body_dofadr[b] + m.body_dofnum[b]])) for b in vb)
    return dict(self_contacts=selfc, interpenetrating_pairs=len(pairs), height_mm=round(1000*float(X[:, 2].max()), 1), footprint_xy_m=[round(float(v), 3) for v in ext],
                vmax_end=round(vmax, 3), on_wall=bool(np.any(np.abs(X[:, 1]) > ROOM["y"][1] - 0.02) or np.any(X[:, 0] > 1.33)))


def world_drop(seed=0, selfcollide="none", T=None, dt=0.001, solver="CG", tag=""):
    """Standalone laundry world (no robot): garments dropped with their seeded pose and velocity field, settled for T s.
    Reports cost, crumple state and self-penetration per garment (self-collision on vs off)."""
    T = T or DROP["T_settle"]; m, info = build_world(seed, selfcollide=selfcollide); W_ = info["spec"]
    m.opt.timestep = dt; m.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + solver.upper())
    if solver.upper() == "CG": m.opt.iterations = CG_ITERS
    d = mujoco.MjData(m); init_garment_velocities(m, d, W_); LC = LatchController(m); n = int(round(T/dt)); t0 = time.time(); bad = False
    for s_ in range(n):
        mujoco.mj_step(m, d); LC.step(m, d)
        if s_ % 50 == 0 and blew_up(m, d, s_ + 1): bad = True; break
    wall = time.time() - t0
    per = {g["name"]: self_metrics(m, d, g["name"]) for g in W_["garments"]}
    st = LaundryState([g["name"] for g in W_["garments"]])
    r = dict(tag=tag, seed=seed, selfcollide=selfcollide, solver=solver, dt=dt, T=T, nflexvert=int(m.nflexvert), wall_per_sim_s=round(wall/((s_ + 1)*dt), 2),
             unstable=bad, garments=per, symbolic=st.summary(), doors=LC.step(m, d), peak_rss_gb=round(peak_rss_gb(), 2))
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/world_drop.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
    print("RESULT", json.dumps(r), flush=True); return r


# ------------------------------------------------------------------------------------------------ summary tables
def summarize(write=True):
    """Markdown tables (hold, drag, cost, world drop, cloth bench) from results/laundry; written to summary.md."""
    import glob
    L_ = ["## Hold trials", "", "| run | dt ms | solver | HELD | lost at s | contacts at lift end | squeeze N at lift end | hold-end max height mm | slip mean/max mm | min hand-cloth dist mm | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(f"{RES}/hold_*.json")):
        r = json.load(open(f)); le = r["snaps"].get("lift_end", {}); he = r["snaps"].get("hold_end", {})
        lost = next((row["t"] for row in r["trace"] if row["t"] > 5.5 and row["n_hand"] == 0), None)
        L_.append(f"| {os.path.basename(f)[5:-5]} | {1000*r['dt']:g} | {r['solver']} | {'**yes**' if r['held'] else 'no'}{' (NaN)' if r['nan'] else ''} | {lost} | {le.get('n_hand')} | {le.get('fn_hand')} | "
                  f"{he.get('zmax_mm')} | {(str(r['slip_mean_mm']) + '/' + str(r['slip_max_mm'])) if r['pinched_verts'] else 'n/a (nothing pinched at lift end)'} | {r['pen_hand_min_mm']} | {r['wall_s']} |")
    L_ += ["", "## Pin-and-drag", "", "| run | dt ms | table mu | tip travel mm | cloth under tip mm | whole cloth mm | far edge mm | drag ratio (near) | normal force mean/max N | wall s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(f"{RES}/drag_*.json")):
        r = json.load(open(f)); e = r["rest_end"]; fns = [row["fn"] for row in r["trace"] if 4.5 <= row["t"] <= 7.0]
        L_.append(f"| {os.path.basename(f)[5:-5]} | {1000*r['dt']:g} | {r['table_mu'] or 'contract 0.8'} | {e.get('tip_dx_mm')} | {e.get('near_dx_mm')} | {e.get('cloth_dx_mm')} | {e.get('far_edge_dx_mm')} | "
                  f"{r['drag_ratio_near']} | {np.mean(fns):.2f}/{np.max(fns):.2f} | {r['wall_s']} |")
    if os.path.exists(f"{RES}/cost.jsonl"):
        L_ += ["", "## Cost (dt 1 ms)", "", "| tag | case | self-collision | solver (iters) | flex vertices | nv | wall s per sim s | mean contacts | mean constraint rows | unstable | peak RSS GB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for l in open(f"{RES}/cost.jsonl"):
            r = json.loads(l)
            L_.append(f"| {r['tag']} | {r['case']} | {r['selfcollide']} | {r['solver']} ({r['iterations']}) | {r['nflexvert']} | {r['nv']} | {r['wall_per_sim_s']} (over {r['sim_done']} s) | {r['ncon_mean']} | {r['nefc_mean']} | {r['unstable']} | {r['peak_rss_gb']} |")
    if os.path.exists(f"{RES}/world_drop.jsonl"):
        L_ += ["", "## World drop (no robot, seed 0, 5 garments)", ""]
        for l in open(f"{RES}/world_drop.jsonl"):
            r = json.loads(l); L_.append(f"- {r['tag']}: self-collision {r['selfcollide']}, {r['nflexvert']} vertices, {r['wall_per_sim_s']} wall s/sim s over {r['T']} s, unstable {r['unstable']}, peak RSS {r['peak_rss_gb']} GB")
            for g, v in r["garments"].items(): L_.append(f"  - {g}: {v}")
    if os.path.exists(f"{RES}/bench_cloth.jsonl"):
        L_ += ["", "## Cloth-only drape bench (CG 300, world contact)", "", "| variant | spacing m | vertices | self-collision | dt ms | stable | wall s/sim s | max edge strain | lowest vertex z (table top 0.40) |", "|---|---|---|---|---|---|---|---|---|"]
        for l in open(f"{RES}/bench_cloth.jsonl"):
            r = json.loads(l); L_.append(f"| {r['variant']} | {r['spacing']} | {r['nvert']} | {r['selfcollide']} | {1000*r['dt']:g} | {r['stable']} | {r['wall_per_sim_s']} | {r['max_edge_strain']} | {r['z_min']} |")
    txt = "\n".join(L_) + "\n"
    if write: open(f"{RES}/summary.md", "w").write("# Laundry substrate: generated tables (laundry_world.summarize)\n\n" + txt)
    return txt


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "bench_cloth":
        bench_cloth(a[1] if len(a) > 1 else "equality", float(a[2]) if len(a) > 2 else 0.02, a[3] if len(a) > 3 else "none",
                    float(a[4]) if len(a) > 4 else 0.001, solver=a[5] if len(a) > 5 else "CG")
    elif a and a[0] == "hold":       # hold <dt> <tag> [json overrides: contact, garment, site, solver, table_mu, T_end]
        kw = json.loads(a[3]) if len(a) > 3 else {}
        pinch_rollout(float(a[1]), tag=a[2] if len(a) > 2 else "", **kw)
    elif a and a[0] == "drag":       # drag <dt> <tag> [json overrides: contact, garment, solver, table_mu]
        kw = json.loads(a[3]) if len(a) > 3 else {}
        pin_drag_rollout(float(a[1]), tag=a[2] if len(a) > 2 else "", **kw)
    elif a and a[0] == "cost":       # cost <case> <selfcollide> <solver> [T] [tag]
        cost_bench(a[1], a[2], a[3], T=float(a[4]) if len(a) > 4 else 1.0, tag=a[5] if len(a) > 5 else "")
    elif a and a[0] == "summary":
        print(summarize())
    elif a and a[0] == "costq":      # costq <case> <tag> <json kwargs: selfcollide, solver, T, dt>
        cost_bench(a[1], tag=a[2], **json.loads(a[3]))
    elif a and a[0] == "worldq":     # worldq <seed> <tag> <json kwargs: selfcollide, T, dt, solver>
        world_drop(int(a[1]), tag=a[2], **json.loads(a[3]))
    elif a and a[0] == "world":      # world <seed> <selfcollide> [T] [tag]
        world_drop(int(a[1]), a[2], T=float(a[3]) if len(a) > 3 else None, tag=a[4] if len(a) > 4 else "")
