"""Body-capability report: which physical-effect families a body can PHYSICALLY support, derived from its spec + MJCF.

This is a feasibility screen for the body x skill matrix, NOT a claim that a skill works: a 'yes' cell means the body has
the means (DoF, effector, support, rated force) for the effect; only a pre-registered certificate can say it does it.
Each cell carries its rule and the numbers it used. Families (Revision 1 vocabulary):
  impulse                 strike/throw/kick/flick: an actuated chain of >= 2 joints ending in a contact-capable link
  sustained_force         push/press/wipe/hold-against: chain >= 3 actuated joints + a base that can react the force
                          (fixed/planar/mounted, legged or wheeled ground support; aerial: thrust surplus T/W >= 1.2 = limited)
  contact_grasp           a grasp effector (parallel_jaw / dex_hand) with a closing actuator or actuated finger chains
  relocate                grasp AND (arm chain >= 4 actuated joints OR a mobile base); hands: only with the declared mount
  support_change          locomotion / support transitions: legged, wheeled, planar base, or flight
  absorb_momentum         land (legged floating base) or catch (grasp + chain >= 5)
  constrained_rotation    crank / door / valve / in-hand turn: grasp + chain >= 5 (orientation control) or a dex hand
  transfer                handover: >= 2 grasp effectors (bimanual), or a dex hand with >= 3 fingers (in-hand regrasp: limited)
  join_separate           insert / stack / plug / unplug: grasp + chain >= 6 actuated joints (full 6-D pose) or dex hand + mount
Numbers: static payload per effector (gravity torques at the start pose vs gear-aware rated limits, vertical load at the
effector body origin), sampled reach (FK over joint ranges, 256 seeded samples), thrust-to-weight for aerial bodies.
usage: PYTHONPATH=src python -m bodyspec.adapters.capability [ids...] [--json out] [--md out]
"""
import sys, json
import numpy as np
from . import spec as S, mjcf as X

FAMILIES = ("impulse", "sustained_force", "contact_grasp", "relocate", "support_change", "absorb_momentum",
            "constrained_rotation", "transfer", "join_separate")
GRASP = ("parallel_jaw", "dex_hand")


def _start(m, d, b):
    import mujoco
    if b.keyframe:
        k = int(b.keyframe[1:]) if b.keyframe.startswith("#") else X.nid(m, "KEY", b.keyframe)
        mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)


def _actuated_chain(m, tip, root, act):
    return [j for j in X.chain_to(m, tip, root) if j in act]


def payload(m, d, b, ebody, chain, rated):
    """Largest vertical load (N) at the effector body origin the chain can hold statically at the start pose:
    min over chain joints of (rated - |gravity torque|) / |J_z|. None if any chain joint has no declared limit."""
    import mujoco
    jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, d.xpos[ebody], ebody)
    best = np.inf
    for j in chain:
        dof = int(m.jnt_dofadr[j]); r = rated.get(j)
        if r is None: return None
        jz = abs(jp[2, dof])
        if jz < 1e-6: continue
        best = min(best, (r - abs(d.qfrc_bias[dof]))/jz)
    return None if not np.isfinite(best) else float(best)


PINCH_MU = 0.8   # the H2 contact contract's sliding friction (engine.precision_pinch CONTACT), declared, not fitted


def finger_force(m, d, b, distal, palm, act, rated):
    """Static fingertip force capacity (N) of one finger at the start pose: min over the finger's actuated joints of
    rated / lever, lever = distance from the joint axis to the centre of the distal collision geoms. Rated = the MJCF's
    gear-aware limit, else the spec's rated_torque (CITED/DECLARED) for the joint or its actuator. None if no joint is rated."""
    ch = _actuated_chain(m, distal, palm, act)
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == distal and (m.geom_contype[g] or m.geom_conaffinity[g])]
    p = np.mean([d.geom_xpos[g] for g in gs], axis=0) if gs else d.xpos[distal]
    best, n_r = np.inf, 0
    for j in ch:
        r = rated.get(j)
        if r is None: r = b.torque_for(X.nm(m, "JOINT", j) or "")
        if r is None:
            for a in range(m.nu):
                if int(m.actuator_trnid[a][0]) == j: r = b.torque_for(X.nm(m, "ACTUATOR", a) or "")
        if isinstance(r, dict): r = r.get("value")
        if r is None: continue
        lever = float(np.linalg.norm(np.cross(d.xaxis[j], p - d.xanchor[j])))
        if lever > 1e-4: best = min(best, float(r)/lever); n_r += 1
    return (None if not np.isfinite(best) else round(best, 3)), n_r, len(ch)


def reach(m, b, ebody, chain, root, n=256, seed=0):
    import mujoco
    d = mujoco.MjData(m); _start(m, d, b); rng = np.random.default_rng(seed); q0 = d.qpos.copy()
    rp = d.xpos[root].copy(); R = d.xmat[root].reshape(3, 3).copy(); pts = []
    for _ in range(n):
        d.qpos[:] = q0
        for j in chain:
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)); d.qpos[int(m.jnt_qposadr[j])] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d); pts.append(R.T @ (d.xpos[ebody] - rp))
    P = np.array(pts); r = np.linalg.norm(P, axis=1)
    return dict(r_max=round(float(r.max()), 3), r_med=round(float(np.median(r)), 3),
                z_range=[round(float(P[:, 2].min()), 3), round(float(P[:, 2].max()), 3)])


def report(bid):
    import mujoco
    b = S.get(bid); m = mujoco.MjModel.from_xml_path(b.mjcf); d = mujoco.MjData(m); _start(m, d, b)
    root = X.nid(m, "BODY", b.root_body); act = X.actuated_joints(m)
    rows = [X.actuator_row(m, a) for a in range(m.nu)]
    rated = {}
    for r, a in zip(rows, range(m.nu)):
        if r["transmission"] == "joint": rated[int(m.actuator_trnid[a][0])] = r["rated"]
    st = set(X.subtree(m, root)) | {root}; mass = float(sum(m.body_mass[x] for x in st))
    eff = {}
    for en, e in b.end_effectors.items():
        eb = X.nid(m, "BODY", e["body"]); ch = _actuated_chain(m, eb, root, act)
        fingers = 0
        if e["kind"] == "dex_hand":
            fingers = sum(1 for _f, db in (e.get("distal") or {}).items()
                          if _actuated_chain(m, X.nid(m, "BODY", db), eb, act))
        closing = bool(e.get("closing_actuators")) or fingers > 0 or (e["kind"] == "dex_hand" and e.get("distal") is None)
        info = dict(kind=e["kind"], chain_actuated=len(ch), closing=closing if e["kind"] in GRASP else None, fingers=fingers or None)
        if e["kind"] in GRASP + ("tool",) and ch:      # payload/reach only for manipulation effectors (not feet / bare links)
            info["payload_N"] = payload(m, d, b, eb, ch, rated)
            info["reach"] = reach(m, b, eb, ch, root)
        if e["kind"] == "dex_hand" and e.get("distal"):   # longest finger chain (palm -> distal), for impulse/flick
            info["finger_chain_max"] = max(len(_actuated_chain(m, X.nid(m, "BODY", db), eb, act)) for db in e["distal"].values())
            ff = {f: finger_force(m, d, b, X.nid(m, "BODY", db), eb, act, rated) for f, db in e["distal"].items()}
            info["fingertip_force_N"] = {f: v[0] for f, v in ff.items()}
            info["fingertip_rated_joints"] = {f: f"{v[1]}/{v[2]}" for f, v in ff.items()}
            th, ix = ff.get("thumb", (None,))[0], ff.get("index", (None,))[0]
            # two-finger (thumb-index) friction pinch holding a vertical load: W = 2 mu min(F_thumb, F_index). A screen, not a certificate.
            info["pinch_payload_N"] = None if th is None or ix is None else round(2*PINCH_MU*min(th, ix), 3)
        eff[en] = info
    grasp = [n for n, e in eff.items() if e["kind"] in GRASP and e["closing"]]
    arm_dof = max([eff[n]["chain_actuated"] for n in grasp] or [0])
    any_dof = max([max(e["chain_actuated"], e.get("finger_chain_max") or 0) for e in eff.values()] or [0])
    if not eff:                              # no declared effector: longest actuated chain to any leaf
        any_dof = max(len(_actuated_chain(m, lb, root, act)) for lb in X.leaf_bodies(m, root)) if X.leaf_bodies(m, root) else 0
    sm, cat = b.support_mode, b.category
    mobile = sm in ("legged", "wheeled", "planar") or cat == "aerial"
    dex = [n for n in grasp if eff[n]["kind"] == "dex_hand"]
    tw = None
    if cat == "aerial":
        tz = sum(r.get("rated_force") or 0 for r in rows if r["kind"] == "thrust"); tw = tz/(mass*9.81)
    legs = len(b.foot_geoms) + len(b.foot_bodies)
    C = {}
    def cell(f, status, why): C[f] = dict(status=status, rule=why)
    # impulse
    if cat == "aerial": cell("impulse", "no", "no actuated limb; body ramming is not a controlled impulse")
    elif any_dof >= 2 or legs: cell("impulse", "yes", f"actuated chain {max(any_dof, 2 if legs else 0)} joints to a contact link")
    elif b.end_effectors.get("kicker"): cell("impulse", "yes", "dedicated kicker actuator")
    else: cell("impulse", "no", f"longest actuated chain {any_dof} < 2")
    if bid == "robot_soccer_kit": cell("impulse", "yes", "dedicated position-servo kicker")
    # sustained force
    if cat == "aerial": cell("sustained_force", "limited" if tw and tw >= 1.2 else "no", f"thrust-to-weight {tw:.2f} (surplus pushes only along thrust)")
    elif any_dof >= 3 or (cat in ("quadruped", "biped", "humanoid") and legs): cell("sustained_force", "yes", f"chain {any_dof} actuated + {sm} support reacts the force")
    elif cat == "gripper": cell("sustained_force", "limited", "squeeze only (1-DoF closing), needs a carrier")
    else: cell("sustained_force", "no", f"chain {any_dof} < 3")
    # grasp
    if grasp: cell("contact_grasp", "yes", f"grasp effectors {grasp}")
    elif cat in ("quadruped", "humanoid", "biped") and any_dof >= 3:
        cell("contact_grasp", "limited", "no hand: non-prehensile only (pin/clamp between links)")
    else: cell("contact_grasp", "no", "no grasp effector")
    # relocate
    if grasp and cat == "hand": cell("relocate", "needs_mount", "hand alone: relocation needs the declared positioning base (H5b A1)")
    elif grasp and (arm_dof >= 4 or mobile): cell("relocate", "yes", f"grasp + {'mobile base' if mobile else f'{arm_dof}-joint arm'}")
    elif grasp: cell("relocate", "no", f"grasp but arm chain {arm_dof} < 4 and fixed base")
    elif mobile and cat != "aerial": cell("relocate", "limited", "push/carry-on-body only (no grasp)")
    else: cell("relocate", "no", "no grasp")
    # support change
    if mobile: cell("support_change", "yes", {"legged": f"{legs} declared feet", "wheeled": "driven wheels", "planar": "planar base joints"}.get(sm, "flight (thrust)"))
    else: cell("support_change", "no", f"base {b.base_type}")
    # absorb momentum
    if sm == "legged": cell("absorb_momentum", "yes", "landing on declared feet" + (" + catch" if grasp and arm_dof >= 5 else ""))
    elif grasp and arm_dof >= 5: cell("absorb_momentum", "yes", f"catch: grasp + {arm_dof}-joint arm")
    elif dex: cell("absorb_momentum", "needs_mount", "hand catch needs the positioning base")
    else: cell("absorb_momentum", "no", "no landing support and no catching arm")
    # constrained rotation
    if dex: cell("constrained_rotation", "yes", "dex hand (in-hand / crank turn)")
    elif grasp and arm_dof >= 5: cell("constrained_rotation", "yes", f"grasp + {arm_dof}-joint arm (orientation control)")
    elif grasp: cell("constrained_rotation", "limited", f"grasp + {arm_dof}-joint arm: rotation about few axes")
    else: cell("constrained_rotation", "no", "no grasp")
    # transfer
    if len(grasp) >= 2: cell("transfer", "yes", f"{len(grasp)} grasp effectors (handover)")
    elif dex and max(eff[n]["fingers"] or 0 for n in dex) >= 3: cell("transfer", "limited", "in-hand regrasp between fingers")
    else: cell("transfer", "no", "fewer than 2 grasp effectors")
    # join / separate
    if grasp and arm_dof >= 6: cell("join_separate", "yes", f"grasp + {arm_dof}-joint arm (6-D pose)")
    elif dex: cell("join_separate", "needs_mount", "dex hand: insertion needs the positioning base")
    elif grasp: cell("join_separate", "limited", f"grasp + {arm_dof}-joint arm (< 6: constrained insertion axes)")
    else: cell("join_separate", "no", "no grasp")
    rated_vals = [r["rated"] for r in rows if r["rated"] is not None]
    return dict(body=bid, category=cat, base=b.base_type, support=sm, mass_kg=round(mass, 3), nu=m.nu,
                actuator_kinds=X.derive(m, b.root_body)["actuator_kinds"],
                actuators_with_declared_limit=f"{len(rated_vals)}/{m.nu}",
                gear_mismatch=sum(1 for r in rows if any(f.startswith("gear_mismatch") for f in r["flags"])),
                rated_speed_cited=bool(b.rated_speed), legs=legs or None, thrust_to_weight=None if tw is None else round(tw, 3),
                effectors=eff, families=C, n_yes=sum(1 for c in C.values() if c["status"] == "yes"))


def markdown(reps, smoke=None):
    ab = dict(yes="Y", limited="l", no="-", needs_mount="m")
    L = ["| body | category | support | " + " | ".join(f.replace("_", " ") for f in FAMILIES) + " | #Y | payload N (best effector) | smoke |",
         "|---|---|---|" + "---|"*len(FAMILIES) + "---|---|---|"]
    for r in reps:
        pl = [e.get("payload_N") if e.get("payload_N") is not None else e.get("pinch_payload_N") for e in r["effectors"].values()]
        pl = [x for x in pl if x is not None]
        sm = ""
        if smoke and r["body"] in smoke:
            s = smoke[r["body"]]; sm = ("pass" if s.get("pass_") else "FAIL") + ("" if s.get("expect_met") else f" ({s.get('expect')} missed)")
        L.append(f"| {r['body']} | {r['category']} | {r['support']} | " + " | ".join(ab[r["families"][f]["status"]] for f in FAMILIES)
                 + f" | {r['n_yes']} | {round(max(pl), 1) if pl else ('T/W ' + str(r['thrust_to_weight']) if r['thrust_to_weight'] else 'n/a')} | {sm} |")
    L.append("\nY = physically supportable (screen), l = limited, m = needs the declared mount, - = not supported. Not a certificate.")
    return "\n".join(L)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    args = sys.argv[1:]
    out = {}
    ids = [x for x in a if x not in (args[args.index("--json") + 1] if "--json" in args else None,
                                      args[args.index("--md") + 1] if "--md" in args else None)] or S.ids()
    reps = []
    for i in ids:
        r = report(i); reps.append(r); print(i, r["n_yes"], {f: r["families"][f]["status"] for f in FAMILIES}, flush=True)
    if "--json" in args: json.dump(reps, open(args[args.index("--json") + 1], "w"), indent=1)
    if "--md" in args:
        import os
        sp = os.path.join(S.REPO, "tests", "bodies", "smoke_results", "SUMMARY.json")
        open(args[args.index("--md") + 1], "w").write(markdown(reps, json.load(open(sp)) if os.path.exists(sp) else None) + "\n")
