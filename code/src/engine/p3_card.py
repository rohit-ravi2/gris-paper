"""p3_hold measurement card. Frozen before any rollout in this file.

Nominal versus P3, sphere, seed 0, both timesteps, pad law, reflex not constructed.
A separate rig exercises the friction limit with the same geom coefficients the sphere scene actually has.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
from engine import h5a_heldout  # registers sphere15; does not step
from engine import precision_pinch as PP

# Schedule with SAGCORR off. HOLD is 3 s. These are the gate times.
T_LIFT_END = 5.7
T_SHAKE = 8.7
MEASURABLE_M = 0.0005
GATE_M = 0.005
LOSS_SAMPLES = 2

# Written before the rollouts below. Do not edit after a result exists.
PREDICTION = {
    "known_before_run": (
        "Compiled sphere scene: npair 0. Object geom priority 2, condim 4, sliding friction 0.8. "
        "Seven unnamed right-hand collision geoms: priority 0, condim 3, sliding friction 1.0. "
        "P3 writes object sliding friction 0.64 and mass scale 1.25, and moves the scene pose. "
        "The recorded P3 rows were monitor mode. This card does not construct the reflex."
    ),
    "friction_scales_slip": (
        "Higher priority selects the object contact parameters. "
        "Probe slip-onset Ft/N at mu scale 0.8 is within 15 percent of 0.8 times the mu-scale-1 onset, at both timesteps. "
        "During the first 0.2 s of the quiet hold, hand-object contact.friction[0] is within 0.05 of 0.80 on nominal and of 0.64 on P3, at both timesteps. "
        "A matching tangential force while the contact is still sticking does not count."
    ),
    "friction_unchanged": (
        "The alternative: onset ratios agree within 5 percent and the grasp contact coefficients agree within 0.05. "
        "Then the P3 friction label did not change the contact mechanics."
    ),
    "acquisition": (
        "All four grasp rows lift at least 9 cm. Nominal passes the existing gate at both timesteps. "
        "P3 at 0.5 ms passes that gate. P3 at 1 ms fails it. That is the recorded monitor-mode pattern."
    ),
    "where_p3_fails": (
        "On P3 at 1 ms the intact tangential slip, not the world displacement, places the failure. "
        "quiet_hold_fails: 5 mm intact tangent or two consecutive contact-free samples before 8.7 s. "
        "shake_fails: the hold is still intact at 8.7 s and one of those events comes at or after 8.7 s. "
        "The legacy 3D slip can exceed 0.2 m while the intact tangent stays under 0.05 m, because a drop is not sliding inside a grasp."
    ),
    "timestep": (
        "At 0.5 s into the quiet hold, P3 contact body names differ across timesteps, or the summed normal force differs by more than 20 percent, "
        "or one timestep has already lost contact. Otherwise the timestep split is the later loss event."
    ),
}

SCHEMA = {
    "controller": "pad, z=0, 4 mm step, 0.05 s interval, 12 step cap",
    "reflex": "not constructed",
    "object": "sphere15",
    "seed": "0, a 1 nm root nudge, not an independent trial",
    "conditions": ["nominal", "P3"],
    "dt_s": [0.001, 0.0005],
    "load_bearing_N": 0.02,
    "measurable_slip_m": MEASURABLE_M,
    "gate_slip_m": GATE_M,
    "initial_lift_m": 0.005,
    "contact_loss": f"{LOSS_SAMPLES} consecutive 5-step samples with no load-bearing hand-object contact",
    "intact_tangent": "hand-frame displacement from the lift-done pose, orthogonal to the strongest contact normal, updated only while a load-bearing contact exists",
    "legacy_slip": "existing 3D hand-frame displacement, kept after contact loss, not used as intact sliding",
    "world_displacement": "object motion in the world from the lift-done position",
    "probe": "two pads, declared 2 N each, object priority 2 and the hand geom friction and priority, no added pair, tangential force ramped to 3 N",
    "scope": "limited rigid-body foundation; bimanual manipulation and non-standing starts are deferred",
}


def _path():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "p3_hold.json")


def _scene(pert):
    o = PP.OBJECTS["sphere15"]
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    desc = json.dumps(dict(v=1, o=o, name="sphere15", c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=dx, dy=dy, yaw=yaw), sort_keys=True)
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _inventory(m):
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    obj = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != ob:
            continue
        obj.append(dict(friction=[round(float(x), 5) for x in m.geom_friction[g]], priority=int(m.geom_priority[g]), condim=int(m.geom_condim[g])))
    hand = {}
    for g in range(m.ngeom):
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if not bname.startswith("right_hand"):
            continue
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        key = (tuple(round(float(x), 5) for x in m.geom_friction[g]), int(m.geom_priority[g]), int(m.geom_condim[g]))
        hand[key] = hand.get(key, 0) + 1
    pairs = []
    for i in range(m.npair):
        pairs.append(dict(g1=int(m.pair_geom1[i]), g2=int(m.pair_geom2[i]), friction=[round(float(x), 5) for x in m.pair_friction[i]]))
    return dict(npair=int(m.npair), object=obj, hand_collision=[{"friction": list(k[0]), "priority": k[1], "condim": k[2], "n": n} for k, n in hand.items()], pairs=pairs)


def _probe_once(dt, mu_scale):
    """Ramp a tangential force until the copied contact slides. Sticking force is not the result."""
    C = PP.CONTACT
    s = mujoco.MjSpec()
    s.option.timestep = dt
    s.option.noslip_iterations = PP.NOSLIP
    s.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    s.option.iterations = 50
    s.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    ob = s.worldbody.add_body(name="obj", pos=[0, 0, 0.3])
    ob.add_freejoint(name="f")
    g = ob.add_geom(name="og", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.0075, 0, 0], mass=0.005)
    g.condim = C["condim"]
    g.friction = [C["friction"][0] * mu_scale, C["friction"][1], C["friction"][2]]
    g.solref = list(C["solref"])
    g.solimp = list(C["solimp"])
    g.priority = C["priority"]
    for i, sg in enumerate((-1, 1)):
        p = s.worldbody.add_body(name=f"pad{i}", pos=[sg * (0.0075 + 0.009 + 0.0005), 0, 0.3])
        p.add_joint(name=f"j{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.5)
        pg = p.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.009, 0, 0], mass=0.02)
        pg.friction = [1.0, 0.005, 0.0001]
        pg.condim = 3
        pg.priority = 0
        a = s.add_actuator(name=f"a{i}", target=f"j{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gear = [-sg, 0, 0, 0, 0, 0]
    m = s.compile()
    d = mujoco.MjData(m)
    fv = np.zeros(6)
    n_settle = int(0.2 / dt)
    n_ramp = int(0.5 / dt)
    onset = None
    stuck = None
    for k in range(n_settle + n_ramp):
        d.ctrl[:] = 2.0
        if k >= n_settle:
            d.xfrc_applied[1, 2] = -3.0 * min(1.0, (k - n_settle) / n_ramp)
        mujoco.mj_step(m, d)
        if d.ncon == 0:
            continue
        mujoco.mj_contactForce(m, d, 0, fv)
        nrm = float(fv[0])
        tan = float(np.hypot(fv[1], fv[2]))
        sample = dict(mu=round(float(d.contact[0].friction[0]), 4), dim=int(d.contact[0].dim), fn=round(nrm, 3),
                      ft=round(tan, 3), ft_n=None if nrm < 0.2 else round(tan / nrm, 4), vz_mm_s=round(1000 * abs(float(d.qvel[2])), 3))
        if k == n_settle:
            stuck = sample
        if onset is None and k > n_settle and nrm > 0.2 and abs(float(d.qvel[2])) > 0.001:
            onset = sample
            onset["t"] = round(k * dt, 4)
            break
    return dict(dt=dt, mu_scale=mu_scale, slipped=onset is not None, onset=onset, at_ramp_start=stuck,
                obj_friction=round(float(m.geom_friction[0][0]), 4))


def _mus(row):
    mus = []
    meas = row.get("measure") or {}
    for e in meas.get("events", []):
        if e["kind"] == "lift_done":
            mus.extend(c["mu"] for c in e["contacts"])
    for tr in meas.get("trace", []):
        if T_LIFT_END <= tr["t"] <= T_LIFT_END + 0.2:
            mus.extend(tr["mus"])
    return mus


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _event_before(row, kinds, t_cut, at_or_after=False):
    for e in row["measure"]["events"]:
        if e["kind"] in kinds and (e["t"] >= t_cut if at_or_after else e["t"] < t_cut):
            return True
    return False


def interpret(doc):
    """Apply the frozen rules. Does not change the prediction."""
    rows = {(r["label"], r["dt"]): r for r in doc["rows"]}
    probe = {(p["dt"], p["mu_scale"]): p for p in doc["probe"]}
    survived = []
    notes = []

    def grow(dt):
        a = probe[(dt, 1.0)]["onset"]
        b = probe[(dt, 0.8)]["onset"]
        if not a or not b or a["ft_n"] in (None, 0) or b["ft_n"] in (None, 0):
            return None
        return b["ft_n"] / a["ft_n"]

    ratios = {dt: grow(dt) for dt in (0.001, 0.0005)}
    grasp_mu = {}
    for label in ("nominal", "P3"):
        for dt in (0.001, 0.0005):
            grasp_mu[(label, dt)] = _median(_mus(rows[(label, dt)]))
    scales = ratios[0.001] is not None and ratios[0.0005] is not None and all(0.68 <= ratios[dt] <= 0.92 for dt in ratios)
    grasp_moved = all(grasp_mu[("nominal", dt)] is not None and abs(grasp_mu[("nominal", dt)] - 0.80) <= 0.05
                      and grasp_mu[("P3", dt)] is not None and abs(grasp_mu[("P3", dt)] - 0.64) <= 0.05
                      for dt in (0.001, 0.0005))
    unchanged_ratio = ratios[0.001] is not None and ratios[0.0005] is not None and all(0.95 <= ratios[dt] <= 1.05 for dt in ratios)
    grasp_same = all(grasp_mu[("nominal", dt)] is not None and grasp_mu[("P3", dt)] is not None
                     and abs(grasp_mu[("nominal", dt)] - grasp_mu[("P3", dt)]) <= 0.05
                     for dt in (0.001, 0.0005))
    if scales and grasp_moved:
        survived.append("friction_scales_slip")
    if unchanged_ratio and grasp_same:
        survived.append("friction_unchanged")
    if "friction_scales_slip" not in survived and "friction_unchanged" not in survived:
        notes.append("friction probe and grasp coefficients did not meet either frozen rule")

    nom = [rows[("nominal", dt)] for dt in (0.001, 0.0005)]
    p3_1 = rows[("P3", 0.001)]
    p3_5 = rows[("P3", 0.0005)]
    pattern = all(r["ok"] for r in nom) and p3_1["lift"] >= 0.09 and p3_5["lift"] >= 0.09 and p3_5["ok"] and (not p3_1["ok"])
    if not pattern:
        survived.append("monitor_not_inert")
    hold = _event_before(p3_1, ("gate_slip", "contact_loss"), T_SHAKE, False)
    shake = _event_before(p3_1, ("gate_slip", "contact_loss"), T_SHAKE, True)
    if hold:
        survived.append("quiet_hold_fails")
    elif shake:
        survived.append("shake_fails")
    else:
        notes.append("P3 at 1 ms did not cross the intact-slip gate or lose contact")
    if p3_1["measure"]["legacy_slip_m"] >= 0.2 and p3_1["measure"]["intact_tangent_m"] < 0.05:
        survived.append("legacy_slip_is_separation")

    s1 = p3_1["measure"]["snaps"].get("compare")
    s5 = p3_5["measure"]["snaps"].get("compare")
    if s1 and s5:
        b1 = tuple(sorted({c["body"] for c in s1["contacts"]}))
        b5 = tuple(sorted({c["body"] for c in s5["contacts"]}))
        fn_gap = abs(s1["fn"] - s5["fn"]) / max(s1["fn"], s5["fn"], 1e-6)
        if b1 != b5 or fn_gap > 0.20 or (s1["n_ho"] == 0) != (s5["n_ho"] == 0):
            survived.append("timestep_force_split")
    return dict(survived=survived, notes=notes, onset_ratio=ratios, grasp_mu=[{ "label": k[0], "dt": k[1], "mu": v} for k, v in grasp_mu.items()])


def main():
    if PP.SAGCORR:
        raise SystemExit("SAGCORR is on; the frozen times assume it is off")
    path = _path()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("rows"):
            raise SystemExit(f"refusing to overwrite {path}")
    else:
        doc = {}
    _scene({})
    _scene(PP.PERTS["P3"])
    doc["prediction"] = PREDICTION
    doc["schema"] = SCHEMA
    doc["rows"] = []
    doc["probe"] = []
    json.dump(doc, open(path, "w"), indent=1)
    nominal_model = mujoco.MjModel.from_xml_path(_scene({}))
    doc["inventory_nominal"] = _inventory(nominal_model)
    json.dump(doc, open(path, "w"), indent=1)
    for dt in (0.001, 0.0005):
        for mu in (1.0, 0.8):
            row = _probe_once(dt, mu)
            doc["probe"].append(row)
            json.dump(doc, open(path, "w"), indent=1)
            print("probe", dt, mu, "slipped", row["slipped"], "onset", row["onset"], flush=True)
    z = np.zeros(PP.NZ)
    os.environ["GRIP_REFLEX"] = "0"
    os.environ["H2_SAGCORR"] = "0"
    os.environ["H2_TRACK"] = "pad"
    PP.TRACK = "pad"
    for label, pert in (("nominal", None), ("P3", PP.PERTS["P3"])):
        for dt in (0.001, 0.0005):
            r = PP.run_one("sphere15", z, dt, pert=pert, seed=0, reflex=False, measure=True)
            row = {k: r.get(k) for k in ("ok", "reasons", "lift", "slip", "slip_hold", "c_err_mm", "kin_z_mm", "pad_steps",
                                          "stop_reason", "contact_at_seek", "first_contact")}
            row.update(label=label, dt=dt, seed=0, reflex="off", measure=r["measure"])
            doc["rows"].append(row)
            json.dump(doc, open(path, "w"), indent=1)
            print(label, dt, "ok", row["ok"], "lift", row["lift"], "legacy", row["slip"],
                  "intact", row["measure"]["intact_tangent_m"], "lost", row["measure"]["contact_lost"], flush=True)
    doc["interpretation"] = interpret(doc)
    json.dump(doc, open(path, "w"), indent=1)
    print("survived", doc["interpretation"]["survived"], flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
