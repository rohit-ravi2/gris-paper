"""Plant for the whole-body controller: stock model, vendor ratings, every actuator a torque motor.

Model edits (listed for the audit, per the no-spec-change rule):
  * every actuator (driven and held) becomes a unit-gain torque motor with ctrlrange = forcerange = the vendor
    peak torque (the project's BI plant already does this for driven joints; held joints were position servos);
  * the back-EMF brake (BI.backemf_brake: braking torque ramping in above rated speed) is applied to every
    actuated joint, not only the driven ones;
  * the robot's declared contact override is kept as BI declares it (H1 geom solref 0.004; STOCK_CONTACT=1 removes it);
  * a dt change goes through BI.apply_dt (re-settle), then all actuators are torque motors again.
Nothing else is changed: masses, inertias, geometry, joint limits, friction and ratings are stock.
"""
import numpy as np
import mujoco

import branch_i as BI


def ratings(S):
    """Per-actuator vendor rating (aid, dof, jnt, tau_max, omega_rated, gear) from the robot spec (spec/<robot>.yaml via
    RobotBody, capacity "peak"; every value there is CITED to the manufacturer URDF or the menagerie MJCF)."""
    m = S["m"]
    J = S["rb"].J
    rows = []
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a][0])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if name not in J:
            raise RuntimeError(f"actuator {a} ({name}) has no vendor rating in the spec")
        rows.append((a, int(m.jnt_dofadr[jid]), jid, float(J[name]["tau"]), float(J[name]["omega"]), float(m.actuator_gear[a][0])))
    return rows


def to_torque_motors(S):
    m = S["m"]
    for (aid, dof, jid, tau, om, gear) in ratings(S):
        BI._as_motor(m, aid, tau)
        m.actuator_forcerange[aid][:] = [-tau, tau]
        m.actuator_forcelimited[aid] = 1


def backemf_all(m, d, R, ramp=0.1):
    """BI.backemf_brake's rule on every actuated dof (rated speed om, rated torque tau)."""
    dofs, tau, om = R["dof"], R["tau"], R["om"]
    w = d.qvel[dofs]
    over = np.clip((np.abs(w) - om) / (ramp * om), 0.0, 1.0)
    d.qfrc_applied[:] = 0.0
    d.qfrc_applied[dofs] = -tau * np.sign(w) * over


def _support_contacts(m, d, feet):
    """(contact index, foot body, world geom) for every foot contact with a world-body geom (floor, strip, stair)."""
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if b1 == 0 and b2 in feet:
            out.append((i, b2, g1))
        elif b2 == 0 and b1 in feet:
            out.append((i, b1, g2))
    return out


def contact_points(S, q):
    """Support points in each foot frame: the foot-world contacts of the settled stance, deduplicated.

    Returns (list of (foot_body, local_point[3]), feet). Derived from the model's own collision geometry at rest,
    on whatever world surface carries the stance (floor, a narrow strip, a stair)."""
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    feet = sorted({int(m.geom_bodyid[g]) for g in S["foot_geoms"]})
    pts = []
    for (i, b, _wg) in _support_contacts(m, d, feet):
        R = d.xmat[b].reshape(3, 3)
        loc = R.T @ (np.asarray(d.contact[i].pos) - d.xpos[b])
        if all(bb != b or np.linalg.norm(loc - p) > 5e-3 for bb, p in pts):
            pts.append((b, loc))
    if not pts:
        raise RuntimeError("no foot-world contacts in the settled stance")
    return pts, feet


def mu_floor(S, q):
    """Friction coefficient MuJoCo uses for the support contacts at rest (min over contacts)."""
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    feet = sorted({int(m.geom_bodyid[g]) for g in S["foot_geoms"]})
    mus = [float(d.contact[i].friction[0]) for (i, _b, _g) in _support_contacts(m, d, feet)]
    return min(mus) if mus else 1.0


def foot_load(m, d, foot):
    """Total normal force (N) on `foot` from world geoms."""
    tot = 0.0
    for (i, b, _g) in _support_contacts(m, d, [foot]):
        fv = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, fv)
        tot += abs(fv[0])
    return tot


def build(robot, dt=None, cond=None):
    """Settled stock plant for `robot` (balance-law prepare), optionally at a new dt (BI.apply_dt), as torque motors.

    Returns (S, facts, R) where R holds rating arrays aligned with actuator ids."""
    from balance_law.body import prepare, discover
    S, facts = prepare(robot, dict(cond or {}))
    native = float(S["m"].opt.timestep)
    edits = ["all actuators -> torque motors at vendor peak torque", "back-EMF brake on every actuated joint"]
    if BI.geom_solref(robot) is not None:
        edits.append(f"declared contact override geom solref {BI.geom_solref(robot)} (BI.ROBOTS)")
    if dt and abs(dt - native) > 1e-12:
        rest = (S["q_settled"].copy(), S["v_settled"].copy()) if S.get("placed_at_rest") else None
        BI.apply_dt(S, float(dt))
        if rest is not None:
            # prepare placed the body at rest because an open-loop settle fails in this situation (slope);
            # a re-settle at the new dt would undo that, so the placed pose is kept
            S["q_settled"], S["v_settled"] = rest
            S["placed_at_rest"] = True
            edits.append("placed-at-rest start kept across apply_dt")
        f2 = discover(S)
        for k in ("cond", "stair_rect", "bar_rect", "rail_pos"):
            f2[k] = facts.get(k)
        facts = f2
        edits.append(f"BI.apply_dt {native:g} -> {dt:g} (re-settle; iterations=50)")
    rows = ratings(S)
    to_torque_motors(S)
    R = dict(aid=np.array([r[0] for r in rows]), dof=np.array([r[1] for r in rows]), jnt=np.array([r[2] for r in rows]),
             qad=np.array([int(S["m"].jnt_qposadr[r[2]]) for r in rows]),
             tau=np.array([r[3] for r in rows]), om=np.array([r[4] for r in rows]), gear=np.array([r[5] for r in rows]),
             native_dt=native, dt=float(S["m"].opt.timestep), edits=edits)
    return S, facts, R
