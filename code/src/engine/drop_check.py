"""Dynamic set-down check (2026-11-22, Mac session; opt-in through task_wide WIDE_DROP_CHECK=1): a small MuJoCo drop test of the column a
set-down lands on, without the robot. The quasi-static stack check (engine.stack_stab) asks whether the column holds its weight; the
wide92_3 diagnostic showed a column that passed it (COM margin 5.8 mm) knocked off its base by the last set-down. Here the arriving
object is released just above its expected landing with the set-down's residual velocity (down, plus a lateral component along the
carry and across it), the scene (the column under the target and every object within NEAR_R of the landing, free bodies with their
measured poses and the plant's contact law) is simulated for T_SIM, and the check fails when an object other than the arriving one moves
more than MOVE_TOL or tilts past TILT_MAX. The margin is the largest lateral release speed (bisection up to V_MAX) the column survives
over the landing ring; the check passes when it is >= V_REF. Finding (2026-11-22): on the recorded set-downs the release alone needs
~0.26 m/s sideways to knock a 3-high column, far above a careful set-down, so the wide92_3 fall most likely came from the hand's own
contact (fingers at release), which this check does not model. Pure in its inputs (bodies as engine.stack_stab uses them); no plant,
no hand: the fingers' own contact with the column is not modelled (stack_stab.path_margin covers the hand's swept volume)."""
import numpy as np

T_SIM = 0.5             # s simulated after release (a set-down settles within ~0.2 s)
DT = 1e-3               # s: the plant's coarser timestep
RELEASE_GAP = 0.002     # m: the object's bottom above the support top at release
V_DOWN = 0.05           # m/s: the descent's residual vertical speed at contact
V_REF = 0.15            # m/s: lateral release speed the column must survive. Conservative on purpose: on the 10 recorded set-downs
                        # onto objects the one fall (wide92_3 step 8) had 0.26 and the 9 that stood 0.27-0.60, so no threshold
                        # separates them; at 0.30 the check refused a recorded success and its re-aims broke the quasi-static margin.
                        # 0.15 refuses none of them (and does not catch wide92_3); it gates clearly unsafe releases, and every
                        # margin is recorded so a physics A/B can set the threshold.
V_MAX = 0.6             # m/s: bisection ceiling
V_TOL = 0.01            # m/s: bisection resolution
MOVE_TOL = 0.005        # m: an object other than the arriving one moved further than this (task_wide.DISTURB_TOL)
TILT_MAX = 0.985        # R[2,2] below this (~10 deg) counts as knocked over (object_path's upright rule)
NEAR_R = 0.10           # m: neighbours within this of the landing are in the scene
FRICTION = (0.8, 0.003, 0.0001)                  # precision_pinch.CONTACT
SOLREF = (0.004, 1.0); SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)
NOSLIP = 10
NUDGE = 0.0005          # m: a release exactly over its support (< NUDGE in xy and < 0.5 deg in yaw) is moved this far along the carry:
                        # exactly coincident boxes are degenerate for MuJoCo's box-box collider (a vertical drop onto an exactly
                        # aligned column throws its top off); measured scenes are never exact, plan-only worlds can be


def _mjcf(bodies, a, land, a_z, top, yaw_a=0.0):
    """MJCF of the table top and the free bodies; a starts at land (xy) with its bottom at a_z."""
    def geom(b, xy, zc, yaw):
        sz = b["size"]; t = "box" if b["shape"] == "box" else "cylinder"
        size = f"{sz[0]} {sz[1]} {sz[2]}" if t == "box" else f"{sz[0]} {b['hz']}"
        q = f"{np.cos(np.radians(yaw)/2)} 0 0 {np.sin(np.radians(yaw)/2)}"
        return (f'<body name="{b["id"]}" pos="{xy[0]} {xy[1]} {zc}" quat="{q}"><freejoint/>'
                f'<geom type="{t}" size="{size}" mass="{b["mass"]}" condim="4" friction="{FRICTION[0]} {FRICTION[1]} {FRICTION[2]}" '
                f'solref="{SOLREF[0]} {SOLREF[1]}" solimp="{" ".join(map(str, SOLIMP))}" priority="2"/></body>')
    out = [f'<mujoco><option timestep="{DT}" noslip_iterations="{NOSLIP}"><flag nativeccd="enable" multiccd="enable"/></option><worldbody>',
           f'<geom type="box" size="1 1 0.02" pos="0 0 {top - 0.02}" solref="{SOLREF[0]} {SOLREF[1]}" solimp="{" ".join(map(str, SOLIMP))}"/>']
    for b in bodies:
        if b["id"] == a: out.append(geom(b, land, a_z + b["hz"], yaw_a))
        else: out.append(geom(b, b["xy"], b["zc"], b.get("yaw_deg", 0.0)))
    return "".join(out) + "</worldbody></mujoco>"


def scene_for(bodies, a, land, onto):
    """The bodies the drop test needs: everything in the column under onto (by stack_stab supports) and every object within NEAR_R of the
    landing, plus a."""
    from engine import stack_stab as SS
    land = np.asarray(land, float); keep = {a, onto}
    top = min(b["zc"] - b["hz"] for b in bodies)
    sup = SS.supports(bodies, top); x = onto
    while sup.get(x): x = sup[x][0]; keep.add(x)
    keep |= {b["id"] for b in bodies if float(np.linalg.norm(np.asarray(b["xy"], float) - land)) <= NEAR_R}
    return [b for b in bodies if b["id"] in keep]


def drop(bodies, a, land, onto, top, v_lat, yaw_a=0.0, v_down=V_DOWN):
    """One drop: a released at land (xy) with its bottom RELEASE_GAP above onto's top, velocity (v_lat[0], v_lat[1], -v_down). Returns
    dict(moved={id: [dxy_mm, dz_mm]} for the others beyond MOVE_TOL, tipped=[ids below TILT_MAX], ok)."""
    import mujoco
    by = {b["id"]: b for b in bodies}; s = by[onto]; a_z = s["zc"] + s["hz"] + RELEASE_GAP; land = np.asarray(land, float)
    if float(np.linalg.norm(land - np.asarray(s["xy"], float))) < NUDGE and abs(((yaw_a - s.get("yaw_deg", 0.0)) + 45) % 90 - 45) < 0.5:
        v = np.asarray(v_lat, float); u = v/np.linalg.norm(v) if np.linalg.norm(v) > 1e-12 else np.array([0.0, 1.0]); land = land + NUDGE*u
    m = mujoco.MjModel.from_xml_string(_mjcf(bodies, a, land, a_z, top, yaw_a)); d = mujoco.MjData(m)
    ja = m.body(a).jntadr[0]; da = m.jnt_dofadr[ja]; d.qvel[da:da + 3] = [float(v_lat[0]), float(v_lat[1]), -float(v_down)]
    mujoco.mj_forward(m, d); p0 = {b["id"]: d.body(b["id"]).xpos.copy() for b in bodies if b["id"] != a}
    for _ in range(int(round(T_SIM/DT))): mujoco.mj_step(m, d)
    moved, tipped = {}, []
    for k, p in p0.items():
        q = d.body(k).xpos; dxy = float(np.linalg.norm(q[:2] - p[:2])); dz = float(q[2] - p[2])
        if dxy > MOVE_TOL or abs(dz) > MOVE_TOL: moved[k] = [round(1000*dxy, 1), round(1000*dz, 1)]
        if float(d.body(k).xmat.reshape(3, 3)[2, 2]) < TILT_MAX: tipped.append(k)
    return dict(moved=moved, tipped=tipped, ok=not moved and not tipped)


def margin(bodies, a, land, onto, top, carry=(0.0, 1.0), ring=0.0, yaw_a=0.0, dirs=None):
    """Largest lateral release speed (m/s, bisection to V_TOL, capped at V_MAX) the scene survives, worst over the release directions
    (along the carry, its reverse, and across) and the landing ring of radius `ring`. 0 when even a vertical release disturbs it."""
    from engine import stack_stab as SS
    bs = scene_for(bodies, a, land, onto); u = np.asarray(carry, float); u = u/np.linalg.norm(u); w = np.array([-u[1], u[0]])
    dirs = [u, -u, w, -w] if dirs is None else [np.asarray(x, float) for x in dirs]
    worst = V_MAX
    for c in SS.ring(np.asarray(land, float), ring, n=4):
        if not drop(bs, a, c, onto, top, (0.0, 0.0), yaw_a)["ok"]: return 0.0
        for e in dirs:
            lo, hi = 0.0, worst
            if drop(bs, a, c, onto, top, hi*e, yaw_a)["ok"]: continue
            while hi - lo > V_TOL:
                mid = (lo + hi)/2
                if drop(bs, a, c, onto, top, mid*e, yaw_a)["ok"]: lo = mid
                else: hi = mid
            worst = min(worst, lo)
    return round(worst, 4)


def aim(bodies, a, tgt, off, onto, top, carry=(0.0, 1.0), v_ref=None, yaw_a=0.0, aim_max=None, step=None, place_ok=None):
    """The smallest aim correction d (|d| <= aim_max, on a step grid, nearest first) whose expected landing tgt + d + off passes check()
    at v_ref, keeps the landing as close to onto's centre as the goal allows (within stack_stab.GOAL_TOL - LAND_R, or no further than
    the nominal landing) and, for d != 0, keeps the quasi-static margin (place_ok(land), default stack_stab.place_margin >= STAB_MIN).
    Returns dict(ok, d (list, or None when nothing passes), nominal_ok, fails (the nominal landing's), v_ref)."""
    from engine import stack_stab as SS
    aim_max = SS.AIM_MAX if aim_max is None else aim_max; step = SS.AIM_STEP*2 if step is None else step; v = V_REF if v_ref is None else v_ref
    tgt, off = np.asarray(tgt, float), np.asarray(off, float); c0 = np.asarray(next(b for b in bodies if b["id"] == onto)["xy"], float)
    place_ok = place_ok or (lambda land: SS.place_margin(bodies, a, land, onto, top)[0] >= SS.STAB_MIN)
    r0 = check(bodies, a, tgt + off, onto, top, carry, v, yaw_a)
    if r0["ok"]: return dict(ok=True, d=[0.0, 0.0], nominal_ok=True, fails=[], v_ref=v)
    lim = max(SS.GOAL_TOL - SS.LAND_R, float(np.linalg.norm(tgt + off - c0)))
    g = np.arange(-aim_max, aim_max + 1e-9, step)
    cands = sorted(((float(np.hypot(x, y)), float(np.arctan2(y, x)), x, y) for x in g for y in g if 1e-9 < np.hypot(x, y) <= aim_max + 1e-9))
    for _, _, x, y in cands:
        land = tgt + [x, y] + off
        if float(np.linalg.norm(land - c0)) > lim + 1e-9 or not place_ok(land): continue
        if check(bodies, a, land, onto, top, carry, v, yaw_a)["ok"]: return dict(ok=True, d=[round(float(x), 4), round(float(y), 4)], nominal_ok=False, fails=r0["fails"], v_ref=v)
    return dict(ok=False, d=None, nominal_ok=False, fails=r0["fails"], v_ref=v)


def check(bodies, a, land, onto, top, carry=(0.0, 1.0), v_ref=None, yaw_a=0.0):
    """Pass/fail at v_ref (V_REF): every release direction at the expected landing survives v_ref (cheap: no bisection)."""
    bs = scene_for(bodies, a, land, onto); v = V_REF if v_ref is None else v_ref; u = np.asarray(carry, float); u = u/np.linalg.norm(u); w = np.array([-u[1], u[0]])
    fails = []
    for e in (np.zeros(2), u, -u, w, -w):
        r = drop(bs, a, land, onto, top, v*e, yaw_a)
        if not r["ok"]: fails.append(dict(dir=np.round(e, 3).tolist(), moved=r["moved"], tipped=r["tipped"]))
    return dict(ok=not fails, fails=fails, v_ref=v)
