"""Limiter analysis and strategy selection from a body's own spec and a tool's demand. MIT licence."""
import numpy as np
from movement_law import objects as O

SAFETY = 2.0

# Official published grasp payloads (not a sim fit). Used as a task-level ceiling beside the measured primitive table.
PUBLISHED_PAYLOAD = {
    "unitree_g1_dex3": dict(mass=0.50, object="5 cm round hard object", poses=("palm_down", "palm_left"),
                            src="https://www.unitree.com/Dex3-1/"),
    "unitree_g1_hands": dict(mass=0.50, object="5 cm round hard object", poses=("palm_down", "palm_left"),
                             src="https://www.unitree.com/Dex3-1/"),
}


def _frcrange(m, i):
    return float(max(abs(m.actuator_forcerange[i][0]), abs(m.actuator_forcerange[i][1]))) if int(m.actuator_forcelimited[i]) else None


def _named_limit(m, pred):
    """min |forcerange| over actuators whose name matches pred(name); None if none limited."""
    vals = []
    for i in range(m.nu):
        n = m.actuator(i).name or ""
        if pred(n):
            v = _frcrange(m, i)
            if v is not None: vals.append((n, v))
    return vals


def body_limits(body, m, mp=None):
    """Capacity numbers from the compiled model and the published payload table. Real spec, nothing raised."""
    fingers = _named_limit(m, lambda n: any(s in n for s in ("thumb", "index", "middle", "finger")) and "wrist" not in n)
    wrists = _named_limit(m, lambda n: "wrist" in n)
    # pitch/yaw are the weak wrist axes on this family; roll is usually stronger
    weak = [v for n, v in wrists if any(a in n for a in ("pitch", "yaw"))] or [v for _, v in wrists]
    strong = [v for n, v in wrists if "roll" in n]
    hands = list((getattr(body, "end_effectors", None) or {}))
    pub = PUBLISHED_PAYLOAD.get(getattr(body, "name", ""), None)
    return dict(
        finger_tau_Nm={n: v for n, v in fingers},
        finger_tau_min=min((v for _, v in fingers), default=None),
        wrist_tau_Nm={n: v for n, v in wrists},
        wrist_weak_Nm=min(weak) if weak else None,
        wrist_strong_Nm=max(strong) if strong else (max(weak) if weak else None),
        n_hands=len(hands),
        hand_names=hands,
        support=getattr(body, "support_mode", None),
        floating_base=getattr(body, "base_type", None) == "floating",
        published_payload=pub,
    )


def hold_demand(spec, s, g=9.81):
    """Weight and gravity torque about the grasp (handle horizontal)."""
    tau = float(O.pivot_torque(spec, s, swing_acc=0.0, g=g))
    return dict(force_N=float(spec.mass * g), torque_Nm=tau, mass=float(spec.mass), s=float(s))


def blow_speed(mass, resist, depth, n_strikes=8):
    """Drop speed required by the nail's Coulomb threshold.

    The nail slide holds until the blow exceeds `resist` (MuJoCo frictionloss, N). Driving
    depth `depth` therefore takes work W = resist * depth. A hammer of mass `mass` must
    arrive at speed v so that n_strikes * (1/2 m v^2) covers W (v_nblow), or one blow
    covers it alone (v_one). Derived from the nail and the tool, not a hand-tuned swing.
    """
    W = float(resist) * float(depth)
    m = max(float(mass), 1e-9)
    n = max(int(n_strikes), 1)
    return dict(work_J=W, v_nblow=(2.0 * W / (n * m)) ** 0.5, v_one=(2.0 * W / m) ** 0.5,
                mass=m, resist=float(resist), depth=float(depth), n=n)


def drop_timing(mass, p, raise_h_min=0.10):
    """Higher lift and a faster drop that meets blow_speed's v_one (joint-speed cap applied later)."""
    bs = blow_speed(mass, p["nail_resist"], p["depth"], p["n_strikes"])
    v = float(bs["v_one"])
    h = max(float(p.get("raise_h", 0.06)), float(raise_h_min))
    t = 2.0 * h / max(v, 1e-6)
    t_floor = 0.06
    if t < t_floor:
        t = t_floor
        h = 0.5 * v * t
    out = dict(p)
    t_reb = float(p.get("t_rebound", 0.07))
    v_drop = 2.0 * h / t
    # Time for the nail's Coulomb friction to stop a free hammer of this mass at v_drop.
    # The blow follows through for this long, then rebounds — no servo brake in the nail.
    t_let = float(bs["mass"]) * v_drop / max(float(bs["resist"]), 1e-9)
    out.update(raise_h=h, t_strike=t, v_drop=v_drop, blow=bs, t_let=t_let,
               rebound_h=float(p.get("rebound_h", 0.04)), t_rebound=t_reb,
               t_dwell=max(float(p.get("t_dwell", 0.06)), t_reb + 0.03))
    return out, bs


def _drop_joint(name):
    n = (name or "").lower()
    return any(s in n for s in ("shoulder", "elbow", "waist"))


def strike_speed_cap(mp, m, Z, Q, drop_only=True):
    """Max |dz/dt| at which the drop joints (shoulder, elbow, waist) stay under cited rated_speed
    along a smoothed q(z). Wrist IK jitter is not allowed to bind the blow; those joints track
    as fast as their own rated speed allows."""
    import numpy as np
    Z = np.asarray(Z, float); Q = np.asarray(Q, float)
    # 3-point moving average, endpoints held, so a single IK step cannot set the cap
    if len(Q) >= 3:
        S = Q.copy(); S[1:-1] = (Q[:-2] + Q[1:-1] + Q[2:]) / 3.0
    else:
        S = Q
    jnames = {}
    try:
        for r in mp.chain_rows:
            jnames[r.joint_id] = r.name
    except Exception:
        pass
    omega = {}
    for r in mp.chain_rows:
        if r.rated_speed is None or r.joint_id not in set(mp.joints):
            continue
        if drop_only and not _drop_joint(jnames.get(r.joint_id, r.name)):
            continue
        omega[r.joint_id] = float(r.rated_speed)
    if not omega:
        return float("inf")
    # 90th-percentile |dq/dz| per joint (ignores isolated spikes)
    samples = {j: [] for j in omega}
    for i in range(1, len(Z)):
        dz = float(Z[i] - Z[i-1])
        if abs(dz) < 1e-9:
            continue
        dq = (S[i] - S[i-1]) / dz
        for k, j in enumerate(mp.joints):
            if j in samples:
                samples[j].append(abs(float(dq[k])))
    cap = float("inf"); bind = None
    for j, xs in samples.items():
        if not xs:
            continue
        xs = sorted(xs)
        p90 = xs[min(len(xs) - 1, int(0.9 * len(xs)))]
        if p90 < 1e-9:
            continue
        vj = omega[j] / p90
        if vj < cap:
            cap = vj; bind = (jnames.get(j, j), p90, omega[j])
    if bind is not None:
        print(f"BLOW_CAP_JOINT {bind[0]} |dq/dz|_p90={bind[1]:.2f} rad/m rated={bind[2]:.1f} rad/s v_cap={cap:.3f}", flush=True)
    return cap


def strike_demand(spec, s, raise_h, t_strike, g=9.81):
    """Wrist / grip torque for a VERTICAL drop of height raise_h in time t_strike (constant accel to the nail).
    A human-style whip of the same height in half the time, with a longer lever, is also estimated for comparison."""
    acc = 2.0 * float(raise_h) / max(float(t_strike) ** 2, 1e-6)
    v = acc * float(t_strike)
    # impact treated as stopping the head over 15 ms (a blow, not a press)
    dt_c = 0.015
    F = float(spec.mass * (v + g * 0) / dt_c)
    a = spec.handle["axis"] if spec.handle else np.array([1.0, 0, 0])
    gp = spec.along(s); lever = float(np.linalg.norm((spec.com - gp) - 0.0))
    tau_drop = F * float(abs((spec.com - gp) @ a))   # torque about an axis normal to the handle (the cage's strong axis)
    # human whip: twice the speed, same mass, same grasp (a wrist snap)
    tau_whip = (2.0 * v * spec.mass / dt_c) * float(abs((spec.com - gp) @ a))
    return dict(v_drop=float(v), F_drop_N=float(F), tau_drop_Nm=float(tau_drop),
                tau_whip_Nm=float(tau_whip), raise_h=float(raise_h), t_strike=float(t_strike), lever=lever)


def _row(name, capacity, demand, unit, source, safety=SAFETY):
    cap = None if capacity is None else float(capacity)
    dem = None if demand is None else float(demand)
    if cap is None or dem is None or cap == 0:
        margin, binding = None, None
    else:
        margin = cap / (safety * dem) if dem > 1e-12 else float("inf")
        binding = bool(margin < 1.0)
    return dict(name=name, capacity=cap, demand=dem, unit=unit, safety=safety, margin=margin, binding=binding, source=source)


def analyze(body, m, spec, grasp_s, capacities, raise_h=0.06, t_strike=0.15, torso_clear=None, reachable=None):
    """Build the limiter table. `capacities` is measured primitive capacity (the rig): {pinch:{F,tau}, cage:{F,tau_strong,tau_weak}, ...}."""
    lim = body_limits(body, m)
    hd = hold_demand(spec, grasp_s)
    sd = strike_demand(spec, grasp_s, raise_h, t_strike)
    pinch = capacities.get("pinch_human") or capacities.get("pinch") or {}
    cage = capacities.get("cage") or capacities.get("wrap_max") or {}
    rows = [
        _row("pinch_hold", pinch.get("tau") or pinch.get("F"), hd["torque_Nm"] if pinch.get("tau") is not None else hd["force_N"],
             "N m" if pinch.get("tau") is not None else "N", pinch.get("source", "measured pinch")),
        _row("cage_hold_strong", cage.get("tau_strong"), hd["torque_Nm"], "N m", cage.get("source", "measured cage")),
        _row("cage_hold_weak", cage.get("tau_weak"), hd["torque_Nm"], "N m", cage.get("source", "measured cage")),
        _row("cage_force", cage.get("F"), hd["force_N"], "N", cage.get("source", "measured cage")),
        _row("wrist_weak_vs_drop", lim["wrist_weak_Nm"], sd["tau_drop_Nm"], "N m", "body actuatorfrcrange (pitch/yaw)"),
        _row("wrist_weak_vs_whip", lim["wrist_weak_Nm"], sd["tau_whip_Nm"], "N m", "body actuatorfrcrange (pitch/yaw)"),
        _row("published_payload", None if not lim["published_payload"] else lim["published_payload"]["mass"],
             hd["mass"], "kg", None if not lim["published_payload"] else lim["published_payload"]["src"], safety=1.0),
    ]
    if lim["finger_tau_min"] is not None:
        rows.append(_row("finger_joint_limit", lim["finger_tau_min"], None, "N m", "model actuatorfrcrange (a capacity ceiling, not a task demand)"))
    if torso_clear is not None:
        rows.append(dict(name="arm_torso_clearance", capacity=1.0 if torso_clear else 0.0, demand=1.0, unit="clear",
                         safety=1.0, margin=1.0 if torso_clear else 0.0, binding=not bool(torso_clear),
                         source="pregrasp self-collision vs keyframe ignore set"))
    if reachable is not None:
        rows.append(dict(name="reach", capacity=1.0 if reachable else 0.0, demand=1.0, unit="reachable",
                         safety=1.0, margin=1.0 if reachable else 0.0, binding=not bool(reachable),
                         source="IK of the chosen pregrasp and strike line"))
    rows.append(dict(name="stance", capacity=None, demand=None, unit="", safety=SAFETY, margin=None, binding=False,
                     source=f"support={lim['support']}, floating_base={lim['floating_base']}; a violent whip would load the CoP, a short drop less so"))
    binding = [r["name"] for r in rows if r.get("binding") is True]
    return dict(body=getattr(body, "name", None), limits=lim, hold=hd, strike=sd, rows=rows, binding=binding)


def choose(analysis, capacities, two_hands=False):
    """Pick grasp + strike from the limiter table. Infeasible human-like options are recorded, not used."""
    rows = {r["name"]: r for r in analysis["rows"]}
    rejected, why = [], []
    # grasp
    pinch = rows.get("pinch_hold")
    if pinch and pinch.get("binding"):
        rejected.append(dict(option="human_pinch", reason=f"pinch capacity {pinch['capacity']} {pinch['unit']} < demand {pinch['demand']} x safety"))
    cage_ok = rows.get("cage_hold_strong") and not rows["cage_hold_strong"].get("binding") and not (rows.get("cage_force") or {}).get("binding")
    # payload ceiling
    pay = rows.get("published_payload")
    if pay and pay.get("binding"):
        return dict(feasible=False, grasp=None, strike=None, why="body limit: tool mass above the published grasp payload", rejected=rejected, binding=analysis["binding"])
    if not cage_ok:
        if two_hands:
            grasp, gwhy = "two_hand_squeeze", "one-hand cage has no margin; a second hand is available"
        else:
            return dict(feasible=False, grasp=None, strike=None, why="no measured grasp primitive has margin on the hold", rejected=rejected, binding=analysis["binding"])
    else:
        grasp, gwhy = "cage_palm_support", "cage puts gravity on a palm normal and the impact on the strong axis; pinch cannot hold"
        why.append(gwhy)
        # official test poses are palm-down / palm-left; palm-up is the same class and stronger for a lift off a bench
        if two_hands and (rows.get("cage_hold_weak") or {}).get("binding"):
            rejected.append(dict(option="two_hand_squeeze", reason="one-hand cage strong-axis margin is enough; two-hand kept in reserve"))
    # strike: refuse a wrist whip if the weak wrist axes cannot carry it
    whip = rows.get("wrist_weak_vs_whip")
    drop = rows.get("wrist_weak_vs_drop")
    if whip and whip.get("binding"):
        rejected.append(dict(option="human_wrist_whip", reason=f"wrist {whip['capacity']} N m cannot carry a whip of {whip['demand']:.2f} N m"))
    if drop and drop.get("binding"):
        # even a short drop overloads the wrist — choke up already applied; last resort is two-hand or refuse
        if two_hands:
            strike, swhy = "two_hand_short_drop", "one-hand wrist cannot carry the drop torque; use both hands and a short drop"
        else:
            return dict(feasible=False, grasp=grasp, strike=None, why="wrist cannot carry the strike torque at this grasp", rejected=rejected, binding=analysis["binding"])
    else:
        strike, swhy = "vertical_drop_shoulder_elbow", (
            "short vertical drop, motion from the shoulder and elbow, wrist along a precomputed q(z) line; "
            "not a human whip. The cage's strong axis takes the blow."
        )
        why.append(swhy)
    # torso / reach recorded as layout filters, not as a different tool primitive
    if (rows.get("arm_torso_clearance") or {}).get("binding"):
        why.append("the first pregrasp hit the torso: keep searching for an outward-shoulder, torso-clear pose")
    return dict(feasible=True, grasp=grasp, strike=strike, why=" ".join(why), rejected=rejected,
                binding=analysis["binding"], raise_h=analysis["strike"]["raise_h"], t_strike=analysis["strike"]["t_strike"],
                grasp_s=analysis["hold"]["s"])


def analyze_and_choose(body, m, spec, grasp_s, capacities, raise_h=0.06, t_strike=0.15, torso_clear=None, reachable=None):
    """One call: limiter table + chosen strategy. Safe to put on Episode.info."""
    two = len((getattr(body, "end_effectors", None) or {})) >= 2
    analysis = analyze(body, m, spec, grasp_s, capacities, raise_h, t_strike, torso_clear, reachable)
    choice = choose(analysis, capacities, two_hands=two)
    return dict(limiters=analysis, strategy=choice)

