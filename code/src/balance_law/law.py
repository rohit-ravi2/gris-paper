"""Recoverable set and the effect interface.

The set is the linear inverted pendulum on whatever support the situation leaves the body.
A state is recoverable when some effect can put the divergent component of motion back inside
a support the model can actually produce. The task layer sends an EffectRequest (a kind and
the situation). It does not send a joint trajectory. The body answers with an EffectResult:
feasible-but-unverified, failed, or UNSUPPORTED, plus a cost in seconds.
"""
import numpy as np

from balance_law import geom as G

STATUSES = ("executed", "UNSUPPORTED", "failed", "feasible-but-unverified")
KINDS = ("ankle", "hip", "arm", "hip_arm", "step", "grab")


class EffectRequest:
    def __init__(self, kind, situation):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.situation = situation


class EffectResult:
    def __init__(self, kind, status, cost, reason, facts=None):
        if status not in STATUSES:
            raise ValueError(status)
        self.kind = kind
        self.status = status
        self.cost = float(cost)
        self.reason = reason
        self.facts = facts or {}

    def as_dict(self):
        return dict(kind=self.kind, status=self.status, cost=None if self.cost == np.inf else round(self.cost, 4),
                    reason=self.reason, facts=_brief(self.facts))


def _brief(facts):
    out = {}
    for k, v in facts.items():
        if isinstance(v, (float, int, np.floating, np.integer)):
            out[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
        elif isinstance(v, str):
            out[k] = v
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (float, int, np.floating)):
            out[k] = [round(float(x), 4) for x in v]
    return out


def rest_to_rest(theta, tau, inertia, omega_max):
    """Rest-to-rest time under a torque limit and a speed limit. Both limits come from the model."""
    theta = abs(float(theta))
    if theta < 1e-5 or tau <= 0 or inertia <= 0:
        return 0.0
    alpha = float(tau) / float(inertia)
    wmax = max(float(omega_max), 1e-3)
    w_peak = np.sqrt(alpha * theta)
    if w_peak <= wmax:
        return float(2 * np.sqrt(theta / alpha))
    t_a = wmax / alpha
    theta_accel = wmax * wmax / alpha
    return float(2 * t_a + (theta - theta_accel) / wmax)


def capture_state(facts, com, v, delay):
    """Generalised capture point.

    On a slope the position is where the gravity line through the COM meets the ground, and
    ω uses the gravity component into the floor. A known sensing delay grows the error about
    the equilibrium point as exp(ω delay), which is the open-loop DCM over that delay.
    """
    gvec = facts["gvec"]
    com = np.asarray(com, float)
    v = np.asarray(v, float)
    h = max(float(com[2]), 0.05)
    gn = max(-float(gvec[2]), 1e-3)
    omega = float(np.sqrt(gn / h))
    t = -com[2] / gvec[2]
    xg = com[:2] + gvec[:2] * t
    vg = v[:2] + gvec[:2] * (-v[2] / gvec[2])
    xi = xg + vg / omega
    # equilibrium of the settled body: its own gravity intersection
    c0 = facts["com"]
    t0 = -c0[2] / gvec[2]
    p0 = c0[:2] + gvec[:2] * t0
    if delay and delay > 0:
        xi = p0 + (xi - p0) * np.exp(omega * float(delay))
    return dict(xi=xi, xg=xg, v=vg, omega=omega, h=h, gn=gn, p0=p0)


def _group_time(group, theta):
    """Rest-to-rest time of the slowest joint in the group. Torque, inertia and speed are the body's."""
    theta = abs(float(theta))
    times = [rest_to_rest(theta, L["tau"], L["inertia"], L["w"]) for L in group["limits"]]
    return float(max(times) if times else 0.0)


def _group_options(group, omega):
    """Discounted gravity-line shift of each measured lean, largest present value first in spirit."""
    out = []
    for node in group["grid"]:
        T = _group_time(group, node["theta"])
        vec = np.asarray(node["vec"], float) * float(np.exp(-omega * T))
        out.append(dict(T=T, theta=float(node["theta"]), vec=vec,
                        vec0=np.asarray(node["vec"], float),
                        joints=list(group["joints"]), w=float(group["w"])))
    return out


def _best_option(options):
    if not options:
        return None
    return max(options, key=lambda o: float(np.linalg.norm(o["vec"])))


def _bounds(options):
    if not options:
        return (0.0, 0.0)
    v = _best_option(options)["vec"]
    return (float(abs(v[0])), float(abs(v[1])))


def build_sets(facts, st, mu):
    """Ankle set, plus the coordinated lean set.

    The lean is not H_max/(M ω h). That credits an angular-momentum dump the trunk cannot
    keep: a joint that starts and ends at rest gives the momentum back. What remains is the
    gravity-line shift the shared servo can hold, and it arrives only after the rest-to-rest
    time, so the present value is the shift times exp(-ω T).
    """
    gt = float(np.hypot(facts["gvec"][0], facts["gvec"][1]))
    slides = mu * st["gn"] < gt - 1e-9
    N = facts["mass"] * st["gn"]
    pts = []
    for f in facts["feet"]:
        rx = f["tau_pitch"] / max(N, 1e-6)
        ry = (f["tau_roll"] / max(N, 1e-6)) if f["has_roll"] else 0.0
        c = f["ankle_xy"]
        if ry > 1e-4:
            rect = G.hull(np.array([c + np.array([sx * rx, sy * ry]) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]))
            piece = G.intersect(rect, f["sole"]) if f["sole"] is not None else rect
            if piece is not None:
                pts.extend(list(piece["pts"]))
        else:
            pts.append(c + np.array([rx, 0.0]))
            pts.append(c + np.array([-rx, 0.0]))
    torque = G.hull(np.array(pts, float)) if pts else None
    if torque is not None and facts["sole"] is not None:
        torque = G.intersect(torque, facts["sole"])
    disk = G.disk(st["xg"], mu * st["h"])
    ankle = G.intersect(torque, disk) if disk is not None else None
    if facts.get("bar_rect") is not None:
        x0, x1, y0, y1 = facts["bar_rect"]
        ankle = G.intersect(ankle, G.rect(x0, x1, y0, y1))
    if slides:
        ankle = None
    grouped = []
    for g in facts.get("groups") or []:
        opts = _group_options(g, st["omega"])
        if opts:
            grouped.append(dict(g, options=opts))
    hip_g = [g for g in grouped if not g["name"].startswith("arm")]
    arm_g = [g for g in grouped if g["name"].startswith("arm")]
    hip_opts = [_best_option(g["options"]) for g in hip_g]
    arm_opts = [_best_option(g["options"]) for g in arm_g]
    hip_opts = [o for o in hip_opts if o is not None and np.linalg.norm(o["vec"]) > 1e-6]
    arm_opts = [o for o in arm_opts if o is not None and np.linalg.norm(o["vec"]) > 1e-6]
    hip = None if ankle is None else G.dilate_gens(ankle, [o["vec"] for o in hip_opts])
    arm = None if ankle is None else G.dilate_gens(ankle, [o["vec"] for o in arm_opts])
    both = None if ankle is None else G.dilate_gens(ankle, [o["vec"] for o in hip_opts + arm_opts])
    d_hip = _sum_abs(hip_opts)
    d_arm = _sum_abs(arm_opts)
    leans = [_lean_of(o) for o in hip_opts + arm_opts]
    return dict(ankle=ankle, hip=hip, arm=arm, both=both, slides=slides,
                d_hip=d_hip, d_arm=d_arm, mu=mu, groups=grouped, leans_full=leans)


def _sum_abs(opts):
    if not opts:
        return (0.0, 0.0)
    v = np.sum([np.abs(o["vec"]) for o in opts], axis=0)
    return (float(v[0]), float(v[1]))


def _lean_of(opt):
    return dict(joints=list(opt["joints"]), theta=float(opt["theta"]),
                vec=[float(opt["vec0"][0]), float(opt["vec0"][1])], w=float(opt["w"]),
                T=float(opt["T"]), scale=1.0)


def _solve_scales(vecs, residual):
    """Scales in [-1, 1] so sum scale_i * vec_i cancels `residual`.

    `residual` is the vector from the ankle set to the capture point. A held lean
    shifts the gravity line by about scale * vec. The full measured shift is scale ±1.
    Anything outside the zonotope saturates there.
    """
    s = np.zeros(len(vecs))
    r = np.asarray(residual, float).copy()
    if not vecs or np.linalg.norm(r) < 1e-6:
        return s
    for _ in range(8):
        for i, v in enumerate(vecs):
            vv = float(np.dot(v, v))
            if vv < 1e-10:
                continue
            delta = -float(np.dot(v, r)) / vv
            new = float(np.clip(s[i] + delta, -1.0, 1.0))
            applied = new - s[i]
            s[i] = new
            r = r + applied * v
    return s


def _scaled(ankle, xi, leans):
    """Interior of the set uses a fraction of each generator, not the boundary lean."""
    if not leans:
        return []
    vecs = [np.asarray(L["vec"], float) for L in leans]
    if ankle is not None and G.inside(ankle, xi):
        residual = np.zeros(2)
    elif ankle is None:
        residual = np.asarray(xi, float)
    else:
        residual = np.asarray(xi, float) - G.closest(ankle, xi)
    scales = _solve_scales(vecs, residual)
    out = []
    for L, s in zip(leans, scales):
        item = dict(L)
        item["scale"] = float(s)
        out.append(item)
    return out


def _lean_covers(ankle, gens, xi):
    dilated = G.dilate_gens(ankle, gens)
    return dilated is not None and G.inside(dilated, xi)


def _cheapest_lean(ankle, groups, omega, xi):
    """Smallest rest-to-rest budget whose discounted leans contain xi. None if none does."""
    cands = sorted({round(o["T"], 5) for g in groups for o in g["options"]})
    for T in cands:
        chosen = []
        for g in groups:
            ok = [o for o in g["options"] if o["T"] <= T + 1e-9]
            best = _best_option(ok)
            if best is not None and np.linalg.norm(best["vec"]) > 1e-6:
                chosen.append(best)
        if _lean_covers(ankle, [o["vec"] for o in chosen], xi):
            return float(T), [_lean_of(o) for o in chosen]
    return None


def _step_time(facts, distance):
    """Time until a foot placed `distance` metres away is on the ground."""
    f = facts["feet"][0]
    omega = facts["omega"]
    T_shift = 1.0 / max(omega, 1e-3)
    lift = 0.05 * f["shank"]
    T_lift = rest_to_rest(lift / f["shank"], f["tau_knee"], max(f["I_shank"], 1e-4), f["w_knee"])
    theta = distance / max(f["leg_len"], 1e-3)
    T_swing = rest_to_rest(theta, f["tau_hip"], max(f["I_leg"], 1e-4), f["w_hip"])
    return dict(shift=T_shift, lift=T_lift, swing=max(T_swing, 1e-3), lower=T_lift,
                total=T_shift + T_lift + max(T_swing, 1e-3) + T_lift, lift_m=lift)


def _clamp_reach(facts, target_xy, stance_xy):
    """Nearest model-reachable placement to target_xy, kept off the stance foot."""
    best, bd = None, 1e9
    for f in facts["feet"]:
        if f["reach"] is None or len(f["reach"]) == 0:
            continue
        world = f["reach"] + f["hip_xy"]
        # this foot swings; the other foot is the stance. Prefer the foot farther from the target.
        for p in world:
            if np.linalg.norm(p - stance_xy) < 0.06:
                continue
            d = float(np.linalg.norm(p - target_xy))
            if d < bd:
                bd, best = d, (p.copy(), f["side"])
    return best  # (xy, swing side) or None


def _covers(facts, swing_side, placement, xi):
    foot = next(f for f in facts["feet"] if f["side"] == swing_side)
    if foot["local_sole"] is None:
        return False
    return G.inside(foot["local_sole"], np.asarray(xi) - np.asarray(placement))


def _nstep(facts, st, sets, n_max=2):
    """Up to n_max steps. The CMP is held at the edge of the hip set while the foot is in the air,
    so the capture point diverges until the new foot covers it."""
    # The step holds the capture point with the stance ankle. The lean is a separate effect
    # and is not credited again while the foot is in the air.
    if sets["ankle"] is None:
        return None
    region = sets["ankle"]
    xi = st["xi"].copy()
    hold = region
    # stance reference: the foot nearer the capture point stays down for the first step
    total_T = 0.0
    first = None
    for k in range(n_max):
        if G.inside(hold, xi):
            return dict(n=k, target=None, total=total_T)
        edge = G.closest(hold, xi)
        # propagate with the best constant CMP (the edge). Guess the distance, then once more.
        dist = float(np.linalg.norm(xi - edge))
        times = _step_time(facts, dist)
        T = times["total"]
        xi_T = edge + (xi - edge) * np.exp(st["omega"] * T)
        # stance foot is the one closer to the current edge
        stance = min(facts["feet"], key=lambda f: np.linalg.norm(f["center"] - edge))
        got = _clamp_reach(facts, xi_T, stance["center"])
        if got is None:
            return None
        placement, swing = got
        times = _step_time(facts, float(np.linalg.norm(placement - next(f["center"] for f in facts["feet"] if f["side"] == swing))))
        T = times["total"]
        xi_T = edge + (xi - edge) * np.exp(st["omega"] * T)
        if first is None:
            first = dict(n=k + 1, target=placement, swing=swing, times=times, total=T)
        if _covers(facts, swing, placement, xi_T):
            first["n"] = k + 1
            first["total"] = total_T + T
            return first
        total_T += T
        xi = xi_T
        hold = G.dilate(G.disk(placement, next(f["cover"] for f in facts["feet"] if f["side"] == swing) or 0.02), 0, 0)
        # the new support is the placed foot; approximate its set as a disk of the foot's inradius
        cover = next(f["cover"] for f in facts["feet"] if f["side"] == swing)
        hold = G.disk(placement, max(cover, 0.01))
    return None


def _grab(facts, st, sets):
    if facts.get("rail_pos") is None or not facts["arms"]:
        return EffectResult("grab", "UNSUPPORTED", np.inf, "this situation has no rail")
    rail = np.asarray(facts["rail_pos"], float)
    best = None
    for a in facts["arms"]:
        dist = float(np.linalg.norm(rail - a["hand"]))
        reach = a["reach"]["length"]
        gap = float(np.linalg.norm(rail - a["shoulder"]))
        if gap > reach + 0.02:
            continue
        v = a["w_pitch"] * max(a["length"], 0.05)
        t = dist / max(v, 1e-3)
        if best is None or t < best[0]:
            best = (t, a, dist)
    if best is None:
        return EffectResult("grab", "failed", np.inf, "the rail is outside the arm's sampled reach",
                            dict(kind="reach"))
    t, arm, dist = best
    # the hand becomes a support point. Feasible when the expanded sole contains the capture point
    # or the arm can pull the residual in.
    pts = []
    if facts["sole"] is not None:
        pts.extend(list(facts["sole"]["pts"]))
    pts.append(rail[:2])
    expanded = G.hull(np.array(pts, float))
    if sets["slides"]:
        return EffectResult("grab", "failed", np.inf, "friction cannot hold a grasp either", dict(time_s=t))
    if expanded is not None and G.inside(expanded, st["xi"]):
        return EffectResult("grab", "feasible-but-unverified", t, "the rail enlarges the sole enough to contain the capture point",
                            dict(time_s=t, dist_m=dist, side=arm["side"]))
    return EffectResult("grab", "failed", np.inf, "even with the rail the capture point is outside the sole",
                        dict(time_s=t, dist_m=dist))


def evaluate(facts, com, v, situation):
    """One EffectResult per kind. Cost is seconds to capture. Ankle costs 0 when the capture
    point is already inside the ankle set, so it wins whenever it is feasible."""
    delay = float(situation.get("delay_s") or 0.0)
    mu = float(situation.get("friction") or 1.0)
    st = capture_state(facts, com, v, delay)
    sets = build_sets(facts, st, mu)
    xi = st["xi"]
    out = []
    # ankle
    if sets["ankle"] is not None and G.inside(sets["ankle"], xi):
        out.append(EffectResult("ankle", "feasible-but-unverified", 0.0,
                                "capture point is inside the torque, friction and delay set",
                                dict(time_s=0.0)))
    elif all(f["ankle_pitch"] is None for f in facts["feet"]):
        out.append(EffectResult("ankle", "UNSUPPORTED", np.inf, "this body has no ankle pitch"))
    else:
        out.append(EffectResult("ankle", "failed", np.inf, "capture point is outside the ankle set"))
    # One lean, using every upper-body group at once. A hip-only or arm-only effect would be
    # a second law. With no arm shift the same maneuver is just the hips and the waist.
    groups = sets.get("groups") or []
    arm_groups = [g for g in groups if g["name"].startswith("arm")]
    lean = None
    if sets["both"] is not None and G.inside(sets["both"], xi):
        lean = _cheapest_lean(sets["ankle"], groups, st["omega"], xi)
        if lean is None and sets["ankle"] is not None and G.inside(sets["ankle"], xi):
            lean = (0.0, [])
    use_arms = bool(arm_groups)
    if facts["tau_hip_pitch"] <= 0 and not groups:
        out.append(EffectResult("hip", "UNSUPPORTED", np.inf, "no hip pitch torque"))
    elif lean is not None and not use_arms:
        t, leans = lean
        sets["leans"] = leans
        out.append(EffectResult("hip", "feasible-but-unverified", t,
                                "the coordinated lean covers the residual",
                                dict(time_s=t)))
    else:
        out.append(EffectResult("hip", "failed", np.inf,
                                "hips lean together with the arms" if use_arms else "the lean does not cover the residual"))
    if not facts["arms"]:
        out.append(EffectResult("arm", "UNSUPPORTED", np.inf, "no arm chain"))
    else:
        out.append(EffectResult("arm", "failed", np.inf, "arms lean together with the hips"))
    if not facts["arms"]:
        out.append(EffectResult("hip_arm", "failed", np.inf, "no arm chain to coordinate"))
    elif lean is not None and use_arms:
        t, leans = lean
        sets["leans"] = leans
        out.append(EffectResult("hip_arm", "feasible-but-unverified", t,
                                "hips, waist and arms lean together",
                                dict(time_s=t)))
    else:
        out.append(EffectResult("hip_arm", "failed", np.inf, "the coordinated lean does not cover the residual"))
    # Always the maximum measured shift, scaled. Switching grid nodes as the
    # capture point grows makes the commanded angle jump.
    sets["leans"] = _scaled(sets["ankle"], xi, list(sets.get("leans_full") or []))
    # step
    stepped = _nstep(facts, st, sets, n_max=2)
    if stepped and stepped.get("target") is not None:
        out.append(EffectResult("step", "feasible-but-unverified", stepped["total"],
                                f"{stepped['n']}-step capturable",
                                dict(time_s=stepped["total"], n=stepped["n"], swing=stepped["swing"],
                                     target_x=float(stepped["target"][0]), target_y=float(stepped["target"][1]),
                                     t_shift=stepped["times"]["shift"], t_lift=stepped["times"]["lift"],
                                     t_swing=stepped["times"]["swing"], t_lower=stepped["times"]["lower"],
                                     lift_m=stepped["times"]["lift_m"])))
    elif stepped and stepped.get("target") is None:
        out.append(EffectResult("step", "failed", np.inf, "already inside the stance set, no step required"))
    else:
        out.append(EffectResult("step", "failed", np.inf, "not 2-step capturable within the sampled reach"))
    out.append(_grab(facts, st, sets))
    return out, st, sets


# Tie-break only. A lower time always wins. Equal times prefer the effect that spends less of the body.
TIE = {"ankle": 0, "hip": 1, "arm": 2, "hip_arm": 3, "step": 4, "grab": 5}


def select(results):
    feas = [r for r in results if r.status == "feasible-but-unverified"]
    if not feas:
        return None
    return min(feas, key=lambda r: (r.cost, TIE[r.kind]))


def predict(facts, situation, push):
    """Analytic prediction from the settled state. The push is an impulse J = F * duration
    applied at the COM. The delay then grows the DCM. No rollout is consulted."""
    com = facts["com"].copy()
    v = np.zeros(3)
    force, dur, direction = push
    direction = np.asarray(direction, float)
    n = np.linalg.norm(direction)
    if force and dur and n > 0:
        J = float(force) * float(dur) * direction / n
        v[:3] += J / facts["mass"]
    results, st, sets = evaluate(facts, com, v, situation)
    choice = select(results)
    return dict(recoverable=choice is not None,
                choice=None if choice is None else choice.kind,
                cost=None if choice is None else choice.cost,
                results=[r.as_dict() for r in results],
                xi=st["xi"].tolist(),
                ankle_area=G.area(sets["ankle"]),
                hip_area=G.area(sets["both"]),
                shift=[sets["d_hip"][0], sets["d_hip"][1], sets["d_arm"][0], sets["d_arm"][1]])
