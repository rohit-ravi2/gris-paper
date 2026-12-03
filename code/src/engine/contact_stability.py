"""Approximate contact feasibility.

This is not the MuJoCo solver. A positive margin here does not certify that the
solver will stick, and a negative margin does not by itself certify the cause of a drop.
The pyramidal stick limit mu/(condim-1) is the reading used by this project's
condim-4 contract. A plain Coulomb limit of mu*N is a different, looser check.
Summed forces across several contacts hide a single contact that is already past its limit.
"""
import math


def _limit(fn, mu, condim, kind):
    if fn < 0 or mu < 0:
        raise ValueError("normal force and friction must be non-negative")
    if condim not in (1, 3, 4, 6):
        raise ValueError(f"unsupported condim {condim}")
    if condim == 1:
        return 0.0
    if kind == "coulomb":
        return mu * fn
    if kind == "pyramidal_stick":
        return mu * fn / (condim - 1)
    raise ValueError(kind)


def margin(fn, ft, mu, condim, kind="pyramidal_stick"):
    """Signed tangential margin. Positive means the tangential force is inside the named limit.

    Approximate. Ignores torsion, rolling, numerical tolerance, and constraint stabilisation.
    """
    if ft < 0:
        raise ValueError("tangential force must be non-negative")
    return _limit(fn, mu, condim, kind) - ft


def classify_contacts(contacts, mu, condim, actuator_at_limit=False):
    """Classify a set of contacts.

    contacts: sequence of mappings with fn and ft.
    A one-contact pyramidal check can be compared with the creep-bench onset.
    A multi-contact summed check is labeled misleading when any single contact is outside
    its own limit while the sum is inside, or the reverse.
    """
    rows = []
    for c in contacts:
        fn = float(c["fn"])
        ft = float(c["ft"])
        stick = margin(fn, ft, mu, condim, "pyramidal_stick")
        coul = margin(fn, ft, mu, condim, "coulomb")
        rows.append(dict(fn=fn, ft=ft, stick_margin=stick, coulomb_margin=coul))
    if not rows or sum(r["fn"] for r in rows) <= 0:
        return dict(status="no_contact", approximate=True, per_contact=rows,
                    summed_stick_margin=None, coulomb_disagrees=False, summed_hides_a_violation=False,
                    reason="no load-bearing contact; a wrench check does not apply")
    fn = sum(r["fn"] for r in rows)
    ft = sum(r["ft"] for r in rows)
    stick = margin(fn, ft, mu, condim, "pyramidal_stick")
    coul = margin(fn, ft, mu, condim, "coulomb")
    any_out = any(r["stick_margin"] < 0 for r in rows)
    any_in = any(r["stick_margin"] >= 0 for r in rows)
    hides = (stick >= 0 and any_out) or (stick < 0 and any_in and len(rows) > 1)
    disagrees = (coul >= 0) != (stick >= 0)
    if any_out and actuator_at_limit:
        status = "actuator_saturation"
        reason = "at least one contact is past the approximate stick limit and the actuator is at its limit"
    elif any_out:
        status = "insufficient_wrench"
        reason = "at least one contact is past the approximate pyramidal stick limit"
    elif actuator_at_limit:
        status = "actuator_saturation"
        reason = "the actuator is at its limit while the approximate stick margin is still non-negative"
    else:
        status = "wrench_available"
        reason = "every contact is inside the approximate pyramidal stick limit"
    return dict(status=status, approximate=True, per_contact=rows, summed_stick_margin=stick,
                coulomb_disagrees=disagrees, summed_hides_a_violation=hides, reason=reason)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return _dot(a, a) ** 0.5


def hand_frame_slip(delta, normal):
    """Split a hand-frame object displacement into normal separation and intact tangent.

    delta is the object position in the hand frame minus the pose when the lift finished.
    A hand that carries the object through the world has a near-zero delta even when the
    world displacement is large. This function does not see the world frame.
    """
    if len(delta) != 3 or len(normal) != 3:
        raise ValueError("delta and normal must be 3-vectors")
    nrm = _norm(normal)
    if nrm <= 1e-12:
        raise ValueError("contact normal is missing")
    u = tuple(x / nrm for x in normal)
    separ = _dot(delta, u)
    tang = tuple(delta[i] - separ * u[i] for i in range(3))
    return dict(tangent_m=_norm(tang), separation_m=separ)


def world_displacement(position, origin):
    """World-frame travel of the object from a stored origin. Not in-grasp slip."""
    if len(position) != 3 or len(origin) != 3:
        raise ValueError("position and origin must be 3-vectors")
    return _norm(tuple(position[i] - origin[i] for i in range(3)))


def update_loss_streak(n_load_bearing, streak, samples=2):
    """Two consecutive load-free samples count as contact loss. One sample does not."""
    if samples < 2:
        raise ValueError("a single sample is not contact loss")
    if n_load_bearing > 0:
        return 0, False
    streak = int(streak) + 1
    return streak, streak >= samples


# Quiet-hold and shake gates used by the measurement cards. Not a certification.
SLIP_ONSET_M = 0.0005
SLIP_GATE_M = 0.005
# One frozen pad command is held at least this long. A longer unused command is a delay flag.
PAD_HOLD_S = 0.05


def retention_windows(quiet_intact_m, shake_intact_m, contact_lost, lost_t, t_shake):
    """Keep the quiet hold and the shake as separate gates."""
    quiet_lost = contact_lost and lost_t is not None and lost_t < t_shake
    shake_lost = contact_lost and not quiet_lost
    quiet_pass = (not quiet_lost) and quiet_intact_m < SLIP_GATE_M
    shake_pass = (not shake_lost) and shake_intact_m < SLIP_GATE_M
    return dict(quiet_pass=quiet_pass, shake_pass=shake_pass, both_pass=quiet_pass and shake_pass)


def diagnose_retention(contacts, mu, condim, tangent_m, contact_lost, actuator_at_limit=False,
                       n_contacts_prev=None, command_lag_s=None, timesteps_disagree=False,
                       load_bearing_n=0.02):
    """Name every retention label that the sample supports.

    The wrench labels reuse the approximate pyramidal check. They are not the MuJoCo solver.
    A positive margin together with measured slip or contact loss is wrench_not_realized:
    the approximation did not predict the motion, so it is not the cause.
    This function never certifies a construction. timesteps_disagree stays visible.
    """
    if tangent_m < 0:
        raise ValueError("tangent slip must be non-negative")
    labels = []
    notes = []
    n_now = sum(1 for c in contacts if float(c.get("fn", 0.0)) > load_bearing_n)
    if n_contacts_prev is not None and n_now != int(n_contacts_prev):
        labels.append("topology_change")
    if command_lag_s is not None and command_lag_s > PAD_HOLD_S:
        labels.append("tracking_delay")
    if timesteps_disagree:
        labels.append("timestep_disagreement")
        notes.append("one timestep is not certification")
    wrench = classify_contacts(contacts, mu, condim, actuator_at_limit=False)
    if contact_lost or wrench["status"] == "no_contact":
        labels.append("no_contact")
        notes.append("a missing contact is not a wrench estimate")
    else:
        if wrench["coulomb_disagrees"]:
            notes.append("Coulomb and the pyramidal stick limit disagree; Coulomb is the looser check")
        if wrench["summed_hides_a_violation"]:
            notes.append("the summed force hides a contact that is already outside the stick limit")
        slipped = tangent_m >= SLIP_ONSET_M
        if wrench["status"] == "insufficient_wrench":
            labels.append("insufficient_wrench")
        elif slipped or contact_lost:
            labels.append("wrench_not_realized")
            labels.append("approximation_invalid")
            notes.append("the approximate margin is non-negative while the object moved; the check is not the solver")
        else:
            labels.append("wrench_available")
    if actuator_at_limit:
        labels.append("actuator_saturation")
    return dict(labels=labels, notes=notes, certifies=False, approximate=True,
                n_load_bearing=n_now, wrench_status=wrench["status"])


# Event thresholds. Declared before the P3 transition rollout. A later change is a new version.
LOAD_N = 0.02
FORCE_DROP_FRAC = 0.20
FORCE_DROP_MIN_N = 2.0
FORCE_BASELINE_S = 0.20
TANGENTIAL_RISE_FRAC = 0.20
TANGENTIAL_RISE_MIN_N = 1.0
MIGRATION_M = 0.002
NORMAL_CHANGE_RAD = 0.349066  # 20 degrees
PAD_GROWTH_M = 0.001
JOINT_GROWTH_RAD = 0.01
ANGVEL_GROWTH = 0.5
SHARE_CHANGE = 0.15
NITER_JUMP = 5
PERSIST_SAMPLES = 2


def _angle(a, b):
    na = _norm(a)
    nb = _norm(b)
    if na <= 1e-12 or nb <= 1e-12:
        return None
    cosine = max(-1.0, min(1.0, _dot(a, b) / (na * nb)))
    return math.acos(cosine)


def _first_run(flags, persist):
    """Index where a run of `persist` true flags begins. One noisy sample does not qualify."""
    if persist < 1:
        raise ValueError("persistence must be at least one sample")
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= persist:
            return i - persist + 1
    return None


def _series(samples, key):
    present = any(key in s and s[key] is not None for s in samples)
    if not present:
        return None
    return [s.get(key) for s in samples]


def _fn_of(sample):
    if "contacts" in sample and sample["contacts"] is not None:
        return sum(float(c.get("fn", 0.0)) for c in sample["contacts"] if float(c.get("fn", 0.0)) > LOAD_N)
    if sample.get("fn") is not None:
        return float(sample["fn"])
    return None


def _ft_of(sample):
    if "contacts" in sample and sample["contacts"] is not None and any("ft" in c for c in sample["contacts"]):
        return sum(float(c.get("ft", 0.0)) for c in sample["contacts"] if float(c.get("fn", 0.0)) > LOAD_N)
    if sample.get("ft") is not None:
        return float(sample["ft"])
    return None


def _ang_of(sample):
    if sample.get("angvel_norm") is not None:
        return float(sample["angvel_norm"])
    if sample.get("angvel") is not None:
        return _norm(sample["angvel"])
    return None


def event_timeline(samples, sample_dt, persist=PERSIST_SAMPLES):
    """First time of each contact event. Times are simulation times, not array indices.

    A crossing must hold for `persist` consecutive samples. One-sample solver chatter
    is not contact loss and is not a force collapse. Signals absent from every sample
    are unavailable, not events that failed to happen.
    """
    if sample_dt <= 0:
        raise ValueError("the sample period must be positive")
    names = (
        "first_contact", "contact_pair_change", "normal_change", "contact_migration",
        "force_reduction", "tangential_increase", "actuator_saturation", "slip_onset",
        "slip_gate", "contact_loss", "tracking_growth", "spin_growth", "share_change", "niter_jump",
    )
    if not samples:
        return dict(events={n: None for n in names}, unavailable=list(names), notes=["empty"], sample_dt=sample_dt)
    for i in range(1, len(samples)):
        if float(samples[i]["t"]) <= float(samples[i - 1]["t"]):
            raise ValueError("sample times must increase")
    times = [float(s["t"]) for s in samples]
    unavailable = []
    notes = []

    fns = [_fn_of(s) for s in samples]
    if all(v is None for v in fns):
        unavailable.extend(["first_contact", "force_reduction", "contact_loss", "share_change"])
        force_i = loss_i = share_i = first_i = None
    else:
        first_i = next((i for i, v in enumerate(fns) if v is not None and v > LOAD_N), None)
        drop_flags = []
        for i, fn in enumerate(fns):
            prior = [fns[j] for j in range(i) if fns[j] is not None and times[j] > times[i] - FORCE_BASELINE_S - 1e-12]
            drop_flags.append(
                fn is not None and bool(prior) and max(prior) - fn >= FORCE_DROP_MIN_N
                and fn <= max(prior) * (1.0 - FORCE_DROP_FRAC)
            )
        force_i = _first_run(drop_flags, persist)
        loss_flags = [not (v is not None and v > LOAD_N) for v in fns]
        # Loss is meaningful only after a contact existed.
        if first_i is None:
            loss_i = None
        else:
            loss_i = _first_run([i > first_i and flag for i, flag in enumerate(loss_flags)], persist)
        shares = []
        share_ok = False
        for s in samples:
            if "contacts" not in s or s["contacts"] is None:
                shares.append(None)
                continue
            share_ok = True
            parts = [float(c.get("fn", 0.0)) for c in s["contacts"] if float(c.get("fn", 0.0)) > LOAD_N]
            shares.append(None if len(parts) < 2 or sum(parts) <= 0 else max(parts) / sum(parts))
        if not share_ok:
            unavailable.append("share_change")
            share_i = None
        else:
            base_share = next((v for v in shares if v is not None), None)
            share_flags = [v is not None and base_share is not None and abs(v - base_share) >= SHARE_CHANGE for v in shares]
            share_i = _first_run(share_flags, persist)

    fts = [_ft_of(s) for s in samples]
    if all(v is None for v in fts):
        unavailable.append("tangential_increase")
        tang_i = None
    else:
        rise_flags = []
        for i, ft in enumerate(fts):
            prior = [fts[j] for j in range(i) if fts[j] is not None and times[j] > times[i] - FORCE_BASELINE_S - 1e-12]
            ref = prior[-1] if prior else None
            rise_flags.append(
                ft is not None and ref is not None and ft - ref >= TANGENTIAL_RISE_MIN_N and ft >= ref * (1.0 + TANGENTIAL_RISE_FRAC)
            )
        tang_i = _first_run(rise_flags, persist)

    have_contacts = any("contacts" in s and s["contacts"] is not None for s in samples)
    if not have_contacts:
        unavailable.extend(["contact_pair_change", "normal_change", "contact_migration"])
        pair_i = normal_i = migr_i = None
    else:
        sets = []
        for s in samples:
            raw = s.get("contacts") or []
            sets.append(tuple(sorted(c.get("id") for c in raw if float(c.get("fn", 0.0)) > LOAD_N)))
        first_set = next((s for s in sets if s), None)
        pair_flags = [bool(s) and first_set is not None and s != first_set for s in sets]
        pair_i = _first_run(pair_flags, persist)
        changes = sum(1 for i in range(1, len(sets)) if sets[i] != sets[i - 1])
        if changes >= 4:
            notes.append("contact identity changed repeatedly; that chatter is not contact loss")
        normals = {}
        points = {}
        normal_flags = []
        migr_flags = []
        saw_normal = saw_point = False
        for s in samples:
            raw = [c for c in (s.get("contacts") or []) if float(c.get("fn", 0.0)) > LOAD_N]
            nflag = pflag = False
            for c in raw:
                ident = c.get("id")
                if c.get("normal") is not None:
                    saw_normal = True
                    if ident not in normals:
                        normals[ident] = c["normal"]
                    else:
                        ang = _angle(normals[ident], c["normal"])
                        if ang is not None and ang >= NORMAL_CHANGE_RAD:
                            nflag = True
                if c.get("point") is not None:
                    saw_point = True
                    if ident not in points:
                        points[ident] = c["point"]
                    elif _norm(tuple(c["point"][k] - points[ident][k] for k in range(3))) >= MIGRATION_M:
                        pflag = True
            normal_flags.append(nflag)
            migr_flags.append(pflag)
        if not saw_normal:
            unavailable.append("normal_change")
            normal_i = None
        else:
            normal_i = _first_run(normal_flags, persist)
        if not saw_point:
            unavailable.append("contact_migration")
            migr_i = None
        else:
            migr_i = _first_run(migr_flags, persist)

    def _growth(values, amount):
        if values is None or all(v is None for v in values):
            return None, False
        base = next(v for v in values if v is not None)
        flags = [v is not None and v - base >= amount for v in values]
        return _first_run(flags, persist), True

    pad_vals = _series(samples, "pad_err_m")
    joint_vals = _series(samples, "joint_err_rad")
    pad_i, pad_ok = _growth(pad_vals, PAD_GROWTH_M)
    joint_i, joint_ok = _growth(joint_vals, JOINT_GROWTH_RAD)
    if not pad_ok and not joint_ok:
        unavailable.append("tracking_growth")
        track_i = None
    else:
        idxs = [i for i in (pad_i, joint_i) if i is not None]
        track_i = min(idxs) if idxs else None

    ang_vals = [_ang_of(s) for s in samples]
    if all(v is None for v in ang_vals):
        unavailable.append("spin_growth")
        spin_i = None
    else:
        base = next(v for v in ang_vals if v is not None)
        spin_i = _first_run([v is not None and v - base >= ANGVEL_GROWTH for v in ang_vals], persist)

    if not any(s.get("saturated") for s in samples) and not any("saturated" in s for s in samples):
        unavailable.append("actuator_saturation")
        sat_i = None
    else:
        sat_i = _first_run([bool(s.get("saturated")) for s in samples], persist)

    tan_vals = _series(samples, "tangent_m")
    if tan_vals is None:
        unavailable.extend(["slip_onset", "slip_gate"])
        slip_i = gate_i = None
    else:
        slip_i = _first_run([v is not None and v >= SLIP_ONSET_M for v in tan_vals], persist)
        gate_i = _first_run([v is not None and v >= SLIP_GATE_M for v in tan_vals], persist)

    niter_vals = _series(samples, "niter")
    if niter_vals is None:
        unavailable.append("niter_jump")
        niter_i = None
    else:
        base = next(v for v in niter_vals if v is not None)
        niter_i = _first_run([v is not None and v - base >= NITER_JUMP for v in niter_vals], persist)

    def at(index):
        return None if index is None else times[index]

    events = dict(
        first_contact=at(first_i) if "first_contact" not in unavailable else None,
        contact_pair_change=at(pair_i) if "contact_pair_change" not in unavailable else None,
        normal_change=at(normal_i) if "normal_change" not in unavailable else None,
        contact_migration=at(migr_i) if "contact_migration" not in unavailable else None,
        force_reduction=at(force_i) if "force_reduction" not in unavailable else None,
        tangential_increase=at(tang_i) if "tangential_increase" not in unavailable else None,
        actuator_saturation=at(sat_i) if "actuator_saturation" not in unavailable else None,
        slip_onset=at(slip_i) if "slip_onset" not in unavailable else None,
        slip_gate=at(gate_i) if "slip_gate" not in unavailable else None,
        contact_loss=at(loss_i) if "contact_loss" not in unavailable else None,
        tracking_growth=at(track_i) if "tracking_growth" not in unavailable else None,
        spin_growth=at(spin_i) if "spin_growth" not in unavailable else None,
        share_change=at(share_i) if "share_change" not in unavailable else None,
        niter_jump=at(niter_i) if "niter_jump" not in unavailable else None,
    )
    return dict(events=events, unavailable=sorted(set(unavailable)), notes=notes, sample_dt=sample_dt)


def _relation(event_t, force_t, sample_dt):
    """How an event sits relative to the force reduction. A tie is not an order."""
    if event_t is None or force_t is None:
        return "absent"
    if event_t + sample_dt < force_t - 1e-12:
        return "leads"
    if event_t > force_t + sample_dt + 1e-12:
        return "follows"
    return "tied"


def classify_transition(fail, twin):
    """Compare one failing timeline with the passing twin. Mechanisms may overlap.

    H5 is not decided here. The factorial already tested the mass and friction gates.
    A signal that also leads on the twin does not discriminate.
    """
    groups = {
        "H1_geometric": ("contact_migration", "normal_change", "spin_growth"),
        "H2_tracking": ("tracking_growth",),
        "H3_redistribution": ("share_change",),
        "H4_numerical": ("niter_jump",),
    }
    force_t = fail["events"].get("force_reduction")
    out = {}
    notes = []
    if force_t is None:
        notes.append("the failing row did not reproduce a force reduction")
        for name in groups:
            out[name] = "inconclusive"
        out["H5_coupled"] = "not_tested"
        return dict(status=out, notes=notes, force_reduction_t=None)
    dt = float(fail["sample_dt"])
    for name, keys in groups.items():
        available = [k for k in keys if k not in fail.get("unavailable", [])]
        if not available:
            out[name] = "inconclusive"
            notes.append(f"{name} has no measurement on the failing row")
            continue
        leads = []
        follows = []
        tied = []
        absent = []
        undisc = []
        for key in available:
            rel = _relation(fail["events"].get(key), force_t, dt)
            if rel == "leads":
                twin_missing = twin is None or key in (twin.get("unavailable") or [])
                twin_rel = "absent" if twin_missing else _relation(twin["events"].get(key), force_t, dt)
                if twin_missing:
                    undisc.append(key)
                    notes.append(f"{key} leads on the failure but the twin has no matching measurement")
                elif twin_rel == "leads":
                    undisc.append(key)
                    notes.append(f"{key} also leads on the passing twin")
                else:
                    leads.append(key)
            elif rel == "follows":
                follows.append(key)
            elif rel == "tied":
                tied.append(key)
            else:
                absent.append(key)
        if leads:
            out[name] = "supported"
        elif undisc or tied:
            out[name] = "inconclusive"
        elif follows or absent:
            out[name] = "falsified"
        else:
            out[name] = "inconclusive"
    out["H5_coupled"] = "not_tested"
    notes.append("H5 stays with the factorial; this timeline does not re-decide it")
    return dict(status=out, notes=notes, force_reduction_t=force_t)


# Reproduction gates for the observational P3 rerun. Written before that rollout.
P3_LOSS_T = 9.72
P3_LOSS_TOL_S = 0.15
P3_COMBINED_MASS = 0.00625
P3_COMBINED_MU = 0.64
P3_FRICTION_MASS = 0.005
P3_FRICTION_MU = 0.64
P3_INTACT_GATE_M = 0.005


def _plant_matches(row, mass, mu):
    measured = row.get("measure") or {}
    got_m = measured.get("obj_mass")
    got_mu = measured.get("obj_mu")
    if got_m is None or got_mu is None:
        return False
    return abs(float(got_m) - mass) <= 1e-4 and abs(float(got_mu) - mu) <= 1e-3


def _loss_time(row):
    for event in (row.get("measure") or {}).get("events") or []:
        if event.get("kind") == "contact_loss":
            return float(event["t"])
    return None


def _gate_passes(row):
    measured = row.get("measure") or {}
    intact = measured.get("intact_tangent_m")
    return bool(row.get("ok")) and not bool(measured.get("contact_lost")) and intact is not None and float(intact) < P3_INTACT_GATE_M


def interpret_transition(fail, twin, fine, fail_tl, twin_tl):
    """Map the three observational rows onto the p3_transition mechanisms.

    Ordering is not interpreted when the plant or the stored pass/fail pattern
    is not reproduced. H5 is not a mechanism of this card.
    """
    survived = []
    notes = []
    plants = (
        _plant_matches(fail, P3_COMBINED_MASS, P3_COMBINED_MU),
        _plant_matches(twin, P3_FRICTION_MASS, P3_FRICTION_MU),
        _plant_matches(fine, P3_COMBINED_MASS, P3_COMBINED_MU),
    )
    if not all(plants):
        survived.append("plant_mismatch")
        notes.append("compiled mass or friction does not match the requested cell")
    loss_t = _loss_time(fail)
    fail_reproduced = (
        (not bool(fail.get("ok")))
        and bool((fail.get("measure") or {}).get("contact_lost"))
        and loss_t is not None
        and abs(loss_t - P3_LOSS_T) <= P3_LOSS_TOL_S + 1e-9
    )
    if not fail_reproduced or not _gate_passes(twin) or not _gate_passes(fine):
        survived.append("control_changed")
        notes.append("the stored pass/fail pattern or the 9.72 s loss was not reproduced")
    if survived:
        notes.append("ordering is not interpreted when the plant or the controller does not match the stored rows")
        return dict(survived=survived, notes=notes, status=None, force_reduction_t=None, fail_events=None, twin_events=None)
    status = classify_transition(fail_tl, twin_tl)
    mapping = (
        ("H1_geometric", "geometric_leads"),
        ("H2_tracking", "tracking_leads"),
        ("H3_redistribution", "redistribution_leads"),
        ("H4_numerical", "numerical_leads"),
    )
    for key, name in mapping:
        if status["status"][key] == "supported":
            survived.append(name)
    if status["force_reduction_t"] is None:
        survived.append("drop_not_reproduced")
    elif not survived:
        survived.append("order_unresolved")
    notes.extend(fail_tl.get("notes") or [])
    notes.extend(status["notes"])
    return dict(
        survived=survived,
        notes=notes,
        status=status["status"],
        force_reduction_t=status["force_reduction_t"],
        fail_events=fail_tl.get("events"),
        twin_events=twin_tl.get("events"),
    )
