"""MuJoCo 3.2.7 contact response, reconstructed from documented solver quantities.

The formulas match ``mj_makeImpedance`` and ``mj_referenceConstraint`` in
``engine_core_constraint.c`` at tag 3.2.7. They are not a Hookean spring.

``solref = (timeconst, dampratio)`` with both positive becomes

    K = 1 / (dmax^2 * timeconst^2 * dampratio^2)
    B = 2 / (dmax * timeconst)

with ``dmax = solimp[1]``. Integrator safety raises ``timeconst`` to ``2 * dt``
when that floor is above the requested value. The reference acceleration is

    aref = -B * vel - K * impedance * (pos - margin)

``pos`` is the constraint position. For a contact that is ``contact.dist``:
negative means penetration, metres. ``vel`` is ``J qvel`` in the same
coordinate, metres per second. ``aref`` is a pseudo-acceleration, not a force.

Realized force is the solver output. It is not ``K * penetration`` and it is
not ``aref / R``. ``R = (1 - impedance) / impedance * diagApprox`` depends on
the diagonal of ``J M^{-1} J^T``, which this module does not invent when the
inertia is absent. Pyramidal ``condim`` 4 creates ``2 * (condim - 1)`` edge
constraints. ``mj_contactForce`` is the resultant in the contact frame. One
edge force is not that resultant.

A positive normal from ``mj_contactForce`` pushes the two geoms apart. The
contact frame normal points from geom 1 toward geom 2.
"""

import math

MJMINVAL = 1e-15

# Frozen P3 contact contract. Read from precision_pinch.CONTACT, not from a comment.
SOLREF = (0.004, 1.0)
SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)
MARGIN_M = 0.0

# Stage-1 gates. Written before the stored-trace fit.
VEL_WINDOW_S = 0.020
CHAR_T0 = 9.20
CHAR_T1 = 9.36
FAIL_T0 = 9.300
FAIL_T1 = 9.360
INTERNAL_RMS_N = 3.0
FAIL_RMS_N = 2.5
DROP_FRACTION = 0.25
MIN_DROP_N = 8.0
MIN_SAMPLES = 30
MISSING_FRAC_MAX = 0.20

# Stage-2 gates. A translation that unloads one finger and loads the other is not
# a grasp-level separation.
STIFF_DROP_N = 5.0
SOFT_DROP_N = 1.0
OPPOSITION_MEAN = 0.3
IMMEDIATE_DT_N = 2.0
HORIZON_DT_N = 5.0
WARM_N = 2.0
FIDELITY_FN_N = 0.5
FIDELITY_QPOS_M = 5e-5


def _pow(a, b):
    if b == 1:
        return a
    if b == 2:
        return a * a
    return math.pow(a, b)


def _sol(solimp):
    if len(solimp) != 5:
        raise ValueError("solimp has five numbers")
    dmin, dmax, width, mid, power = (float(v) for v in solimp)
    if width < 0 or power < 1:
        raise ValueError("solimp width and power are out of range")
    return dmin, dmax, width, mid, power


def impedance(solimp, pos, margin=0.0):
    """Return ``(impedance, d(impedance)/d(pos))`` for one constraint residual.

    ``pos`` and ``margin`` are metres in the constraint coordinate. The shape
    matches ``getimpedance``: saturated outside one width, quadratic by default
    inside it, flat when ``dmin == dmax`` or the width is below ``MJMINVAL``.
    """
    dmin, dmax, width, mid, power = _sol(solimp)
    if dmin == dmax or width <= MJMINVAL:
        return 0.5 * (dmin + dmax), 0.0
    x = (float(pos) - float(margin)) / width
    sgn = 1.0
    if x < 0.0:
        x = -x
        sgn = -1.0
    if x >= 1.0 or x <= 0.0:
        return (dmax if x >= 1.0 else dmin), 0.0
    if power == 1.0:
        y, y_p = x, 1.0
    elif x <= mid:
        a = 1.0 / _pow(mid, power - 1.0)
        y = a * _pow(x, power)
        y_p = power * a * _pow(x, power - 1.0)
    else:
        b = 1.0 / _pow(1.0 - mid, power - 1.0)
        y = 1.0 - b * _pow(1.0 - x, power)
        y_p = power * b * _pow(1.0 - x, power - 1.0)
    imp = dmin + y * (dmax - dmin)
    imp_p = y_p * sgn * (dmax - dmin) / width
    return imp, imp_p


def reference_gains(solref, solimp, dt, refsafe=True):
    """Stiffness and damping that MuJoCo stores in ``efc_KBIP``.

    Units: ``K`` is 1/s^2, ``B`` is 1/s. Both already divide by ``dmax``.
    Direct (negative) ``solref`` is rejected. The grasp contract is the
    time-constant form.
    """
    if len(solref) != 2:
        raise ValueError("solref has two numbers")
    tau, zeta = float(solref[0]), float(solref[1])
    if tau <= 0.0 or zeta <= 0.0:
        raise ValueError("direct solref is not this contact contract")
    if dt <= 0.0:
        raise ValueError("timestep must be positive")
    if refsafe:
        tau = max(tau, 2.0 * float(dt))
    dmax = _sol(solimp)[1]
    k = 1.0 / max(MJMINVAL, dmax * dmax * tau * tau * zeta * zeta)
    b = 2.0 / max(MJMINVAL, dmax * tau)
    return k, b, tau


def reference_acceleration(pos, vel, solref, solimp, dt, margin=0.0, refsafe=True):
    """One constraint's reference pseudo-acceleration, in 1/s^2.

    ``pos`` and ``margin`` are metres. ``vel`` is metres per second in the same
    coordinate. The derivative of impedance is returned and is not part of
    ``aref``; MuJoCo 3.2.7 does not multiply by it.
    """
    k, b, tau = reference_gains(solref, solimp, dt, refsafe=refsafe)
    imp, imp_p = impedance(solimp, pos, margin)
    aref = -b * float(vel) - k * imp * (float(pos) - float(margin))
    return dict(aref=aref, K=k, B=b, imp=imp, impP=imp_p, timeconst=tau,
                pos_m=float(pos), vel_mps=float(vel), margin_m=float(margin))


def constraint_row(data, address):
    """One solver row from a live ``MjData``.

    ``efc_pos`` is metres in the constraint coordinate. For a contact that
    coordinate is ``contact.dist``: negative is penetration. ``efc_vel`` is
    ``J qvel`` in the same coordinate, metres per second. Positive velocity
    increases ``efc_pos``. ``efc_aref`` is a pseudo-acceleration, not a force.
    ``efc_force`` is this row's constraint force. On a pyramidal cone it is one
    edge, not the contact-frame resultant from ``mj_contactForce``.

    ``efc_J`` is stored flat, one row of width ``nv`` per constraint, in
    ``qvel`` order. The returned Jacobian is a list so it can be stored.
    """
    adr = int(address)
    if adr < 0 or adr >= int(data.nefc):
        raise ValueError("constraint is not active")
    kb = data.efc_KBIP[adr]
    qvel = [float(v) for v in data.qvel]
    nv = len(qvel)
    # MuJoCo stores efc_J flat, one row of width nv per constraint.
    flat = data.efc_J
    jac = [float(flat[adr * nv + i]) for i in range(nv)]
    vel = sum(a * b for a, b in zip(jac, qvel))
    return dict(
        address=adr,
        pos_m=float(data.efc_pos[adr]),
        vel_mps=float(data.efc_vel[adr]),
        vel_from_jacobian_mps=vel,
        aref=float(data.efc_aref[adr]),
        force_n=float(data.efc_force[adr]),
        K=float(kb[0]),
        B=float(kb[1]),
        imp=float(kb[2]),
        impP=float(kb[3]),
        R=float(data.efc_R[adr]),
        diag_approx=float(data.efc_diagApprox[adr]),
        jacobian=jac,
    )


def contact_edges(model, data, contact_index):
    """Active edge rows of one contact, in solver order.

    The row count is the distance to the next active contact, or to ``nefc``.
    It is not assumed to be ``condim``. A contact with ``efc_address < 0`` is
    in the gap and has no rows. Generalized force is ``J^T f`` over those rows,
    in ``qvel`` coordinates, and is not a Cartesian contact wrench by itself.
    """
    if contact_index < 0 or contact_index >= int(data.ncon):
        raise ValueError("contact index is outside ncon")
    c = data.contact[int(contact_index)]
    adr = int(c.efc_address)
    frame = [float(c.frame[i]) for i in range(9)]
    base = dict(
        active=adr >= 0,
        dist_m=float(c.dist),
        geom1=int(c.geom1),
        geom2=int(c.geom2),
        dim=int(c.dim),
        normal=frame[0:3],
        tangent1=frame[3:6],
        tangent2=frame[6:9],
        mu=float(c.friction[0]),
    )
    if adr < 0:
        base.update(rows=(), generalized_force=(), nedge=0)
        return base
    nxt = int(data.nefc)
    for j in range(int(contact_index) + 1, int(data.ncon)):
        other = int(data.contact[j].efc_address)
        if other >= 0:
            nxt = other
            break
    if nxt < adr:
        raise ValueError("contact rows are not in solver order")
    rows = tuple(constraint_row(data, k) for k in range(adr, nxt))
    nv = len(rows[0]["jacobian"]) if rows else 0
    qfrc = [0.0] * nv
    for row in rows:
        for i, jv in enumerate(row["jacobian"]):
            qfrc[i] += jv * row["force_n"]
    base.update(rows=rows, generalized_force=tuple(qfrc), nedge=len(rows))
    return base


def regularization(impedance_value, diag_approx):
    """``R = (1 - d) / d * diagApprox``. Absent inertia is not filled in."""
    d = float(impedance_value)
    if d <= 0.0 or d >= 1.0:
        raise ValueError("impedance must lie strictly between 0 and 1")
    if diag_approx is None:
        raise ValueError("diagApprox is not available")
    if float(diag_approx) < 0.0:
        raise ValueError("diagApprox must be non-negative")
    return (1.0 - d) / d * float(diag_approx)


def _rows_by_id(sample):
    rows = {}
    for c in sample.get("contacts") or []:
        if "id" not in c or "dist_m" not in c or "fn" not in c:
            raise ValueError("a contact row needs id, dist_m, and fn")
        rows[c["id"]] = c
    return rows


def reconstruct_window(samples, dt, t0, t1, solref=SOLREF, solimp=SOLIMP, margin=MARGIN_M,
                       vel_window_s=VEL_WINDOW_S):
    """Summed normal force and summed reference acceleration on a time window.

    Velocity is the change in stored ``dist_m`` over ``vel_window_s``, not one
    integration step. The stored log rounds distance to 1e-6 m, so a one-step
    difference at 1 ms is coarser than the decompression rate. Samples whose
    load-bearing contacts lack that earlier distance are omitted and counted.
    """
    if dt <= 0.0 or vel_window_s <= 0.0:
        raise ValueError("dt and the velocity window must be positive")
    chosen = [s for s in samples if t0 - 1e-9 <= float(s["t"]) <= t1 + 1e-9]
    by_t = {round(float(s["t"]), 6): s for s in samples}
    rows = []
    missing = 0
    for s in chosen:
        spec = _rows_by_id(s)
        if not spec:
            missing += 1
            continue
        prev_t = round(float(s["t"]) - vel_window_s, 6)
        prev = by_t.get(prev_t)
        if prev is None:
            missing += 1
            continue
        prev_rows = _rows_by_id(prev)
        fn = 0.0
        aref = 0.0
        pos = 0.0
        vel = 0.0
        n = 0
        ok = True
        for ident, c in spec.items():
            old = prev_rows.get(ident)
            if old is None:
                ok = False
                break
            v = (float(c["dist_m"]) - float(old["dist_m"])) / vel_window_s
            ref = reference_acceleration(float(c["dist_m"]), v, solref, solimp, dt, margin)
            fn += float(c["fn"])
            aref += ref["aref"]
            pos += float(c["dist_m"])
            vel += v
            n += 1
        if not ok or n == 0:
            missing += 1
            continue
        rows.append(dict(t=float(s["t"]), fn=fn, aref=aref, n=n,
                         pos_m=pos / n, vel_mps=vel / n))
    return dict(rows=rows, n_window=len(chosen), n_used=len(rows), n_missing=missing)


def fit_gain(rows):
    """Through-origin gain, newtons per unit of summed reference acceleration.

    An intercept is not fit. An intercept could hide the unload. A negative
    gain is returned as calculated. ``interpret_stored`` rejects it. The gain
    is not clamped to zero.
    """
    if len(rows) < 2:
        raise ValueError("the gain needs at least two samples")
    den = sum(r["aref"] * r["aref"] for r in rows)
    if den <= 0.0:
        raise ValueError("reference acceleration does not vary and is zero")
    num = sum(r["fn"] * r["aref"] for r in rows)
    return num / den


def _rms(rows, gain):
    err = [(r["fn"] - gain * r["aref"]) for r in rows]
    return math.sqrt(sum(e * e for e in err) / len(err))


def _drop(rows, gain):
    measured = rows[0]["fn"] - rows[-1]["fn"]
    predicted = gain * (rows[0]["aref"] - rows[-1]["aref"])
    return measured, predicted


def interpret_stored(friction, fine, fail, missing_frac):
    """Stage 1. The gain is fit on the friction-only rows and nowhere else."""
    if missing_frac > MISSING_FRAC_MAX:
        return dict(survived=("telemetry_insufficient",), gain=None, rms_fine=None,
                    rms_fail=None, measured_drop_n=None, predicted_drop_n=None,
                    reason="too many samples lacked a velocity baseline")
    if min(len(friction), len(fine), len(fail)) < MIN_SAMPLES:
        return dict(survived=("telemetry_insufficient",), gain=None, rms_fine=None,
                    rms_fail=None, measured_drop_n=None, predicted_drop_n=None,
                    reason="a window has fewer samples than the declared minimum")
    measured, _ = _drop(fail, 0.0)
    if measured < MIN_DROP_N:
        return dict(survived=("window_miss",), gain=None, rms_fine=None, rms_fail=None,
                    measured_drop_n=measured, predicted_drop_n=None,
                    reason="the failing window did not contain the declared unload")
    gain = fit_gain(friction)
    rms_fine = _rms(fine, gain)
    rms_fail = _rms(fail, gain)
    measured, predicted = _drop(fail, gain)
    base = dict(gain=gain, rms_fine=rms_fine, rms_fail=rms_fail,
                measured_drop_n=measured, predicted_drop_n=predicted)
    if gain < 0.0:
        base.update(survived=("local_model_rejected",),
                    reason="the through-origin gain is negative and is not clamped")
        return base
    if rms_fine > INTERNAL_RMS_N:
        base.update(survived=("local_model_rejected",),
                    reason="the friction-only gain does not describe the other passing row")
        return base
    close = abs(predicted - measured) <= DROP_FRACTION * abs(measured)
    if rms_fail <= FAIL_RMS_N and close:
        base.update(survived=("compliant_predicts",),
                    reason="the passing-row gain predicts the failing unload")
        return base
    base.update(survived=("coupled_response",),
                reason="both passing rows share the gain and the failing row does not")
    return base


def interpret_branches(report):
    """Stage 2. Force claims are withheld when the restore does not replay."""
    survived = []
    notes = []
    if not report.get("fidelity_ok"):
        return dict(survived=("snapshot_unfaithful",),
                    notes=("the restored continuation does not match the original",))
    if report.get("mean_decompression_norm", 1.0) < OPPOSITION_MEAN:
        survived.append("separation_confounded")
        notes.append("no single translation decompresses both contacts")
    per = report.get("per_contact") or []
    if per and "separation_confounded" not in survived:
        drops = [float(p["dfn"]) for p in per]
        if all(v <= -STIFF_DROP_N for v in drops):
            survived.append("local_contact_stiff")
        elif all(v > -SOFT_DROP_N for v in drops):
            survived.append("local_contact_soft")
    elif per and report.get("contacts_stable"):
        drops = [float(p["dfn"]) for p in per]
        if all(v <= -STIFF_DROP_N for v in drops):
            survived.append("local_contact_stiff")
            notes.append("each contact is stiff along its own normal; the pair still has no shared translation")
        elif all(v > -SOFT_DROP_N for v in drops):
            survived.append("local_contact_soft")
    if abs(float(report.get("first_step_dt_n", 0.0))) > IMMEDIATE_DT_N:
        survived.append("immediate_numerical")
    elif abs(float(report.get("horizon_dt_n", 0.0))) > HORIZON_DT_N:
        survived.append("timestep_divergence")
    if abs(float(report.get("warm_n", 0.0))) > WARM_N:
        notes.append("warm-start changes the one-step force above the declared bound")
    if not survived:
        survived.append("unresolved")
    return dict(survived=tuple(survived), notes=tuple(notes))
