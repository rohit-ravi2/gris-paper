"""Same-state contact branches.

``restore`` copies the MuJoCo state and recomputes derived fields. The Python
controller is not resumed. Branches replay a recorded ``ctrl`` sequence.
A failed fidelity check withholds force claims. Moving the free object changes
every contact that object touches; a per-contact number is not a one-variable
grasp effect when those directions oppose.
"""

from engine.contact_response import (
    FIDELITY_FN_N,
    FIDELITY_QPOS_M,
    HORIZON_DT_N,
    IMMEDIATE_DT_N,
    OPPOSITION_MEAN,
    WARM_N,
)
from engine.state_snapshot import restore


def _np_mj():
    import mujoco
    import numpy as np
    return mujoco, np


def sum_hand_normal(model, data, hand_bodies, object_body):
    """Sum of contact-frame normal force over active hand-object contacts.

    Positive pushes the geoms apart. Inactive contacts, ``efc_address < 0``,
    are omitted. The tangential magnitude is the norm of the two shear
    components and is not a friction certificate.
    """
    mujoco, np = _np_mj()
    total = 0.0
    rows = []
    obj = int(object_body)
    for i in range(int(data.ncon)):
        c = data.contact[i]
        if int(c.efc_address) < 0:
            continue
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        bodies = {b1, b2}
        if obj not in bodies or not (bodies & set(hand_bodies)):
            continue
        fv = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, fv)
        total += float(fv[0])
        rows.append(dict(
            index=i, geom1=int(c.geom1), geom2=int(c.geom2),
            dist_m=float(c.dist), fn=float(fv[0]),
            ft=float((fv[1] ** 2 + fv[2] ** 2) ** 0.5),
            normal=[float(c.frame[k]) for k in range(3)],
        ))
    return total, rows


def _same(row, other):
    return other is not None and {row["geom1"], row["geom2"]} == {other["geom1"], other["geom2"]}


def _find(rows, geom1, geom2):
    want = {int(geom1), int(geom2)}
    for row in rows:
        if {row["geom1"], row["geom2"]} == want:
            return row
    return None


def replay(model, data, snap, ctrls):
    """Apply each ctrl and step. Returns post-step qpos and summed normal force."""
    mujoco, _np = _np_mj()
    restore(model, data, snap, warmstart=True)
    taken = []
    for ctrl in ctrls:
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        taken.append([float(v) for v in data.qpos])
    return taken


def fidelity(model, data, snap, trace, hand_bodies, object_body,
             qpos_tol=FIDELITY_QPOS_M, fn_tol=FIDELITY_FN_N, pre_step=None):
    """Open-loop continuation against the recorded post-step state.

    ``trace`` rows are the steps after ``snap``, in order. Each row has the
    ``ctrl`` that produced it, the post-step ``qpos``, and ``fn`` from
    ``sum_hand_normal`` on that same step. ``pre_step(model, data)`` runs after
    ``ctrl`` is copied and before ``mj_step``. The grasp plant uses it for the
    speed brake that writes ``qfrc_applied``. Omitting that call is a different
    plant. It does not change ``solref``.
    """
    mujoco, _np = _np_mj()
    restore(model, data, snap, warmstart=True)
    max_q = 0.0
    max_fn = 0.0
    for row in trace:
        data.ctrl[:] = row["ctrl"]
        if pre_step is not None:
            pre_step(model, data)
        mujoco.mj_step(model, data)
        dq = max(abs(float(data.qpos[i]) - float(row["qpos"][i])) for i in range(model.nq))
        fn, _rows = sum_hand_normal(model, data, hand_bodies, object_body)
        max_q = max(max_q, dq)
        max_fn = max(max_fn, abs(fn - float(row["fn"])))
    return dict(
        fidelity_ok=max_q <= qpos_tol and max_fn <= fn_tol,
        max_qpos=max_q, max_fn=max_fn, steps=len(trace),
        qpos_tol=qpos_tol, fn_tol=fn_tol,
    )


def decompression_axes(model, data, snap, qadr, hand_bodies, object_body, probe_m=1e-6):
    """Object translation, per contact, that increases that contact's distance.

    The probe is kinematic: ``mj_forward`` only. A translation that does not
    move the distance by at least half the probe is left unknown.
    """
    mujoco, np = _np_mj()
    restore(model, data, snap, warmstart=True)
    _fn0, base = sum_hand_normal(model, data, hand_bodies, object_body)
    axes = []
    for row in base:
        normal = np.array(row["normal"], float)
        nrm = float(np.linalg.norm(normal))
        if nrm < 1e-12:
            axes.append(None)
            continue
        normal = normal / nrm
        data.qpos[qadr:qadr + 3] += probe_m * normal
        mujoco.mj_forward(model, data)
        _fn, moved_rows = sum_hand_normal(model, data, hand_bodies, object_body)
        moved = _find(moved_rows, row["geom1"], row["geom2"])
        data.qpos[qadr:qadr + 3] -= probe_m * normal
        mujoco.mj_forward(model, data)
        if moved is None:
            axes.append(None)
            continue
        delta = float(moved["dist_m"]) - float(row["dist_m"])
        if abs(delta) < 0.5 * probe_m:
            axes.append(None)
            continue
        axes.append((normal if delta > 0.0 else -normal).tolist())
    known = [np.array(a, float) for a in axes if a is not None]
    if len(known) != len(axes) or not known:
        mean_norm = 0.0
    else:
        mean_norm = float(np.linalg.norm(sum(known) / len(known)))
    return dict(contacts=base, axes=axes, mean_decompression_norm=mean_norm,
                opposed=mean_norm < OPPOSITION_MEAN)


def separation(model, data, snap, qadr, hand_bodies, object_body, scales_m):
    """Instant force after a prescribed object translation. No integration step."""
    mujoco, np = _np_mj()
    axes = decompression_axes(model, data, snap, qadr, hand_bodies, object_body)
    trials = []
    for scale in scales_m:
        per = []
        stable = True
        for row, axis in zip(axes["contacts"], axes["axes"]):
            if axis is None:
                stable = False
                per.append(dict(geom1=row["geom1"], geom2=row["geom2"], dfn=None, other_dfn=None))
                continue
            restore(model, data, snap, warmstart=True)
            data.qpos[qadr:qadr + 3] += float(scale) * np.array(axis, float)
            mujoco.mj_forward(model, data)
            _fn, now = sum_hand_normal(model, data, hand_bodies, object_body)
            hit = _find(now, row["geom1"], row["geom2"])
            if hit is None:
                stable = False
                per.append(dict(geom1=row["geom1"], geom2=row["geom2"], dfn=None,
                                active=False, dist_m=None))
                continue
            others = [r["fn"] - _baseline_fn(axes["contacts"], r) for r in now if not _same(row, r)]
            per.append(dict(
                geom1=row["geom1"], geom2=row["geom2"], dfn=float(hit["fn"]) - float(row["fn"]),
                active=True, dist_m=float(hit["dist_m"]),
                other_dfn=None if not others else float(sum(others) / len(others)),
            ))
        trials.append(dict(scale_m=float(scale), per_contact=per, contacts_stable=stable))
    return dict(axes=axes, trials=trials)


def _baseline_fn(base, row):
    hit = _find(base, row["geom1"], row["geom2"])
    return 0.0 if hit is None else float(hit["fn"])


def normal_velocity(model, data, snap, qadr, vadr, hand_bodies, object_body, speeds):
    """Add an object linear velocity along each decompression axis. No step.

    The position is not changed. Every contact on that object feels the new
    velocity. ``other_dvel`` is that coupling, in metres per second of the
    other contacts' normal component of the object velocity.
    """
    mujoco, np = _np_mj()
    axes = decompression_axes(model, data, snap, qadr, hand_bodies, object_body)
    trials = []
    for speed in speeds:
        per = []
        for row, axis in zip(axes["contacts"], axes["axes"]):
            if axis is None:
                per.append(dict(geom1=row["geom1"], geom2=row["geom2"], dfn=None))
                continue
            restore(model, data, snap, warmstart=True)
            direction = np.array(axis, float)
            data.qvel[vadr:vadr + 3] += float(speed) * direction
            mujoco.mj_forward(model, data)
            _fn, now = sum_hand_normal(model, data, hand_bodies, object_body)
            hit = _find(now, row["geom1"], row["geom2"])
            dfn = None if hit is None else float(hit["fn"]) - float(row["fn"])
            other = []
            for r in now:
                if _same(row, r):
                    continue
                other.append(float(np.dot(np.array(r["normal"], float), float(speed) * direction)))
            per.append(dict(
                geom1=row["geom1"], geom2=row["geom2"], dfn=dfn,
                active=hit is not None,
                other_normal_speed=None if not other else float(sum(other) / len(other)),
            ))
        trials.append(dict(speed_mps=float(speed), per_contact=per))
    return dict(axes=axes, trials=trials)


def timestep_compare(model, data, snap, ctrls, dt_other, horizon, hand_bodies, object_body,
                     pre_step=None):
    """Same state, two timesteps, recorded commands held across substeps.

    ``ctrls[k]`` is the command for millisecond ``k`` at the model's current
    timestep. ``pre_step`` is the same plant hook as in ``fidelity``. The
    function restores ``opt.timestep`` before returning. A timestep branch is
    not a certification of the frozen controller.
    """
    mujoco, _np = _np_mj()
    dt0 = float(model.opt.timestep)
    if dt0 <= 0.0 or dt_other <= 0.0:
        raise ValueError("timesteps must be positive")
    sub = max(1, int(round(dt0 / float(dt_other))))

    def _fn_now():
        fn, rows = sum_hand_normal(model, data, hand_bodies, object_body)
        return fn, len(rows)

    def _apply(ctrl):
        data.ctrl[:] = ctrl
        if pre_step is not None:
            pre_step(model, data)
        mujoco.mj_step(model, data)

    try:
        restore(model, data, snap, warmstart=True)
        fn_a, n_a = _fn_now()
        model.opt.timestep = float(dt_other)
        restore(model, data, snap, warmstart=True)
        fn_b, n_b = _fn_now()
        immediate = fn_b - fn_a
        model.opt.timestep = dt0
        restore(model, data, snap, warmstart=True)
        _apply(ctrls[0])
        fn_step_a, _n = _fn_now()
        pos_a = [float(v) for v in data.qpos]
        model.opt.timestep = float(dt_other)
        restore(model, data, snap, warmstart=True)
        for _i in range(sub):
            _apply(ctrls[0])
        fn_step_b, _n = _fn_now()
        pos_b = [float(v) for v in data.qpos]
        first = fn_step_b - fn_step_a
        model.opt.timestep = dt0
        restore(model, data, snap, warmstart=True)
        for k in range(horizon):
            _apply(ctrls[min(k, len(ctrls) - 1)])
        fn_h_a, n_h_a = _fn_now()
        model.opt.timestep = float(dt_other)
        restore(model, data, snap, warmstart=True)
        for k in range(horizon):
            for _i in range(sub):
                _apply(ctrls[min(k, len(ctrls) - 1)])
        fn_h_b, n_h_b = _fn_now()
        horizon_df = fn_h_b - fn_h_a
        return dict(
            immediate_dt_n=immediate, first_step_dt_n=first, horizon_dt_n=horizon_df,
            fn_immediate=(fn_a, fn_b), contacts_immediate=(n_a, n_b),
            contacts_horizon=(n_h_a, n_h_b),
            qpos_first_step_max=max(abs(a - b) for a, b in zip(pos_a, pos_b)),
            dt=(dt0, float(dt_other)), substeps=sub, horizon=horizon,
            immediate_numerical=abs(immediate) > IMMEDIATE_DT_N,
            first_step_splits=abs(first) > IMMEDIATE_DT_N,
            horizon_splits=abs(horizon_df) > HORIZON_DT_N,
        )
    finally:
        model.opt.timestep = dt0


def warm_start(model, data, snap, ctrl, hand_bodies, object_body, pre_step=None):
    """One step with the stored warm-start, and one step from a zero warm-start.

    ``pre_step`` matches ``fidelity``. Zeroing the warm-start is a solver
    initialization probe. It does not change ``solref`` or ``solimp``.
    """
    mujoco, _np = _np_mj()

    def _once(use_warm):
        restore(model, data, snap, warmstart=use_warm)
        data.ctrl[:] = ctrl
        if pre_step is not None:
            pre_step(model, data)
        mujoco.mj_step(model, data)

    _once(True)
    fn_kept, _rows = sum_hand_normal(model, data, hand_bodies, object_body)
    niter_kept = _niter(data)
    _once(False)
    fn_zero, _rows = sum_hand_normal(model, data, hand_bodies, object_body)
    niter_zero = _niter(data)
    delta = fn_zero - fn_kept
    return dict(warm_n=delta, fn_kept=fn_kept, fn_zero=fn_zero,
                niter_kept=niter_kept, niter_zero=niter_zero,
                above_bound=abs(delta) > WARM_N)


def _niter(data):
    niter = getattr(data, "solver_niter", None)
    if niter is None:
        return None
    vals = [int(v) for v in niter]
    return None if not vals else max(vals)
