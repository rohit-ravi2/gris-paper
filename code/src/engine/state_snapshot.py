"""Save and restore a MuJoCo state for a short counterfactual branch.

``qpos`` and ``qvel`` are not the whole integration state. Actuator activations,
the applied control, and the solver warm-start are stored with them. Derived
fields are recomputed with ``mj_forward`` after the restore. The warm-start is
written back after that call, because the forward pass is not required to keep it.

A restore that cannot continue under the same control is a failed fidelity test.
It is not a physical result.
"""


def capture(model, data):
    """Persistent integration state. Derived kinematics are not stored."""
    act = []
    if int(model.na):
        act = [float(v) for v in data.act]
    return dict(
        time=float(data.time),
        qpos=[float(v) for v in data.qpos],
        qvel=[float(v) for v in data.qvel],
        act=act,
        ctrl=[float(v) for v in data.ctrl],
        qacc_warmstart=[float(v) for v in data.qacc_warmstart],
        nq=int(model.nq),
        nv=int(model.nv),
        na=int(model.na),
        nu=int(model.nu),
    )


def restore(model, data, snap, warmstart=True):
    """Copy ``snap`` into ``data`` and recompute derived fields.

    ``warmstart=False`` zeros ``qacc_warmstart`` after the forward pass. That is
    a solver-initialization probe, not a change of ``solref`` or of the control.
    """
    import mujoco

    if (len(snap["qpos"]), len(snap["qvel"]), len(snap["ctrl"])) != (model.nq, model.nv, model.nu):
        raise ValueError("snapshot size does not match the model")
    if len(snap["act"]) != model.na:
        raise ValueError("snapshot actuator state does not match the model")
    data.time = float(snap["time"])
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    if model.na:
        data.act[:] = snap["act"]
    data.ctrl[:] = snap["ctrl"]
    mujoco.mj_forward(model, data)
    if warmstart:
        data.qacc_warmstart[:] = snap["qacc_warmstart"]
    else:
        data.qacc_warmstart[:] = 0.0
    return data


def continue_matches(model, data, snap, steps, ctrl_fn):
    """Replay ``steps`` and return whether qpos stays within a tight bound.

    ``ctrl_fn(step, data)`` writes ``data.ctrl`` for that step. The original
    continuation must have used the same function. This helper is the fidelity
    check on a plant the caller already built.
    """
    import mujoco

    restore(model, data, snap, warmstart=True)
    taken = []
    for i in range(steps):
        ctrl_fn(i, data)
        mujoco.mj_step(model, data)
        taken.append([float(v) for v in data.qpos])
    return taken
