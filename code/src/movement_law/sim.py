"""Rollouts: one fresh plant per run, a controller called every physics step, a recorded trace, optional TG-1 probe.

A controller is any callable  ctrl(m, d) -> None  that writes d.ctrl (it may read d.time). Perturbations are applied by the
Rollout before the first step (initial-state noise, object offsets, mass scale) and during it (timed pushes)."""
import time
import numpy as np


def _mj():
    import mujoco
    return mujoco


class Trace:
    """Decimated record of a rollout (every `every` steps): time, qpos, qvel, ctrl, actuator_force, plus named probes."""
    def __init__(self, every):
        self.every = every; self.t = []; self.qpos = []; self.qvel = []; self.ctrl = []; self.force = []; self.extra = {}

    def add(self, m, d):
        self.t.append(float(d.time)); self.qpos.append(np.array(d.qpos)); self.qvel.append(np.array(d.qvel))
        self.ctrl.append(np.array(d.ctrl)); self.force.append(np.array(d.actuator_force))

    def arrays(self):
        return dict(t=np.array(self.t), qpos=np.array(self.qpos), qvel=np.array(self.qvel), ctrl=np.array(self.ctrl), actuator_force=np.array(self.force))


def apply_push(m, d, body_id, force, start, dur):
    """External force on a body for [start, start + dur) (world frame, at the body's COM)."""
    if start <= d.time < start + dur: d.xfrc_applied[body_id, :3] = force
    else: d.xfrc_applied[body_id, :3] = 0.0


def rollout(model_fn, init_fn, controller, horizon, record_every_s=0.01, monitors=(), probe_dir=None, probe_spec=None, events=()):
    """Run one episode.
      model_fn()        -> fresh MjModel (timestep already set)
      init_fn(m, d)     -> sets the initial state (and applies static perturbations)
      controller(m, d)  -> writes d.ctrl
      monitors          -> callables mon(m, d) called every step (they accumulate their own state; e.g. contact checks)
      events            -> callables ev(m, d) called before every step (pushes)
      probe_dir         -> if set, the TG-1 probe (movement_law.certify.tg1_probe) records requested vs applied torque
    Returns (trace, info)."""
    mj = _mj(); m = model_fn(); d = mj.MjData(m)
    init_fn(m, d); mj.mj_forward(m, d)
    every = max(1, int(round(record_every_s / m.opt.timestep))); tr = Trace(every)
    P = None
    if probe_dir is not None:
        from movement_law.certify import tg1_probe
        P = tg1_probe.Probe(mj, str(probe_dir), "", body_spec=probe_spec)
    n = int(round(horizon / m.opt.timestep)); t0 = time.time(); err = None
    try:
        for k in range(n):
            for ev in events: ev(m, d)
            controller(m, d)
            mj.mj_step(m, d)                        # looked up on the module every step, so the probe's wrapper is used
            for mon in monitors: mon(m, d)
            if k % every == 0: tr.add(m, d)
            if not np.all(np.isfinite(d.qacc)): err = f"simulation diverged at t={d.time:.4f}"; break
        tr.add(m, d)
    finally:
        if P is not None:
            mj.mj_step = P.orig; P.close("return"); P.runs.clear()   # flushed final; free the per-run buffers
    return tr, dict(dt=float(m.opt.timestep), steps=n, wall_s=round(time.time() - t0, 3), error=err, model=m, data=d)
