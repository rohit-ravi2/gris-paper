"""Run one skill episode on one body at one timestep: the single-episode entry point used by `mlaw run` and the certifier."""
import time
import numpy as np


def run_episode(body, skill, params=None, dt=1e-3, seed=0, perturbation="nominal", probe_dir=None, record_every_s=0.01, probe_spec=None,
                controller_factory=None, horizon=None, instance=None, allow_heldout=False, keep_model=False):
    """Returns a result dict: ok, metrics, reasons, wall time, and (key '_trace') the recorded Trace.
    controller_factory(m, d, episode) -> controller(m, d): replaces the skill's own controller (certifying another system's
    trajectory or policy against the same scene, initial state, perturbation and goal). horizon overrides the skill's.
    instance: draw the task parameters from the skill's generator (skills.generate); explicit params override the draw."""
    from movement_law.spec import load_body
    from movement_law import skills as S
    from movement_law.goals import Context
    from movement_law.sim import rollout
    b = load_body(body) if isinstance(body, str) else body
    sk = S.get(skill) if isinstance(skill, str) else skill
    t0 = time.time()
    if instance is not None and sk.backend == "movement_law":
        params = dict(S.generate(sk, instance, allow_heldout=allow_heldout), **(params or {}))
    if sk.backend == "engine.v1":
        from movement_law.skills.legacy import run_legacy
        r = run_legacy(sk.name, seed=seed, dts=(dt,))
        return dict(body=b.name, skill=sk.name, dt=dt, seed=seed, perturbation=perturbation, ok=bool(r.get("ok")), metrics={}, reasons=[] if r.get("ok") else [str(r.get("runs", [{}])[0].get("error") or "engine.v1 task failed")[:300]],
                    wall_s=round(time.time() - t0, 2), backend="engine.v1", legacy=r)
    try:
        ep = sk.episode(b, params, dt=dt, seed=seed, perturbation=perturbation)
    except Exception as ex:
        return dict(body=b.name, skill=sk.name, dt=dt, seed=seed, perturbation=perturbation, ok=False, metrics={}, reasons=[f"construction failed: {type(ex).__name__}: {ex}"[:300]],
                    wall_s=round(time.time() - t0, 2), construction_error=True)
    bound = {}
    def model_fn():
        m = ep.model_fn()
        from movement_law.scene import _clamp_to_real_spec; _clamp_to_real_spec(m, b)   # real-spec actuator limits for every task model (idempotent)
        bound["ctx"] = Context(b, m, ep.objects, ep.effector); ep.goal.bind(bound["ctx"]); return m
    ctl = ep.controller
    if controller_factory is not None:
        from movement_law.skills.base import Lazy
        ctl = Lazy(lambda m, d: controller_factory(m, d, ep))
    from movement_law.skills.base import ConstructionError
    try:
        tr, info = rollout(model_fn, ep.init_fn, ctl, ep.horizon if horizon is None else horizon, record_every_s=record_every_s, monitors=(lambda m, d: ep.goal.monitor(m, d),),
                           probe_dir=probe_dir, probe_spec=probe_spec, events=ep.events)
    except ConstructionError as ex:
        return dict(body=b.name, skill=sk.name, dt=dt, seed=seed, perturbation=perturbation, ok=False, metrics={}, reasons=[f"construction failed: {ex}"[:300]],
                    wall_s=round(time.time() - t0, 2), construction_error=True)
    m, d = info["model"], info["data"]
    if info["error"]: ok, met, why = False, {}, [info["error"]]
    else:
        try: ok, met, why = ep.goal.evaluate(m, d, tr)
        except Exception as ex: ok, met, why = False, {}, [f"evaluation failed: {type(ex).__name__}: {ex}"[:300]]
    return dict(body=b.name, skill=sk.name, skill_version=sk.version, dt=float(m.opt.timestep), seed=seed, perturbation=perturbation, ok=bool(ok),
                metrics=met, reasons=why, sim_s=round(float(d.time), 4), wall_s=round(time.time() - t0, 2), episode_info=_clean(ep.info), goal=ep.goal.describe(), controller="external" if controller_factory else "skill", instance=instance,
                params=_clean({k: v for k, v in (params or {}).items()}), _trace=tr, **({"_model": m} if keep_model else {}))


def _clean(x):
    if isinstance(x, dict): return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer)): return x.item()
    return x
