"""certify_skill / certify_trajectory / certify_policy: the same grid, goal check, TG-1 probe and certificate for all three.

Decision rule (written into every certificate): certified <=> every rollout in the grid (timesteps x seeds x perturbations)
reaches the skill's physical goal with no simulation error. TG-1 is reported per run and in aggregate; it gates only with
tg1_gate=True. A certificate is a statement about THIS simulator, model file and grid; it is not a claim about hardware."""
import os, json, time, hashlib, platform, datetime
import numpy as np

DEFAULT_DTS = (1e-3, 5e-4)
DEFAULT_SEEDS = (0, 1, 2)
DECISION_RULE = ("certified iff every rollout in dts x seeds x perturbations reaches the skill goal without simulation error; "
                 "TG-1 requested-torque gate reported per run and in aggregate (gating only when tg1_gate is true)")
LIMITATIONS = [
    "Simulation only (MuJoCo); no sim-to-real claim.",
    "Contact, friction and actuator models are the model file's; rated limits are the body spec's (CITED/DECLARED) or the model's own clamp (DERIVED).",
    "The grid is finite: a certificate covers the listed timesteps, seeds and perturbations only.",
    "TG-1 covers joint and tendon actuators; site/thrust actuators are listed under tg1.not_covered.",
]


def _env():
    import mujoco
    from movement_law import __version__
    return dict(movement_law=__version__, mujoco=mujoco.__version__, python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, git=_git_rev())


def _git_rev():
    try:
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run(["git", "-C", here, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0: return None
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "."], capture_output=True, text=True, timeout=5).stdout.strip()
        return r.stdout.strip() + ("+dirty" if dirty else "")
    except Exception: return None


def _jsonable(x):
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def _grid(dts, seeds, perts):
    return [(float(dt), int(s), p) for dt in dts for s in seeds for p in perts]


def _certify(body, skill, subject, out_dir, dts, seeds, perturbations, params, tg1, tg1_gate, controller_factory, horizon, progress, max_runs,
             generated=False, allow_heldout=False):
    from movement_law.spec import load_body
    from movement_law import skills as S
    from movement_law.runner import run_episode
    from movement_law.certify import tg1 as T
    from movement_law.certify.schema import SCHEMA, validate
    from movement_law.certify.report import render_report
    b = load_body(body) if isinstance(body, str) else body
    sk = S.get(skill) if isinstance(skill, str) else skill
    if sk.backend != "movement_law":
        raise ValueError(f"{sk.name} runs on the legacy engine.v1 backend; certify it with the release harness (see docs/LIMITATIONS.md)")
    ok, missing = sk.can_run(b)
    if not ok: raise ValueError(f"skill {sk.name} cannot run on {b.name}: missing capabilities {missing}")
    perts = list(perturbations) if perturbations else list(sk.perturbations)
    bad = [p for p in perts if p not in sk.perturbations]
    if bad: raise ValueError(f"{sk.name} does not define perturbations {bad} (has {list(sk.perturbations)})")
    grid = _grid(dts, seeds, perts)
    if max_runs is not None and len(grid) > max_runs:
        raise ValueError(f"grid has {len(grid)} rollouts > max_runs {max_runs}")
    os.makedirs(out_dir, exist_ok=True)
    spec_path = None
    if tg1:
        spec_path = T.write_probe_spec(b, os.path.join(out_dir, "tg1_probe_spec.yaml"))
    runs = []; graded_all = []; t0 = time.time()
    for i, (dt, seed, pert) in enumerate(grid):
        pdir = os.path.join(out_dir, "probe", f"dt{dt:g}_s{seed}_{pert}") if tg1 else None
        r = run_episode(b, sk, params, dt=dt, seed=seed, perturbation=pert, probe_dir=pdir, probe_spec=spec_path,
                        controller_factory=controller_factory, horizon=horizon, instance=seed if generated else None, allow_heldout=allow_heldout)
        r.pop("_trace", None)
        row = dict(dt=dt, seed=seed, perturbation=pert, ok=r["ok"], metrics=_jsonable(r.get("metrics", {})), reasons=r.get("reasons", []),
                   sim_s=r.get("sim_s", 0.0), wall_s=r.get("wall_s", 0.0))
        if r.get("construction_error"): row["construction_error"] = True
        if generated: row["params"] = _jsonable(r.get("params", {}))
        if tg1:
            g = T.grade_dir(pdir); graded_all += g
            row["tg1"] = [dict(verdict=x[1]["verdict"] if x[1] else "UNREADABLE", peak_body_u_app=x[1]["peak_body_u_app"] if x[1] else None,
                               fails=x[1]["fails"][:3] if x[1] else [], k1=x[2]) for x in g]
        runs.append(row)
        if progress: progress(i + 1, len(grid), row)
    n_ok = sum(1 for r in runs if r["ok"])
    tgs = T.summarize(graded_all, gating=tg1_gate) if tg1 else dict(mode="off", bars={}, records=0, verdicts={}, gating=False, note="TG-1 probe disabled")
    all_ok = n_ok == len(runs) and len(runs) > 0
    tg_ok = (tgs.get("fail_records", 0) == 0 and not tgs.get("k1_errors")) if tg1_gate else True
    def frac(rows): return dict(n=len(rows), ok=sum(1 for r in rows if r["ok"]))
    summary = dict(n_runs=len(runs), n_ok=n_ok, pass_rate=round(n_ok / max(1, len(runs)), 4),
                   by_dt={f"{dt:g}": frac([r for r in runs if r["dt"] == dt]) for dt in sorted({r["dt"] for r in runs})},
                   by_perturbation={p: frac([r for r in runs if r["perturbation"] == p]) for p in perts},
                   first_failures=[dict(dt=r["dt"], seed=r["seed"], perturbation=r["perturbation"], reasons=r["reasons"][:3]) for r in runs if not r["ok"]][:10],
                   wall_s=round(time.time() - t0, 2))
    m = b.fresh_model(dts[0])
    cert = dict(schema=SCHEMA, created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), certified=bool(all_ok and tg_ok),
                decision_rule=DECISION_RULE, subject=subject,
                body=dict(name=b.name, model_sha256=b.model_sha256(), spec_sha256=b.spec_sha256(), schema=b.schema, draft=bool(b.draft),
                          base=b.base_type, support=b.support_mode, license=b.license, nu=int(m.nu), nq=int(m.nq),
                          actuators=[a.to_dict() for a in b.actuators(m)]),
                skill=dict(sk.card(), params=_jsonable(dict(sk.defaults, **(params or {})))),
                grid=dict(dts=[float(x) for x in dts], seeds=[int(s) for s in seeds], perturbations=perts, generated=bool(generated),
                          heldout=bool(any(int(s) >= 1000 for s in seeds) and generated)),
                runs=runs, summary=summary, tg1=_jsonable(tgs), environment=_env(), limitations=list(LIMITATIONS))
    cert = _jsonable(cert)
    probs = validate(cert)
    if probs: raise RuntimeError(f"certificate failed its own schema check: {probs}")
    with open(os.path.join(out_dir, "certificate.json"), "w") as f: json.dump(cert, f, indent=1)
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f: f.write(render_report(cert))
    return cert


def certify_skill(body, skill, out_dir, dts=DEFAULT_DTS, seeds=DEFAULT_SEEDS, perturbations=None, params=None, tg1=True, tg1_gate=False,
                  progress=None, max_runs=None, generated=False, allow_heldout=False):
    """Certify one skill's own constructed controller on one body. generated=True: each seed is also a task instance drawn from
    the skill's generator (held-out seeds >= 1000 need allow_heldout, i.e. a pre-registered run)."""
    name = skill if isinstance(skill, str) else skill.name
    return _certify(body, skill, dict(kind="skill", name=name), out_dir, dts, seeds, perturbations, params, tg1, tg1_gate, None, None, progress, max_runs,
                    generated=generated, allow_heldout=allow_heldout)


def _replay_factory(ctrl, ctrl_dt, names):
    """Zero-order-hold replay of a (T x k) control array sampled every ctrl_dt seconds; names maps columns to actuator names."""
    ctrl = np.asarray(ctrl, float)
    if ctrl.ndim != 2: raise ValueError("ctrl must be a 2-D array (T x actuators)")
    def factory(m, d, ep):
        import mujoco as mj
        if names is None:
            if ctrl.shape[1] != m.nu: raise ValueError(f"ctrl has {ctrl.shape[1]} columns, model has nu={m.nu}; pass actuator names")
            idx = np.arange(m.nu)
        else:
            if len(names) != ctrl.shape[1]: raise ValueError("len(names) must equal the number of ctrl columns")
            idx = np.array([mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
            if (idx < 0).any(): raise ValueError(f"unknown actuators {[n for n, i in zip(names, idx) if i < 0]}")
        held = np.array(d.ctrl)                    # actuators not in the trajectory keep their initial command
        t_start = float(d.time)
        def ctl(m, d):
            k = min(len(ctrl) - 1, int(np.floor((float(d.time) - t_start) / ctrl_dt + 1e-9)))
            d.ctrl[:] = held; d.ctrl[idx] = ctrl[k]
        return ctl
    return factory


def certify_trajectory(body, skill, ctrl, ctrl_dt, out_dir, names=None, source="external", dts=DEFAULT_DTS, seeds=DEFAULT_SEEDS,
                       perturbations=None, params=None, tg1=True, tg1_gate=False, progress=None, max_runs=None):
    """Certify an open-loop control trajectory produced by ANOTHER system (planner, optimizer, teleop log) against a skill's scene,
    initial state, perturbations and goal. ctrl: T x k array (actuator commands in the model's ctrl units), held for ctrl_dt each."""
    ctrl = np.asarray(ctrl, float)
    fac = _replay_factory(ctrl, float(ctrl_dt), list(names) if names is not None else None)
    horizon = len(ctrl) * float(ctrl_dt)
    sha = hashlib.sha256(np.ascontiguousarray(ctrl).tobytes()).hexdigest()[:16]
    subj = dict(kind="trajectory", name=source, ctrl_sha256=sha, ctrl_dt=float(ctrl_dt), steps=int(len(ctrl)), columns=list(names) if names is not None else None)
    return _certify(body, skill, subj, out_dir, dts, seeds, perturbations, params, tg1, tg1_gate, fac, horizon, progress, max_runs)


def certify_policy(body, skill, policy, out_dir, source="external", control_dt=None, dts=DEFAULT_DTS, seeds=DEFAULT_SEEDS, perturbations=None,
                   params=None, tg1=True, tg1_gate=False, progress=None, max_runs=None):
    """Certify a closed-loop policy from another system. policy(obs) -> ctrl (length nu), where obs is a dict with
    time, qpos, qvel, ctrl, sensordata (numpy copies). control_dt: policy rate (None = every physics step; held between calls)."""
    def factory(m, d, ep):
        last = {"t": -1e9, "u": np.array(d.ctrl)}
        def ctl(m, d):
            if control_dt is None or float(d.time) - last["t"] >= control_dt - 1e-12:
                u = np.asarray(policy(dict(time=float(d.time), qpos=np.array(d.qpos), qvel=np.array(d.qvel), ctrl=np.array(d.ctrl),
                                           sensordata=np.array(d.sensordata))), float)
                if u.shape != (m.nu,): raise ValueError(f"policy returned shape {u.shape}, want ({m.nu},)")
                last["u"] = u; last["t"] = float(d.time)
            d.ctrl[:] = last["u"]
        return ctl
    subj = dict(kind="policy", name=source, control_dt=control_dt)
    return _certify(body, skill, subj, out_dir, dts, seeds, perturbations, params, tg1, tg1_gate, factory, None, progress, max_runs)
