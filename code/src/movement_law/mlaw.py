"""`mlaw`: the movement_law command line.

  mlaw list-bodies                         body specs on the search path (+ the bundled toy bodies)
  mlaw list-skills [--body B]              skill library; with --body, which skills that body can run (and what is missing)
  mlaw matrix [B ...]                      body x skill instantiation matrix
  mlaw check-body B                        load a body, derive its actuator table and capabilities, report problems
  mlaw add-body MODEL.xml --out DIR/body.yaml [--name N]   draft a body spec from any MJCF (review it, then use it)
  mlaw run B SKILL [--dt 1e-3 --seed 0 --perturbation nominal --param k=v]   one episode, prints the goal check
  mlaw certify B SKILL --out DIR [--dts 1e-3,5e-4 --seeds 0,1,2 --perturbations all --no-tg1 --tg1-gate]
  mlaw certify B SKILL --out DIR --trajectory ctrl.npz [--names a,b,c]     certify another system's control trajectory
  mlaw certify B SKILL --out DIR --policy pkg.module:function              certify another system's policy
  mlaw validate-cert certificate.json      schema check
  mlaw report certificate.json             (re)render REPORT.md to stdout

CPU by default: before mujoco is imported, MUJOCO_GL is set to 'disable' (no window, no GL import) unless already set, and BLAS
threads to 1. --mem-max GB bounds the process's address space (RLIMIT_AS) so a runaway sim cannot take the machine down."""
import os, sys, json, argparse

CPU_ENV = {"MUJOCO_GL": "disable", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
MAX_RUNS_DEFAULT = 64


def cpu_defaults(env=os.environ):
    for k, v in CPU_ENV.items(): env.setdefault(k, v)


def bound_memory(gb):
    if not gb: return
    import resource
    lim = int(float(gb) * (1 << 30))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY: lim = min(lim, hard)
    try: resource.setrlimit(resource.RLIMIT_AS, (lim, hard))
    except (ValueError, OSError) as ex:                    # macOS does not enforce RLIMIT_AS for all processes
        print(f"mlaw: --mem-max not enforceable here ({ex}); continuing unbounded", file=sys.stderr)


def _floats(s): return [float(x) for x in str(s).split(",") if x.strip()]
def _ints(s): return [int(x) for x in str(s).split(",") if x.strip()]


def _params(kvs):
    out = {}
    for kv in kvs or []:
        k, _, v = kv.partition("=")
        try: out[k] = json.loads(v)
        except Exception: out[k] = v
    return out


def _bodies():
    from movement_law.spec import list_specs
    return list_specs()


def cmd_list_bodies(a):
    for n, p in _bodies(): print(f"{n:24s} {p}")
    return 0


def cmd_vacuity(a):
    from movement_law.certify.vacuity import vacuity
    r = vacuity(a.body, a.skill, dt=a.dt, seed=a.seed); print(json.dumps(r, indent=1, default=str)); return 0 if r.get("verified") else 1


def cmd_evidence(a):
    from movement_law import skills as S
    from movement_law.skills import evidence as E
    bound_memory(a.mem_gb)
    path = a.file or E.PATH; ev = E.load(path); names = a.skills or [s.name for s in S.list_skills() if s.backend == "movement_law"]
    for n in names:
        sk = S.get(n)
        if not a.redo and E.status(sk, ev) in ("verified", "vacuous"): continue
        r = E.collect(sk, bodies=a.bodies or None, seed=a.seed)
        if r is None: print(f"{n}: no candidate body can run it"); continue
        ev[n] = r; E.save(ev, path); print(f"{n}: {r['status']} on {r['body']} (nulls {r['nulls']})", flush=True)
    return 0


def cmd_catalog(a):
    from movement_law.skills import catalog as C
    if a.markdown: print(C.markdown(), end=""); return 0
    if a.json: print(json.dumps(dict(summary=C.summary(), entries=C.as_dicts()), indent=1)); return 0
    s = C.summary(); print(C.counts_line(s) + f" {s['vacuous']} vacuous; none certified without a prereg official certificate (MATRIX-1 is a pilot, not of record; MATRIX-2 is the first official round, not yet run); S1-S3 skill-counting rules unsettled.")
    for f, v in s["by_form"].items(): print(f"  {f:13s} implemented {v['implemented']:3d}  planned {v['planned']:3d}")
    if a.all:
        for e in C.entries(): print(f"  [{'x' if e.status == 'implemented' else ' '}] {e.id:28s} {e.effect:34s} {e.contact_mode:16s} {e.form}")
    return 0


def cmd_list_skills(a):
    from movement_law import skills as S
    if a.body:
        from movement_law.spec import load_body
        b = load_body(a.body); caps = b.capabilities()
        print(f"{b.name}: capabilities {sorted(caps)}")
        for s in S.list_skills():
            ok, miss = s.can_run(b, caps)
            print(f"  {'yes' if ok else 'no ':3s} {s.name:16s} {s.effect:26s} {s.contact_mode:10s}" + ("" if ok else f" missing {miss}"))
        return 0
    if a.json: print(json.dumps([s.card() for s in S.list_skills()], indent=1)); return 0
    for s in S.list_skills():
        print(f"{s.name:16s} {s.effect:26s} {s.contact_mode:10s} {s.status:14s} requires {sorted(s.requires)}")
    return 0


def cmd_matrix(a):
    from movement_law import skills as S
    names = a.bodies or [n for n, _ in _bodies()]
    M = S.matrix(names); sk = [s.name for s in S.list_skills()]
    if a.json: print(json.dumps(M, indent=1)); return 0
    print("body".ljust(18) + " ".join(x[:7].ljust(7) for x in sk))
    for b, row in M.items():
        if "_error" in row: print(b.ljust(18) + "ERROR " + row["_error"]); continue
        print(b.ljust(18) + " ".join(("  x    " if row.get(x) else "  .    ") for x in sk))
    return 0


def cmd_check_body(a):
    from movement_law.spec import load_body
    b = load_body(a.body); m = b.fresh_model()
    probs = b.check(m)
    print(json.dumps(b.summary(m), indent=1, default=str))
    print("actuators:")
    for r in b.actuators(m):
        print(f"  {r.index:3d} {r.name:28s} {r.type:9s} {r.transmission:7s} -> {r.target:24s} rated {r.rated if r.rated is not None else '-'} [{r.rated_tag}] role {r.role} {r.tg_class}")
    print("capabilities:", sorted(b.capabilities(m)))
    if probs: print("PROBLEMS:"); [print("  -", p) for p in probs]
    return 1 if probs else 0


def cmd_add_body(a):
    from movement_law.spec import write_draft
    out, raw = write_draft(a.model, a.out, name=a.name, overwrite=a.overwrite)
    print(f"wrote draft {out}  (base {raw.get('base', {}).get('type')}, support {raw.get('support', {}).get('mode')})")
    print("review it (license, feet, end effectors, ratings), remove the `draft:` block, then: mlaw check-body", out)
    return 0


def cmd_run(a):
    from movement_law.runner import run_episode
    r = run_episode(a.body, a.skill, _params(a.param), dt=a.dt, seed=a.seed, perturbation=a.perturbation, probe_dir=a.probe, instance=a.instance)
    r.pop("_trace", None)
    if a.json: print(json.dumps(r, indent=1, default=str))
    else:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['skill']} on {r['body']}  dt={r['dt']:g} seed={r['seed']} {r['perturbation']}  sim {r.get('sim_s', 0)} s, wall {r.get('wall_s')} s")
        print("  metrics:", json.dumps(r.get("metrics", {}), default=str))
        for why in r.get("reasons", []): print("  reason:", why)
    return 0 if r["ok"] else 2


def cmd_render(a):
    from movement_law.render import render_episode
    r = render_episode(a.body, a.skill, a.out, params=_params(a.param), dt=a.dt, seed=a.seed, perturbation=a.perturbation, instance=a.instance,
                       fps=a.fps, width=a.width, height=a.height, azimuth=a.azimuth, elevation=a.elevation, zoom=a.zoom)
    print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['skill']} on {r['body']}: {r['frames']} frames -> {r['video']} (engineering render, not a certificate)")
    return 0


def _load_callable(spec):
    import importlib
    mod, _, fn = spec.partition(":")
    if not fn: raise SystemExit("--policy must be module:function")
    return getattr(importlib.import_module(mod), fn)


def cmd_certify(a):
    from movement_law import certify as C
    from movement_law import skills as S
    sk = S.get(a.skill)
    perts = None if a.perturbations in (None, "all") else a.perturbations.split(",")
    kw = dict(dts=_floats(a.dts), seeds=_ints(a.seeds), perturbations=perts, params=_params(a.param), tg1=not a.no_tg1, tg1_gate=a.tg1_gate,
              max_runs=a.max_runs, progress=(lambda i, n, r: print(f"[{i}/{n}] dt={r['dt']:g} seed={r['seed']} {r['perturbation']}: {'ok' if r['ok'] else 'FAIL ' + '; '.join(r['reasons'])[:160]}", flush=True)))
    if a.trajectory and a.policy: raise SystemExit("give --trajectory or --policy, not both")
    if a.trajectory:
        import numpy as np
        z = np.load(a.trajectory, allow_pickle=False)
        names = a.names.split(",") if a.names else ([str(x) for x in z["names"]] if "names" in z else None)
        c = C.certify_trajectory(a.body, sk, z["ctrl"], float(z["ctrl_dt"]) if "ctrl_dt" in z else a.ctrl_dt, a.out, names=names, source=os.path.basename(a.trajectory), **kw)
    elif a.policy:
        c = C.certify_policy(a.body, sk, _load_callable(a.policy), a.out, source=a.policy, control_dt=a.control_dt, **kw)
    else:
        c = C.certify_skill(a.body, sk, a.out, generated=a.generated, **kw)
    s = c["summary"]
    print(f"{'CERTIFIED' if c['certified'] else 'NOT CERTIFIED'}: {s['n_ok']}/{s['n_runs']} rollouts reached the goal; TG-1 {c['tg1'].get('verdicts')} ({'gating' if c['tg1'].get('gating') else 'reported'})")
    print(f"wrote {os.path.join(a.out, 'certificate.json')} and REPORT.md")
    return 0 if c["certified"] else 3


def cmd_validate(a):
    from movement_law.certify.schema import validate
    p = validate(json.load(open(a.cert)))
    print("valid" if not p else "\n".join(p)); return 0 if not p else 1


def cmd_report(a):
    from movement_law.certify.report import render_report
    sys.stdout.write(render_report(json.load(open(a.cert)))); return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="mlaw", description="movement_law: certified movement for any robot body from its spec and a physical goal")
    ap.add_argument("--mem-max", type=float, default=None, help="address-space cap for this process, GB")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-bodies").set_defaults(f=cmd_list_bodies)
    p = sub.add_parser("list-skills"); p.add_argument("--body"); p.add_argument("--json", action="store_true"); p.set_defaults(f=cmd_list_skills)
    p = sub.add_parser("catalog", help="the planned skill library (effect x contact mode x form) and what is implemented")
    p.add_argument("--json", action="store_true"); p.add_argument("--markdown", action="store_true"); p.add_argument("--all", action="store_true"); p.set_defaults(f=cmd_catalog)
    p = sub.add_parser("vacuity", help="run a skill and its null controllers on one body (non-vacuity screen)"); p.add_argument("body"); p.add_argument("skill")
    p.add_argument("--dt", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0); p.set_defaults(f=cmd_vacuity)
    p = sub.add_parser("evidence", help="collect per-skill evidence (passes on a body + vacuity) into skills/evidence.json")
    p.add_argument("--skills", nargs="*"); p.add_argument("--bodies", nargs="*"); p.add_argument("--seed", type=int, default=0); p.add_argument("--redo", action="store_true")
    p.add_argument("--file", default=None); p.add_argument("--mem-gb", type=float, default=3.0); p.set_defaults(f=cmd_evidence)
    p = sub.add_parser("matrix"); p.add_argument("bodies", nargs="*"); p.add_argument("--json", action="store_true"); p.set_defaults(f=cmd_matrix)
    p = sub.add_parser("check-body"); p.add_argument("body"); p.set_defaults(f=cmd_check_body)
    p = sub.add_parser("add-body"); p.add_argument("model"); p.add_argument("--out", required=True); p.add_argument("--name"); p.add_argument("--overwrite", action="store_true"); p.set_defaults(f=cmd_add_body)
    p = sub.add_parser("run"); p.add_argument("body"); p.add_argument("skill"); p.add_argument("--dt", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perturbation", default="nominal"); p.add_argument("--param", action="append"); p.add_argument("--probe"); p.add_argument("--json", action="store_true")
    p.add_argument("--instance", type=int, default=None, help="draw task parameters from the skill's generator (dev instances < 1000)"); p.set_defaults(f=cmd_run)
    p = sub.add_parser("certify"); p.add_argument("body"); p.add_argument("skill"); p.add_argument("--out", required=True)
    p.add_argument("--dts", default="1e-3,5e-4"); p.add_argument("--seeds", default="0,1,2"); p.add_argument("--perturbations", default="all")
    p.add_argument("--param", action="append"); p.add_argument("--no-tg1", action="store_true"); p.add_argument("--tg1-gate", action="store_true")
    p.add_argument("--max-runs", type=int, default=MAX_RUNS_DEFAULT); p.add_argument("--trajectory"); p.add_argument("--names"); p.add_argument("--ctrl-dt", type=float, default=0.01)
    p.add_argument("--policy"); p.add_argument("--control-dt", type=float, default=None)
    p.add_argument("--generated", action="store_true", help="each seed is also a task instance from the skill's generator (dev seeds < 1000)"); p.set_defaults(f=cmd_certify)
    p = sub.add_parser("render", help="run one episode and write an offscreen mp4/gif (engineering media, not evidence)")
    p.add_argument("body"); p.add_argument("skill"); p.add_argument("--out", required=True); p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--perturbation", default="nominal"); p.add_argument("--instance", type=int)
    p.add_argument("--param", action="append", default=[]); p.add_argument("--fps", type=int, default=30); p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480); p.add_argument("--azimuth", type=float, default=135.0); p.add_argument("--elevation", type=float, default=-20.0)
    p.add_argument("--zoom", type=float, default=1.0); p.set_defaults(f=cmd_render)
    p = sub.add_parser("activities", help="external task libraries (BEHAVIOR-1K / LIBERO / RoboCasa) as G1 segment chains: plan | run | report")
    p.add_argument("action", choices=("plan", "run", "report")); p.add_argument("--source", choices=sorted(_SOURCES), default="behavior")
    p.add_argument("--task"); p.add_argument("--dt", type=float, default=1e-3); p.add_argument("--out", default="activities_out")
    p.add_argument("dirs", nargs="*", help="report: record directories"); p.set_defaults(f=cmd_activities)
    p = sub.add_parser("validate-cert"); p.add_argument("cert"); p.set_defaults(f=cmd_validate)
    p = sub.add_parser("report"); p.add_argument("cert"); p.set_defaults(f=cmd_report)
    return ap


_SOURCES = {"behavior": "movement_law.humanize.b1k_segments", "libero": "movement_law.humanize.libero", "robocasa": "movement_law.humanize.robocasa"}


def cmd_activities(a):
    """External task libraries (BEHAVIOR-1K, LIBERO, RoboCasa) as G1 segment chains: plan every task, run one, or the scoreboard."""
    import importlib, json as _j
    if a.action == "report":
        from movement_law.humanize import b1k_report as R
        print(_j.dumps(R.summary(R.load(a.dirs)), indent=1)); return 0
    mod = importlib.import_module(_SOURCES[a.source])
    if a.action == "plan": mod.plan_all(a.out); return 0
    if a.action == "run":
        sys.argv = ["", "run", a.task, str(a.dt), a.out]; import runpy; runpy.run_module(_SOURCES[a.source], run_name="__main__"); return 0
    return 1


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["render"] and os.environ.get("MUJOCO_GL", "disable") == "disable":
        os.environ["MUJOCO_GL"] = "egl"          # offscreen GL for rendering only (osmesa/egl if set explicitly); every other command stays GL-free
    cpu_defaults()
    a = build_parser().parse_args(argv)
    bound_memory(a.mem_max)
    try: return a.f(a)
    except (KeyError, ValueError, FileNotFoundError, FileExistsError) as ex:
        print(f"mlaw: {type(ex).__name__}: {ex}", file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main())
