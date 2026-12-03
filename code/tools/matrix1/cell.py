"""MATRIX-1: one (body, skill) cell in its own process. Writes <out>/certificate.json (+ REPORT.md, TG-1 probe records) and
prints one JSON record on the last stdout line. Seeds >= 1000 (held-out task instances) are refused without --heldout, which
only the frozen MATRIX-1 run passes (see MATRIX1_PREREG.md)."""
import os, sys, json, time, argparse, traceback

for k, v in {"MUJOCO_GL": "disable", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
    os.environ.setdefault(k, v)


def _same(a, b):
    """bitwise-equal metrics and verdict of two repeats of the same rollout"""
    return a["ok"] == b["ok"] and json.dumps(a.get("metrics", {}), sort_keys=True, default=str) == json.dumps(b.get("metrics", {}), sort_keys=True, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("skill"); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--dts", default="1e-3,5e-4")
    ap.add_argument("--heldout", action="store_true"); ap.add_argument("--no-nulls", action="store_true"); ap.add_argument("--no-repeat", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]; dts = [float(x) for x in a.dts.split(",")]
    rec = dict(body=a.body, skill=a.skill, seeds=seeds, dts=dts, heldout=bool(a.heldout), t_start=time.time())
    try:
        from movement_law.certify.certifier import certify_skill, _jsonable
        from movement_law.certify.vacuity import FACTORIES, NULLS, VACUITY_VERSION
        from movement_law.runner import run_episode
        from movement_law.spec import load_body
        from movement_law import skills as S
        b = load_body(a.body); sk = S.get(a.skill)
        cert = certify_skill(b, sk, a.out, dts=dts, seeds=seeds, generated=True, allow_heldout=a.heldout, max_runs=None)
        s = cert["summary"]; tg = cert["tg1"]
        rec.update(certified=bool(cert["certified"]), n_runs=s["n_runs"], n_ok=s["n_ok"], by_dt=s["by_dt"], by_perturbation=s["by_perturbation"],
                   first_failures=s["first_failures"][:4], construction_error=any(r.get("construction_error") for r in cert["runs"]),
                   tg1_verdicts=tg.get("verdicts"), tg1_fail_records=tg.get("fail_records"), tg1_worst=tg.get("worst_peak_body_u_app", tg.get("worst")),
                   tg1_not_covered=bool(tg.get("not_covered")), tg1_k1=bool(tg.get("k1_errors")),
                   skill_version=sk.version, effect=sk.effect, contact_mode=sk.contact_mode, has_ranges=bool(sk.ranges),
                   support=b.support_mode, base=b.base_type, model_sha256=cert["body"]["model_sha256"], spec_sha256=cert["body"]["spec_sha256"],
                   git=cert["environment"]["git"], mujoco=cert["environment"]["mujoco"], cert_wall_s=s["wall_s"])
        # determinism: repeat the first rollout (no probe) twice; both must be bitwise equal
        kw = dict(dt=dts[0], seed=seeds[0], perturbation=list(sk.perturbations)[0], instance=seeds[0], allow_heldout=a.heldout)
        if not a.no_repeat:
            r1 = run_episode(b, sk, **kw); r2 = run_episode(b, sk, **kw); r1.pop("_trace", None); r2.pop("_trace", None)
            rec["repeat_equal"] = bool(_same(_jsonable(r1), _jsonable(r2)))
        # vacuity: null controllers on the nominal rollout of the first seed, at every dt; non-vacuous iff every null fails everywhere
        if not a.no_nulls:
            nulls = {}
            for n in NULLS:
                for dt in dts:
                    rn = run_episode(b, sk, dt=dt, seed=seeds[0], perturbation="nominal" if "nominal" in sk.perturbations else list(sk.perturbations)[0],
                                     instance=seeds[0], allow_heldout=a.heldout, controller_factory=FACTORIES[n])
                    nulls[f"{n}@{dt:g}"] = bool(rn["ok"])
            rec.update(nulls=nulls, non_vacuous=not any(nulls.values()), vacuity_version=VACUITY_VERSION)
        rec["status"] = "done"
    except Exception as ex:
        rec.update(status="error", certified=False, error=f"{type(ex).__name__}: {ex}"[:400], tb=traceback.format_exc()[-1200:])
    rec["wall_s"] = round(time.time() - rec.pop("t_start"), 2)
    print(json.dumps(rec, default=str), flush=True)


if __name__ == "__main__":
    main()
