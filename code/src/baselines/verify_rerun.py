"""Adversarial verifier re-run (track A_rl_baseline): one solution at one dt on a FRESH plant in its own process
(no cross-dt plant sharing possible). usage: verify_rerun.py construct <ledger.json> <dt> | ppo <policy.pt> <dt>
Prints one JSON line: speed, verdict, reasons, the plant's actual timestep, lag, and the driven/held ratings seen."""
import torch  # noqa
import sys, os, json, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import throw as T
from baselines import hr_plant as HP
kind, path, dt = sys.argv[1], sys.argv[2], float(sys.argv[3])
if kind == "construct":
    from baselines.perturb_throw import construct_runner
    import baselines.perturb_throw as PT
    seen = {}
    _orig = PT.perturb
    def spy(S, name): seen["ts"] = S["m"].opt.timestep; seen["rat"] = HP.ratings_report(S); return _orig(S, name)
    PT.perturb = spy
    r = construct_runner(path)(dt, "nominal"); out = dict(speed=r["v"], valid=r["ok"], reasons=r["reasons"], timestep=seen["ts"], ratings=seen["rat"])
else:
    from baselines.train_throw import verify
    import baselines.throw_env as TE
    v = verify(path); k = str(dt) if str(dt) in v else ("0.0005" if dt < 0.00075 else "0.001")
    e = TE.ThrowEnv(dt, fresh=True)
    out = dict(speed=v[k]["rollout_speed"], valid=v[k]["rollout_valid"], reasons=v[k]["rollout_reasons"], env_speed=v[k]["env_speed"], env_valid=v[k]["env_valid"],
               other_dt={kk: (v[kk]["rollout_speed"], v[kk]["rollout_valid"], v[kk]["rollout_reasons"]) for kk in ("0.001", "0.0005")}, timestep=e.m.opt.timestep, ratings=HP.ratings_report(e.S))
out.update(kind=kind, path=path.split("baselines/")[-1], dt=dt, lag=T.LAG_TAU, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
print(json.dumps(out, default=float), flush=True)
