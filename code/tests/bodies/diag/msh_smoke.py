"""ms_human_700_locomotion engineering smoke (2026-11-23; ungraded): smoke.run (stock v1 hold: muscles unsupported -> zero ctrl),
then holds v3 and vm at T 1 s (both dt) and 5 s (1 ms)."""
import sys, json, time; sys.path.insert(0, "src")
from bodyspec.adapters import spec as S, smoke as SM
b = S.get("ms_human_700_locomotion"); out = []
r = SM.run("ms_human_700_locomotion")
print(json.dumps({k: r.get(k) for k in ("compile_ok", "names_missing", "derived_base", "base_matches_spec", "numerics_ok", "expect_met")}))
for hold, T, dt in [("v1", 1.0, 1e-3), ("v3", 1.0, 1e-3), ("vm", 1.0, 1e-3), ("vm", 1.0, 5e-4), ("vm", 5.0, 1e-3)]:
    e = SM.episode(b, dt, T=T, hold=hold)
    row = dict(hold=hold, T=T, dt=dt, **{k: e.get(k) for k in ("numerics_ok", "warnings", "up", "z_start", "z_end", "root_disp", "qvel_inf",
               "wall_s", "nonfoot_floor_contact")}, n_unsupported=len(e["unsupported_actuators"]))
    print(json.dumps(row)); out.append(row); sys.stdout.flush()
json.dump(out, open(sys.argv[1], "w"), indent=1)
