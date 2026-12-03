import sys, json; sys.path.insert(0, "src")
import mujoco
from bodyspec.adapters import spec as S, smoke as SM, mjcf as X
b = S.get("shadow_dexee"); m = mujoco.MjModel.from_xml_path(b.mjcf)
print("kinds", sorted({X.actuator_kind(m, a) for a in range(m.nu)}), "ctl", sorted({X.control_class(m, a) for a in range(m.nu)}))
print("validate", S.validate_ext(b.file_raw) if hasattr(S, "validate_ext") else "n/a")
r = SM.run("shadow_dexee"); print(json.dumps({k: r.get(k) for k in ("compile_ok", "names_missing", "derived_base", "base_matches_spec", "numerics_ok")}))
for e in r["episodes"]: print({k: e.get(k) for k in ("dt", "expect_met", "qvel_inf", "root_disp", "warnings", "unsupported_actuators")})
from bodyspec.adapters import capability as C
rep = C.report("shadow_dexee"); print({k: rep.get(k) for k in ("n_yes",)}, rep["effectors"])
