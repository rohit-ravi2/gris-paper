"""HoldV2 diagnosis probe (engineering, not graded): ToddlerBot warnings; Berkeley servo setpoint clipping."""
import sys, os, json, numpy as np, mujoco
sys.path.insert(0, "src")
from bodyspec.adapters import spec as S, smoke as SM, control as C, mjcf as X
r = SM.episode(S.get("toddlerbot_2xc"), 0.0005, T=5.0, hold="v2")
print("toddler", {k: r[k] for k in ("numerics_ok", "finite", "warnings", "up", "z_end", "nonfoot_floor_contact", "expect_met")})
b = S.get("berkeley_humanoid"); m = mujoco.MjModel.from_xml_path(b.mjcf); d = mujoco.MjData(m)
if b.keyframe: mujoco.mj_resetDataKeyframe(m, d, int(b.keyframe[1:]) if b.keyframe.startswith("#") else X.nid(m, "KEY", b.keyframe))
mujoco.mj_forward(m, d)
if not b.keyframe: SM.place_on_floor(m, d, X.nid(m, "BODY", b.root_body), set(X.subtree(m, X.nid(m, "BODY", b.root_body))), SM._floor(m, b)); mujoco.mj_forward(m, d)
for _ in range(50): mujoco.mj_step(m, d)
feet = [(X.nid(m, "BODY", fb), -1) for fb in b.foot_bodies]
H = C.HoldV2(m, d, b.root_body, feet=feet); F = H.static(m, d); u = H(m, d)
rows = []
for a in H.servo if hasattr(H, "servo") else H.acts:
    pass
for a in H.acts:
    g = float(m.actuator_gainprm[a][0]); lo, hi = m.actuator_ctrlrange[a]; want = (F[a] - m.actuator_biasprm[a][0] - m.actuator_biasprm[a][1]*H.L0[a])/g
    rows.append((X.nm(m, "ACTUATOR", a), round(g, 2), round(F[a], 2), round(float(m.actuator_forcerange[a][1]), 1), round(want, 3), [round(lo, 2), round(hi, 2)], bool(want < lo or want > hi)))
print("berkeley static residual", H.last_residual); [print(r) for r in rows]
