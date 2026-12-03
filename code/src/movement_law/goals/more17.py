"""Effect goals, seventeenth set (object-awareness: shovel dig). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts
from .more6 import _r


class MaterialTransferred(Goal):
    """transfer:granular:dig: at least `k_min` grains (free bodies named grain0..grainN-1) end inside a receiving tray (centre xy
    inside the tray's inner rectangle `tray_c` / `tray_half` / `tray_yaw`, below its rim `tray_rim_z`) after starting in a walled
    bin. All of: >= k_min grains in the tray; the robot never touches a grain (material moves only on the tool); the robot holds
    the tool at the end and the tool touches no static geometry then; the robot touches nothing static except its base support."""
    effect = "transfer:granular:dig"

    def reset(self):
        self.robot_grain = 0.0; self.bad = set(); self.gg = None

    def monitor(self, m, d):
        P = self.params
        if self.gg is None: self.gg = set().union(*[self.ctx.object_geoms[f"grain{i}"] for i in range(P["n_grains"])])
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.gg)
        if f > 0: self.robot_grain += float(m.opt.timestep)
        self.bad |= forbidden_contacts(m, d, self.ctx)

    def in_tray(self, m, d):
        import mujoco as mj
        P = self.params; c = np.asarray(P["tray_c"], float); hx, hy = P["tray_half"]; y = P["tray_yaw"]; R = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])
        n = 0
        for i in range(P["n_grains"]):
            p = d.xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"grain{i}")]; q = R @ (p[:2] - c)
            if abs(q[0]) <= hx and abs(q[1]) <= hy and p[2] <= P["tray_rim_z"]: n += 1
        return n

    def evaluate(self, m, d, trace):
        P = self.params; why = []
        n = self.in_tray(m, d)
        held, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["tool"]])
        tool_world, _ = contacts_between(m, d, self.ctx.object_geoms[P["tool"]], self.ctx.world_geoms)
        if n < P["k_min"]: why.append(f"{n} grains in the tray (need >= {P['k_min']})")
        if self.robot_grain > 0: why.append(f"the robot touched the material directly for {self.robot_grain:.3f} s")
        if held <= 0: why.append("the tool is not held at the end")
        if tool_world > 0: why.append("the tool rests on static geometry at the end")
        if self.bad: why.append(f"robot geoms hit the static world: {sorted(self.bad)[:4]}")
        return not why, dict(grains_in_tray=int(n), robot_grain_s=_r(self.robot_grain, 3), held_end=bool(held > 0)), why
