"""Effect goals, sixteenth set (object-awareness showcase, behaviour #101 approved by Rohit 2026-11-27). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts
from .more6 import _r


class NailDriven(Goal):
    """drive:fastener:impact: a nail on a friction-resisted slide is DRIVEN at least `depth` (m) into its board by BLOWS OF A HELD
    TOOL. All of: final depth >= depth; the nail is touched only by the tool (never by the robot); the tool-nail contacts form
    between 1 and n_max blows (contacts separated by gaps > gap_s; shorter gaps are the same blow) and none lasts longer than press_max_s (a slow press is not a
    blow); the robot holds the tool at the end (robot-tool contact, tool clear of the board and table); the robot touches nothing
    static except its own base support."""
    effect = "drive:fastener:impact"

    def reset(self):
        self.q0 = None; self.strikes = 0; self.longest = 0.0; self.last_c = -1e9; self.t_on = 0.0; self.robot_nail = 0.0; self.bad = set()

    def monitor(self, m, d):
        import mujoco as mj
        P = self.params; j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, P["joint"]); q = float(d.qpos[m.jnt_qposadr[j]]); t = float(d.time)
        if self.q0 is None: self.q0 = q
        self.depth = self.q0 - q
        cn, _ = contacts_between(m, d, self.ctx.object_geoms[P["tool"]], self.ctx.object_geoms[P["obj"]])
        rn, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]])
        if rn > 0: self.robot_nail += float(m.opt.timestep)
        if cn > 0:                                   # one blow = contacts with gaps shorter than gap_s (chatter is the same blow)
            if t - self.last_c > P["gap_s"]: self.strikes += 1; self.t_on = t
            self.last_c = t; self.longest = max(self.longest, t - self.t_on)
        self.bad |= forbidden_contacts(m, d, self.ctx)

    def evaluate(self, m, d, trace):
        P = self.params; why = []
        held, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["tool"]])
        tool_world, _ = contacts_between(m, d, self.ctx.object_geoms[P["tool"]], self.ctx.world_geoms)
        depth = float(getattr(self, "depth", 0.0))
        if depth < P["depth"]: why.append(f"nail driven {depth * 1000:.1f} mm (need >= {P['depth'] * 1000:.1f} mm)")
        if self.robot_nail > 0: why.append(f"the robot touched the nail directly for {self.robot_nail:.3f} s")
        if not 1 <= self.strikes <= P["n_max"]: why.append(f"{self.strikes} tool strikes (need 1..{P['n_max']})")
        if self.longest > P["press_max_s"]: why.append(f"a tool-nail contact lasted {self.longest:.2f} s (> {P['press_max_s']} s: a press, not a blow)")
        if held <= 0: why.append("the tool is not held at the end")
        if tool_world > 0: why.append("the tool rests on the board / table at the end")
        if self.bad: why.append(f"robot geoms hit the static world: {sorted(self.bad)[:4]}")
        return not why, dict(depth_mm=_r(depth * 1000, 2), strikes=int(self.strikes), longest_contact_s=_r(self.longest, 3),
                             robot_nail_s=_r(self.robot_nail, 3), held_end=bool(held > 0)), why
