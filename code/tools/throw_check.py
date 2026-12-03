"""Release diagnostics for throw_object (engineering diagnostics; not evidence). MIT licence.

  python tools/throw_check.py BODY [--instance N] [--perturbation P] [--param k=v ...]
Reports the object's state at release (last step with any robot-object contact): position relative to the shoulder (first
chain joint's body), velocity, angular velocity and its spin about the throw's lateral axis (s = w . (z x u): > 0 topspin /
forward spin, < 0 backspin), the drag-free ballistic range from the release state vs the first floor touchdown, and the final
rest distance. Prints one JSON line."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))


def main():
    import mujoco as mj
    import movement_law.skills.library14 as L
    from movement_law.runner import run_episode
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("--instance", type=int, default=None); ap.add_argument("--perturbation", default="nominal")
    ap.add_argument("--param", action="append", default=[]); a = ap.parse_args()
    P = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.param)}
    st = dict(last=None, touch=None, rel_cmd=None, info=None)
    orig = L.FeedbackReleaseRunner.__call__
    def call(self, m, d):
        orig(self, m, d)
        c = mj.mj_name2id(m, 1, "cube"); rb = set(range(1, m.nbody)) - {c}
        robot = {b for b in rb if int(m.body_rootid[b]) != b or m.body_jntnum[b] == 0} if st["info"] is None else st["info"]["robot"]
        if st["info"] is None:
            j0 = self.mp.joints[0]; st["info"] = dict(robot=robot, u=self.u, o=self.o, sh=np.array(d.xpos[int(m.jnt_bodyid[j0])]))
        touch = False; floor = False
        for i in range(d.ncon):
            ct = d.contact[i]; b1, b2 = int(m.geom_bodyid[ct.geom1]), int(m.geom_bodyid[ct.geom2])
            if c in (b1, b2):
                o = b2 if b1 == c else b1
                if o == 0: floor = True
                elif int(m.body_rootid[o]) != c: touch = True
        v6 = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, c, v6, 0)
        s = dict(t=float(d.time), x=np.array(d.xpos[c]), v=v6[3:].copy(), w=v6[:3].copy())
        if touch: st["touch"] = s
        if self.t_rel is not None and st["rel_cmd"] is None: st["rel_cmd"] = float(d.time)
        if floor and st["touch"] is not None and st.get("land") is None and d.time > (st["rel_cmd"] or 1e9): st["land"] = s
        st["last"] = s
        qd = np.array([abs(float(d.qvel[m.jnt_dofadr[j]])) for j in self.mp.joints]); st["qd"] = np.maximum(st.get("qd", 0 * qd), qd)
        tq = np.array([abs(float(d.qfrc_actuator[m.jnt_dofadr[j]])) for j in self.mp.joints]); st["tq"] = np.maximum(st.get("tq", 0 * tq), tq)
        if st.get("jn") is None: st["jn"] = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) for j in self.mp.joints]; st["eb"] = self.mp.eb
        hv = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.mp.eb, hv, 0); st["hand_v"] = max(st.get("hand_v", 0.0), float(np.linalg.norm(hv[3:])))
    L.FeedbackReleaseRunner.__call__ = call
    r = run_episode(a.body, "throw_object", P or None, seed=a.instance or 0, perturbation=a.perturbation, instance=a.instance)
    I = st["info"]; u = np.array([*I["u"], 0.0]); lat = np.cross([0, 0, 1.0], u); R = st["touch"]; g = 9.81
    x, v = R["x"], R["v"]; zl = float(r["episode_info"].get("half", 0.018)) if False else 0.018
    tf = (v[2] + np.sqrt(max(v[2] ** 2 + 2 * g * max(x[2] - zl, 0), 0))) / g; xb = x[:2] + v[:2] * tf
    land = st.get("land"); o = I["o"]
    out = dict(body=a.body, ok=bool(r["ok"]), reasons=r["reasons"][:1], release_cmd_t=st["rel_cmd"], release_t=round(R["t"], 3),
               release_ahead_of_shoulder_m=round(float((x - I["sh"])[:2] @ u[:2]), 3), release_height_above_shoulder_m=round(float(x[2] - I["sh"][2]), 3),
               release_speed=round(float(np.linalg.norm(v)), 3), launch_angle_deg=round(float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2])))), 1),
               spin_lateral_rad_s=round(float(R["w"] @ lat), 2), spin_kind="topspin" if R["w"] @ lat > 0.5 else ("backspin" if R["w"] @ lat < -0.5 else "neutral"),
               omega=np.round(R["w"], 2).tolist(), ballistic_range_m=round(float((xb - o) @ u[:2]), 3),
               touchdown_range_m=round(float((land["x"][:2] - o) @ u[:2]), 3) if land else None,
               rest_range_m=round(float((st["last"]["x"][:2] - o) @ u[:2]), 3), metrics=r["metrics"])
    from movement_law.realism.specs import joint_speed_limits, joint_torque_limits, SPECS
    vl, tl = joint_speed_limits(a.body, st["jn"]), joint_torque_limits(a.body, st["jn"])
    out["style"] = r["episode_info"].get("style"); out["peak_hand_speed"] = round(st["hand_v"], 2)
    out["peak_joint_speed"] = {n: round(float(v), 2) for n, v in zip(st["jn"], st["qd"])}
    out["over_speed_spec"] = {n: f"{v:.2f} > {lim:.2f}" for n, v, lim in zip(st["jn"], st["qd"], vl) if lim is not None and v > lim * 1.02}
    out["over_torque_spec"] = {n: f"{v:.1f} > {lim:.1f}" for n, v, lim in zip(st["jn"], st["tq"], tl) if lim is not None and v > lim * 1.02}
    out["spec_source"] = SPECS.get(a.body, {}).get("source", "no real-robot spec (toy body)")
    print(json.dumps(out))


if __name__ == "__main__": main()
