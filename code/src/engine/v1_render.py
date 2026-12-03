"""v1 TRUTHFUL RENDER: replay the recorded qpos of every step of a run on the exact compiled model that step simulated
(.mjb saved beside each trace), at real time, one segment per step, concatenated. Every abstraction is labelled on screen:
  - each executor builds its own scene; the world carried between steps is the MEASURED final world of the previous step
  - "RE-STAND": the table and objects are shifted with the robot standing still (a labelled stand-in for walking), when used
  - the sim timestep, and that the pass/fail shown is the predicate check on the final simulated world
usage: python -m engine.v1_render <record_prefix> <out.mp4> [result.json]"""
import sys, os, glob, json, subprocess, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

def _tmpdir():
    """Render scratch on disk (results/release_v1/_tmp): /tmp is tmpfs on rohit-pc and counts against the job's memory cap."""
    from movement_law.paths import RESULTS
    d = RESULTS / "release_v1" / "_tmp"; d.mkdir(parents=True, exist_ok=True); return str(d)


os.environ.setdefault("TMPDIR", _tmpdir())      # render_any's frame directory (hundreds of MB of PNGs) also goes to disk


STEP_LABEL = {"place": "pick and place (pinch, contact-gated set-down)", "catch": "catch a toss", "wrap": "wrap grasp: lift and hold a tool",
              "throw": "throw at a floor target", "relay": "relay: set down part-way (planner split)"}


def render_run(prefix, out, result=None):
    from engine import render_any as RA
    segs = sorted(glob.glob(f"{prefix}_s*.npz"), key=lambda f: int(f.rsplit("_s", 1)[1][:-4]))
    if not segs: raise FileNotFoundError(f"no recorded steps {prefix}_s*.npz")
    steps = (result or {}).get("steps", []); plan = (result or {}).get("plan", []); dt_sim = (result or {}).get("dt")
    tmp = tempfile.mkdtemp(prefix="v1render_", dir=_tmpdir()); parts = []
    for f in segs:
        si = int(f.rsplit("_s", 1)[1][:-4]); z = np.load(f, allow_pickle=True); mjb = f[:-4] + ".mjb"
        st = steps[si - 1] if si - 1 < len(steps) else {}
        det = st.get("detail") or {}
        # the executor of THIS step: place steps carry stance_dy at the top level of their record; relay steps inserted by the planner
        # shift the indices, so the compiled plan is only the fallback
        ex = "place" if "stance_dy" in st else (plan[si - 1][0] if si - 1 < len(plan) else "?")
        if ex == "place" and st.get("pred") and st["pred"][0] == "relay": ex = "relay"
        from engine import task_ir as TI
        wk_ = st.get("walk") if st.get("walk") is not None else det.get("walk")
        walked = wk_ is not None and not wk_.get("skipped")
        dy_ = st.get("stance_dy", det.get("stance_dy"))
        restand = (not walked) and ((ex in ("place", "relay") and dy_ not in (None, 0, 0.0)) or (ex == "wrap" and TI.WRAP_DY != 0))
        ok = st.get("ok"); verdict = "" if ok is None else ("PASS" if ok else "FAIL: " + ", ".join(map(str, st.get("reasons", [])[:2])))
        title = f"step {si}: {STEP_LABEL.get(ex, ex)}   {verdict}"
        if ok and st.get("gate_reasons"):    # judged by the goal predicate (in the bin) after the set-down gate failed: say so in the title
            title = f"step {si}: place in bin   PASS by goal (gate: " + ", ".join(map(str, st["gate_reasons"][:2])).replace("place_err>=2cm", ">=2cm off spot") + ")"
        sub = f"MuJoCo, sim dt {dt_sim or '?'} s, real time | own scene per step, world carried = measured" + (f" | RE-STAND: table shifted {dy_:+.3f} m, not walked" if restand and isinstance(dy_, (int, float)) else (" | RE-STAND: table shifted, not walked" if restand else "")) + (" | WALKED to stance" if walked else "")
        Q = z["qpos"]; dtf = float(z["dt"])
        if len(Q) > 2: parts.append(RA.render(mjb, Q, dtf, f"{tmp}/p{si:02d}.mp4", title=title, sub=sub, sheet=False))
        bt = z["ball_traj"] if "ball_traj" in z.files else None
        if ex == "throw" and bt is not None and getattr(bt, "ndim", 0) == 2 and len(bt) > 2 and len(Q) > 2:
            # the ball's flight to landing as SIMULATED by the judge (throw_release: a ball twin stepped at the same dt from the release
            # state, positions every 10 steps). The robot is held at its last recorded pose during this segment; labelled as such.
            import mujoco
            mm = mujoco.MjModel.from_binary_path(mjb); fj = [j for j in range(mm.njnt) if mm.jnt_type[j] == 0]
            named = [j for j in fj if "ball" in (mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j) or "")]
            ja = (named or fj[-1:])[0]; qa = int(mm.jnt_qposadr[ja]); Qx = np.repeat(Q[-1:], len(bt), axis=0); Qx[:, qa:qa + 3] = bt
            p0 = np.array(Q[-1, :2], float); p1 = np.array(bt[-1, :2], float); dv = p1 - p0; span = float(np.linalg.norm(dv))
            mid = [*(0.5*(p0 + p1)), 0.9]; az = float(np.degrees(np.arctan2(dv[1], dv[0]))) + 90.0      # side-on view of the whole flight
            parts.append(RA.render(mjb, Qx, 10*dtf, f"{tmp}/p{si:02d}f.mp4", title=f"step {si}: ball flight to landing   {verdict}",
                                   sub=f"ball flight as simulated by the judge (ball twin, sim dt {dtf} s), real time | robot held at its last recorded pose",
                                   sheet=False, camera="fixed", lookat=mid, azimuth=az, distance=0.9*span + 2.0, elevation=-10))
    lst = f"{tmp}/list.txt"; open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    shutil.rmtree(tmp); return out


if __name__ == "__main__":
    a = sys.argv; res = json.load(open(a[3])) if len(a) > 3 else None
    if res and "runs" in res: res = res["runs"][0]
    print("RENDERED", render_run(a[1], a[2], res))


class Capture:
    """Universal recorder for executors without their own record hook (body tasks): wraps mujoco.mj_step for the duration of a run and
    keeps qpos at 30 fps of SIMULATED time for each model that is stepped. Nothing is re-simulated; the render replays these states.
    The trace kept for the render is the model stepped the longest (the task's main rollout)."""
    def __init__(self, fps=30):
        self.fps = fps; self.tr = {}
    def __enter__(self):
        import mujoco
        self._mj = mujoco; self._orig = mujoco.mj_step; cap = self
        def step(m, d, *a, **k):
            r = cap._orig(m, d, *a, **k); key = (id(m), id(d)); e = cap.tr.get(key)
            if e is None: e = cap.tr[key] = dict(m=m, d=d, n=0, q=[], seq=len(cap.tr), every=max(1, int(round(1.0/cap.fps/float(m.opt.timestep)))), dt=float(m.opt.timestep))
            if e["n"] % e["every"] == 0: e["q"].append(d.qpos.copy())
            e["n"] += 1; return r
        mujoco.mj_step = step; return self
    def __exit__(self, *exc):
        self._mj.mj_step = self._orig; return False
    def main(self):
        if not self.tr: return None
        # the task's rollout = the LAST simulation state (MjData) created that ran at least 1 s of simulated time: settles, reach-time
        # identification and plant warm-ups create their own MjData earlier (a fall clip first came out 199 s long from one of those)
        long = [e for e in self.tr.values() if e["n"]*e["dt"] >= 1.0] or list(self.tr.values())
        e = max(long, key=lambda e: e["seq"]); return e["m"], np.asarray(e["q"]), e["dt"]*e["every"]


def render_body(cap, out, title, sub):
    import mujoco
    from engine import render_any as RA
    got = cap.main()
    if got is None: raise RuntimeError("no simulation was stepped")
    m, Q, dtf = got; tmp = tempfile.mkdtemp(prefix="v1body_", dir=_tmpdir()); mjb = f"{tmp}/m.mjb"; mujoco.mj_saveModel(m, mjb, None)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez_compressed(os.path.splitext(out)[0] + "_qpos.npz", qpos=Q, dt=dtf)
        return RA.render(mjb, Q, dtf, out, title=title, sub=sub, sheet=False)
    finally: shutil.rmtree(tmp, ignore_errors=True)
