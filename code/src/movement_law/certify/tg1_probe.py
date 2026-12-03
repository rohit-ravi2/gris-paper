"""TORQUE GATE PROBE (TG-1, 2026-11-23; TORQUE_GATE_PREREG.md). Read-only instrumentation of mujoco.mj_step.

Why: both harnesses clamp actuator force at the rated value and their old checks require util <= 1.0, so a clipped command
reads as exactly 1.0 and the check cannot fail; the overshoot and the time spent at the limit were never recorded.

What it records, at EVERY step of every MjData the process steps (nothing is sub-sampled):
  per actuator a (joint transmission): commanded torque BEFORE any MuJoCo clamp (effective clamp = actuator forcerange, a motor's
  ctrlrange x gain x gear, and the joint's actfrcrange, whichever binds; re-read every step),
      motor  (biastype NONE):   tau_cmd = gear * gain * ctrl_raw            (the ctrlrange clamp IS a torque clamp here)
      servo  (biastype AFFINE): tau_cmd = gear * (gain*ctrl_c + b0 + b1*len + b2*vel)  (ctrl_c = ctrl clamped to ctrlrange:
                                for a position servo that clamp is a position-target limit, not a torque limit)
  and the torque actually applied at the joint, tau_app = qfrc_actuator[dof] (after actuator forcerange AND joint actfrcrange).
  u_cmd = |tau_cmd| / L, u_app = |tau_app| / L, L = the RATED limit: menagerie actuatorfrcrange for G1 joints (the spec the
  overnight campaign used), else the model's own effective clamp (hands: forcerange / jnt_actfrcrange).
  AT LIMIT at a step  <=>  u_app >= 0.999  or  the command was clipped (|tau_cmd| > effective clamp * (1 + 1e-9)).
  Episodes = maximal runs of consecutive at-limit steps: (t_start, n_steps, duration_s, peak u_cmd, upstream_clip flag).
  upstream_clip: at limit with |tau_cmd| == clamp exactly, i.e. the harness clipped in Python before MuJoCo (motor_envelope);
  the overshoot is then unknown, but the time at limit is still exact.
  Self-check: the probe's own clamp of tau_cmd must equal d.actuator_force (rel 1e-6); mismatches are counted per actuator
  (any mismatch on a supported actuator = harness error, TG kill criterion K1). Unsupported dyn/gain/bias types are listed.
  Also: a 10 ms max-pooled trace of u_cmd and u_app for every actuator (float16), and the peak back-EMF brake torque
  (qfrc_applied at the actuated dofs) / L.

Output: one JSON + one NPZ per (process, MjData) in $TG_PROBE_OUT, named <start-ns>_<pid>_<k>, flushed every 20000 steps and
FINAL (amendment 3) when the rollout function returns (inject/sitecustomize.py wraps TG_ROLLOUT, default
engine.object_path:execute, and calls finish()), on SIGTERM (a handler flushes, then re-raises the default SIGTERM so the exit is
unchanged; multiprocessing's Pool.terminate() kills its workers with SIGTERM, which skipped atexit and voided raised01 at
150b335d), at a reset, and at exit. The record's "end" says which. It never writes ctrl, qpos, qvel, the model or any harness file; the step itself is the original mj_step, called first.
Off unless TG_PROBE_OUT is set (inject/sitecustomize.py installs it).

BODY-SPEC MODE (2026-11-23, portability groundwork; off unless TG_BODY_SPEC is set): TG_BODY_SPEC = path of a
spec/bodies/<name>.yaml. Then L = the spec's declared rated torque for an actuator (row `rated_torque.value`, matched by actuator
OR joint name), else the model's own effective clamp, and the class comes from the row's `tg_class` (graded -> "body",
descriptive -> "hand", the judge's existing classes) instead of the "hand"-substring rule. TG_MEN_G1 is ignored in this mode.
TENDON actuators (Panda gripper, Shadow J0 couplings) are supported in both modes: tau_app = |actuator_force| (tendon force
after forcerange), no joint actfrcrange and no brake term; before 2026-11-23 they were listed as unsupported (K1). Models with
only joint actuators (every G1 model) are recorded exactly as before."""
import os, json, time, atexit, signal
import numpy as np

SPEC_FILES = ("g1.xml", "g1_with_hands.xml")
AT_LIMIT_U = 0.999
POOL_S = 0.010
MAX_EPISODES = 5000


def body_spec_rows(path):
    """name -> (rated limit or None, cls) from a body-spec YAML's `actuators:` rows."""
    import yaml
    with open(path) as f: raw = yaml.safe_load(f) or {}
    out = {}
    for a in raw.get("actuators") or []:
        rt = a.get("rated_torque"); L = float(rt["value"]) if isinstance(rt, dict) and "value" in rt else None
        out[a["name"]] = (L, "hand" if a.get("tg_class", "graded") == "descriptive" else "body")
    return out


def spec_limits(men_g1):
    import xml.etree.ElementTree as ET
    out = {}
    for f in SPEC_FILES:
        p = os.path.join(men_g1, f)
        if not os.path.exists(p): continue
        for j in ET.parse(p).iter("joint"):
            r = j.get("actuatorfrcrange")
            if j.get("name") and r: out[j.get("name")] = float(r.split()[1])
    return out


class _Run:
    """State for one MjData."""
    def __init__(self, probe, m, d, k):
        mj = probe.mj; self.k = k; self.m = m; self.t0 = float(d.time); self.n = 0; self.dt = float(m.opt.timestep)
        self.tag = f"{time.time_ns()}_{os.getpid()}_{k}"; self.wall0 = time.time(); self.last_t = float(d.time)
        nu = m.nu; self.names = []; self.cls = []; self.kind = []; self.dof = np.full(nu, -1); self.gear = np.ones(nu); self.jnt = np.full(nu, -1)
        self.ten = np.zeros(nu, bool); rows = probe.body_rows
        L = np.full(nu, np.inf); clamp = np.full(nu, np.inf); self.unsupported = []; sup = []
        for a in range(nu):
            jn = ""
            if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT):
                j = int(m.actuator_trnid[a][0]); jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
                self.jnt[a] = j; self.dof[a] = int(m.jnt_dofadr[j]); self.gear[a] = float(m.actuator_gear[a][0])
                c = np.inf
                if m.actuator_forcelimited[a]: c = min(c, float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) * abs(self.gear[a]))
                if hasattr(m, "jnt_actfrclimited") and m.jnt_actfrclimited[j]: c = min(c, float(max(abs(m.jnt_actfrcrange[j][0]), abs(m.jnt_actfrcrange[j][1]))))
                clamp[a] = c
                L[a] = probe.spec.get(jn, c)
            elif int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_TENDON):       # 2026-11-23: tendon transmission
                t = int(m.actuator_trnid[a][0])
                jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or mj.mj_id2name(m, mj.mjtObj.mjOBJ_TENDON, t) or f"tendon{t}"
                self.ten[a] = True; self.gear[a] = float(m.actuator_gear[a][0])
                c = float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) * abs(self.gear[a]) if m.actuator_forcelimited[a] else np.inf
                clamp[a] = c; L[a] = c
            else:
                self.unsupported.append(f"a{a}: trntype {int(m.actuator_trntype[a])}")
            cls = "hand" if "hand" in jn else "body"
            if rows is not None:                                                   # body-spec mode: limit and class from the spec
                an = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or ""
                row = rows.get(an) or rows.get(jn)
                cls = row[1] if row else "body"
                if row and row[0] is not None: L[a] = row[0]
            self.names.append(jn); self.cls.append(cls)
            bt = int(m.actuator_biastype[a]); gt = int(m.actuator_gaintype[a]); dy = int(m.actuator_dyntype[a])
            bad = dy != 0 or gt != 0 or bt not in (0, 1)
            if bad: self.unsupported.append(f"{jn or a}: dyn {dy} gain {gt} bias {bt}")
            sup.append(bool((self.dof[a] >= 0 or self.ten[a]) and not bad))
            self.kind.append("motor" if bt == 0 else "servo")
        self.L = L; self.clamp = clamp; self.ok_a = np.array(sup)
        if rows is None:
            self.has_spec = np.array([n in probe.spec for n in self.names]); self.spec_L = np.array([probe.spec.get(n, np.inf) for n in self.names])
        else:                                                                       # spec-declared limits are fixed; others follow the clamp
            dec = {a for a in range(nu) if (rows.get(mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "") or rows.get(self.names[a]) or (None,))[0] is not None}
            self.has_spec = np.array([a in dec for a in range(nu)]); self.spec_L = np.where(self.has_spec, L, np.inf)
        self.max_clamp_change = 0.0
        self.motor = np.array([k == "motor" for k in self.kind])
        self.peak_cmd = np.zeros(nu); self.peak_app = np.zeros(nu); self.peak_brake = np.zeros(nu)
        self.n_at = np.zeros(nu, int); self.n_clip = np.zeros(nu, int); self.n_mis = np.zeros(nu, int)
        self.cur = [None] * nu; self.eps = [[] for _ in range(nu)]; self.n_eps = np.zeros(nu, int)
        self.pool_n = max(1, int(round(POOL_S / self.dt))); self.pc = np.zeros(nu); self.pa = np.zeros(nu); self.tr_cmd = []; self.tr_app = []

    def step(self, mj, m, d):
        a_ok = self.ok_a; nu = m.nu
        # the harness may change limits in place (servo setup, capacity scaling): the effective clamp is re-read every step
        fr = np.max(np.abs(m.actuator_forcerange[:nu]), axis=1) * np.abs(self.gear)
        clamp = np.where(m.actuator_forcelimited[:nu].astype(bool), fr, np.inf)
        cr = np.max(np.abs(m.actuator_ctrlrange[:nu]), axis=1) * np.abs(m.actuator_gainprm[:nu, 0] * self.gear)
        clamp = np.where(self.motor & m.actuator_ctrllimited[:nu].astype(bool), np.minimum(clamp, cr), clamp)   # a motor's ctrlrange is a torque clamp
        if hasattr(m, "jnt_actfrclimited"):
            jj = np.where(self.jnt >= 0, self.jnt, 0); jl = m.jnt_actfrclimited[jj].astype(bool) & (self.jnt >= 0)
            clamp = np.where(jl, np.minimum(clamp, np.max(np.abs(m.jnt_actfrcrange[jj]), axis=1)), clamp)
        fin = np.isfinite(clamp) & np.isfinite(self.clamp)
        if fin.any(): self.max_clamp_change = max(self.max_clamp_change, float(np.max(np.abs(clamp[fin] - self.clamp[fin]))))
        self.clamp = clamp; self.L = np.where(self.has_spec, self.spec_L, clamp)
        ctrl = np.array(d.ctrl[:nu], float)
        ctrl_c = np.where(m.actuator_ctrllimited[:nu].astype(bool), np.clip(ctrl, m.actuator_ctrlrange[:nu, 0], m.actuator_ctrlrange[:nu, 1]), ctrl)
        g = m.actuator_gainprm[:nu, 0]; b = m.actuator_biasprm[:nu, :3]
        f_c = g * ctrl_c + b[:, 0] + b[:, 1] * d.actuator_length[:nu] + b[:, 2] * d.actuator_velocity[:nu]
        f_raw = np.where(self.motor, g * ctrl, f_c)                       # motors: the ctrlrange clamp counts as a torque clip
        fl = m.actuator_forcelimited[:nu].astype(bool)
        f_pred = np.where(fl, np.clip(f_c, m.actuator_forcerange[:nu, 0], m.actuator_forcerange[:nu, 1]), f_c)
        mis = np.abs(f_pred - d.actuator_force[:nu]) > 1e-6 * np.maximum(1.0, np.abs(d.actuator_force[:nu]))
        self.n_mis += (mis & a_ok)
        tau_cmd = np.abs(f_raw * self.gear)
        dofs = np.where(self.dof >= 0, self.dof, 0)
        tau_app = np.where(self.dof >= 0, np.abs(d.qfrc_actuator[dofs]), np.where(self.ten, np.abs(d.actuator_force[:nu] * self.gear), 0.0))
        brake = np.where(self.dof >= 0, np.abs(d.qfrc_applied[dofs]), 0.0)
        u_cmd = tau_cmd / self.L; u_app = tau_app / self.L
        clip = tau_cmd > self.clamp * (1 + 1e-9)
        at = (u_app >= AT_LIMIT_U) | clip
        upstream = at & ~clip & (np.abs(tau_cmd - np.minimum(self.clamp, self.L)) <= 1e-9 * np.maximum(1.0, tau_cmd))
        self.peak_cmd = np.maximum(self.peak_cmd, u_cmd); self.peak_app = np.maximum(self.peak_app, u_app)
        self.peak_brake = np.maximum(self.peak_brake, brake / self.L)
        self.n_at += at; self.n_clip += clip
        t = float(d.time) - self.dt                                          # the step's state time (before integration)
        for a in np.flatnonzero(at | np.array([c is not None for c in self.cur])):
            c = self.cur[a]
            if at[a]:
                if c is None: self.cur[a] = [t, 1, float(u_cmd[a]), bool(upstream[a])]
                else: c[1] += 1; c[2] = max(c[2], float(u_cmd[a])); c[3] = c[3] or bool(upstream[a])
            elif c is not None: self._close(a)
        self.pc = np.maximum(self.pc, u_cmd); self.pa = np.maximum(self.pa, u_app); self.n += 1
        if self.n % self.pool_n == 0:
            self.tr_cmd.append(self.pc.astype(np.float16)); self.tr_app.append(self.pa.astype(np.float16)); self.pc[:] = 0; self.pa[:] = 0

    def _close(self, a):
        t0, n, pk, up = self.cur[a]; self.cur[a] = None; self.n_eps[a] += 1
        if len(self.eps[a]) < MAX_EPISODES: self.eps[a].append([round(t0, 6), int(n), round(n * self.dt, 6), round(pk, 4), up])

    def record(self, final=False):
        end = getattr(self, "end", None)
        cur = [list(c) if c is not None else None for c in self.cur]          # open episodes are reported, not closed
        acts = []
        for a in range(len(self.names)):
            if self.dof[a] < 0 and not self.ten[a]: continue
            e = list(self.eps[a]) + ([[round(cur[a][0], 6), cur[a][1], round(cur[a][1] * self.dt, 6), round(cur[a][2], 4), cur[a][3]]] if cur[a] else [])
            acts.append(dict(a=a, joint=self.names[a], cls=self.cls[a], kind=self.kind[a], L=float(self.L[a]), clamp=float(self.clamp[a]),
                             spec_limit=bool(self.has_spec[a]), peak_u_cmd=round(float(self.peak_cmd[a]), 4), peak_u_app=round(float(self.peak_app[a]), 4),
                             peak_brake_u=round(float(self.peak_brake[a]), 4), steps_at_limit=int(self.n_at[a]), steps_clipped=int(self.n_clip[a]),
                             n_episodes=int(self.n_eps[a]) + (1 if cur[a] else 0), longest_s=round(max([x[2] for x in e], default=0.0), 6),
                             episodes=e, mismatch_steps=int(self.n_mis[a])))
        return dict(tag=self.tag, pid=os.getpid(), k=self.k, dt=self.dt, t0=self.t0, steps=self.n, sim_s=round(self.n * self.dt, 6),
                    wall_s=round(time.time() - self.wall0, 2), final=final, end=end if final else None, callers=getattr(self, "callers", []), max_clamp_change=round(self.max_clamp_change, 6), unsupported=self.unsupported, nu=int(self.m.nu),
                    env={k: os.environ.get(k) for k in ("PLACE", "PINCH_SIDE", "PINCH_STACK_DECOR", "TG_RUN_LABEL", "TG_BODY_SPEC") if os.environ.get(k) is not None},
                    actuators=acts)

    def flush(self, out, final=False):
        r = self.record(final); p = os.path.join(out, self.tag)
        with open(p + ".json.tmp", "w") as f: json.dump(r, f)
        os.replace(p + ".json.tmp", p + ".json")
        if self.tr_cmd:
            np.savez_compressed(p + ".npz.tmp.npz", u_cmd=np.array(self.tr_cmd), u_app=np.array(self.tr_app), pool_s=POOL_S, joints=np.array(self.names))
            os.replace(p + ".npz.tmp.npz", p + ".npz")


class Probe:
    def __init__(self, mj, out, men_g1, body_spec=None):
        self.mj = mj; self.out = out; os.makedirs(out, exist_ok=True)
        bs = body_spec if body_spec is not None else os.environ.get("TG_BODY_SPEC", "")
        self.body_rows = body_spec_rows(bs) if bs else None                        # None = legacy (G1 spec files / clamp)
        self.spec = {} if self.body_rows is not None else (spec_limits(men_g1) if men_g1 else {})
        self.runs = {}; self.k = 0; self.orig = mj.mj_step; mj.mj_step = self.step; atexit.register(self.close)
        self._sigterm()

    def _sigterm(self):
        """Backup for a worker killed by SIGTERM (Pool.terminate): flush every record final, then die of SIGTERM as before."""
        import threading
        if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL: return
        def h(signum, frame):
            self.close("sigterm")
            signal.signal(signal.SIGTERM, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGTERM)
        signal.signal(signal.SIGTERM, h)

    def finish(self, k_from, end="return"):
        """The rollout function returned (or raised): every MjData first stepped during it is complete; write it final now."""
        for r in list(self.runs.values()):
            if r.k > k_from:
                r.end = end
                try: r.flush(self.out, final=True)
                except Exception: pass

    def step(self, m, d, *args, **kw):
        self.orig(m, d, *args, **kw)
        key = id(d); r = self.runs.get(key)
        if r is None or r.m is not m or float(d.time) <= r.last_t:          # a new MjData, a new model, or time went back (reset)
            if r is not None: r.end = "reset"; r.flush(self.out, final=True)
            self.k += 1; r = self.runs[key] = _Run(self, m, d, self.k); r.t0 = float(d.time) - r.dt; r.callers = _callers()
        r.last_t = float(d.time)
        r.step(self.mj, m, d)
        if r.n % 20000 == 0: r.flush(self.out)

    def close(self, end="exit"):
        for r in list(self.runs.values()):
            try:
                if getattr(r, "end", None) is None: r.end = end
                r.flush(self.out, final=True)
            except Exception: pass


def _callers(n=12):
    """file:function of the frames that started this MjData's first step (attribution: the judge grades the records whose callers
    include the harness's rollout function, e.g. object_path.py:execute, and reports the rest, settles included, as auxiliary)."""
    import sys
    f = sys._getframe(2); out = []
    while f is not None and len(out) < n:
        out.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"); f = f.f_back
    return out


PROBE = None


def install():
    global PROBE
    out = os.environ.get("TG_PROBE_OUT")
    if not out or PROBE is not None: return PROBE
    import mujoco
    PROBE = Probe(mujoco, out, os.environ.get("TG_MEN_G1", ""))
    return PROBE
