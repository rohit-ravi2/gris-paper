"""FLUIDITY (2026-11-13, Rohit: "jerky, not fluid; find the deeper physics principle"). Diagnosis of the screen's vertical jump:
elbows at 34 rad/s, waist pitch 32 rad/s, waist and ankle accelerations near 5,000 rad/s^2 (the search drives every joint to its speed
limit, because nothing in the objective charges it). The principle tested here, from the motor's own physics: every joint pays the
motor's copper loss for its torque (Joule heat ~ (tau/tau_rated)^2) and for its speed beyond what the effect needs (mechanical power
it then has to brake); a movement that achieves the effect at least electrical cost is smooth as a consequence. Same task (JumpTask,
ascent prior, the landing controller), same budget (2,400 evaluations); arms differ only in the cost.
usage: fluid.py jump <arm> <seed> [iters] [workers]   arms: speed | joule | joule_brake | contact | contact_joule"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "unified", "cycle3", "fluid"); os.makedirs(OUT, exist_ok=True)
DEMAND = dict(land=True, prior="ascent")
LAM = dict(speed=(0.0, 0.0), joule=(0.15, 0.0), joule_brake=(0.15, 0.05), contact=(0.0, 0.0), contact_joule=(0.15, 0.0), dissipation=(0.0, 0.0), contact_gate=(0.0, 0.0))
LAM_C = dict(contact=0.5, contact_joule=0.5)
LAM_D = dict(dissipation=0.15)      # Helmholtz-Rayleigh: weight on the energy the contacts dissipate (J), the analogue of minimum dissipation in Stokes flow       # weight on the support force's total variation beyond one takeoff and one landing (in body weights)   # weights on the Joule integral and on the braking work (both normalised)

_T = {}
def _task():
    if "t" not in _T:
        from tasks.jump import JumpTask
        _T["t"] = JumpTask("G1")
    return _T["t"]


def evaluate(z, dt=1e-3, record=False):
    T = _task(); S = T.plant(DEMAND, dt=dt); p = T.unpack(S, DEMAND, np.asarray(z)); fn = T.controller(S, DEMAND, p)
    import mujoco
    J = S["jarr"]; tau_r = np.asarray(J["tau"], float); om_r = np.asarray(J["om"], float); log = dict(E=0.0, B=0.0, n=0, wmax=np.zeros(len(tau_r)), acc=[], qv=None, F=[], ch=0, on=None, D=0.0, W=[])
    fl = S["floor"]; Mg = float(S["M"])*9.81
    # measurements on EVERY physics step (a hook on mj_step: the tracker's ctrl_fn is only called during the push, the landing controller
    # runs after it, and the first version of these measures stopped at takeoff)
    import branch_i as BI_; _step0 = BI_.mujoco.mj_step
    def _step(m_, d_):
        _step0(m_, d_)
        if m_ is S["m"]: wrap(None, d_, S, measure_only=True)
    def wrap(t, d, S_, measure_only=False):
        f = d.actuator_force[J["aid"]]; w = d.qvel[J["dof"]]; dt_ = S_["m"].opt.timestep
        if not measure_only: return fn(t, d, S_) if fn is not None else 0.0
        log["E"] += float(np.sum((f/tau_r)**2))*dt_; pw = f*w; log["B"] += float(np.sum(np.where(pw < 0, -pw, 0.0)))*dt_
        log["wmax"] = np.maximum(log["wmax"], np.abs(w)/om_r)
        if log["qv"] is not None: log["acc"].append(float(np.max(np.abs(w - log["qv"]))/dt_))
        log["qv"] = w.copy(); log["n"] += 1; log["W"].append(w.copy())
        fz = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            if fl in (c.geom1, c.geom2): f6 = np.zeros(6); mujoco.mj_contactForce(S_["m"], d, ci, f6); fz += f6[0]
        log["F"].append(fz/Mg); on = fz > 0.02*Mg
        pc = float(np.dot(d.qfrc_constraint, d.qvel)); log["D"] += max(0.0, -pc)*dt_        # power the contacts and limits take out of the body
        if log["on"] is not None and on != log["on"]: log["ch"] += 1
        log["on"] = on
        return None
    BI_.mujoco.mj_step = _step
    try: rec = T.rollout(S, DEMAND, p, ctrl_fn=wrap, record=record)
    finally: BI_.mujoco.mj_step = _step0
    acc = np.asarray(log["acc"]) if log["acc"] else np.zeros(1)
    F = np.asarray(log["F"]) if log["F"] else np.zeros(2); tv = float(np.sum(np.abs(np.diff(F))))
    off = np.where(F < 0.02)[0]; i_off = int(off[0]) if len(off) else len(F) - 1; i_on = int(off[-1]) + 1 if len(off) else len(F) - 1
    tv_push = float(np.sum(np.abs(np.diff(F[:i_off + 1])))); tv_land = float(np.sum(np.abs(np.diff(F[i_on:])))) if i_on < len(F) - 1 else 0.0
    peak_push = float(F[:i_off + 1].max()) if i_off > 0 else 0.0; peak_land = float(F[i_on:].max()) if i_on < len(F) else 0.0
    # quiet standing after the landing has settled (from 0.5 s after touchdown): support-force swing per second and its dominant frequency
    q0_ = min(len(F) - 2, i_on + 500); Fq = F[q0_:]; tv_quiet_ps = float(np.sum(np.abs(np.diff(Fq))))/max(len(Fq)*1e-3, 1e-3)
    f_dom = 0.0
    if len(Fq) > 64:
        sp = np.abs(np.fft.rfft(Fq - Fq.mean())); fr = np.fft.rfftfreq(len(Fq), 1e-3); f_dom = float(fr[1 + int(np.argmax(sp[1:]))])
    Wv = np.asarray(log["W"]); hf_ratio = None
    if len(Wv) > 64:
        A_ = np.diff(Wv, axis=0)/1e-3; sp_ = np.abs(np.fft.rfft(A_ - A_.mean(0), axis=0))**2; fr_ = np.fft.rfftfreq(len(A_), 1e-3)
        hf_ratio = float(np.sqrt(sp_[fr_ > 8].sum())/max(np.sqrt(sp_[(fr_ > 0) & (fr_ <= 8)].sum()), 1e-9))     # joint-accel RMS above 8 Hz / below 8 Hz, all driven joints
    rec["fluid"] = dict(hf_ratio=hf_ratio, tv_quiet_per_s=tv_quiet_ps, f_quiet_hz=f_dom, quiet_s=len(Fq)*1e-3, tv_push=tv_push, tv_land=tv_land, peak_push_bw=peak_push, peak_land_bw=peak_land, t_off=i_off*1e-3, t_on=i_on*1e-3, dissipated_J=log["D"], support_tv=tv, contact_changes=int(log["ch"]), joule=log["E"], brake_J=log["B"], wmax_frac=float(np.max(log["wmax"])), wmax_mean=float(np.mean(log["wmax"])), acc_p99=float(np.percentile(acc, 99)), acc_max=float(acc.max()))
    return rec


def score(rec, arm):
    lj, lb = LAM[arm]; f = rec["fluid"]
    if rec["violation"] > 0 or not rec["valid"]: return 100.0 + max(rec["violation"], 1e-3) - 0.01*rec["value"]
    # contact arms: the support force should rise and fall once each way (one takeoff, one landing: total variation ~ 2 x the peak); chatter is charged
    if arm == "contact_gate":      # smoothness as a GATE, not a weight: the jump must leave and land in one clean transition each (<= 4 foot contact
        # changes for two feet, support-force swing <= 10 body weights); inside the gate the objective is the effect alone
        if rec["violation"] > 0 or not rec["valid"]: return 100.0 + max(rec["violation"], 1e-3) - 0.01*rec["value"]
        over = max(0, f["contact_changes"] - 4) + max(0.0, f["support_tv"] - 10.0)/10.0
        return (50.0 + over - 0.01*rec["value"]) if over > 0 else -rec["value"]
    if arm in LAM_D:
        if rec["violation"] > 0 or not rec["valid"]: return 100.0 + max(rec["violation"], 1e-3) - 0.01*rec["value"]
        return -rec["value"] + LAM_D[arm]*f["dissipated_J"]/10.0
    lc = LAM_C.get(arm, 0.0); excess = max(0.0, f["support_tv"] - 6.0)
    return -rec["value"] + lj*f["joule"] + lb*f["brake_J"]/100.0 + lc*excess/10.0 + (0.05*max(0, f["contact_changes"] - 2) if lc else 0.0)


def _eval(args):
    z, arm = args; os.environ.setdefault("MUJOCO_GL", "egl")
    try: r = evaluate(z); return score(r, arm), dict(value=r["value"], valid=r["valid"], **r["fluid"])
    except Exception as ex: return 150.0, dict(error=str(ex)[:120])


def run(arm, seed, iters=150, workers=8):
    import cma
    from multiprocessing import get_context
    T = _task(); S = T.plant(DEMAND); n = T.n_params(S, DEMAND); z0 = np.zeros(n)
    es = cma.CMAEvolutionStrategy(z0, 0.10, {"bounds": [-1, 1], "seed": seed, "verbose": -9, "maxiter": iters, "popsize": 16}); best = None; t0 = time.time(); hist = []
    with get_context("spawn").Pool(workers) as pool:
        while not es.stop():
            X = es.ask(); R = pool.map(_eval, [(x, arm) for x in X]); F = [r[0] for r in R]
            errs = [r[1]["error"] for r in R if "error" in r[1]]
            if len(errs) == len(R): raise RuntimeError("every evaluation in a generation raised: " + errs[0])      # never let a broken worker read as a converged search
            es.tell(X, F); k = int(np.argmin(F))
            if best is None or F[k] < best[0]: best = (F[k], np.array(X[k]), R[k][1])
            hist.append(round(best[0], 4))
            if es.countiter % 10 == 0: print(f"[{arm} s{seed}] it {es.countiter} best {best[0]:.3f} {best[2]} {time.time() - t0:.0f}s", flush=True)
    meas = []
    for dt in (1e-3, 5e-4):
        r = evaluate(best[1], dt=dt); meas.append(dict(dt=dt, value=r["value"], valid=r["valid"], reasons=r["reasons"], **r["fluid"]))
    out = dict(arm=arm, seed=seed, iters=iters, lam=LAM[arm], best_f=best[0], z=best[1].tolist(), meas=meas, hist=hist, secs=round(time.time() - t0))
    json.dump(out, open(f"{OUT}/jump_{arm}_s{seed}.json", "w"), indent=1, default=float)
    print(f"DONE {arm} s{seed}", json.dumps(meas, default=float), flush=True); return out


if __name__ == "__main__":
    if sys.argv[1] == "jump": run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 150, int(sys.argv[5]) if len(sys.argv) > 5 else 8)
    elif sys.argv[1] == "split":      # split <json>...: the stored solutions' support force by phase
        for f_ in sys.argv[2:]:
            d_ = json.load(open(f_)); r = evaluate(np.array(d_["z"])); g = r["fluid"]
            print("SPLIT", d_["arm"], "v %.2f" % r["value"], {k: round(g[k], 2) for k in ("hf_ratio", "tv_quiet_per_s", "f_quiet_hz", "quiet_s", "tv_push", "tv_land", "peak_push_bw", "peak_land_bw", "t_off", "t_on", "contact_changes")}, flush=True)
    elif sys.argv[1] == "probe":
        r = evaluate(np.zeros(_task().n_params(_task().plant(DEMAND), DEMAND))); print("PROBE", r["value"], r["valid"], r["reasons"], r["fluid"])


def stiff_sweep(path, values=(368.0, 250.0, 160.0, 100.0, 60.0)):
    """The stance/landing controller's servo stiffness (natural frequency, rad/s) on a stored jump: does the 57 Hz buzz follow it, and
    does the landing still hold? The stored value 368 rad/s (58.6 Hz) came from the Phase 14 tuning; the controller runs as implicit
    MuJoCo servos with NO actuator lag (branch_i landing mode), a stiffness no 10-40 ms-lag motor can realise."""
    from engine import core
    z = np.array(json.load(open(path))["z"]); lc0 = core.landing_controller
    for om in values:
        def lc(S, robot="G1", _om=om):
            c, par = lc0(S, robot); c.p["stiff"] = _om; return c, dict(par, stiff=_om)
        core.landing_controller = lc
        try:
            for dt in (1e-3, 5e-4):
                r = evaluate(z, dt=dt); g = r["fluid"]
                print("STIFF", om, "rad/s", round(om/2/np.pi, 1), "Hz", "dt", dt, "valid", r["valid"], r["reasons"], "v %.2f" % r["value"], {k: round(g[k], 2) for k in ("hf_ratio", "tv_quiet_per_s", "f_quiet_hz", "tv_land", "peak_land_bw", "contact_changes", "acc_p99")}, flush=True)
        finally: core.landing_controller = lc0


if __name__ == "__main__" and sys.argv[1] == "stiff":
    stiff_sweep(sys.argv[2])
