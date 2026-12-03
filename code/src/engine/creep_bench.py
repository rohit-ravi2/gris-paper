"""F2 creep bench (2026-10-21): soft-contact creep of the shared fingertip contract at rest under load.

Rig: a free object (box, declared mass m) squeezed between two pads (spheres r 9 mm, 20 g = the Dex3 distal link mass) on
x-slide joints, each pushed by a constant-force motor N_cmd. The pads cannot move in y/z, so the object's weight plus an
applied vertical load F_ext is carried by friction alone: per contact F_t = (m g + F_ext)/2, utilisation r = F_t/(mu N).
Contact contract = precision_pinch.CONTACT on the object geom (condim 4, mu 0.8/0.003/1e-4, solref 0.004, solimp
0.99/0.999/0.001), solver options as the hand tasks (pyramidal cone, Newton, 50 iterations, noslip 10, native+multi CCD).
No welds, no equality constraints. Fresh model per (dt, m, N, r).

Per condition (steady()): per-contact ratio rho = F_t/N held 0.3 s after a 0.3 s settle; steady creep speed = mean v_z of the
object over the last 0.15 s, creep accel = slope of v_z (gross slip runs away; creep does not). Summary: stick limit, onset, V_CAP.
Usage: creep_bench.py [out.json]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP

C = PP.CONTACT


def model(dt, mass, size=0.01):
    s = mujoco.MjSpec(); s.option.timestep = dt; s.option.noslip_iterations = PP.NOSLIP; s.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    s.option.iterations = 50; s.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    ob = s.worldbody.add_body(name="obj", pos=[0, 0, 0.3]); ob.add_freejoint(name="f")
    g = ob.add_geom(name="og", type=mujoco.mjtGeom.mjGEOM_BOX, size=[size]*3, mass=mass)
    g.condim = C["condim"]; g.friction = list(C["friction"]); g.solref = list(C["solref"]); g.solimp = list(C["solimp"]); g.priority = C["priority"]
    for i, sg in enumerate((-1, 1)):
        p = s.worldbody.add_body(name=f"pad{i}", pos=[sg*(size + 0.009 + 0.0005), 0, 0.3])
        p.add_joint(name=f"j{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.5)
        p.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.009, 0, 0], mass=0.02)
        a = s.add_actuator(name=f"a{i}", target=f"j{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT); a.gear = [-sg, 0, 0, 0, 0, 0]
    m = s.compile(); return m


def steady(dt, mass, N, rho, condim=4, mu=None, T=0.6):
    """Hold per-contact load ratio rho = F_t/N (weight + vertical push shared by the two contacts); steady creep over the last 0.15 s."""
    m = model(dt, mass); m.geom_condim[0] = condim
    if mu is not None: m.geom_friction[0][0] = mu
    d = mujoco.MjData(m); n0 = int(0.3/dt); F = max(0.0, 2*rho*N - mass*9.81); fv = np.zeros(6); vs = []; rs = []
    for k in range(int(T/dt)):
        d.ctrl[:] = N
        if k >= n0: d.xfrc_applied[1, 2] = -F*min(1.0, (k - n0)/(0.02/dt))
        mujoco.mj_step(m, d)
        if k >= int((T - 0.15)/dt):
            vs.append(-float(d.qvel[2]))
            if d.ncon: mujoco.mj_contactForce(m, d, 0, fv); rs.append(np.hypot(fv[1], fv[2])/max(fv[0], 1e-9))
    vs = np.array(vs); acc = float(np.polyfit(np.arange(len(vs))*dt, vs, 1)[0])
    lost = bool(d.ncon == 0 or abs(np.mean(vs)) > 0.2)
    return dict(dt=dt, mass=mass, N=N, rho=rho, condim=condim, mu=float(m.geom_friction[0][0]), v_mm_s=round(1e3*float(np.mean(vs)), 4),
                acc=round(acc, 4), rho_meas=round(float(np.mean(rs)), 4) if rs and not lost else None, gross=lost)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else f"{PP.core.RES}/hands/F2_creep_aware_slip/creep_bench.json"
    rows = []; RHO = [0.1, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.78]
    for dt in (0.001, 0.0005):
        for mass in (0.008, 0.015, 0.06):
            for N in (0.5, 2.0, 8.0, 16.0):
                for rho in RHO:
                    if 2*rho*N < mass*9.81: continue
                    rows.append(steady(dt, mass, N, rho))
    for condim, mu in ((3, 0.8), (4, 0.64), (4, 0.72), (4, 1.0)):       # stick limit vs condim and mu (1 ms, 15 g, 8 N)
        for rho in RHO: rows.append(steady(0.001, 0.015, 8.0, rho, condim, mu))
    # derived constants: stick limit = largest rho with zero creep (< 1 um/s); creep line; V_CAP = largest steady creep speed
    def stick(sel): return max([r["rho"] for r in sel if abs(r["v_mm_s"]) < 1e-3 and not r["gross"]], default=None)
    def onset(sel): return min([r["rho"] for r in sel if abs(r["v_mm_s"]) >= 1e-3 or r["gross"]], default=None)
    groups = {}
    for r in rows: groups.setdefault((r["dt"], r["mass"], r["N"], r["condim"], r["mu"]), []).append(r)
    summ = [dict(dt=k[0], mass=k[1], N=k[2], condim=k[3], mu=k[4], rho_stick=stick(g), rho_onset=onset(g),
                 stick_over_mu=None if stick(g) is None else round(stick(g)/k[4], 4), onset_over_mu=None if onset(g) is None else round(onset(g)/k[4], 4),
                 v_steady_max=max([r["v_mm_s"] for r in g if not r["gross"]], default=0.0), acc_steady_max=max([abs(r["acc"]) for r in g if not r["gross"]], default=0.0))
            for k, g in groups.items()]
    for s_ in summ: print(json.dumps(s_), flush=True)
    json.dump(dict(rows=rows, summary=summ), open(out, "w"), indent=1)
