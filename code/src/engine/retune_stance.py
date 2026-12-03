"""RETUNE THE STANCE/LANDING CONTROLLER WITH A REALISABLE STIFFNESS (2026-11-13). The Phase 14 controller (balance.py) holds every
driven joint with an implicit servo at 368 rad/s (58.6 Hz), with no actuator lag in the landing phase; in quiet stance it buzzes at
~57 Hz (support swing ~200 body weights per second at 1 ms). Here the servo bandwidth is capped by the actuator: omega <= 1/tau_lag
(tau_lag = 10 ms, the project's hardware rule -> 100 rad/s), the other eight gains are re-searched with the Phase 14 suite (drops
10-62 cm x 6 perturbations, objective landings survived), and quiet stance is a GATE: a nominal 10 cm drop must stand with a support
swing under 15 body weights per second over its last second, at 1 ms. Then validation at 1 and 0.5 ms on the held-out perturbations.
usage: python -m engine.retune_stance [iters] [workers]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cma
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "unified", "cycle3", "fluid"); os.makedirs(OUT, exist_ok=True)
OMEGA_MAX = 1.0/0.010
H = (0.10, 0.20, 0.30, 0.45, 0.62)
PERT = [(0, 0, 0), (0.3, 0, 0), (-0.3, 0, 0), (0, 0.15, 0), (0, 0, 0.08), (0, 0, -0.08)]
PERT_VAL = [(0.15, 0.1, 0.04), (-0.2, -0.1, -0.05), (0.25, 0, -0.06), (-0.1, 0.15, 0.06)]
_S = {}


def unpack(z):
    z = np.clip(z, -1, 1); u = (z + 1)/2
    return dict(stiff=30.0 + (OMEGA_MAX - 30.0)*u[0], k_cp=3.0*u[1], k_trunk=2.0*u[2], crouch=1.2*u[3], t_down=0.05 + 0.25*u[4],
                t_hold=0.05 + 0.45*u[5], t_up=0.2 + 1.0*u[6], pre_bend=0.4*u[7], k_foot=1.5*u[8], mode="land", ff=os.environ.get("STANCE_FF", "0") == "1")


def sim(args):
    params, h, pert, dt, quiet = args
    import branch_i as BI, balance as B, aprior_standard as AS, mujoco
    if dt not in _S:
        c = AS.clip0(); S = BI.setup(c["start"]); BI.apply_dt(S, dt); _S[dt] = (S, np.array(S["q_settled"]))
    S, q = _S[dt]; q0 = q.copy(); q0[2] += h
    if pert[2]:
        a = pert[2]/2; dq = np.array([np.cos(a), 0, np.sin(a), 0]); w, x, y, zq = q0[3:7]
        q0[3:7] = [dq[0]*w - dq[2]*y, dq[0]*x + dq[2]*zq, dq[0]*y + dq[2]*w, dq[0]*zq - dq[2]*x]
    v0 = np.zeros(S["m"].nv); v0[0], v0[1] = pert[0], pert[1]
    ctl = B.BalanceController(S, q, params=params); F = []
    if quiet:
        fl = S["floor"]; Mg = float(S["M"])*9.81; st0 = B.mujoco.mj_step
        def st(m_, d_):
            st0(m_, d_); fz = 0.0
            for ci in range(d_.ncon):
                c_ = d_.contact[ci]
                if fl in (c_.geom1, c_.geom2): f6 = np.zeros(6); mujoco.mj_contactForce(m_, d_, ci, f6); fz += f6[0]
            F.append(fz/Mg)
        B.mujoco.mj_step = st
    try: r = B.simulate(S, ctl, q0, v0=v0, T=3.0)
    finally:
        if quiet: B.mujoco.mj_step = st0
    if quiet:
        n1 = int(round(1.0/dt)); Fq = np.asarray(F[-n1:]); r["quiet_tv_per_s"] = float(np.sum(np.abs(np.diff(Fq))))/max(len(Fq)*dt, 1e-3) if len(F) >= n1 else 999.0
        r["n_steps"] = len(F); r["mean_support_bw"] = float(np.mean(Fq)) if len(Fq) else 0.0
    return r


def suite(params, pool, perts, dt=1e-3):
    rs = pool.map(sim, [(params, h, p, dt, False) for h in H for p in perts])
    ok = sum(r["ok"] for r in rs); margin = sum(min(1.0, max(0.0, r["up_end"])) + min(1.0, max(0.0, r["z_end"]/0.66)) for r in rs)
    return ok, margin, rs


def main(iters=25, workers=2):
    from multiprocessing import get_context
    t0 = time.time(); hist = []
    with get_context("spawn").Pool(workers) as pool:
        z0 = np.array([0.4, -0.33, 0.0, 0.33, 0.0, -0.2, -0.5, -0.25, 0.33])
        es = cma.CMAEvolutionStrategy(z0, 0.3, {"bounds": [-1, 1], "seed": 1, "verbose": -9, "maxiter": iters, "popsize": 10})
        while not es.stop():
            Z = es.ask(); F = []
            for z in Z:
                p = unpack(z); qr = pool.apply(sim, ((p, 0.10, (0, 0, 0), 1e-3, True),))
                quiet = qr["quiet_tv_per_s"] if (qr["ok"] and qr.get("n_steps", 1) > 0) else 999.0      # quiet stance counts only if the robot stands (a fall can end the run early with no floor force)
                ok, mg, _ = suite(p, pool, PERT); gate = max(0.0, quiet - 15.0)
                F.append(-(ok + 0.05*mg) + (100.0 + gate/10.0 if gate > 0 else 0.0)); hist.append(dict(ok=ok, margin=float(mg), quiet=quiet, p=p))
            es.tell(Z, F); b = hist[int(np.argmin([-(h["ok"] + 0.05*h["margin"]) + (100 if h["quiet"] > 15 else 0) for h in hist]))]
            print(f"iter {es.countiter}: best {b['ok']}/{len(H)*len(PERT)} landed, quiet {b['quiet']:.1f} BW/s, stiff {b['p']['stiff']:.0f} ({time.time() - t0:.0f}s)", flush=True)
        ok_h = [h for h in hist if h["quiet"] <= 15.0]
        best = max(ok_h, key=lambda h: h["ok"] + 0.05*h["margin"])["p"] if ok_h else unpack(es.result.xbest)
        res = {}
        for dt in (1e-3, 5e-4):
            qr = pool.apply(sim, ((best, 0.10, (0, 0, 0), dt, True),)); res[f"quiet_dt{dt}"] = qr["quiet_tv_per_s"] if qr["ok"] else None; res[f"quiet_stands_dt{dt}"] = bool(qr["ok"])
            for name, perts in (("train", PERT), ("held_out", PERT_VAL)):
                ok, mg, rs = suite(best, pool, perts, dt); res[f"{name}_dt{dt}"] = dict(ok=ok, n=len(rs)); print(name, dt, ok, "/", len(rs), "quiet", res[f"quiet_dt{dt}"], "stands", qr["ok"], flush=True)
    out = dict(best=best, results=res, history=hist, omega_max=OMEGA_MAX, gate_quiet_bw_per_s=15.0, secs=round(time.time() - t0))
    json.dump(out, open(f"{OUT}/stance_retune{'_ff' if os.environ.get('STANCE_FF') == '1' else ''}.json", "w"), default=float, indent=1)
    if os.environ.get("REMOTE_OUT"): json.dump(out, open(os.path.join(os.environ["REMOTE_OUT"], f"stance_retune{'_ff' if os.environ.get('STANCE_FF') == '1' else ''}.json"), "w"), default=float, indent=1)
    print("DONE", json.dumps(dict(best=best, results=res), default=float), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25, int(sys.argv[2]) if len(sys.argv) > 2 else 2)
