"""Track B driver: damaged-joint walking. The damage case comes ONLY from MOVEMENT_DAMAGE (src/damage.py); this driver adds no
per-case logic. Commands (from src/):
  python engine/damage_walk.py healthy_scaffold <gait json> <out pkl>     (MOVEMENT_DAMAGE unset) dump the healthy scaffold
  python engine/damage_walk.py replay <gait json> <healthy pkl> <out json> (MOVEMENT_DAMAGE=case) healthy gait + healthy scaffold
                                                                           on the damaged plant, 1 ms and 0.5 ms, recorded
  python engine/damage_walk.py ceiling <out json>                          spec-ceiling (preferred stride per speed) on the current spec
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import walk as W, core
import damage, numpy as np


def healthy_scaffold(gpath, out):
    assert damage.case() is None
    g = json.load(open(gpath)); P = W.Walk(g["robot"], g["v"], g.get("turn", 0.0), g["stride"]); pickle.dump(P.R, open(out, "wb"))


def trace_summary(r):
    """Failure description from a recorded rollout (what failed and when)."""
    keys = ("value", "valid", "reasons", "periodic", "per_n", "t_run", "slip_max", "ds_min", "n_td", "n_early", "step_len", "cadence_spm", "flight_max", "J_per_m", "cot")
    return {k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys}


def _clip_start():
    """Replay variant: the start state's joint angles clipped to the (damaged) joint ranges, so a locked joint does not start
    outside its range (the healthy start has the left knee folded; the clip removes the t = 0 limit impact, nothing else)."""
    f0 = W.initial_state
    def f(S, R, p, noise=None):
        q, v, ph0 = f0(S, R, p, noise); m = S["m"]
        for j in range(m.njnt):
            if m.jnt_limited[j] and m.jnt_type[j] == 3:
                a = m.jnt_qposadr[j]; q[a] = min(max(q[a], m.jnt_range[j][0]), m.jnt_range[j][1])
                if m.jnt_range[j][1] - m.jnt_range[j][0] < 1e-6: v[m.jnt_dofadr[j]] = 0.0
        return q, v, ph0
    W.initial_state = f


def replay(gpath, hpkl, out):
    c = damage.case(); assert c
    if os.environ.get("REPLAY_CLIP_START") == "1": _clip_start()
    g = json.load(open(gpath)); P = W.Walk.__new__(W.Walk)
    P.robot, P.v, P.turn = g["robot"], float(g["v"]), float(g.get("turn", 0.0)); P.st = g["stride"]
    P.S = {dt: W.SP.plant(P.robot, dt) for dt in (core.DT_OPT, core.DT_CHECK)}; P.nominal = {dt: W.nominal_pose(S_) for dt, S_ in P.S.items()}
    P.R = pickle.load(open(hpkl, "rb"))
    res = dict(case=c, clip_start=os.environ.get("REPLAY_CLIP_START") == "1", gait=gpath, note="healthy gait z + healthy scaffold/feedforward/cached inertias on the DAMAGED plant (fresh process)", runs={})
    for dt in (core.DT_OPT, core.DT_CHECK):
        t0 = time.time(); r = P.run(g["z"], dt, record=True); s = trace_summary(r); s["secs"] = round(time.time() - t0, 1)
        res["runs"][str(dt)] = s; print(dt, s, flush=True)
        np.savez_compressed(out.replace(".json", f"_trace_{dt}.npz"), **{k: np.asarray(v) for k, v in r["trace"].items()}, td_all=np.asarray(r["td_all"], float))
        s["td_log"] = r["td_log"][:40]; s["slip_log"] = r["slip_log"][:20]; res["runs"][str(dt)] = s
    json.dump(res, open(out, "w"), indent=1, default=float)


def record(gpath, out, hpkl=None):
    """Nominal run of a gait record on the CURRENT spec (MOVEMENT_DAMAGE or healthy) at 1 ms and 0.5 ms, trace saved (render/analysis).
    hpkl: use this scaffold pickle instead of the gait's own (replay)."""
    g = json.load(open(gpath)); P = W.Walk(g["robot"], g["v"], g.get("turn", 0.0), g["stride"])
    if hpkl: P.R = pickle.load(open(hpkl, "rb"))
    res = dict(case=damage.case(), gait=gpath, runs={})
    for dt in (core.DT_OPT, core.DT_CHECK):
        r = P.run(g["z"], dt, record=True); s = trace_summary(r); s["slip_log"] = r["slip_log"][:12]; res["runs"][str(dt)] = s; print(dt, s, flush=True)
        np.savez_compressed(out.replace(".json", f"_trace_{dt}.npz"), **{k: np.asarray(v) for k, v in r["trace"].items()}, td_all=np.asarray(r["td_all"], float))
    json.dump(res, open(out, "w"), indent=1, default=float)


def search_forced(v, stride_json, warm_json, minutes, tag):
    """DIAGNOSTIC (not the construction): bypass the spec ceiling with a HEALTHY stride record (the planner found none on the damaged
    spec) and run the unchanged scaffold + repair-2 search on the damaged plant. Separates 'the planner says no' from 'the search
    finds nothing'."""
    import signal
    st = json.load(open(stride_json))["stride"]; z0 = json.load(open(warm_json))["z"]
    signal.alarm(int(minutes*60))
    W.search("G1", v, 30, 12, 3, 4, z0=z0, stride=st, tag=tag)


def ceiling(out):
    B = W.walk_body("G1"); rows = []
    for v in np.round(np.arange(0.15, 1.31, 0.05), 2):
        st = W.preferred(B, v); rows.append(dict(v=float(v), feasible=st is not None, stride=W.stride_rec(st) if st else None))
    vmax = max([r_["v"] for r_ in rows if r_["feasible"]], default=None)
    res = dict(case=damage.case(), ratings_used=B.get("ratings_used"), hip=B["hip"], knee=B["knee"], vmax_pred=vmax, rows=rows)
    json.dump(res, open(out, "w"), indent=1, default=float); print(damage.case(), "vmax", vmax, B["hip"], B["knee"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "healthy_scaffold": healthy_scaffold(sys.argv[2], sys.argv[3])
    elif cmd == "replay": replay(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "ceiling": ceiling(sys.argv[2])
    elif cmd == "search_forced": search_forced(float(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6])
    elif cmd == "record": record(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
