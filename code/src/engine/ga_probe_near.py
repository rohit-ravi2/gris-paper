"""GA-1 mechanism probe for the held-out `near` pick-place carry.

Does not change the controller, the gates, or the 8-config score. Search stays at 1 ms
(robust=False, the historical harness). The z that search returns is then replayed at
0.5 ms with adaptation off. Writes only under this worktree's results/generalize_auto/.

Usage: python src/engine/ga_probe_near.py <base|near> [reach_iters] [adapt_iters]
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
from engine import core, world as W, compose as C, task as TK
from engine.generalize import HELD_OUT
from tasks.reach import ReachTask

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
G = 9.80665


class EventLog:
    """First floor-contact and first foot-unload on each committed rollout. Sampled, not a full trace."""

    def __init__(self):
        self.phases = {}

    def __call__(self, step_i, phase, t, d, S):
        key = f"{step_i}:{phase}"
        st = self.phases.get(key)
        if st is None:
            m = S["m"]
            st = {"step": step_i, "phase": phase, "samples": [], "first_nonfoot": None,
                  "first_unload": None, "_next": 0.0, "_m": m, "_fl": S["floor"], "_feet": S["feet"],
                  "_robot": S.get("robot_geoms", set()), "_bw": float(S["M"]) * G,
                  "_tb": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")}
            self.phases[key] = st
        m = st["_m"]
        ff = [0.0, 0.0]
        hit = []
        fl = st["_fl"]
        for ci in range(d.ncon):
            c = d.contact[ci]
            if fl not in (c.geom1, c.geom2):
                continue
            fv = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, fv)
            o = c.geom2 if c.geom1 == fl else c.geom1
            if o in st["_feet"][0]:
                ff[0] += fv[0]
            elif o in st["_feet"][1]:
                ff[1] += fv[0]
            elif o in st["_robot"]:
                gid = int(o)
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or str(gid)
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or "?"
                hit.append(f"{bname}/{gname}")
        loaded = min(ff) >= 0.10 * st["_bw"]
        if hit and st["first_nonfoot"] is None:
            Rzz = float(d.xmat[st["_tb"]].reshape(3, 3)[2, 2]) if st["_tb"] >= 0 else None
            st["first_nonfoot"] = {
                "t": round(float(t), 4), "geoms": sorted(set(hit))[:8],
                "foot_n": [round(float(x), 2) for x in ff],
                "both_feet_loaded": bool(loaded),
                "com_z": round(float(d.subtree_com[0][2]), 4),
                "torso_zz": None if Rzz is None else round(Rzz, 4),
            }
            print(f"  EVENT step {step_i} {phase} t={t:.3f} NONFOOT {st['first_nonfoot']['geoms']} feet_loaded={loaded} ff={ff[0]:.1f}/{ff[1]:.1f}", flush=True)
        if t > 0.02 and min(ff) < 1.0 and st["first_unload"] is None:
            st["first_unload"] = {"t": round(float(t), 4), "foot_n": [round(float(x), 2) for x in ff],
                                   "nonfoot_already": st["first_nonfoot"] is not None}
            print(f"  EVENT step {step_i} {phase} t={t:.3f} UNLOAD ff={ff[0]:.1f}/{ff[1]:.1f} nonfoot_already={st['first_nonfoot'] is not None}", flush=True)
        if t + 1e-9 >= st["_next"]:
            st["samples"].append({"t": round(float(t), 3), "ff": [round(float(x), 1) for x in ff], "hit": bool(hit)})
            st["_next"] = t + 0.05

    def dump(self):
        out = {}
        for k, st in self.phases.items():
            out[k] = {kk: st[kk] for kk in ("step", "phase", "first_nonfoot", "first_unload", "samples")}
        return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k != "demand"}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float):
        return float(o)
    return o


def _vec(x):
    if x is None:
        return None
    a = np.asarray(x, float).reshape(-1)
    if a.size < 3:
        return None
    return a[:3]


def _delta(a, b):
    if a is None or b is None:
        return None
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"d": [round(float(v), 4) for v in d], "dxy": round(float(np.linalg.norm(d[:2])), 4)}


def carry_geom(step, target, post_pos):
    """Split a placed-cube error into palm tracking, weld offset, and the post-release settle.

    The carry gate scores the palm site. effect_place scores the cube after a 0.5 s settle
    with the robot frozen. These three vectors add up to the published horizontal miss.
    """
    ex = step.get("extra") or {}
    palm = _vec(ex.get("palm_end"))
    wa = ex.get("world_after") or {}
    cube = _vec((wa.get("cube") or {}).get("pos")) if isinstance(wa, dict) else None
    post = _vec(post_pos)
    tgt = _vec(target)
    return {
        "palm_end": None if palm is None else [round(float(v), 4) for v in palm],
        "cube_pre": None if cube is None else [round(float(v), 4) for v in cube],
        "cube_post": None if post is None else [round(float(v), 4) for v in post],
        "dmin": None if ex.get("dmin") is None else round(float(ex["dmin"]), 4),
        "dist_end": None if ex.get("dist_end") is None else round(float(ex["dist_end"]), 4),
        "hold_mean": None if ex.get("hold_mean") is None else round(float(ex["hold_mean"]), 4),
        "palm_vs_target": _delta(palm, tgt),
        "cube_pre_vs_target": _delta(cube, tgt),
        "cube_pre_vs_palm": _delta(cube, palm),
        "settle_vs_pre": _delta(post, cube),
    }


def _print_geom(label, g):
    if not g:
        return
    def y(key):
        d = (g.get(key) or {}).get("d")
        return None if not d else round(d[1], 4)
    print(f"  DECOMP {label} palm_y {y('palm_vs_target')} weld_y {y('cube_pre_vs_palm')} settle_y {y('settle_vs_pre')} "
          f"dmin {g.get('dmin')} dist_end {g.get('dist_end')} hold_mean {g.get('hold_mean')}", flush=True)


def run(name, reach_iters, adapt, cfg=None, robust=False, seed=1, diag=False, score_held=False, score_release=False):
    cfg = dict(cfg) if cfg is not None else next(c for c in HELD_OUT if c["name"] == name)
    cfg["name"] = name
    os.makedirs(OUT, exist_ok=True)
    objs = [W.obj("cube", kind="box", size=(cfg["size"],) * 3, mass=cfg["mass"], pos=cfg["obj"], rgba=(0.2, 0.5, 0.9, 1))]
    surfs = [W.surface("table", pos=(0.50, 0, cfg["table_z"]), size=(0.40, 0.4, 0.02))]
    scene = W.build_scene("G1", objs, surfs)
    rt = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    target = list(cfg["target"])
    d1 = dict(rt.demand_default(), target_object="cube", tol=0.03, hold=0.15, grasp_on_reach="cube", omega_servo=120.0)
    d_lift = dict(rt.demand_default(), target_object="cube", offset=[0.0, 0.0, 0.10], tol=0.05, hold=0.15, omega_servo=120.0)
    d2 = dict(rt.demand_default(), target_world=target, tol=0.06, hold=0.15, release_at_end=True, omega_servo=120.0)
    if score_held or score_release:
        d2["score_held"] = True
    if score_release:
        d2["score_release"] = True
    S = rt.plant(d1)
    n = rt.n_params(S, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    print(f"GA {name} n_params={n} reach_iters={reach_iters} adapt={adapt} robust={robust} seed={seed} score_held={bool(score_held or score_release)} score_release={score_release}", flush=True)
    t0 = time.time()
    r1 = TK.optimize(rt, d1, seed=seed, iters=reach_iters, pop=8, z0=z0, sigma=0.05, robust=robust, measure_after=False)
    print(f"  reach search {time.time() - t0:.0f}s score {r1['score']:.2f}", flush=True)
    mid = [0.5 * (cfg["obj"][0] + target[0]) - 0.05, 0.5 * (cfg["obj"][1] + target[1]), max(cfg["obj"][2], target[2]) + 0.12]
    lift_alts = [dict(offset=[0.0, 0.0, 0.05]), dict(offset=[-0.04, 0.0, 0.08])]
    carry_alts = [dict(target_world=mid, release_at_end=False, tol=0.06), dict(omega_servo=80.0)]
    steps = [dict(task=rt, demand=d1, z=r1["z"]),
             dict(task=rt, demand=d_lift, z=z0, alts=lift_alts),
             dict(task=rt, demand=d2, z=z0, alts=carry_alts)]
    obs = EventLog()
    res = C.run_sequence("G1", steps, settle_T=0, adapt_iters=adapt, freeze_T=0, observe=obs, robust=robust, seed=seed)
    print(f"  1ms steps {[(s['i'], s['valid'], s['reasons'], s.get('phase')) for s in res['steps']]}", flush=True)
    q, v = res["final_state"]
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    eff = W.effect_place(rt.world(S), None, d, "cube", target, tol=0.06, surface="table")
    # Frozen-z replay at 0.5 ms. No re-search. This is the check the J17 harness never ran.
    steps_r = [dict(task=rt, demand=s["demand"], z=np.asarray(s["z"], float)) for s in res["steps"]]
    obs5 = EventLog()
    t1 = time.time()
    res5 = C.run_sequence("G1", steps_r, settle_T=0, adapt_iters=0, freeze_T=0, dt=core.DT_CHECK, observe=obs5)
    print(f"  0.5 ms replay {time.time() - t1:.0f}s", flush=True)
    print(f"  0.5ms steps {[(s['i'], s['valid'], s['reasons'], s.get('phase')) for s in res5['steps']]}", flush=True)
    q5, _v5 = res5["final_state"]
    S5 = rt.plant(d1, core.DT_CHECK)
    d5 = mujoco.MjData(S5["m"])
    if len(q5) == S5["m"].nq:
        d5.qpos[:] = q5
        mujoco.mj_forward(S5["m"], d5)
        eff5 = W.effect_place(rt.world(S5), None, d5, "cube", target, tol=0.06, surface="table")
    else:
        eff5 = {"ok": False, "note": f"nq mismatch {len(q5)} vs {d5.nq}"}
    geom1 = carry_geom(res["steps"][-1], target, eff.get("pos"))
    geom5 = carry_geom(res5["steps"][-1], target, eff5.get("pos"))
    _print_geom("1ms", geom1)
    _print_geom("0.5ms", geom5)
    summary = {
        "case": name, "cfg": cfg, "reach_iters": reach_iters, "adapt": adapt, "robust": robust, "seed": seed,
        "score_held": bool(score_held or score_release), "score_release": score_release,
        "wall_s": round(time.time() - t0, 1),
        "effect_1ms": eff, "effect_0p5ms": eff5,
        "carry_geom_1ms": geom1, "carry_geom_0p5ms": geom5,
        "steps_1ms": [_jsonable({k: s[k] for k in ("i", "valid", "reasons", "violation", "settled", "adapted", "phase", "alt_used", "before_alt") if k in s}) for s in res["steps"]],
        "steps_0p5ms": [_jsonable({k: s[k] for k in ("i", "valid", "reasons", "violation", "settled", "adapted", "phase") if k in s}) for s in res5["steps"]],
        "events_1ms": obs.dump(), "events_0p5ms": obs5.dump(),
        "note": "Reduced budget versus the historical adapt=150. Not a new 8-config score. Controller unchanged.",
    }
    if diag or score_held or score_release:
        summary["z_1ms"] = [np.asarray(s["z"], float).tolist() for s in res["steps"]]
    tag_i = sys.argv.index("--tag") if "--tag" in sys.argv else -1
    tag_arg = sys.argv[tag_i + 1] if tag_i >= 0 and tag_i + 1 < len(sys.argv) else None
    if tag_arg:
        tag = f"{tag_arg}_{name}_r{int(bool(robust))}_s{seed}"
    elif name.startswith("fam1_"):
        tag = f"{name}_r{int(bool(robust))}_s{seed}"
    else:
        tag = "ga1" if (not robust and seed == 1 and name in ("base", "near")) else f"ga2_{name}_r{int(bool(robust))}_s{seed}"
        if score_release:
            tag = f"ga6_{name}_r{int(bool(robust))}_s{seed}" if adapt == 12 else f"ga7_{name}_r{int(bool(robust))}_s{seed}"
        elif score_held:
            tag = f"ga5_{name}_r{int(bool(robust))}_s{seed}"
        elif diag:
            tag = f"ga4_{name}_r{int(bool(robust))}_s{seed}"
    path = os.path.join(OUT, f"{tag}.json")
    json.dump(_jsonable(summary), open(path, "w"), indent=1)
    print(f"WROTE {path}", flush=True)
    print(f"1ms effect {eff.get('ok')} dist {eff.get('dist')} steps {[(s['i'], s['valid'], s['reasons'], s.get('phase')) for s in res['steps']]}", flush=True)
    print(f"0.5ms effect {eff5.get('ok')} steps {[(s['i'], s['valid'], s['reasons'], s.get('phase')) for s in res5['steps']]}", flush=True)


DEV = {
    # Not in the eight held-out configs. Fixed before GA-2 ran.
    "dev_close": dict(name="dev_close", obj=(0.16, -0.30, 0.73), size=0.03, mass=0.2, table_z=0.68, target=(0.30, -0.14, 0.76)),
    "dev_closer": dict(name="dev_closer", obj=(0.14, -0.18, 0.73), size=0.03, mass=0.2, table_z=0.68, target=(0.30, -0.06, 0.76)),
    # fam1 locked 2026-10-30 ~19:00 ET, before the closer-cube result. Not one of the eight.
    # Run only if both dev_closer seeds pass. One shot, no retune.
    "fam1_lateral": dict(name="fam1_lateral", obj=(0.22, -0.36, 0.73), size=0.03, mass=0.2, table_z=0.68, target=(0.34, -0.18, 0.76)),
    "fam1_height": dict(name="fam1_height", obj=(0.16, -0.30, 0.89), size=0.03, mass=0.2, table_z=0.84, target=(0.30, -0.14, 0.92)),
}

if __name__ == "__main__":
    name = sys.argv[1]
    reach_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    adapt = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    robust = "--robust" in sys.argv
    diag = "--diag" in sys.argv
    score_held = "--score-held" in sys.argv
    score_release = "--score-release" in sys.argv
    seed = 1
    if "--seed" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
    run(name, reach_iters, adapt, cfg=DEV.get(name), robust=robust, seed=seed, diag=diag, score_held=score_held, score_release=score_release)
