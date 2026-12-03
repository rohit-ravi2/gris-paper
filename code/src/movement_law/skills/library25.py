"""Generic skills, twenty-fifth set (step 5, widened forms; wheeled). New path.
  drive_through_gates  relocate:base_path:gates  rolling  slalom through K laterally offset gates, each only `clear` wider than the
                                                          chassis on each side, without touching a post, and stop beyond the last
Gate openings come from the chassis's own lateral extent (robot collision-geom bounding boxes about the COM, across the heading)
plus `clear`. The gates alternate sides, so the straight line to the end point misses them; a differential drive has to re-align
its heading with each gate's axis before entering (a diagonal crossing sweeps a wider footprint than the opening allows)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import make_init
from .library2 import _wheeled_base
from .library4 import _quat_yaw_pitch
from .library24 import _extent


def build_gates(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    fwd = np.array([np.cos(yaw0), np.sin(yaw0)]); lat = np.array([-fwd[1], fwd[0]])
    L, _, _ = _extent(m0, d0, body, start, lat); hw = L + p["clear"]; r = p["post_r"]; ph = p["post_h"]
    o0 = start[:2] + p["_dxy"]; K = int(p["n_gates"])
    gates = [o0 + fwd * (p["first"] + i * p["spacing"]) + lat * (p["offset"] * (1 if i % 2 == 0 else -1)) for i in range(K)]
    end = gates[-1] + fwd * p["beyond"]; q = _quat_yaw_pitch(yaw0, 0.0)
    def scene():
        sc = Scene(body)
        for i, g in enumerate(gates):
            for nm, sg in (("l", 1), ("r", -1)):
                c = g + lat * sg * (hw + r); sc = sc.add_wall(f"gate{i}_{nm}", (c[0], c[1], ph / 2), (r, r, ph / 2), quat=q)
        return sc
    # per gate: drive to a pre-gate point on the gate's axis, turn on the spot onto the axis, then pure-pursuit along the axis
    # through the opening to a post-gate point; after the last gate, the same along-axis pursuit runs on to the end point
    legs = [(g - fwd * p["approach"], g + fwd * (p["approach"] if i < K - 1 else p["beyond"])) for i, g in enumerate(gates)]
    if p.get("route", "gates") != "gates": legs = [(None, end)]          # tests: route="direct" drives straight at the end point (must fail)
    def ctl(m, d):
        g0 = GoTo(body, m, d, legs[0][0] if legs[0][0] is not None else end, tol=p["stop_tol"], frac=p["frac"]); dd = g0.dd
        wmax = p["frac"] * dd.vmax / max(abs(w["y"]) for w in dd.wheels); st = dict(k=0, ph=0 if legs[0][0] is not None else 2, g=g0)
        def f(m_, d_):
            k = st["k"]; a, bb = legs[k]; c = np.array(d_.subtree_com[root][:2]); _, yaw = dd.pose(d_)
            if st["ph"] == 0:                                            # to the pre-gate point
                if np.linalg.norm(c - a) < p["switch_tol"]: st["ph"] = 1
                else: st["g"].goal = a; st["g"].tol = p["stop_tol"]; st["g"](m_, d_); return
            if st["ph"] == 1:                                            # turn on the spot onto the gate axis
                e = float((yaw0 - yaw + np.pi) % (2 * np.pi) - np.pi)
                if abs(e) < p["align_tol"]: st["ph"] = 2
                else: dd.command(m_, d_, 0.0, float(np.clip(3.0 * e, -wmax, wmax))); return
            if a is None: st["g"].goal = bb; st["g"].tol = p["stop_tol"]; st["g"](m_, d_); return
            s_ = float((c - a) @ fwd); Ls = float((bb - a) @ fwd)             # along-axis pursuit (follow_line's law)
            if s_ >= Ls - p["switch_tol"] and k < len(legs) - 1:
                st["k"] += 1; st["ph"] = 0; return
            st["g"].goal = a + fwd * min(s_ + p["lookahead"], Ls); st["g"].tol = p["stop_tol"] if s_ + p["lookahead"] >= Ls else 0.0
            st["g"](m_, d_)
        return f
    goal = G.GatesPassed(prefix="gate", gates=[(g.tolist(), hw) for g in gates], n=tuple(fwd), lat=tuple(lat), target=end.tolist(),
                         tol=p["tol"], hold_s=p["hold_s"], v_end=0.05)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"],
                   info=dict(gate_half_w=hw, chassis_half_lat=L, gates=[g.tolist() for g in gates], end=end.tolist()))


register(Skill("drive_through_gates", "relocate:base_path:gates", "rolling", frozenset({"wheeled"}), build_gates,
               "slalom through alternating-side gates only `clear` wider than the chassis per side, touching no post, and stop beyond the last",
               "driving through doorways and narrow aisles, gate courses, pallet-rack lanes",
               defaults=dict(n_gates=3, clear=0.06, first=0.6, spacing=0.8, offset=0.25, beyond=0.4, approach=0.3, align_tol=0.02, lookahead=0.15, post_r=0.03, post_h=0.3,
                             frac=0.5, switch_tol=0.04, stop_tol=0.02, tol=0.05, hold_s=1.0, horizon_s=30.0, offset_m=0.03, route="gates"),
               perturbations=("nominal", "offset"), ranges=dict(clear=(0.05, 0.08), offset=(0.2, 0.3), spacing=(0.7, 0.9))))
