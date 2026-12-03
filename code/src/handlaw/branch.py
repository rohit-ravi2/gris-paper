"""Run one exploratory execution of the certified lift. Not a sealed battery.

Usage: python -m handlaw.branch equalize|preshape
"""

import json
import sys
import time

from handlaw.constants import RESULT_DIR
from handlaw.execute import (
    find_clearance,
    find_transport_clearance,
    rollout_equalize,
    rollout_preshape,
    rollout_transport,
)
from handlaw.explore import _jsonable, source_hash
from handlaw.plant import build, friction_rule, mount_quat
from handlaw.solve import solve
from handlaw.synergy import derive

# name, selector, clearance, rollout, which geoms may contact, how transport stops
LAWS = {
    "equalize": ("v0.4-equalize", "min_cost", None, rollout_equalize, "any", "gap"),
    "preshape": ("v0.5-preshape", "min_cost", "plain", rollout_preshape, "any", "gap"),
    "transport": ("v0.6-transport", "min_cost", "spread", rollout_transport, "any", "gap"),
    "cage": ("v0.7-cage", "max_support", "spread", rollout_transport, "any", "gap"),
    "surface": ("v0.8-surface", "min_cost", "spread", rollout_transport, "any", "touch"),
    "tips": ("v0.8-tips", "min_cost", "spread", rollout_transport, "tip", "touch"),
    "bisect": ("v0.9-bisect", "min_cost", "spread", rollout_transport, "tip", "touch"),
    "bisect_wide": ("v0.9-bisect-wide", "min_cost", "spread", rollout_transport, "tip", "touch"),
    "bisect_mask": ("v0.10-mask", "min_cost", "spread", rollout_transport, "tip", "touch"),
    "bisect_near": ("v0.10-near", "min_cost", "spread", rollout_transport, "tip", "touch"),
    "pose_near": ("v0.11-pose-near", "min_cost", "spread", rollout_transport, "tip", "pose"),
    "pose_mask": ("v0.11-pose-mask", "min_cost", "spread", rollout_transport, "tip", "pose"),
    "seat_near": ("v0.11-seat-near", "min_cost", "spread", rollout_transport, "tip", "seat"),
    "box_seat": ("v0.12-box-seat", "min_cost", "spread", rollout_transport, "tip", "seat"),
    "box_pose": ("v0.12-box-pose", "min_cost", "spread", rollout_transport, "tip", "pose"),
    "yaw_seat": ("v0.13-yaw-seat", "min_cost", "spread", rollout_transport, "tip", "seat"),
    "yaw_sync": ("v0.14-yaw-sync", "min_cost", "spread", rollout_transport, "tip", "sync"),
    "yaw_meter": ("v0.15-yaw-meter", "min_cost", "spread", rollout_transport, "tip", "meter"),
    "yaw_seal": ("v0.16-yaw-seal", "min_cost", "spread", rollout_transport, "tip", "seal"),
    "yaw_load": ("v0.17-yaw-load", "min_cost", "spread", rollout_transport, "tip", "load"),
    "yaw_pace": ("v0.18-yaw-pace", "min_cost", "spread", rollout_transport, "tip", "pace"),
    "yaw_carry": ("v0.18-yaw-carry", "min_cost", "spread", rollout_transport, "tip", "carry"),
    "yaw_wrap": ("v0.19-yaw-wrap", "min_cost", "spread", rollout_transport, "tip", "wrap"),
    "yaw_live": ("v0.20-yaw-live", "min_cost", "spread", rollout_transport, "tip", "live"),
}

# Arm spacing at or under twice the contact window. Not fit to the cube.
PLACE_GRID = {
    "bisect": (0.024, 7, "all"),
    "bisect_wide": (0.048, 9, "all"),
    "bisect_mask": (0.024, 7, "support"),
    "bisect_near": (0.024, 7, "near"),
    "pose_near": (0.024, 7, "near"),
    "pose_mask": (0.024, 7, "support"),
    "seat_near": (0.024, 7, "near"),
    "box_seat": (0.024, 7, "support", "box"),
    "box_pose": (0.024, 7, "support", "box"),
    "yaw_seat": (0.024, 7, "support", "box", 8),
    "yaw_sync": (0.024, 7, "support", "box", 8),
    "yaw_meter": (0.024, 7, "support", "box", 8),
    "yaw_seal": (0.024, 7, "support", "box", 8),
    "yaw_load": (0.024, 7, "support", "box", 8),
    "yaw_pace": (0.024, 7, "support", "box", 8),
    "yaw_carry": (0.024, 7, "support", "box", 8),
    "yaw_wrap": (0.024, 7, "support", "box", 8),
    "yaw_live": (0.024, 7, "support", "box", 8),
}

DEV_CUBE = {
    "name": "dev_cube",
    "shape": "cube",
    "size": 0.02,
    "mass": 0.05,
    "mu": 1.0,
    "xy": (0.0, 0.0),
    "mu_table": 0.8,
}


def _no_pose(dt: float) -> dict:
    return {
        "dt": dt,
        "pass": False,
        "dz": None,
        "drift": None,
        "table_normal": None,
        "hand_contacts": 0,
        "exploded": False,
        "z_rest": None,
        "z_end": None,
        "lift_t0": None,
        "cap_fired": False,
        "tracked": None,
        "first_motion_t": None,
        "reason": "no_surface_pose",
        "trace": {"t": [], "phase": [], "z": [], "x": [], "y": [], "n": [], "tips": [], "arm": []},
    }


def run(law_key: str, obj: dict) -> dict:
    law_name, select, clearance_kind, rollout, contact, arrive = LAWS[law_key]
    t0 = time.time()
    syn = derive()
    quat = mount_quat()
    rule = friction_rule()
    m, d, info = build(obj, quat, dt=0.001)
    t_solve0 = time.time()
    if law_key in PLACE_GRID:
        from handlaw.place import place_tips
        spec = PLACE_GRID[law_key]
        span, steps, keep = spec[:3]
        surface = spec[3] if len(spec) > 3 else "tip"
        yaw_steps = spec[4] if len(spec) > 4 else 1
        plan = place_tips(
            m, d, syn, obj, rule, span, steps, keep=keep,
            surface=surface, yaw_steps=yaw_steps,
        )
    else:
        plan = solve(m, d, syn, obj, effect="lift", rule=rule, select=select, contact=contact)
    t_solve = time.time() - t_solve0
    clearance = None
    if plan["chosen"] is not None and clearance_kind == "plain":
        clearance = find_clearance(m, d, plan["maps"], syn, plan)
    elif plan["chosen"] is not None and clearance_kind == "spread":
        clearance = find_transport_clearance(m, d, plan["maps"], syn, plan)
    plan = dict(plan)
    plan["arrive"] = arrive
    if clearance is not None:
        plan["clearance"] = clearance
    predicted = bool(plan["predicted"])
    if plan["chosen"] is None:
        out_1 = _no_pose(0.001)
        info5 = {"arm_force": info["arm_force"], "dt": 0.0005}
        out_5 = _no_pose(0.0005)
    else:
        out_1 = rollout(m, d, syn, obj, plan)
        m5, d5, info5 = build(obj, quat, dt=0.0005)
        out_5 = rollout(m5, d5, syn, obj, plan)
    both = bool(out_1["pass"] and out_5["pass"])
    result = {
        "law": law_name,
        "frozen": False,
        "source_hash": source_hash(),
        "friction_rule": rule,
        "mount": {"name": mount_quat.name, "scores_dz": mount_quat.scores, "quat": quat.tolist()},
        "synergy": {
            "k": syn["k"],
            "var_frac": syn["var_frac"].tolist(),
            "q_open": syn["q_open"].tolist(),
        },
        "plant": info,
        "plant_0p5ms": {"arm_force": info5["arm_force"], "dt": info5["dt"]},
        "object": obj,
        "clearance": clearance,
        "prediction": {
            "pass": predicted,
            "wrench": plan["wrench"],
            "chosen": plan["chosen"],
            "nearest_dist": plan["nearest"]["dist"],
            "n_tested": plan["n_tested"],
            "n_contact_poses": plan["n_contact_poses"],
            "n_spear": plan.get("n_spear"),
            "n_table": plan.get("n_table"),
            "n_self": plan.get("n_self"),
            "support_hist": plan.get("support_hist"),
            "select": plan.get("select"),
            "contact": plan.get("contact"),
            "frame": plan["frame"],
        },
        "outcome_1ms": out_1,
        "outcome_0p5ms": out_5,
        "both_dt_pass": both,
        "prediction_correct": predicted == both,
        "solve_s": t_solve,
        "wall_s": time.time() - t0,
    }
    return _jsonable(result)


def _brief(result):
    pred = result["prediction"]
    print("law", result["law"], "hash", result["source_hash"], flush=True)
    print("tested", pred["n_tested"], "contact_poses", pred["n_contact_poses"],
          "spear", pred.get("n_spear"), "table", pred.get("n_table"),
          "self", pred.get("n_self"),
          "hist", pred.get("support_hist"), "select", pred.get("select"),
          "contact", pred.get("contact"),
          "predicted", pred["pass"],
          "margin", None if not pred["chosen"] else round(pred["chosen"]["margin"], 3),
          "digits", None if not pred["chosen"] else pred["chosen"]["digits"],
          "yaw", None if not pred["chosen"] else round(float(pred["chosen"].get("yaw") or 0.0), 3),
          "s", None if not pred["chosen"] else [round(v, 3) for v in pred["chosen"]["s"]],
          flush=True)
    if result.get("clearance"):
        c = result["clearance"]
        print("clearance_h", c.get("h"), "found", c.get("found"),
              "worst", c.get("worst"), "spread", c.get("spread"), flush=True)
    for label, key in (("1ms", "outcome_1ms"), ("0.5ms", "outcome_0p5ms")):
        o = result[key]
        print(label, "pass", o["pass"], "dz", o["dz"], "tableF", o["table_normal"],
              "hand", o["hand_contacts"], "drift", o["drift"],
              "lift_t0", o.get("lift_t0"), "z_grasp", o.get("z_at_grasp"),
              "z_meas", o.get("z_meas"),
              "arm_err", o.get("arm_err"), "cap", o.get("cap_fired"),
              "tracked", o.get("tracked"), "first_motion", o.get("first_motion_t"),
              "exploded", o["exploded"], flush=True)
    print("both", result["both_dt_pass"], "prediction_correct", result["prediction_correct"],
          "solve_s", round(result["solve_s"], 1), "wall_s", round(result["wall_s"], 1), flush=True)


def main():
    law_key = sys.argv[1]
    obj = DEV_CUBE
    result = run(law_key, obj)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"explore_cube_{law_key}.json"
    path.write_text(json.dumps(result, indent=2))
    _brief(result)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
