"""First exploratory lift. Not a sealed battery. Not a frozen law."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from handlaw.constants import RESULT_DIR
from handlaw.plant import build, friction_rule, mount_quat
from handlaw.rollout import rollout
from handlaw.solve import solve
from handlaw.synergy import derive


def source_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "maps"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run_lift(obj: dict) -> dict:
    t0 = time.time()
    syn = derive()
    quat = mount_quat()
    rule = friction_rule()
    m, d, info = build(obj, quat, dt=0.001)
    t_solve0 = time.time()
    plan = solve(m, d, syn, obj, effect="lift", rule=rule)
    t_solve = time.time() - t_solve0
    # Prediction is fixed before either rollout.
    predicted = bool(plan["predicted"])
    out_1 = rollout(m, d, syn, obj, plan)
    m5, d5, info5 = build(obj, quat, dt=0.0005)
    out_5 = rollout(m5, d5, syn, obj, plan)
    both = bool(out_1["pass"] and out_5["pass"])
    result = {
        "law": "v0.3-explore",
        "frozen": False,
        "source_hash": source_hash(),
        "friction_rule": rule,
        "mount": {"name": mount_quat.name, "scores_dz": mount_quat.scores, "quat": quat.tolist()},
        "synergy": {
            "k": syn["k"],
            "eig": syn["eig"].tolist(),
            "var_frac": syn["var_frac"].tolist(),
            "q_open": syn["q_open"].tolist(),
            "open_spread": syn["open_spread"],
            "U0": syn["U"][:, 0].tolist(),
        },
        "plant": info,
        "plant_0p5ms": {"arm_force": info5["arm_force"], "dt": info5["dt"]},
        "object": obj,
        "prediction": {
            "pass": predicted,
            "wrench": plan["wrench"],
            "chosen": plan["chosen"],
            "nearest_dist": plan["nearest"]["dist"],
            "n_tested": plan["n_tested"],
            "n_contact_poses": plan["n_contact_poses"],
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


def main():
    obj = {
        "name": "dev_cube",
        "shape": "cube",
        "size": 0.02,
        "mass": 0.05,
        "mu": 1.0,
        "xy": (0.0, 0.0),
        "mu_table": 0.8,
    }
    result = run_lift(obj)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "explore_cube_v03.json"
    path.write_text(json.dumps(result, indent=2))
    pred = result["prediction"]
    print("hash", result["source_hash"], "mount", result["mount"]["name"], result["mount"]["scores_dz"])
    print("friction", result["friction_rule"], "synergy k", result["synergy"]["k"],
          "var", [round(v, 3) for v in result["synergy"]["var_frac"]])
    print("arm_force", round(result["plant"]["arm_force"], 2), "hand_mass", round(result["plant"]["hand_mass"], 3))
    print("tested", pred["n_tested"], "contact_poses", pred["n_contact_poses"],
          "nearest_mm", None if pred["nearest_dist"] is None else round(1000 * pred["nearest_dist"], 1))
    print("predicted", pred["pass"], "chosen_margin", None if not pred["chosen"] else round(pred["chosen"]["margin"], 3))
    for label, key in (("1ms", "outcome_1ms"), ("0.5ms", "outcome_0p5ms")):
        o = result[key]
        print(label, "pass", o["pass"], "dz", o["dz"], "tableF", o["table_normal"],
              "hand", o["hand_contacts"], "drift", o["drift"], "exploded", o["exploded"],
              "zrest", o["z_rest"], "zend", o["z_end"])
    print("both", result["both_dt_pass"], "prediction_correct", result["prediction_correct"],
          "solve_s", round(result["solve_s"], 1), "wall_s", round(result["wall_s"], 1))
    print("wrote", path)


if __name__ == "__main__":
    main()
