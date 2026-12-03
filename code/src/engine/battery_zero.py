"""Zero-shot battery. One frozen config, six tasks, three bodies.

The spec below is the freeze. --hash prints it and does not roll anything out.
A scored mode aborts if the balance-law sources or the frozen k have moved.
A failed cell stays in the record. Nothing in this file retunes after a result.
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import hashlib
import json
import os
import subprocess
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
BAL = _REPO
BAL_SRC = os.path.join(BAL, "src")
# BATTERY_OUT redirects the record (reproductions must not append to the scored v1 file).
OUT = os.environ.get("BATTERY_OUT") or os.path.join(ROOT, "results", "generalize_auto", "battery_v1.json")
# BATTERY_REPRO=1: a labelled reproduction. Source-hash and formula mismatches are recorded, not fatal.
REPRO = os.environ.get("BATTERY_REPRO") == "1"
SCENE_DIR = os.path.join(ROOT, "results", "generalize_auto", "scenes")
RENDER_DIR = os.path.join(ROOT, "results", "generalize_auto", "renders")
if os.environ.get("BATTERY_OUT"):
    RENDER_DIR = os.path.join(os.path.dirname(os.environ["BATTERY_OUT"]), "renders")
PY = sys.executable

FROZEN_SOURCES = {
    "law.py": "d9068f4255a96a939d4a051fa44460c56758b70124a7f4a796b3dab0492b56db",
    "sim.py": "b12eacbbf9a2d740d6f61221a022f7f85f70a5553f8f3dcf5d96466ef9b8a717",
    "body.py": "3c45bcfbdaec1eab411f6714f8c2cffc2473accef15b64453c610c653bded157",
    "geom.py": "eb48580a6eefbc986cbcf161ba18a745f738261f7ae2938a5b3164650a5d4db8",
}

# Pushes already used by balance-law. The battery refuses any match on
# (force, duration, direction), with or without an extra condition.
FORBIDDEN = [
    ("D1", 50, 0.15, (1, 0, 0)), ("D2", 50, 0.15, (-1, 0, 0)),
    ("D3", 120, 0.15, (1, 0, 0)), ("D4", 120, 0.15, (-1, 0, 0)),
    ("D5", 160, 0.15, (0, 1, 0)), ("D6", 70, 0.15, (1, 0, 0)),
    ("D7", 0, 0.15, (0, 0, 0)),
    ("H01", 90, 0.12, (1, 0, 0)), ("H02", 160, 0.10, (-1, 0, 0)),
    ("H03", 70, 0.18, (0, -1, 0)), ("H04", 80, 0.12, (0.707, 0.707, 0)),
    ("H05", 100, 0.15, (1, 0, 0)), ("H06", 80, 0.15, (1, 0, 0)),
    ("H07", 50, 0.15, (1, 0, 0)), ("H08", 50, 0.15, (-1, 0, 0)),
    ("H09", 60, 0.15, (1, 0, 0)), ("H10", 0, 0.15, (0, 0, 0)),
    ("H11", 50, 0.15, (1, 0, 0)), ("H12", 40, 0.15, (0, 1, 0)),
    ("H13", 90, 0.12, (1, 0, 0)), ("H14", 80, 0.15, (1, 0, 0)),
    ("H15", 60, 0.15, (1, 0, 0)), ("H16", 180, 0.12, (1, 0, 0)),
    ("H17", 180, 0.12, (1, 0, 0)),
    ("N01", 40, 0.20, (1, 0, 0)), ("N02", 100, 0.08, (1, 0, 0)),
    ("N03", 140, 0.12, (-1, 0, 0)), ("N04", 55, 0.16, (0, 1, 0)),
    ("N05", 90, 0.10, (1, -1, 0)), ("N06", 60, 0.12, (1, 0, 0)),
    ("N07", 90, 0.10, (-1, 0, 0)), ("N08", 70, 0.12, (1, 0, 0)),
    ("N09", 30, 0.15, (-1, 0, 0)), ("N10", 40, 0.12, (0, 1, 0)),
    ("N11", 0, 0.15, (0, 0, 0)), ("N12", 80, 0.10, (1, 0, 0)),
    ("N13", 30, 0.12, (0, -1, 0)), ("N14", 50, 0.15, (1, 0, 0)),
    ("N15", 70, 0.12, (1, 0, 0)), ("N16", 110, 0.10, (-1, 0, 0)),
    ("N17", 140, 0.15, (1, 0, 0)),
]

SPEC = {
    "name": "battery_v1",
    "formula": "lipm-v6",
    "balance_k": 1.0,
    "balance_margin": 0.0,
    "balance_method": "law",
    "gate_at_freeze": {"improved": False, "passes": 3, "correct": 4, "n": 7},
    "bodies": ["G1", "H1", "T1"],
    "pushes": [
        {"id": "B1", "push": [45, 0.11, [1, 0, 0]], "name": "forward"},
        {"id": "B2", "push": [45, 0.11, [-1, 0, 0]], "name": "backward"},
        {"id": "B3", "push": [45, 0.11, [0, 1, 0]], "name": "left"},
        {"id": "B4", "push": [45, 0.11, [0, -1, 0]], "name": "right"},
    ],
    "push_pass": "Trial.run ok under the balance thresholds, flat scene, native timestep. The task passes only if all four directions pass.",
    "reach_targets_m": {"A": [0.22, -0.16, 0.04], "B": [0.16, 0.12, -0.06]},
    "reach_tol_m": 0.03,
    "reach_hold_s": 0.20,
    "omega_servo": 60.0,
    "k_cp": 0.25,
    "k_trunk": 0.5,
    "reach_tscale_at_z0": 0.87,
    "reach_pass": "ReachTask rollout valid at 1 ms and 0.5 ms. Both targets.",
    "box_mass_kg": 0.20,
    "box_half_m": 0.04,
    "box_offset_m": [0.28, -0.16, 0.04],
    "box_push_m": 0.15,
    "box_pass": "box moves at least 0.10 m in +x, lateral shift at most 0.08 m, bottom stays within 0.03 m of its start height, torso_link up at least 0.9, COM drop under 0.35 m. Both timesteps.",
    "strike": {"tee": "raised", "shift_z_m": 0.12, "amp": 0.6, "tscale": 1.02, "omega": 20.0, "aim_cap": 0.30},
    "strike_pass": "raised tee only, existing impact grade valid at both timesteps. Graded direction stays (0, 0).",
    "step_height_m": 0.04,
    "step_half_m": [0.10, 0.15, 0.02],
    "step_gap_m": 0.08,
    "step_reach_m": 0.02,
    "step_horizon_s": 4.0,
    "step_pass": "swing foot body comes within 0.06 m of the box center and at least 0.025 m above its start, then returns within 0.08 m and 0.02 m of its start height, and the balance stand rule passes at the end.",
    "stack": "same two light boxes and the same place-point grade as the closed stack. Servo is the reach default 60, z is zero, tscale is 0.87. The closed 0/4 run is a different config and is not replaced.",
    "dual_dt": [0.001, 0.0005],
    "no_search": True,
}


def spec_hash():
    blob = json.dumps(SPEC, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _file_hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _sources():
    out = {}
    for name in FROZEN_SOURCES:
        out[name] = _file_hash(os.path.join(BAL_SRC, "balance_law", name))
    return out


def _forbid_ok():
    banned = set()
    for _i, force, dur, direction in FORBIDDEN:
        banned.add((float(force), round(float(dur), 5), tuple(direction)))
    for item in SPEC["pushes"]:
        force, dur, direction = item["push"]
        key = (float(force), round(float(dur), 5), tuple(direction))
        if key in banned:
            raise SystemExit(f"push {item['id']} matches a balance-law push")
    return True


def check_freeze():
    _forbid_ok()
    live = _sources()
    drift = [name for name, pinned in FROZEN_SOURCES.items() if live[name] != pinned]
    text = open(os.path.join(BAL_SRC, "balance_law", "run.py")).read()
    if 'FORMULA = "lipm-v6"' not in text:
        drift.append("run.py:FORMULA")
    if drift and not REPRO:
        raise SystemExit(f"balance sources changed before the run: {drift}")
    if drift:
        print("REPRO_DRIFT", drift, json.dumps(live), flush=True)
    frozen = json.load(open(os.path.join(BAL, "results", "balance", "lipm-v6", "frozen.json")))
    k = float(frozen["frozen"]["law"]["params"]["k"])
    if abs(k - 1.0) > 1e-12:
        raise SystemExit(f"frozen law k is {k}")
    gate = json.load(open(os.path.join(BAL, "results", "balance", "lipm-v6", "gate.json")))
    return live, gate


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return float(value)
    mod = type(value).__module__
    if mod == "numpy":
        item = getattr(value, "item", None)
        if item is not None and value.shape == ():
            return _clean(item())
        if item is not None:
            return _clean(value.tolist())
    return str(value)


def _load_doc():
    if not os.path.exists(OUT):
        return {"spec_hash": spec_hash(), "rows": []}
    doc = json.load(open(OUT))
    if doc.get("spec_hash") != spec_hash():
        raise SystemExit("existing battery file has a different spec hash")
    return doc


def _save(doc):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    json.dump(_clean(doc), open(tmp, "w"), indent=1)
    os.replace(tmp, OUT)


def _done(doc):
    return {r["key"] for r in doc["rows"]}


def _add(doc, row):
    row = _clean(row)
    doc["rows"].append(row)
    _save(doc)
    print(f"CELL {row['key']} {row.get('status')} {row.get('reason', '')}", flush=True)


def _clip(stem, Q, frame_dt, scene, lookat):
    import numpy as np
    Q = np.asarray(Q, float)
    if Q.ndim != 2 or len(Q) == 0:
        return None
    frame_dt = float(frame_dt)
    grid = max(frame_dt, 1.0 / 30.0)
    if frame_dt < grid - 1e-9 and len(Q) > 1:
        n = int(round((len(Q) - 1) * frame_dt / grid)) + 1
        idx = np.clip(np.round(np.arange(n) * grid / frame_dt).astype(int), 0, len(Q) - 1)
        Q = Q[idx]
        frame_dt = grid
    os.makedirs(RENDER_DIR, exist_ok=True)
    path = os.path.join(RENDER_DIR, stem + ".npz")
    np.savez(path, Q=Q, dt=np.array(frame_dt), scene=np.array(str(scene)),
             lookat=np.asarray(lookat, float), kind=np.array("bat"))
    return path


def _unsupported(doc, key, task, robot, reason, **extra):
    row = dict(key=key, task=task, robot=robot, status="UNSUPPORTED", reason=reason, ok=False)
    row.update(extra)
    _add(doc, row)


def _fail(doc, key, task, robot, reason, **extra):
    row = dict(key=key, task=task, robot=robot, status="FAIL", reason=reason, ok=False)
    row.update(extra)
    _add(doc, row)


def _meshdir(spec, src):
    md = spec.meshdir or ""
    if os.path.isabs(md) and os.path.isdir(md):
        return
    base = os.path.dirname(src)
    candidate = os.path.join(base, md) if md else os.path.join(base, "assets")
    if not os.path.isdir(candidate):
        assets = os.path.join(base, "assets")
        candidate = assets if os.path.isdir(assets) else base
    spec.meshdir = candidate


def _write_xml(spec, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    spec.compile()
    tmp = path + f".{os.getpid()}.tmp"
    open(tmp, "w").write(spec.to_xml())
    os.replace(tmp, path)
    return path


def _robot_mjcf(robot):
    import branch_i as BI
    import throw as T
    return T.CFG[robot].get("mjcf") or BI.ROBOTS[robot]["mjcf"]


def _hand_body(robot):
    return {"G1": "right_wrist_yaw_link", "H1": "right_elbow_link", "T1": "right_hand_link"}[robot]


def build_objects(robot, objects, surfaces, tag, pairs=False):
    """Scene XML under this worktree. Does not call balance-law write_scene."""
    import mujoco
    src = _robot_mjcf(robot)
    desc = json.dumps(dict(robot=robot, src=src, objects=objects, surfaces=surfaces, pairs=pairs), sort_keys=True)
    name = tag or hashlib.sha256(desc.encode()).hexdigest()[:10]
    path = os.path.join(SCENE_DIR, f"{robot}_{name}.xml")
    if os.path.exists(path):
        return path
    spec = mujoco.MjSpec.from_file(src)
    _meshdir(spec, src)
    for s in surfaces:
        b = spec.worldbody.add_body(name=s["name"], pos=s["pos"])
        g = b.add_geom(name=s["name"] + "_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=s["size"], rgba=s["rgba"], mass=0.0)
        g.solref = [0.002, 1.0]
        g.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
    kinds = dict(ball=mujoco.mjtGeom.mjGEOM_SPHERE, box=mujoco.mjtGeom.mjGEOM_BOX)
    for o in objects:
        b = spec.worldbody.add_body(name=o["name"], pos=o["pos"])
        b.add_freejoint(name=o["name"] + "_free")
        g = b.add_geom(name=o["name"] + "_geom", type=kinds[o["kind"]], size=list(o["size"]) + [0] * (3 - len(o["size"])),
                       mass=float(o["mass"]), rgba=o["rgba"])
        g.solref = [0.002, 1.0]
        g.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
        if o.get("graspable", True):
            e = spec.add_equality(name=f"grasp_{o['name']}", type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=_hand_body(robot), name2=o["name"])
            e.active = False
    pad = [v for o in objects for v in (list(o["pos"]) + [1, 0, 0, 0])]
    for k in spec.keys:
        k.qpos = list(k.qpos) + pad
        if len(k.qvel):
            k.qvel = list(k.qvel) + [0.0] * (6 * len(objects))
    _write_xml(spec, path)
    if pairs:
        _add_push_pairs(path, robot, objects[0]["name"] + "_geom")
    return path


def _add_push_pairs(path, robot, box_geom):
    import mujoco
    m = mujoco.MjModel.from_xml_path(path)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
    if sid < 0:
        raise RuntimeError("no right_palm for the push pair")
    bid = int(m.site_bodyid[sid])
    names = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == bid:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if nm:
                names.append(nm)
    if not names:
        raise RuntimeError("palm body has no geom to pair with the box")
    spec = mujoco.MjSpec.from_file(path)
    _meshdir(spec, _robot_mjcf(robot))
    for i, name in enumerate(names):
        p = spec.add_pair()
        p.name = f"pushpair_{i}"
        p.geomname1 = name
        p.geomname2 = box_geom
        p.condim = 3
        p.friction[:] = [1.0, 1.0, 0.005, 0.0001, 0.0001]
        p.solref[:] = [0.002, 1.0]
        p.margin = 0.0
    _write_xml(spec, path)


def build_step_scene(robot, toe_x, tag):
    """A 4 cm box in front of the toes. Written only under this worktree."""
    import mujoco
    import branch_i as BI
    h = float(SPEC["step_height_m"])
    hx, hy, hz = SPEC["step_half_m"]
    gap = float(SPEC["step_gap_m"])
    cx = float(toe_x) + gap + hx
    src = BI.ROBOTS[robot]["mjcf"]
    path = os.path.join(SCENE_DIR, f"{robot}_step_{tag}.xml")
    spec = mujoco.MjSpec.from_file(src)
    _meshdir(spec, src)
    g = spec.worldbody.add_geom()
    g.name = "stair"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size[:] = [hx, hy, hz]
    g.pos[:] = [cx, 0.0, hz]
    g.friction[0] = 1.0
    foot_names = []
    pairs = list(spec.pairs)
    ref = pairs[0] if pairs else None
    for p in pairs:
        if p.geomname2 == "floor":
            foot_names.append(p.geomname1)
        elif p.geomname1 == "floor":
            foot_names.append(p.geomname2)

    def add_pair(a, b, name):
        p = spec.add_pair()
        p.name = name
        p.geomname1 = a
        p.geomname2 = b
        p.condim = 3 if ref is None else int(ref.condim)
        if ref is not None:
            p.friction[:] = ref.friction
            p.solref[:] = ref.solref
        p.margin = 0.0

    if foot_names:
        for i, name in enumerate(sorted(set(foot_names))):
            add_pair(name, "stair", f"stairpair_{i}")
    else:
        g.contype = 1
        g.conaffinity = 1
    _write_xml(spec, path)
    rect = (cx - hx, cx + hx, -hy, hy, h)
    return path, rect


def _patch_plant():
    import branch_i as BI
    from engine import core
    from tasks.reach import ReachTask
    if getattr(ReachTask, "_battery_patched", False):
        return

    def plant(self, demand, dt=core.DT_OPT, fresh=False):
        S = ReachTask._plant_orig(self, demand, dt=dt, fresh=fresh)
        BI.apply_dt(S, dt)
        if abs(float(S["m"].opt.timestep) - float(dt)) > 1e-12:
            raise SystemExit(f"timestep {S['m'].opt.timestep} != {dt}")
        return S

    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = plant
    ReachTask._battery_patched = True


def _classify(exc):
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if "landing_par" in low or "balance_tuning" in low or "no right_palm" in low or "right_palm" in low and "assert" in low:
        return "UNSUPPORTED", text
    if isinstance(exc, KeyError) and "T1" in text:
        return "UNSUPPORTED", text
    if isinstance(exc, FileNotFoundError):
        return "UNSUPPORTED", text
    return "FAIL", text


def run_push():
    sys.path.insert(0, BAL_SRC)
    import numpy as np
    from balance_law.body import prepare
    from balance_law.law import predict
    from balance_law.sim import Trial
    import branch_i as BI
    doc = _load_doc()
    have = _done(doc)
    thresholds = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)
    for robot in SPEC["bodies"]:
        if all(f"push|{robot}|{item['id']}" in have for item in SPEC["pushes"]):
            print(f"SKIP push {robot}", flush=True)
            continue
        try:
            S, facts = prepare(robot, {})
        except Exception as exc:
            status, reason = _classify(exc)
            for item in SPEC["pushes"]:
                key = f"push|{robot}|{item['id']}"
                if key in have:
                    continue
                row = dict(key=key, task="push", robot=robot, status=status, reason=reason, ok=False, push=item["id"])
                _add(doc, row)
                have.add(key)
            continue
        scene = BI.ROBOTS[robot]["mjcf"]
        for item in SPEC["pushes"]:
            key = f"push|{robot}|{item['id']}"
            if key in have:
                continue
            try:
                pred = predict(facts, {}, item["push"])
                trial = Trial(S, facts, {}, "law", 1.0, 0.0)
                if abs(trial.k - 1.0) > 1e-12:
                    raise SystemExit("k moved")
                out = trial.run(item["push"], horizon=2.5, t_push=0.5, thresholds=thresholds, record_q=True)
                look = [float(S["q_settled"][0]), float(S["q_settled"][1]), 0.8]
                clip = _clip(f"bat_push_{robot}_{item['name']}", out.get("q"), out.get("dt_q") or 0.033, scene, look)
                ok = bool(out["ok"])
                _add(doc, dict(key=key, task="push", robot=robot, push=item["id"], name=item["name"],
                               status="PASS" if ok else "FAIL", ok=ok, reason=out["reason"],
                               decision=out["decision"], n_steps=out["n_steps"], end_v=out["end_v"],
                               pred_choice=pred.get("choice"), pred_recoverable=bool(pred.get("recoverable")),
                               clip=clip))
            except Exception as exc:
                status, reason = _classify(exc)
                _add(doc, dict(key=key, task="push", robot=robot, push=item["id"], status=status, reason=reason, ok=False))
            have.add(key)


class StepTrial:
    """The task asks for one step onto the box and one step back.

    The body uses lipm-v6's own step tracker. The target is not moved onto
    the capture point. k stays 1.
    """

    def __init__(self, trial, swing, box_xy, home_xy):
        self.trial = trial
        self.swing = swing
        self.box_xy = box_xy
        self.home_xy = home_xy
        self.samples = []
        self.t_clear = None
        self.t_back = None
        trial._battery_step = self
        trial._law = self._law

    def _law(self, q, d, obs, t, e_xi):
        from balance_law.sim import Trial
        from balance_law.law import _step_time
        tr = self.trial
        kind = Trial._law(tr, q, d, obs, t, e_xi)
        foot = next(f for f in tr.facts["feet"] if f["side"] == self.swing)
        p = tr._foot_body_pos(d, foot)
        self.samples.append((float(t), float(p[0]), float(p[1]), float(p[2]), int(tr.n_steps)))
        if tr.step is not None:
            return kind
        if tr.n_steps == 0 and t >= 0.40:
            dist = float(abs(self.box_xy[0] - foot["center"][0]) + abs(self.box_xy[1] - foot["center"][1]))
            tr._start_step(d, self.box_xy, self.swing, _step_time(tr.facts, max(dist, 1e-3)))
            return "step"
        if tr.n_steps == 1 and self.t_back is None:
            if self.t_clear is None:
                self.t_clear = float(t)
            if t >= self.t_clear + 0.30:
                dist = float(abs(self.home_xy[0] - foot["center"][0]) + abs(self.home_xy[1] - foot["center"][1]))
                tr._start_step(d, self.home_xy, self.swing, _step_time(tr.facts, max(dist, 1e-3)))
                self.t_back = float(t)
                return "step"
        return kind


def _grade_step(samples, box_xy, home_xy, stood):
    if not samples:
        return False, "NO_SAMPLES"
    z0 = samples[0][3]
    onto_i = None
    for i, (t, x, y, z, _n) in enumerate(samples):
        if ((x - box_xy[0]) ** 2 + (y - box_xy[1]) ** 2) ** 0.5 <= 0.06 and z >= z0 + 0.025:
            onto_i = i
            break
    if onto_i is None:
        return False, "NOT_ON_BOX"
    for t, x, y, z, _n in samples[onto_i:]:
        if ((x - home_xy[0]) ** 2 + (y - home_xy[1]) ** 2) ** 0.5 <= 0.08 and abs(z - z0) <= 0.02:
            if stood:
                return True, None
            return False, "STOOD_FAIL"
    return False, "NOT_OFF_BOX"


def run_step():
    sys.path.insert(0, BAL_SRC)
    import numpy as np
    from balance_law.body import prepare, discover, _load
    from balance_law.sim import Trial
    import branch_i as BI
    doc = _load_doc()
    have = _done(doc)
    thresholds = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)
    for robot in SPEC["bodies"]:
        key = f"step|{robot}"
        if key in have:
            continue
        try:
            S0, facts0 = prepare(robot, {})
            soles = [f["sole"]["pts"] for f in facts0["feet"] if f["sole"] is not None]
            if not soles:
                _unsupported(doc, key, "step", robot, "no sole")
                continue
            toe = max(float(np.max(p[:, 0])) for p in soles)
            path, rect = build_step_scene(robot, toe, f"{toe:.3f}")
            S = _load(robot, path)
            BI.settle(S)
            facts = discover(S)
            facts["stair_rect"] = rect
            cx = 0.5 * (rect[0] + rect[1])
            cy = 0.5 * (rect[2] + rect[3])
            box_xy = np.array([cx, cy], float)
            best = None
            for f in facts["feet"]:
                if f["reach"] is None or len(f["reach"]) == 0:
                    continue
                world = np.asarray(f["reach"], float) + np.asarray(f["hip_xy"], float)
                dist = np.linalg.norm(world - box_xy, axis=1)
                j = int(np.argmin(dist))
                if best is None or float(dist[j]) < best[0]:
                    best = (float(dist[j]), f["side"])
            if best is None or best[0] > float(SPEC["step_reach_m"]):
                reason = "box center is outside the sampled foot reach"
                q = S["q_settled"]
                clip = _clip(f"bat_step_{robot}", [q], 1.0, path, [float(q[0]), float(q[1]), 0.7])
                _unsupported(doc, key, "step", robot, reason, reach_m=None if best is None else best[0], scene=path, clip=clip)
                continue
            swing = best[1]
            foot = next(f for f in facts["feet"] if f["side"] == swing)
            import mujoco
            d = mujoco.MjData(S["m"])
            d.qpos[:] = S["q_settled"]
            mujoco.mj_forward(S["m"], d)
            trial = Trial(S, facts, {}, "law", 1.0, 0.0)
            home = trial._foot_body_pos(d, foot)
            home_xy = np.array(home[:2], float)
            StepTrial(trial, swing, box_xy, home_xy)
            out = trial.run([0, 0.11, [0, 0, 0]], horizon=float(SPEC["step_horizon_s"]), t_push=0.5,
                            thresholds=thresholds, record_q=True)
            holder = trial._battery_step
            ok, why = _grade_step(holder.samples, box_xy, home_xy, bool(out["ok"]))
            reason = None if ok else (why or out["reason"])
            clip = _clip(f"bat_step_{robot}", out.get("q"), out.get("dt_q") or 0.033, path,
                         [float(cx), 0.0, 0.7])
            _add(doc, dict(key=key, task="step", robot=robot, status="PASS" if ok else "FAIL", ok=ok,
                           reason=reason, stand_ok=bool(out["ok"]), stand_reason=out["reason"],
                           swing=swing, reach_m=best[0], n_steps=out["n_steps"], clip=clip, scene=path))
        except Exception as exc:
            status, reason = _classify(exc)
            traceback.print_exc()
            _add(doc, dict(key=key, task="step", robot=robot, status=status, reason=reason, ok=False))


def _reach_z(task, S, demand):
    import numpy as np
    n = task.n_params(S, demand)
    return np.zeros(n)


def _torso_up(m, d):
    import mujoco
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if tb < 0:
        return 0.0
    return float(d.xmat[tb].reshape(3, 3)[2, 2])


def run_reach():
    import numpy as np
    from engine import core
    from tasks.reach import ReachTask
    _patch_plant()
    doc = _load_doc()
    have = _done(doc)
    for robot in SPEC["bodies"]:
        for name, target in SPEC["reach_targets_m"].items():
            for dt in SPEC["dual_dt"]:
                key = f"reach|{robot}|{name}|{dt}"
                if key in have:
                    continue
                tag = "1ms" if abs(dt - 0.001) < 1e-9 else "05ms"
                try:
                    if robot not in core.LANDING_PAR:
                        _unsupported(doc, key, "reach", robot, "core.LANDING_PAR has no entry for this body")
                        continue
                    task = ReachTask(robot)
                    demand = dict(task.demand_default(), target=list(target), tol=SPEC["reach_tol_m"], hold=SPEC["reach_hold_s"])
                    if "omega_servo" in demand:
                        raise SystemExit("the demand set a servo")
                    S = task.plant(demand, dt=dt)
                    z = _reach_z(task, S, demand)
                    p = task.unpack(S, demand, z)
                    if abs(float(p["tscale"]) - 0.87) > 1e-9:
                        raise SystemExit(f"tscale {p['tscale']} is not the z=0 value")
                    rec = task.rollout(S, demand, p, record=True)
                    scene = _robot_mjcf(robot)
                    trace = rec.get("extra", {}).get("trace")
                    clip = None
                    if trace:
                        clip = _clip(f"bat_reach_{robot}_{name}_{tag}", trace, 10 * dt, scene,
                                     [float(S["q_settled"][0]) + 0.2, float(S["q_settled"][1]), 0.8])
                    ok = bool(rec["valid"])
                    _add(doc, dict(key=key, task="reach", robot=robot, target=name, dt=dt,
                                   status="PASS" if ok else "FAIL", ok=ok, reason=",".join(rec["reasons"]),
                                   dmin=rec["extra"].get("dmin"), tscale=p["tscale"], clip=clip))
                except Exception as exc:
                    status, reason = _classify(exc)
                    traceback.print_exc()
                    _add(doc, dict(key=key, task="reach", robot=robot, target=name, dt=dt, status=status, reason=reason, ok=False))


def _settled_pelvis(robot):
    import numpy as np
    import mujoco
    import branch_i as BI
    import throw as T
    from engine import core
    S = T.setup(robot, ball=False)
    BI.apply_dt(S, core.DT_OPT)
    BI.settle(S)
    d = mujoco.MjData(S["m"])
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(S["m"], d)
    bid = mujoco.mj_name2id(S["m"], mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return np.array(d.xpos[bid], float), S


def run_box():
    import numpy as np
    import mujoco
    from engine import core, world as W
    from tasks.reach import ReachTask
    W.HAND["T1"] = _hand_body("T1")
    _patch_plant()
    doc = _load_doc()
    have = _done(doc)
    eight = [(0.25, -0.25, 0.73), (0.22, -0.32, 0.73), (0.25, -0.25, 0.75), (0.25, -0.25, 0.63),
             (0.22, -0.25, 0.81), (0.18, -0.22, 0.73), (0.25, -0.28, 0.72)]
    for robot in SPEC["bodies"]:
        try:
            if robot not in core.LANDING_PAR:
                for dt in SPEC["dual_dt"]:
                    key = f"box|{robot}|{dt}"
                    if key not in have:
                        _unsupported(doc, key, "box", robot, "core.LANDING_PAR has no entry for this body")
                continue
            pel, _S = _settled_pelvis(robot)
            off = np.asarray(SPEC["box_offset_m"], float)
            pos = (float(pel[0] + off[0]), float(pel[1] + off[1]), float(off[2]))
            if any(np.allclose(pos, e, atol=1e-6) for e in eight):
                raise SystemExit("box landed on one of the eight")
            half = float(SPEC["box_half_m"])
            obj = dict(name="box", kind="box", size=[half, half, half], mass=float(SPEC["box_mass_kg"]),
                       pos=list(pos), rgba=[0.85, 0.55, 0.15, 1], graspable=False)
            scene = build_objects(robot, [obj], [], "pushbox", pairs=True)
        except Exception as exc:
            status, reason = _classify(exc)
            traceback.print_exc()
            for dt in SPEC["dual_dt"]:
                key = f"box|{robot}|{dt}"
                if key not in have:
                    _add(doc, dict(key=key, task="box", robot=robot, dt=dt, status=status, reason=reason, ok=False))
            continue
        for dt in SPEC["dual_dt"]:
            key = f"box|{robot}|{dt}"
            if key in have:
                continue
            tag = "1ms" if abs(dt - 0.001) < 1e-9 else "05ms"
            try:
                task = ReachTask(robot, scene=scene, objects=[obj], surfaces=[])
                target = [pos[0] + float(SPEC["box_push_m"]), pos[1], pos[2]]
                demand = dict(task.demand_default(), target_world=target, tol=0.05, hold=0.15)
                S = task.plant(demand, dt=dt)
                z = _reach_z(task, S, demand)
                p = task.unpack(S, demand, z)
                d0 = mujoco.MjData(S["m"])
                d0.qpos[:] = S["q_settled"]
                mujoco.mj_forward(S["m"], d0)
                start = task.world(S).pos(d0, "box")
                z0 = float(d0.subtree_com[0][2])
                rec = task.rollout(S, demand, p, record=True)
                q, v = rec["extra"]["final_state"]
                d = mujoco.MjData(S["m"])
                d.qpos[:] = q
                d.qvel[:] = v
                mujoco.mj_forward(S["m"], d)
                end = task.world(S).pos(d, "box")
                dx = float(end[0] - start[0])
                dy = float(end[1] - start[1])
                dz = float((end[2] - half) - (start[2] - half))
                up = _torso_up(S["m"], d)
                fell = float(d.subtree_com[0][2]) < z0 - 0.35
                ok = dx >= 0.10 and abs(dy) <= 0.08 and abs(dz) <= 0.03 and up >= 0.9 and not fell
                reason = None
                if not ok:
                    reason = f"dx={dx:.3f} dy={dy:.3f} dz={dz:.3f} up={up:.2f} fell={fell}"
                trace = rec.get("extra", {}).get("trace")
                clip = _clip(f"bat_box_{robot}_{tag}", trace, 10 * dt, scene, [pos[0], pos[1], 0.6]) if trace else None
                _add(doc, dict(key=key, task="box", robot=robot, dt=dt, status="PASS" if ok else "FAIL", ok=ok,
                               reason=reason, dx=dx, dy=dy, dz=dz, up=up, fell=fell, pos=list(pos), clip=clip))
            except Exception as exc:
                status, reason = _classify(exc)
                traceback.print_exc()
                _add(doc, dict(key=key, task="box", robot=robot, dt=dt, status=status, reason=reason, ok=False))


def run_strike():
    import numpy as np
    from engine import core
    from engine.construct import SCENARIOS, make_task
    from engine.strike_phasec import _ctrl, _params, _reference, _roll, _zeros
    from task_law.strike_request import aim_from, perturbed_pos, prior_amp, prior_tscale
    doc = _load_doc()
    have = _done(doc)
    pos = list(perturbed_pos())
    for robot in SPEC["bodies"]:
        for dt in SPEC["dual_dt"]:
            key = f"strike|{robot}|{dt}"
            if key in have:
                continue
            tag = "1ms" if abs(dt - 0.001) < 1e-9 else "05ms"
            try:
                base = dict(SCENARIOS["strike_ball"])
                task, demand = make_task(robot, base)
                demand = dict(demand)
                demand["object"] = dict(demand["object"], pos=pos)
                demand["direction"] = (0.0, 0.0)
                S = task.plant(demand, dt=0.001)
                import mujoco
                d = mujoco.MjData(S["m"])
                d.qpos[:] = S["q_settled"]
                mujoco.mj_forward(S["m"], d)
                palm = [float(v) for v in d.site_xpos[S["site"]]]
                aim = aim_from(palm, pos)
                if max(abs(a) for a in aim) > 1e6:
                    raise SystemExit("aim is not finite")
                ref = _reference(task, S, demand, aim)
                z = _zeros(S, ref)
                amp = float(prior_amp())
                tscale = float(prior_tscale())
                if abs(amp - 0.6) > 1e-9 or abs(tscale - 1.02) > 1e-9:
                    raise SystemExit("strike prior moved")
                p = _params(task, S, demand, z, amp, tscale)
                if abs(p["omega"] - 20.0) > 1e-12:
                    raise SystemExit("omega moved")
                _S, rec = _roll(task, demand, p, ref, dt, True)
                scene = task.scene(demand)
                trace = rec.get("trace") or {}
                q = trace.get("q") if isinstance(trace, dict) else None
                frame_dt = float(trace.get("dt", dt)) if isinstance(trace, dict) else dt
                clip = _clip(f"bat_strike_{robot}_{tag}", q, frame_dt, scene, [pos[0], pos[1], pos[2]]) if q is not None else None
                ok = bool(rec["valid"])
                extra = rec["extra"]
                _add(doc, dict(key=key, task="strike", robot=robot, dt=dt, status="PASS" if ok else "FAIL", ok=ok,
                               reason=",".join(rec["reasons"]), ball_speed=extra.get("ball_speed"),
                               dmin=extra.get("dmin_obj"), aim=[float(aim[0]), float(aim[1])],
                               amp=amp, tscale=tscale, clip=clip))
            except Exception as exc:
                status, reason = _classify(exc)
                traceback.print_exc()
                _add(doc, dict(key=key, task="strike", robot=robot, dt=dt, status=status, reason=reason, ok=False))


def run_stack():
    import numpy as np
    import mujoco
    from engine import compose as C
    from engine import core, world as W
    from engine.stack_light import SHIFT, _grade, _scene, _targets
    from tasks.reach import ReachTask
    W.HAND["T1"] = _hand_body("T1")
    _patch_plant()
    doc = _load_doc()
    have = _done(doc)
    for robot in SPEC["bodies"]:
        for shift in ((0.0, 0.0, 0.0), tuple(SHIFT)):
            for dt in SPEC["dual_dt"]:
                key = f"stack|{robot}|{shift[0]:.2f}|{shift[1]:.2f}|{dt}"
                if key in have:
                    continue
                tag = "n" if shift[0] == 0 else "s"
                dtag = "1ms" if abs(dt - 0.001) < 1e-9 else "05ms"
                try:
                    if robot not in core.LANDING_PAR:
                        _unsupported(doc, key, "stack", robot, "core.LANDING_PAR has no entry for this body")
                        continue
                    objs, surfs, base, free = _scene(shift)
                    for o in objs:
                        o["graspable"] = True
                    scene = build_objects(robot, objs, surfs, f"stack_{tag}")
                    task = ReachTask(robot, scene=scene, objects=objs, surfaces=surfs)
                    place, lift, _rules = _targets(base, free)
                    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15, grasp_on_reach="free")
                    d_lift = dict(task.demand_default(), target_object="free", offset=[float(x) for x in lift], tol=0.05, hold=0.15)
                    d2 = dict(task.demand_default(), target_world=[float(x) for x in place], tol=0.06, hold=0.15, release_at_end=True)
                    for dmd in (d1, d_lift, d2):
                        if "omega_servo" in dmd:
                            raise SystemExit("stack demand set a servo")
                    S = task.plant(d1, dt=dt)
                    z0 = _reach_z(task, S, d1)
                    p = task.unpack(S, d1, z0)
                    if abs(float(p["tscale"]) - 0.87) > 1e-9:
                        raise SystemExit("stack tscale moved")
                    steps = [dict(task=task, demand=d1, z=z0), dict(task=task, demand=d_lift, z=z0),
                             dict(task=task, demand=d2, z=z0)]
                    res = C.run_sequence(robot, steps, settle_T=0, adapt_iters=0, freeze_T=0, dt=dt)
                    q, v = res["final_state"]
                    grade = _grade(task, S, q, v)
                    ok = bool(grade["ok"])
                    tr = res.get("trace") or []
                    clip = None
                    if len(tr) > 1:
                        ts = np.asarray([t for t, _q in tr], float)
                        QQ = np.asarray([qq for _t, qq in tr], float)
                        clip = _clip(f"bat_stack_{robot}_{tag}_{dtag}", QQ, float(np.median(np.diff(ts))), scene,
                                     [0.30, -0.28, 0.72])
                    _add(doc, dict(key=key, task="stack", robot=robot, dt=dt, shift=list(shift),
                                   status="PASS" if ok else "FAIL", ok=ok,
                                   reason=None if ok else f"dxy={grade['dxy']:.3f} gap={grade['gap']:.3f} up={grade['up']:.2f}",
                                   grade=grade, place=[float(x) for x in place], clip=clip,
                                   steps=[dict(valid=bool(s["valid"]), reasons=list(s["reasons"])) for s in res["steps"]]))
                except Exception as exc:
                    status, reason = _classify(exc)
                    traceback.print_exc()
                    _add(doc, dict(key=key, task="stack", robot=robot, dt=dt, shift=list(shift), status=status, reason=reason, ok=False))


def _table(rows):
    bodies = SPEC["bodies"]
    tasks = ["push", "reach", "box", "strike", "step", "stack"]
    table = {}
    for task in tasks:
        table[task] = {}
        for robot in bodies:
            cells = [r for r in rows if r["task"] == task and r["robot"] == robot]
            if not cells:
                table[task][robot] = "missing"
                continue
            if all(r["status"] == "UNSUPPORTED" for r in cells):
                table[task][robot] = "UNSUPPORTED"
                continue
            n = sum(1 for r in cells if r.get("ok"))
            table[task][robot] = f"{'PASS' if n == len(cells) else 'FAIL'} {n}/{len(cells)}"
    return table


def smoke():
    sys.path.insert(0, SRC)
    import mujoco
    path, rect = build_step_scene("G1", 0.13, "smoke")
    m = mujoco.MjModel.from_xml_path(path)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "stair")
    if gid < 0:
        raise SystemExit("smoke step scene has no stair geom")
    obj = dict(name="box", kind="box", size=[0.04, 0.04, 0.04], mass=0.2, pos=[0.34, -0.16, 0.04],
               rgba=[0.8, 0.5, 0.1, 1], graspable=False)
    box = build_objects("G1", [obj], [], "smoke_push", pairs=True)
    m2 = mujoco.MjModel.from_xml_path(box)
    if mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "box_geom") < 0:
        raise SystemExit("smoke push scene has no box")
    if m2.npair < 1:
        raise SystemExit("smoke push scene has no pair")
    print("SMOKE", path, rect, "pairs", m2.npair, flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--run"
    if mode in ("--push", "--step"):
        sys.path.insert(0, BAL_SRC)
    elif mode != "--hash":
        sys.path.insert(0, SRC)
    if mode == "--hash":
        _forbid_ok()
        print(spec_hash(), flush=True)
        for name, digest in _sources().items():
            print(name, digest, flush=True)
        return
    if mode == "--smoke":
        smoke()
        return
    check_freeze()
    if mode == "--push":
        run_push()
        return
    if mode == "--step":
        run_step()
        return
    if mode == "--reach":
        run_reach()
        return
    if mode == "--box":
        run_box()
        return
    if mode == "--strike":
        run_strike()
        return
    if mode == "--stack":
        run_stack()
        return
    if mode != "--run":
        raise SystemExit(mode)
    doc = {"spec_hash": spec_hash(), "formula": SPEC["formula"], "rows": []}
    if os.path.exists(OUT):
        doc = _load_doc()
    else:
        _save(doc)
    here = os.path.abspath(__file__)
    for flag in ("--push", "--reach", "--box", "--strike", "--step", "--stack"):
        print("RUN", flag, flush=True)
        proc = subprocess.run([PY, here, flag])
        if proc.returncode != 0:
            print("BATTERY_FAIL", flag, proc.returncode, flush=True)
            raise SystemExit(proc.returncode)
    doc = _load_doc()
    doc["table"] = _table(doc["rows"])
    _save(doc)
    print("TABLE", json.dumps(doc["table"]), flush=True)
    print("BATTERY_DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
