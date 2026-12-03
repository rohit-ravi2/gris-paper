"""KINEMATIC STAND-IN for the wide world's physics steps (2026-11-21, Mac session, while the heavy slot belongs to other lines): runs
task_wide.run_wide's REAL control flow (stationing, hop chains, blocker moves, parks, loose relays, square-up hops, the closed-loop
corrective walk, the world carried between steps) with wide_iso.place / wide_iso.walk_to replaced by draws from MEASURED models.
No plant is built; a 12-task seed runs in seconds.
Models (fitted by code, results/v101/wide/kin_model.json, provenance inside):
  landing: the yaw set-down probe's base runs (yaw_place_probe.jsonl; 6 kinds x yaw {-45, 0, 30, 37.5, 45} x carry {6, 16} cm x 2 dt).
    The offset is set at the pick and does not depend on the carry, so a step draws one recorded (res_xy, end yaw) of its kind at each
    recorded yaw bracketing its own (same sign or 0; past the same-sign range, the mirrored opposite rows), interpolates the offset
    linearly, takes the end yaw from the nearer row, and adds Gaussian jitter of half the set-down model's sd. A kind the probe did not run uses the set-down model (setdown_model.json: N(mu, sd) per dt, yaw unchanged).
  support: the object comes to rest on the highest top its landing footprint overlaps; it fails 'tipped' when its centre is outside that
    top face shrunk by delta, or when the combined centre of mass above any lower support leaves that support's face
    (setdown_model.p_fail_stack's static criterion).
  other modes: rate eps (set-down model, 0.7%) as 'dropped'; eps=0 for deterministic tests.
  walk: the measured stance = the request + N(0, 3 mm) per axis (long-walk pilot errors 1.0-9.6 mm); walks never tip here.
What it is for: tests of run_wide's executed path (a loose relay re-plans its chain; a square-up hop takes the offset) and plan-level
PREDICTIONS for preregs. It is not evidence: every decision still comes from physics runs and their judges.
usage (from v101/src):
  python -m engine.wide_kin fit                                  (refit kin_model.json from the probe records)
  python -m engine.wide_kin bench <gen> <seed> [k0 k1] [--dt 0.001] [--draws 20]
  python -m engine.wide_kin validate                             (column A/B seeds 97+98: predicted vs observed failing step)"""
import os, sys, json, hashlib, contextlib, tempfile
import numpy as np

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(_R, "results", "v101", "wide", "kin_model.json")
PROBE = os.path.join(_R, "results", "v101", "grasp", "yaw_place_probe.jsonl")
WALK_SD = 0.003              # m per axis
HEAD_SD = 0.5                # deg: a turning walk's heading error
JITTER = 0.5                 # x the set-down model's sd, added to a resampled probe landing
DELTA_STACK = None           # the stack criterion's edge shrink: None = the set-down model's delta (static model, stack probe 2)


def fit(probe=PROBE):
    """kin_model from the probe's base runs: {cls: {yaw_deg: [(res_x, res_y, end_yaw_folded_deg, dt), ...]}} + the set-down model."""
    from engine import task_wide as TW, wide_plan as WP, setdown_model as SM
    rows = {}
    for l in open(probe):
        r = json.loads(l)
        if r.get("arm") != "base" or r.get("res_xy") is None or r.get("yaw_end_deg") is None or r.get("harness_error"): continue
        cls = TW.PINCH_CLASS.get(r["kind"], r["kind"])
        ye = WP.fold_yaw_deg(r["yaw_end_deg"], TW.geom(r["kind"]))
        rows.setdefault(cls, {}).setdefault(f"{float(r['yaw_deg']):g}", []).append([round(r["res_xy"][0], 4), round(r["res_xy"][1], 4), round(ye, 2), r["dt"]])
    sha = hashlib.sha256(open(probe, "rb").read()).hexdigest()[:16]
    return dict(source=dict(probe=os.path.relpath(probe, _R), probe_sha256_16=sha, setdown_model=os.path.relpath(SM.MODEL_PATH, _R)),
                landing=rows, setdown=SM.load_model())


def load(path=MODEL_PATH):
    with open(path) as f: return json.load(f)


def bracket(cells, yaw_deg):
    """The recorded yaws around yaw_deg for interpolation: [(yaw key, weight, mirrored)] (one entry at or beyond the recorded range).
    Rows of the same sign and 0 are used; a negative (positive) yaw past every same-sign row uses the mirrored opposite rows as well."""
    y = float(yaw_deg); rows = [(float(k), k, False) for k in cells if float(k) == 0.0 or np.sign(float(k)) == np.sign(y) or y == 0.0]
    if not rows or y < min(r[0] for r in rows) or y > max(r[0] for r in rows):
        rows += [(-float(k), k, True) for k in cells if float(k) != 0.0 and (-float(k), k, True) not in rows]
    rows.sort(); vs = [r[0] for r in rows]
    if y <= vs[0]: return [(rows[0][1], 1.0, rows[0][2])]
    if y >= vs[-1]: return [(rows[-1][1], 1.0, rows[-1][2])]
    i = int(np.searchsorted(vs, y)); lo, hi = rows[i - 1], rows[i]
    if hi[0] == y: return [(hi[1], 1.0, hi[2])]
    w = (y - lo[0])/(hi[0] - lo[0]); return [(lo[1], 1.0 - w, lo[2]), (hi[1], w, hi[2])]


def nearest_row(cells, yaw_deg):
    """The recorded yaw to draw from for a pick at yaw_deg: the nearest recorded yaw of the same sign (0 counts for both), or the mirror
    of the nearest positive one when that is nearer. Returns (yaw key, mirrored)."""
    ys = sorted(float(k) for k in cells); y = float(yaw_deg); best = None
    for v in ys:
        for mir in (False, True):
            if mir and v == 0.0: continue
            vv = -v if mir else v
            if v != 0.0 and np.sign(vv) != np.sign(y) and y != 0.0: continue
            key = (abs(vv - y), mir)
            if best is None or key < best[0]: best = (key, v, mir)
    return (f"{best[1]:g}", best[2]) if best else (None, False)


class Kin:
    """Draws step outcomes. seed fixes the draws; eps None = the set-down model's other-mode rate."""
    def __init__(self, model=None, seed=0, eps=None, walk_sd=WALK_SD):
        self.M = model or load(); self.rng = np.random.default_rng(seed); self.sm = self.M["setdown"]
        self.eps = self.sm.get("eps", 0.0) if eps is None else eps; self.walk_sd = walk_sd; self.log = []

    # ---------------------------------------------------------------- walking
    def walk_to(self, dx, dy, dt):
        req = np.array([dx, dy], float); meas = req + self.rng.normal(0.0, self.walk_sd, 2)
        r = dict(ok=True, reason=None, request=req.round(4).tolist(), measured=meas.round(4).tolist(), err_mm=round(1000*float(np.linalg.norm(meas - req)), 1), upright_min=0.95, kin=True)
        self.log.append(("walk", r)); return r

    def walk_pose(self, dx, dy, dpsi_deg, dt):
        """A walk with a heading change (wide_iso.walk_pose / engine.walk_turn): the request plus WALK_SD per axis and HEAD_SD on the
        heading (walk_turn pilots: 30 deg in 10 deg pairs landed 1.7 mm / 30.3 deg)."""
        req = np.array([dx, dy], float); meas = req + self.rng.normal(0.0, self.walk_sd, 2); dyaw = float(dpsi_deg) + float(self.rng.normal(0.0, HEAD_SD))
        r = dict(ok=True, reason=None, request=[float(dx), float(dy), float(dpsi_deg)], measured=meas.round(4).tolist(), err_mm=round(1000*float(np.linalg.norm(meas - req)), 1),
                 dyaw_deg=round(dyaw, 2), head_err_deg=round(dyaw - float(dpsi_deg), 2), upright_min=0.92, kin=True)
        self.log.append(("walk_pose", r)); return r

    # ---------------------------------------------------------------- landing model
    def landing(self, cls, yaw_deg, dt, side="right"):
        """(offset xy along the scene frame of `side`, end yaw deg) for a pick of cls at yaw_deg."""
        from engine import setdown_model as SM
        mu, sd = SM._ms(self.sm, dt); cells = self.M["landing"].get(cls)
        if cells:        # one recorded landing drawn per bracketing yaw, the offset interpolated linearly; the end yaw from the nearer row
            off = np.zeros(2); ye, wmax = 0.0, -1.0
            for key, w, mir in bracket(cells, yaw_deg):
                rec = cells[key][int(self.rng.integers(len(cells[key])))]; off += w*np.array(rec[:2], float)
                if w > wmax: ye, wmax = float(rec[2])*(-1.0 if mir else 1.0), w
            off = off + self.rng.normal(0.0, JITTER*np.asarray(sd, float))
        else: off = self.rng.normal(mu, sd); ye = float(yaw_deg)
        if side == "left": off[1] = -off[1]
        return off, ye

    # ---------------------------------------------------------------- one place step (the wide_iso.place signature)
    def place(self, name, plan, dt, seed, pert, record, side="right", cls=None):
        from engine import precision_pinch as PP, setdown_model as SM, task_wide as TW
        e0 = PP.OBJECTS[name]; cls = cls or name; nom = TW.nominal(side)
        dxy = np.array([float(v) for v in os.environ["PLACE"].split(",")])
        half_a = float(e0["size"][2]) if e0.get("kind") == "box" else float(e0["size"][1])
        obj = np.array([nom[0] + pert["dx"], nom[1] + pert["dy"]]); z_obj = PP.TOP + float(e0.get("z0", 0.0)) + half_a
        ex = [dict(e, xy=obj + np.asarray(e["dxy"], float), zc=PP.TOP + float(e["z"])) for e in e0.get("extras", [])]
        tgt = obj + dxy; off, ye = self.landing(cls, np.degrees(pert.get("yaw", 0.0)), dt, side); land = tgt + off
        hx = lambda e: (np.array(e["size"][:2], float) if e["kind"] == "box" else np.array([e["size"][0]]*2, float))
        hz = lambda e: float(e["size"][2]) if e["kind"] == "box" else float(e["size"][1])
        on_face = lambda p, e, shrink=0.0: SM.inside_face(p, e["xy"], hx(e), e.get("yaw", 0.0), shrink)
        # the object is lowered at its landing until its bottom face meets a top: the support is the highest object whose top overlaps the
        # landing footprint (axis-aligned bound, both yaws ignored), not the one under the target point (column aim targets the base axis)
        ha = np.array(e0["size"][:2], float) if e0.get("kind") == "box" else np.array([e0["size"][0]]*2, float)
        sup = [e for e in ex if np.all(np.abs(land - e["xy"]) < hx(e) + ha) and e["zc"] + hz(e) < z_obj + 0.5]
        sup = max(sup, key=lambda e: e["zc"] + hz(e)) if sup else None
        reasons = []; dl = self.sm.get("delta", 0.0); ds = dl if DELTA_STACK is None else DELTA_STACK; z_land = PP.TOP + half_a; up = 1.0
        if sup is not None:
            z_land = sup["zc"] + hz(sup) + half_a
            if not on_face(land, sup, dl): reasons.append("tipped")
            else:          # every support below `sup` must hold the combined centre of mass above it (bottom-up column under the target)
                col = [sup]
                while True:
                    c_ = col[-1]; below = [e for e in ex if e is not c_ and abs(e["zc"] + hz(e) - (c_["zc"] - hz(c_))) < 0.005 and on_face(c_["xy"], e)]
                    if not below: break
                    col.append(max(below, key=lambda e: e["zc"]))
                for j in range(1, len(col)):
                    above = col[:j]; M_ = sum(e["mass"] for e in above) + float(e0["mass"])
                    com = (sum(e["mass"]*e["xy"] for e in above) + float(e0["mass"])*land)/M_
                    if not on_face(com, col[j], ds): reasons.append("tipped"); break
        if self.rng.random() < self.eps: reasons = ["dropped", "lift<9cm"] + reasons
        err = float(np.linalg.norm(land - tgt))
        if err >= 0.02 and "dropped" not in reasons: reasons.insert(0, "place_err>=2cm")
        if "tipped" in reasons: up = 0.5; z_land = PP.TOP + half_a*0.8
        if "dropped" in reasons: land = obj.copy(); z_land = PP.TOP + half_a
        w = dict(obj=dict(pos=[float(land[0]), float(land[1]), float(z_land)], up=up, yaw_deg=round(ye, 2)))
        for j, e in enumerate(ex): w[f"extra_{j}"] = dict(pos=[float(e["xy"][0]), float(e["xy"][1]), float(e["zc"])], up=1.0, yaw_deg=round(float(np.degrees(e.get("yaw", 0.0))), 2))
        ok = not reasons
        r = dict(ok=ok, reasons=reasons, world=w, place=dict(err_xy=round(err, 4), res_xy=np.round(land - tgt, 4).tolist(), upright=up, target_xy=tgt.round(4).tolist(), dxy=dxy.tolist(), on_support=True, hand_free=True),
                 node=dict(yaw_turn_deg=0.0), carry_residual_mm=None, child_peak_mib=None, kin=True)
        self.log.append(("place", dict(name=name, cls=cls, ok=ok, reasons=reasons, support=None if sup is None else True))); return r


@contextlib.contextmanager
def patched(kin):
    """Run run_wide against `kin` instead of physics: wide_iso.place/walk_to/enabled and object_path.load_plan are swapped, and plan
    files are looked up in an empty temporary directory (no per-step plan copies are written into the results tree)."""
    from engine import wide_iso as WI, object_path as OP, task_ir as TI
    saved = (WI.place, WI.walk_to, WI.walk_pose, WI.enabled, OP.load_plan, OP.OUT, TI._run_other)
    tmp = tempfile.mkdtemp(prefix="wide_kin_")
    def no_other(st, *a, **k):     # catch/throw are physics skills the stand-in does not model; running them here loaded the plant
        raise NotImplementedError(f"wide_kin: the kinematic stand-in does not model {st.get('executor')} steps (widemix); 2026-11-22 a survey that ran one hit MEMCAP_KILL at 797 MiB")
    WI.place, WI.walk_to, WI.walk_pose, WI.enabled, OP.load_plan, OP.OUT, TI._run_other = kin.place, kin.walk_to, kin.walk_pose, (lambda: True), (lambda *a, **k: {}), tmp, no_other
    try: yield kin
    finally: WI.place, WI.walk_to, WI.walk_pose, WI.enabled, OP.load_plan, OP.OUT, TI._run_other = saved


def run(spec, dt=1e-3, seed=0, model=None, eps=None):
    """One kinematic run of a task: run_wide's result dict (with kin=True)."""
    from engine import task_wide as TW
    k = Kin(model, seed=seed, eps=eps)
    with patched(k):
        r = TW.run_wide(spec, dt, seed=seed, verbose=False)
    r["kin"] = True; return r


def first_fail(r):
    s = next((x for x in r.get("steps", []) if not x["ok"]), None)
    return None if s is None else dict(step=s["step"], pred=s["pred"], reasons=s.get("reasons"))


def bench(gen, seed, ks, dt=1e-3, draws=20, model=None):
    """Pass rate per task over `draws` kinematic draws: [(name, shape, p_pass, {first failing pred class: count})]."""
    from engine import task_wide as TW, task_rearrange as TR, task_corner as TC
    G = dict(TW.GENERATORS, **{k_: v for k_, v in getattr(TR, "GENERATORS", {}).items()}, **{k_: v for k_, v in getattr(TC, "GENERATORS", {}).items()})
    M = model or load(); out = []
    for k in ks:
        spec = G[gen](k, seed); n_ok = 0; why = {}
        for d in range(draws):
            r = run(spec, dt, seed=1000*k + d, model=M); n_ok += bool(r.get("ok"))
            f = first_fail(r)
            if f: why[f"{f['pred'][0]}:{'+'.join(f['reasons'] or [])}"] = why.get(f"{f['pred'][0]}:{'+'.join(f['reasons'] or [])}", 0) + 1
        out.append((spec["name"], spec.get("shape"), n_ok/draws, why))
    return out


def validate(draws=40, model=None, dirs=("ab_column_s97", "ab_column_s98")):
    """Column A/B records: per selected task x arm x dt, the observed first failing step (or pass) vs the kinematic prediction:
    P(pass) and P(first failure at the observed step with the observed predicate). Planner and column aim as recorded."""
    from engine import task_wide as TW
    M = model or load(); rows = []
    for d in dirs:
        f = os.path.join(_R, "results", "v101", "wide", d, f"ab_column_wide_s{d[-2:]}.jsonl")
        if not os.path.exists(f): continue
        for l in open(f):
            t = json.loads(l)
            if not t.get("selected"): continue
            spec = TW.GENERATORS["wide"](int(t["task"].split("_")[1]), int(d[-2:]))
            for arm, ob in t["runs"].items():
                ca, dt = arm.split("_"); dt = float(dt); saved = (TW.COLUMN_AIM, os.environ.get("WIDE_PLAN"))
                TW.COLUMN_AIM = ca == "col1"; os.environ["WIDE_PLAN"] = str(t.get("wide_plan", "1"))
                try:
                    res = [run(spec, dt, seed=1000*int(dt == 5e-4) + i, model=M) for i in range(draws)]
                finally:
                    TW.COLUMN_AIM = saved[0]
                    if saved[1] is None: os.environ.pop("WIDE_PLAN", None)
                    else: os.environ["WIDE_PLAN"] = saved[1]
                fo = ob.get("fail") or {}
                same = sum(1 for r in res if (f_ := first_fail(r)) and f_["step"] == fo.get("step") and f_["pred"] == fo.get("pred"))
                rows.append(dict(task=t["task"], arm=arm, observed_ok=bool(ob["ok"]), observed_fail=(None if ob["ok"] else [fo.get("step"), fo.get("pred"), fo.get("reasons")]),
                                 p_pass=round(sum(bool(r.get("ok")) for r in res)/draws, 3), p_same_fail=round(same/draws, 3)))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "fit":
        m = fit(); json.dump(m, open(MODEL_PATH, "w"), indent=1); print("wrote", MODEL_PATH, {k: len(v) for k, v in m["landing"].items()})
    elif a and a[0] == "bench":
        dt = float(a[a.index("--dt") + 1]) if "--dt" in a else 1e-3; draws = int(a[a.index("--draws") + 1]) if "--draws" in a else 20
        pos = [x for i, x in enumerate(a[1:], 1) if not x.startswith("--") and a[i - 1] not in ("--dt", "--draws")]
        gen, seed = pos[0], int(pos[1]); ks = range(int(pos[2]), int(pos[3])) if len(pos) > 3 else range(12)
        for row in bench(gen, seed, ks, dt, draws): print("KIN", *row)
    elif a and a[0] == "validate":
        for row in validate(): print("KINVAL", json.dumps(row, default=str))
