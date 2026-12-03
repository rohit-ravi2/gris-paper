"""SET-DOWN LANDING MODEL (v1.0.1 dev, 2026-11-20 Mac session, records only, no physics). Turns the constant set-down bias
(object_path.AIM_BIAS) into a calibrated failure probability for a set-down onto an object, and tests it out of sample.

Model: the placed object's centre lands at destination + e, e ~ N(mu, diag(sd^2)) in the scene frame of the hand (y mirrored for the
left hand). A set-down onto an object fails (tips off) when the centre lands outside the support's top face:
    p_off(top) = 1 - P(|e_x| <= hx) * P(|e_y| <= hy)       (hx, hy: the top's half extents; wide_plan.top_half)
PLACE_AIM=1 moves the hand command by -AIM_BIAS, so mu becomes mu - AIM_BIAS (sd unchanged: the aim test's H1).
Fit and test sets are disjoint by construction:
  * FIT: successful set-downs onto the TABLE (level 1, 'relay'/'place'/'in' steps; a tip there needs > 1 cm, which the 2 cm error bar
    never reaches), signed residual = object position after the step - target_xy. A successful set-down is a truncated sample (the
    misses beyond 2 cm are another mode: cube15, dropped objects), so the fit is robust: median and MAD-sd, then a 4-sd trim.
  * TEST: every set-down onto an object (level >= 2), outcome only (no residual is needed), pick-stage failures excluded (dropped, lift,
    close gate, descent ended early, balance): the model predicts the failure count per support-top kind before looking at them.
Deduplication: one record per (task, step, dt); the first file in sorted path order wins (benches re-run under the same task names).
usage: python -m engine.setdown_model [--json out.json]     (harvests results/**/*.jsonl, fits, prints the calibration table)"""
import glob, json, math, os, sys
from collections import defaultdict
import numpy as np

PICK_FAIL = ("dropped", "lift<", "gate failed at close", "descent ended", "balance", "slip>=", "no certified")     # failure before the set-down
OFF_REASONS = ("tipped", "place_err>=2cm", "not_on_support")
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _phi(z):
    return 0.5*(1.0 + math.erf(z/math.sqrt(2.0)))


def p_inside(h, mu, sd):
    """P(|e| <= h) for e ~ N(mu, sd^2)."""
    if sd <= 0: return float(abs(mu) <= h)
    return _phi((h - mu)/sd) - _phi((-h - mu)/sd)


def p_off(half, mu, sd):
    """Probability that the landing centre leaves a top face of half extents half=(hx, hy)."""
    return 1.0 - p_inside(half[0], mu[0], sd[0])*p_inside(half[1], mu[1], sd[1])


def harvest(paths):
    """Set-down rows from bench jsonl files: dict(src, task, step, dt, pred, obj, top, chain, lvl, ok, reasons, res, pick_fail, off)."""
    rows, seen = [], set()
    for f in sorted(paths):
        for line in open(f):
            try: r = json.loads(line)
            except ValueError: continue
            if not isinstance(r, dict) or not isinstance(r.get("runs"), list): continue
            kinds = {o["id"]: o["kind"] for o in (r.get("spec") or {}).get("scene", {}).get("objects", [])}
            for run in r["runs"]:
                if not isinstance(run, dict): continue
                under = {}
                for s in run.get("steps") or []:
                    pr = s.get("pred") or []; pl = s.get("place") or {}
                    if not pr or "place_dxy" not in s: continue
                    lvl, chain = 1, []
                    if pr[0] == "on":
                        y = pr[2]; lvl = 2; chain = [kinds.get(y)]
                        while y in under: y = under[y]; lvl += 1; chain.append(kinds.get(y))
                        if s["ok"]: under[pr[1]] = pr[2]
                    elif pr[1] in under: under.pop(pr[1])
                    key = (r.get("task"), s["step"], run.get("dt"))
                    if key in seen: continue
                    seen.add(key)
                    why = s.get("reasons") or []; w = (s.get("world") or {}).get("obj") or {}; t = pl.get("target_xy")
                    res = [w["pos"][0] - t[0], w["pos"][1] - t[1]] if (w.get("pos") and t) else None
                    pick_fail = any(p in x for x in why for p in PICK_FAIL)
                    rows.append(dict(src=os.path.relpath(f, _R), task=key[0], step=key[1], dt=key[2], pred=pr[0], obj=kinds.get(pr[1]),
                                     top=chain[0] if chain else None, chain=chain, lvl=lvl, ok=bool(s["ok"]), reasons=why, res=res,
                                     hand=s.get("hand") or (r.get("spec") or {}).get("hand") or "right", pick_fail=pick_fail,
                                     off=(not s["ok"]) and not pick_fail and any(o in x for x in why for o in OFF_REASONS)))
    return rows


WIDE_TOP = 0.015             # m: tops with half extents >= this are the FIT population (no landing there reached the edge: max 13.3 mm)
DT_KEYS = ("0.001", "0.0005")


def _dtk(dt):
    return None if dt is None else ("0.001" if abs(float(dt) - 1e-3) < 2.5e-4 else "0.0005")


def is_fit(r):
    """FIT row: a successful set-down onto an object whose top is wide (both half extents >= WIDE_TOP), residual known."""
    from engine import wide_plan as WP
    return r["lvl"] >= 2 and r["top"] is not None and min(WP.top_half(r["top"])) >= WIDE_TOP - 1e-9 and r["res"] is not None


def is_test(r):
    """TEST row: a set-down onto an object with a narrow top, outcome known, pick-stage failures excluded."""
    from engine import wide_plan as WP
    return r["lvl"] >= 2 and r["top"] is not None and min(WP.top_half(r["top"])) < WIDE_TOP - 1e-9 and not r["pick_fail"]


def _gauss(E):
    return dict(mu=E.mean(0).round(5).tolist(), sd=E.std(0, ddof=1).round(5).tolist(), n=int(len(E)))


def fit(rows, delta=0.0):
    """Landing model from the FIT rows (right-hand convention), per dt and pooled; delta = effective edge shrink (m), 0 = the pure
    centre-of-mass criterion. eps = the rate of other-mode failures onto wide tops (not edge losses: short landings, a tip)."""
    F = [r for r in rows if is_fit(r)]
    if len(F) < 20: raise ValueError(f"too few fit rows ({len(F)})")
    E = lambda sel: np.array([[r["res"][0], r["res"][1]*(-1.0 if r["hand"] == "left" else 1.0)] for r in F if sel(r) and r["ok"]])
    from engine import wide_plan as WP
    wide = [r for r in rows if r["lvl"] >= 2 and r["top"] is not None and min(WP.top_half(r["top"])) >= WIDE_TOP - 1e-9 and not r["pick_fail"]]
    return dict(pooled=_gauss(E(lambda r: True)), dt={k: _gauss(E(lambda r, k=k: _dtk(r["dt"]) == k)) for k in DT_KEYS},
                delta=float(delta), eps=round(sum(r["off"] for r in wide)/max(1, len(wide)), 5), n_wide=len(wide))


def _ms(model, dt):
    g = model["dt"].get(_dtk(dt)) if dt is not None and "dt" in model else None
    g = g or model.get("pooled", model); return np.array(g["mu"], float), np.array(g["sd"], float)


def model_mu(model, aim=False, side="right", aim_bias=None, dt=None):
    """Expected landing offset (scene frame of the side) for a model, with or without the PLACE_AIM correction."""
    from engine import object_path as OP
    mu = _ms(model, dt)[0]
    if aim: mu = mu - np.array(aim_bias if aim_bias is not None else OP.AIM_BIAS, float)
    return np.array([mu[0], (-1.0 if side == "left" else 1.0)*mu[1]])


def p_fail_onto(kind, model, aim=False, side="right", dt=None):
    """Predicted probability that a set-down onto a `kind` support top fails: an edge loss (the centre lands beyond the top's half
    extent minus delta) or, at rate eps, another mode."""
    from engine import wide_plan as WP
    h = np.asarray(WP.top_half(kind)) - model.get("delta", 0.0); sd = _ms(model, dt)[1]; eps = model.get("eps", 0.0)
    return eps + (1 - eps)*p_off(h, model_mu(model, aim, side, dt=dt), sd)


def poisson_binom_tail(ps, k):
    """P(X >= k) and P(X <= k) for X a sum of independent Bernoulli(ps) (exact, by convolution)."""
    dist = np.zeros(len(ps) + 1); dist[0] = 1.0
    for p in ps: dist[1:] = dist[1:]*(1 - p) + dist[:-1]*p; dist[0] *= (1 - p)
    return float(dist[k:].sum()), float(dist[:k + 1].sum())


def calibrate(rows, model, aim=False, sel=None):
    """The TEST: per support-top kind, predicted vs observed failures among set-downs onto a narrow top (pick failures excluded)."""
    by = defaultdict(list)
    for r in rows:
        if (sel or is_test)(r): by[r["top"]].append(r)
    out = []
    for top, v in sorted(by.items()):
        ps = [p_fail_onto(top, model, aim, r["hand"], r["dt"]) for r in v]; k = sum(r["off"] for r in v)
        hi, lo = poisson_binom_tail(ps, k)
        out.append(dict(top=top, n=len(v), observed=k, expected=round(float(sum(ps)), 2), p_each=round(float(np.mean(ps)), 4),
                        p_ge_obs=round(hi, 4), p_le_obs=round(lo, 4), other_fail=sum((not r["ok"]) and not r["off"] for r in v)))
    return out


def loglik(rows, model):
    """Bernoulli log-likelihood of the TEST outcomes under a model."""
    ll = 0.0
    for r in rows:
        if not is_test(r): continue
        p = min(max(p_fail_onto(r["top"], model, False, r["hand"], r["dt"]), 1e-9), 1 - 1e-9); ll += math.log(p if r["off"] else 1 - p)
    return ll


DELTA_GRID = np.round(np.arange(0.0, 0.0041, 0.0001), 5)


def fit_delta(rows, model):
    """Maximum-likelihood edge shrink on the TEST rows given (grid DELTA_GRID)."""
    return float(max(DELTA_GRID, key=lambda d: loglik(rows, dict(model, delta=float(d)))))


def cv_delta(rows):
    """Leave-one-source-file-out: delta fit on the narrow-top rows of every other file, then the held-out file's rows predicted.
    The landing Gaussian comes from the wide tops only, so it never sees a test row. Returns per-top pooled predictions and per-fold deltas."""
    M = fit(rows); srcs = sorted({r["src"] for r in rows if is_test(r)}); preds = defaultdict(lambda: [0.0, 0, 0, []]); folds = []
    for s in srcs:
        d = fit_delta([r for r in rows if r["src"] != s], M); Md = dict(M, delta=d); folds.append((s, d))
        for r in rows:
            if is_test(r) and r["src"] == s:
                p = p_fail_onto(r["top"], Md, False, r["hand"], r["dt"]); q = preds[r["top"]]; q[0] += p; q[1] += r["off"]; q[2] += 1; q[3].append(p)
    out = [dict(top=t, n=q[2], observed=q[1], expected=round(q[0], 2), p_ge_obs=round(poisson_binom_tail(q[3], q[1])[0], 4),
                p_le_obs=round(poisson_binom_tail(q[3], q[1])[1], 4)) for t, q in sorted(preds.items())]
    return dict(folds=folds, per_top=out)


def plan_p_fail(res, spec, model, aim=None):
    """Per planned set-down onto an object: (step, onto kind, p_fail), and the task's predicted set-down success (product)."""
    from engine.task_wide import CATALOG
    aim = (os.environ.get("PLACE_AIM") == "1") if aim is None else aim
    objs = {o["id"]: o for o in spec["scene"]["objects"]}; out = []
    for p in res.get("plan", []):
        if "station" not in p or p.get("onto") not in objs or "size" not in CATALOG.get(objs[p["onto"]]["kind"], {}): continue
        out.append((p["step"], objs[p["onto"]]["kind"], round(p_fail_onto(objs[p["onto"]]["kind"], model, aim, p.get("hand", "right")), 4)))
    return out, float(np.prod([1 - q for _, _, q in out])) if out else 1.0


# ------------------------------------------------------------------ stack model (2026-11-20, after stage A s94)
# The edge model above only asks whether the placed object's centre leaves its immediate support's top. Stage A s94 (aim off) failed
# 20/40 where the edge model expected ~12, and the failures split 17/20 vs 3/20 by where the support sat on its base: whole-stack moves
# (11/40), which depend on the combined centre of mass of everything above each lower support. p_fail_stack samples the landing offset
# and fails a sample when, after the set-down, (i) the placed object's centre leaves its support's top face shrunk by delta, or (ii)
# for any lower support, the combined COM of everything above it leaves that support's top face shrunk by delta. Faces are yaw-aware.

def inside_face(p, centre, half, yaw, shrink=0.0):
    """Is xy point p inside the top face (centre, half extents, yaw rad) shrunk by `shrink` on every side?"""
    import numpy as np
    c, s_ = np.cos(-yaw), np.sin(-yaw); d = np.asarray(p, float) - np.asarray(centre, float)
    q = np.array([c*d[0] - s_*d[1], s_*d[0] + c*d[1]])
    return bool(np.all(np.abs(q) <= np.asarray(half, float) - shrink))


def p_fail_stack(column, placed, model, aim=False, side="right", dt=None, n=4000, seed=0, target=None, delta_stack=None):
    """column: bottom-up list of dict(kind, xy (m, measured or planned), yaw (rad), mass) already standing; placed: dict(kind, mass) set
    down aiming at `target` (default the top's centre). Returns dict(p_fail, p_edge, p_stack) over n samples of the landing offset
    (the model's per-dt Gaussian; PLACE_AIM removes the bias)."""
    import numpy as np
    from engine import wide_plan as WP
    rng = np.random.default_rng(seed); mu = model_mu(model, aim, side, dt=dt); sd = _ms(model, dt)[1]; dl = model.get("delta", 0.0); eps = model.get("eps", 0.0)
    ds = model.get("delta_stack", dl) if delta_stack is None else delta_stack     # the stack term's own edge shrink (static: = delta)
    top = column[-1]; tgt = np.asarray(top["xy"] if target is None else target, float)
    E = rng.normal(mu, sd, size=(n, 2)); P = tgt + E
    edge = np.array([not inside_face(p, top["xy"], WP.top_half(top["kind"]), top.get("yaw", 0.0), dl) for p in P])
    stack = np.zeros(n, bool)
    for j in range(len(column) - 1):              # support j holds column[j+1:] + the placed object
        above = column[j + 1:]; M = sum(o["mass"] for o in above) + placed["mass"]
        base_com = sum(o["mass"]*np.asarray(o["xy"], float) for o in above)
        for i in np.nonzero(~stack)[0]:
            com = (base_com + placed["mass"]*P[i])/M
            if not inside_face(com, column[j]["xy"], WP.top_half(column[j]["kind"]), column[j].get("yaw", 0.0), ds): stack[i] = True
    fail = edge | stack
    return dict(p_fail=float(eps + (1 - eps)*fail.mean()), p_edge=float(edge.mean()), p_stack=float((stack & ~edge).mean()))


MIRROR_TOL = 0.002           # m: the left bias "is the mirror" when its difference from the mirrored right bias is inside this, per axis


def mirror_test(res_left, mu_right, tol=MIRROR_TOL, z=1.96):
    """Is the left hand's set-down bias the right one mirrored in y? res_left: left residuals in the RIGHT-hand convention (certify.py
    records them so: y mirrored back); mu_right: the right-hand bias (same convention). Equivalence logic per axis on the 95% CI of
    (left mean - right mean): inside +-tol -> 'mirror'; wholly outside -> 'measured' (use the left mean); otherwise 'undecided'
    (more runs needed; keep the mirror, since it is the prior). Returns dict(verdict, mean, sd, n, ci, bias_left_scene)."""
    E = np.asarray(res_left, float)
    if len(E) < 3: return dict(verdict="undecided", n=int(len(E)), reason="fewer than 3 residuals")
    mu = E.mean(0); sd = E.std(0, ddof=1); se = sd/np.sqrt(len(E)); dlt = mu - np.asarray(mu_right, float)
    lo, hi = dlt - z*se, dlt + z*se
    inside = bool(np.all((lo >= -tol) & (hi <= tol))); outside = bool(np.any((lo > tol) | (hi < -tol)))
    v = "mirror" if inside else "measured" if outside else "undecided"
    return dict(verdict=v, n=int(len(E)), mean=mu.round(5).tolist(), sd=sd.round(5).tolist(), diff=dlt.round(5).tolist(),
                ci=[lo.round(5).tolist(), hi.round(5).tolist()], bias_left_scene=[round(float(mu[0]), 5), round(float(-mu[1]), 5)])


MODEL_PATH = os.path.join(_R, "results", "v101", "wide", "setdown_model.json")


def load_model(path=MODEL_PATH):
    with open(path) as f: return json.load(f)["model"]


def default_paths():
    return [p for p in glob.glob(os.path.join(_R, "results", "**", "*.jsonl"), recursive=True) if "_attic" not in p]


def report(rows):
    """Everything the calibration claims, as one dict: the pure model (delta 0) tested out of sample, the leave-one-file-out delta, the
    final model (delta fit on every test row: used for prediction, not for any claim about its own fit), aim-on predictions."""
    M0 = fit(rows); cv = cv_delta(rows); d = fit_delta(rows, M0); M = dict(M0, delta=d)
    return dict(model=M, pure_test=calibrate(rows, M0), cv=cv, final_in_sample=calibrate(rows, M), final_aim_on=calibrate(rows, M, aim=True),
                n_rows=len(rows), n_fit=sum(map(is_fit, rows)), n_test=sum(map(is_test, rows)), sources=sorted({r["src"] for r in rows}))


def _table(title, cal):
    print(title); print(f"  {'top':8s} {'n':>4s} {'obs':>4s} {'exp':>6s} {'P(>=obs)':>9s} {'P(<=obs)':>9s}")
    for c in cal: print(f"  {c['top']:8s} {c['n']:4d} {c['observed']:4d} {c['expected']:6.2f} {c['p_ge_obs']:9.4f} {c['p_le_obs']:9.4f}")


if __name__ == "__main__":
    R = report(harvest(default_paths()))
    print("MODEL", json.dumps(R["model"])); print("rows", R["n_rows"], "fit", R["n_fit"], "test", R["n_test"])
    _table("pure model (delta 0), out of sample:", R["pure_test"]); print("CV folds (held-out file, delta mm):", [(s.split("/")[-1], round(d*1000, 1)) for s, d in R["cv"]["folds"]])
    _table("leave-one-file-out delta, held-out predictions:", R["cv"]["per_top"]); _table("final model, PLACE_AIM=1:", R["final_aim_on"])
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]; json.dump(R, open(out, "w"), indent=1, default=float); print("wrote", out)
