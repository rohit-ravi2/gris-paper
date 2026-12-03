"""Landing effect requests. The body answers without starting a rollout.

A request names one parameter of the counted controller. A joint trajectory and a
task rule are UNSUPPORTED. A shift that meets a parameter stop is failed. A shift
already stored in LB-1 or LB-2 is returned as that stored result and is not a new
experiment.

The touchdown line on the stored fall is more head-forward than on the jump that
lands. The first earlier effect that would reduce launch pitch is the launch trunk,
and that shift clips. The revision is trunk extension during flight, which is set
before the touchdown line is recorded. The equal-budget baseline raises the
capture gain, which is applied only after that line is stored.
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json
import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from engine.boxjump2 import PAR, par_from, u_from_par

STATUSES = ("executed", "UNSUPPORTED", "failed", "feasible-but-unverified")
ROOT = os.path.dirname(_SRC)
U_PATH = f"{_REPO}/results/movements/M3b_box_jump/ladder_L1_anchor_s8220/validation_h0.20.json"
LB1 = os.path.join(ROOT, "results", "generalize_auto", "lb1_c07.json")
LB2 = os.path.join(ROOT, "results", "generalize_auto", "lb2_c07.json")
# Locked magnitudes. The sign of the trunk requests is the sign of the stored line gap.
TRUNK_DELTA = 0.10
FLIGHT_DELTA = 0.15
BASELINE_DELTA = 0.30
# kcp is read only in the land phase, after the touchdown line is stored.
POST_TOUCHDOWN = ("kcp",)
# waist_fly is added to the waist target in flight, before that line is stored.
BEFORE_TOUCHDOWN = ("waist_fly",)
# phi is the launch direction of the push, set before flight.
LAUNCH = ("phi",)
# t_tuck blends the flight tuck. It is read in flight, before the touchdown line is stored.
TUCK = ("t_tuck",)
# absorb is read only after that line has been stored.
AFTER_SNAPSHOT = ("absorb",)
# Phase C does not re-test these. choose() is unchanged.
CLOSED = frozenset({
    "torso_dip", "t_ramp", "lean_dip", "k_e", "torso_push", "kcp", "waist_fly", "phi",
})


def _bounds(name):
    for n, lo, hi, _d in PAR:
        if n == name:
            return float(lo), float(hi)
    return None


def _counted_u():
    return json.load(open(U_PATH))["u"]


def _shift(u, name, delta):
    par = par_from(u)
    before = float(par[name])
    par[name] = before + float(delta)
    after = float(par_from(u_from_par(par))[name])
    lo, hi = _bounds(name)
    return dict(kind="bound", name=name, before=before, requested=before + float(delta),
                after=after, lo=lo, hi=hi, clipped=abs(after - (before + float(delta))) > 1e-6)


def _stored(name, delta):
    found = None
    source = None
    counted = None
    for path in (LB1, LB2):
        doc = json.load(open(path))
        rows = []
        for row in doc["rows"]:
            note = row.get("note") or {}
            if note.get("name") != name:
                continue
            if abs((float(note["requested"]) - float(note["before"])) - float(delta)) > 1e-6:
                continue
            rows.append(row)
        if not rows:
            continue
        if found is not None:
            raise RuntimeError(f"{name} {delta} is in both landing files")
        found = rows
        source = os.path.basename(path)
        counted = {}
        for row in doc["rows"]:
            if row["label"] == "counted":
                counted[(row["trial"], row["dt"])] = row
    return source, found, counted


def _status(status, reason, facts, request):
    if status not in STATUSES:
        raise ValueError(status)
    return dict(status=status, reason=reason, facts=facts, ran=False, request=request)


def classify(request):
    """One effect request. Does not roll out."""
    request = dict(request)
    if request.get("joints") is not None:
        return _status("UNSUPPORTED", "the body does not take a joint trajectory", [], request)
    if request.get("task_rule"):
        return _status("UNSUPPORTED", "a task rule is not a mechanical fact", [], request)
    if request.get("kind") != "land":
        return _status("UNSUPPORTED", "this body answers a landing effect, not a joint command", [], request)
    name = request.get("name")
    if _bounds(name) is None or "delta" not in request:
        return _status("UNSUPPORTED", f"{name} is not a parameter of the counted controller", [], request)
    delta = float(request["delta"])
    source, rows, counted = _stored(name, delta)
    if rows is not None:
        facts = []
        for row in rows:
            key = (row["trial"], row["dt"])
            base = counted.get(key)
            facts.append(dict(kind="stored", source=source, trial=row["trial"], dt=row["dt"],
                              valid=bool(row["valid"]), td_rod=row["td_rod"],
                              td_rod_counted=None if base is None else base["td_rod"]))
        return _status("failed", "stored rollout was not kept", facts, request)
    bound = _shift(_counted_u(), name, delta)
    if bound["clipped"]:
        return _status("failed", "the shift meets the parameter stop", [bound], request)
    when = None
    if name in POST_TOUCHDOWN:
        when = "after_touchdown"
        reason = "the gain is applied after the touchdown line is stored"
    elif name in BEFORE_TOUCHDOWN:
        when = "flight"
        reason = "no stored rollout; the target is set before the touchdown line is stored"
    elif name in LAUNCH:
        when = "launch"
        reason = "no stored rollout; the launch direction is set before flight"
    elif name in TUCK:
        when = "flight"
        reason = "no stored rollout; the tuck blend is read in flight, before the touchdown line is stored"
    elif name in AFTER_SNAPSHOT:
        when = "after_touchdown"
        reason = "no stored rollout; absorb is read after the touchdown line is stored"
    else:
        reason = "no stored rollout of this shift"
    return _status("feasible-but-unverified", reason, [dict(bound, when=when)], request)


def _counted_par():
    return par_from(_counted_u())


def expert_request():
    """Largest unused departure of the counted controller from the construction default.

    The step is one quarter of the way back toward that default. Closed shifts are skipped.
    The counted failure trace is not used.
    """
    par = _counted_par()
    best = None
    for name, lo, hi, default in PAR:
        if name in CLOSED:
            continue
        norm = abs(float(par[name]) - float(default)) / (float(hi) - float(lo))
        if best is None or norm > best[0]:
            best = (norm, name, float(par[name]), float(default), float(lo), float(hi))
    norm, name, counted, default, lo, hi = best
    return dict(kind="land", name=name, delta=0.25 * (default - counted),
                norm=norm, counted=counted, default=default, lo=lo, hi=hi)


def task_absorb_request():
    """Less yield, from the parameter span. The counted value is not read."""
    for name, lo, hi, default in PAR:
        if name == "absorb":
            return dict(kind="land", name="absorb", delta=-0.25 * (float(hi) - float(lo)))
    raise RuntimeError("absorb is not a parameter")


def feedback_absorb_request():
    """The largest unclipped step in that same direction, on the clean counted controller."""
    par = _counted_par()
    for name, lo, hi, default in PAR:
        if name == "absorb":
            return dict(kind="land", name="absorb", delta=float(lo) - float(par["absorb"]),
                        counted=float(par["absorb"]), lo=float(lo), hi=float(hi))
    raise RuntimeError("absorb is not a parameter")


def _bare(request):
    return dict(kind=request["kind"], name=request["name"], delta=request["delta"])


def phase_c_plan():
    expert = expert_request()
    task = task_absorb_request()
    feedback = feedback_absorb_request()
    return dict(
        expert=expert, expert_rec=classify(_bare(expert)),
        task=task, task_rec=classify(_bare(task)),
        feedback=feedback, feedback_rec=classify(_bare(feedback)),
    )


def assert_phase_c_plan(plan=None):
    """The phase C requests. choose() is a different, frozen decision."""
    plan = phase_c_plan() if plan is None else plan
    expert, task, feedback = plan["expert"], plan["task"], plan["feedback"]
    if expert["name"] != "t_tuck":
        raise RuntimeError(f"expert-guided request is not the tuck: {expert['name']}")
    if abs(expert["delta"] - 0.25 * (expert["default"] - expert["counted"])) > 1e-15:
        raise RuntimeError("expert-guided step is not one quarter of the way to the default")
    erec = plan["expert_rec"]
    if erec["status"] != "feasible-but-unverified" or erec["facts"][0].get("clipped"):
        raise RuntimeError(f"tuck shift is not available: {erec['status']}")
    if erec["facts"][0].get("when") != "flight":
        raise RuntimeError("tuck is not tagged as flight")
    if task["name"] != "absorb" or abs(task["delta"] + 0.02) > 1e-15:
        raise RuntimeError(f"task-law absorb step is not -0.02: {task}")
    trec = plan["task_rec"]
    if trec["status"] != "failed" or not trec["facts"][0].get("clipped") or trec["ran"] is not False:
        raise RuntimeError(f"task-law request did not clip: {trec['status']}")
    frec = plan["feedback_rec"]
    if frec["status"] != "feasible-but-unverified" or frec["facts"][0].get("clipped"):
        raise RuntimeError(f"feedback absorb step is not available: {frec['status']}")
    if frec["facts"][0].get("when") != "after_touchdown":
        raise RuntimeError("absorb is not tagged as after the touchdown line")
    if abs(feedback["counted"] + feedback["delta"] - feedback["lo"]) > 1e-12:
        raise RuntimeError("feedback step does not land on the low stop")
    return plan


def _line_sign():
    """Negative when the stored fall is more head-forward than the jump that lands."""
    doc = json.load(open(LB2))
    rods = {}
    for row in doc["rows"]:
        if row["label"] == "counted" and row["dt"] == 0.001:
            rods[row["trial"]] = float(row["td_rod"])
    gap = rods["C07"] - rods["N0"]
    if gap > 0.1:
        return -1.0, gap
    if gap < -0.1:
        return 1.0, gap
    raise RuntimeError(f"stored touchdown lines do not separate: {rods}")


def choose():
    """Refuse the clipped launch pitch, then name the revision and the baseline.

    The two rollouts are the revision and the baseline. Nothing else is selected.
    """
    sign, gap = _line_sign()
    clipped_req = dict(kind="land", name="torso_push", delta=sign * TRUNK_DELTA)
    revised_req = dict(kind="land", name="waist_fly", delta=sign * FLIGHT_DELTA)
    baseline_req = dict(kind="land", name="kcp", delta=BASELINE_DELTA)
    clipped = classify(clipped_req)
    revised = classify(revised_req)
    baseline = classify(baseline_req)
    if clipped["status"] != "failed" or not clipped["facts"][0].get("clipped"):
        raise RuntimeError("the launch-pitch refusal is the premise of the revision")
    if revised["status"] != "feasible-but-unverified" or revised["facts"][0].get("clipped"):
        raise RuntimeError("the flight revision is not available")
    if baseline["status"] != "feasible-but-unverified":
        raise RuntimeError("the baseline is not a permitted construction")
    return dict(gap_rad=gap, sign=sign, clipped=clipped, selected=revised, baseline=baseline)
