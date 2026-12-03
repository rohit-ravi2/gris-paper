"""Physical-effect interface between a task layer and the body.

The task layer may ask for an effect. It may not send a joint trajectory, and a task rule
is not a fact this layer will report. Reach answers use the frozen whole-body kinematic
screen (palm down) and the stored workspace rollouts of that screen. A point past the
screen is not refused: those rollouts already succeeded on most of the past-screen points.
A refusal is either an effect this body does not have, or a stored rollout of that same
point that failed at both timesteps.
"""
import json
import os
import sys

STATUSES = ("executed", "UNSUPPORTED", "failed", "feasible-but-unverified")
EFFECTS = ("reach", "lift", "carry", "place", "grasp", "release", "land", "strike")
HEIGHTS = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20)
RAY_AXIS = {
    "forward": lambda x, y: (abs(y + 0.20) <= 0.01, x),
    "outward": lambda x, y: (abs(x - 0.20) <= 0.01 and y < 0, -y),
    "inward": lambda x, y: (abs(x - 0.30) <= 0.01 and y > 0, y),
}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _height(z):
    for h in HEIGHTS:
        if abs(z - h) <= 0.005:
            return h
    return None


class MovementLawAdapter:
    def __init__(self, prediction_path=None, workspace_path=None):
        root = _root()
        prediction_path = prediction_path or os.path.join(root, "results", "wholebody", "prediction_v2.json")
        workspace_path = workspace_path or os.path.join(root, "results", "wholebody", "workspace_check.json")
        self.prediction = json.load(open(prediction_path))
        self.workspace = json.load(open(workspace_path))
        self.summary = self.prediction["summary"]
        self.targets = self.workspace["targets"]
        self.rows = self.workspace["rows"]
        self.screen = self._screen_record()

    def available_effects(self):
        return list(EFFECTS)

    def estimate_feasibility(self, request):
        """Feasibility from mechanics only. No joint trajectory, no task rule."""
        kind = request.get("kind")
        if kind in ("land", "strike"):
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            if kind == "land":
                from land_request import classify
                return classify(request)
            from strike_request import classify
            return classify(request, self._stored, self._ray_fact)
        if request.get("joints") is not None:
            return self._status("UNSUPPORTED", "the body does not take a joint trajectory", [])
        if request.get("task_rule"):
            return self._status("UNSUPPORTED", "a task rule is not a mechanical fact", [])
        if kind not in EFFECTS:
            return self._status("UNSUPPORTED", f"{kind} is not an effect this body offers", [])
        target = request.get("target")
        if kind != "reach" or target is None:
            return self._status(
                "feasible-but-unverified",
                "no mechanical screen is loaded for this effect",
                [dict(kind="no_screen", effect=kind)],
            )
        stored = self._stored(target)
        if stored is not None:
            return stored
        facts = [self._ray_fact(target)]
        return self._status("feasible-but-unverified", "no stored rollout of this point", facts)

    def execute_verified(self, request, runner=None):
        """Run a supplied checker, or return the stored rollout when there is one.

        runner(request) -> {valid: bool, reasons: [...]} . A missing runner does not
        invent an execution.
        """
        est = self.estimate_feasibility(request)
        if est["status"] == "UNSUPPORTED":
            return dict(est, ran=False)
        if runner is None:
            return dict(est, ran=False)
        result = runner(request)
        valid = bool(result.get("valid"))
        reasons = list(result.get("reasons") or [])
        status = "executed" if valid else "failed"
        return self._status(status, None if valid else "the rollout broke the support contract", est["facts"], reasons=reasons, ran=True)

    def explain_failure(self, record):
        if record.get("status") != "failed":
            return None
        return dict(reasons=list(record.get("reasons") or []), facts=list(record.get("facts") or []))

    def _status(self, status, reason, facts, reasons=None, ran=False):
        if status not in STATUSES:
            raise ValueError(status)
        out = dict(status=status, reason=reason, facts=facts, ran=ran)
        if reasons is not None:
            out["reasons"] = reasons
        return out

    def _screen_record(self):
        """How often a past-screen point still executed. Computed from the stored rows."""
        out = {}
        for dt, tag in ((0.001, "1ms"), (0.0005, "0_5ms")):
            rows = [r for r in self.rows if r["cls"] == "ws_beyond" and r["dt"] == dt]
            out[tag] = dict(n=len(rows), n_ok=sum(1 for r in rows if r["ok"]))
        return out

    def _ray_fact(self, target):
        x, y, z = (float(v) for v in target)
        h = _height(z)
        hit = None
        if h is not None:
            hits = []
            for ray, test in RAY_AXIS.items():
                on, val = test(x, y)
                if not on:
                    continue
                key = f"wholebody|down|z{h:g}|{ray}"
                rec = self.summary.get(key)
                if rec is None:
                    continue
                hits.append(dict(kind="static_screen", key=key, query_m=round(float(val), 4),
                                 max_m=rec.get("max"), screen=self.screen, refuses=False))
            if len(hits) == 1:
                hit = hits[0]
        if hit is None:
            hit = dict(kind="static_screen", key=None, screen=self.screen, refuses=False,
                       note="off the measured rays")
        return hit

    def _stored(self, target):
        tx, ty, tz = (float(v) for v in target)
        match = None
        for t in self.targets:
            px, py, pz = t["hands"][0]["pos"]
            if max(abs(px - tx), abs(py - ty), abs(pz - tz)) <= 0.005:
                match = t
                break
        if match is None:
            return None
        rows = [r for r in self.rows if r["id"] == match["id"]]
        by_dt = {}
        for r in rows:
            by_dt.setdefault(r["dt"], []).append(r)
        if 0.001 not in by_dt or 0.0005 not in by_dt:
            return self._status("feasible-but-unverified", "stored rollout is missing a timestep",
                                [dict(kind="stored", id=match["id"], dts=sorted(by_dt))])
        ok = {dt: all(r["ok"] for r in rs) for dt, rs in by_dt.items()}
        reasons = []
        for r in rows:
            if not r["ok"]:
                reasons.extend(r.get("reasons") or [])
        facts = [dict(kind="stored", id=match["id"], ok_1ms=ok[0.001], ok_0_5ms=ok[0.0005])]
        if ok[0.001] and ok[0.0005]:
            return self._status("executed", "stored rollout passed at both timesteps", facts, reasons=[])
        return self._status("failed", "stored rollout did not pass at both timesteps", facts, reasons=reasons)
