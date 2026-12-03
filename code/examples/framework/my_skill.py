"""Example: add a skill. `trace_square` moves the end effector through the four corners of a horizontal square and back.

The skill is defined at the EFFECT level (the effector visits every waypoint, in order, within tol) and is built only from what
the body spec and the compiled model provide (effector point, joint chain, IK, body-derived servo gains). It therefore runs on any
body with the `effector` capability, not just the toy arm.

  python examples/framework/my_skill.py            # registers the skill, runs one episode on toy_arm, prints the goal check
"""
import numpy as np
from movement_law import skills as S, goals as G
from movement_law.scene import Scene
from movement_law.construct.traj import Plan
from movement_law.skills.base import Skill, Episode, Lazy
from movement_law.skills.library import perturb, make_init, _probe_manip, PlanRunner
from movement_law.skills.manip import Manip


class VisitedInOrder(G.Goal):
    """effect: the effector point passes within tol of each waypoint, in order."""
    effect = "relocate:effector_path"

    def reset(self): self.k = 0; self.closest = [np.inf] * len(self.params["waypoints"])

    def monitor(self, m, d):
        wps = self.params["waypoints"]
        if self.k >= len(wps): return
        e = float(np.linalg.norm(self.ctx.effector_point(d) - np.asarray(wps[self.k])))
        self.closest[self.k] = min(self.closest[self.k], e)
        if e <= self.params["tol"]: self.k += 1

    def evaluate(self, m, d, trace):
        n = len(self.params["waypoints"]); ok = self.k == n
        return ok, dict(visited=self.k, of=n, closest_m=[round(float(x), 4) for x in self.closest]), ([] if ok else [f"visited {self.k}/{n} waypoints in order"])


def build(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    scene = lambda: Scene(body)
    mp, m, d = _probe_manip(body, scene)
    c = mp.point_pos(d) + np.array([0.0, 0.0, -0.05]) + np.r_[p["_dxy"], 0.0]
    h = p["side"] / 2
    wps = [c + np.array(o) for o in ((h, h, 0), (h, -h, 0), (-h, -h, 0), (-h, h, 0), (h, h, 0))]
    q = mp.chain_q(d); plan = Plan(q)
    for w in wps:
        q, err, _ = mp.solve(q, w, down=False)
        if err > 1e-3: raise RuntimeError(f"waypoint {w.round(3)} unreachable (IK error {err:.4f} m)")
        plan.add(p["seg_s"], q, None, "corner")
    goal = G.AllOf(VisitedInOrder(waypoints=[w.tolist() for w in wps], tol=p["tol"]), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)),
                   goal, plan.duration + 0.5, info=dict(waypoints=[w.tolist() for w in wps]))


SKILL = Skill("trace_square", "relocate:effector_path", "none", frozenset({"effector"}), build,
              description="move the effector through the corners of a horizontal square, in order",
              use="inspection sweeps, dispensing or scanning along a path",
              defaults=dict(side=0.12, seg_s=0.8, tol=0.01, offset_m=0.02, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise"),
              status="experimental")

if "trace_square" not in S.base.REGISTRY: S.register(SKILL)

if __name__ == "__main__":
    from movement_law.runner import run_episode
    r = run_episode("toy_arm", "trace_square")
    print(r["ok"], r["metrics"], r["reasons"])
