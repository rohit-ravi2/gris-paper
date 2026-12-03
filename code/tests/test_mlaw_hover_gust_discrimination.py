"""hover_gust is not vacuous for a merely stable hover: a controller that damps velocity (or holds attitude only) but has no
position feedback passes in still air and fails once the gust hits; the full position-holding hover passes both."""
import numpy as np, pytest
from movement_law.runner import run_episode
from movement_law.spec import load_body
from movement_law.construct.aerial import AerialController
from movement_law.skills.library4 import _takeoff


def _fac(body, mode):
    def f(m, d, ep):
        hover = np.array(ep.info["hover"]); rb = [i for i in range(m.nbody) if m.body(i).name == body.root_body][0]
        c = AerialController(body, m, d, _takeoff(d.xpos[rb].copy(), hover)); tg = 3.0
        def ctl(m, d):
            if mode != "full" and d.time >= tg:
                c.kp[:2] = 0.0
                if mode == "att": c.kd[:2] = 0.0
            return c(m, d)
        return ctl
    return f


@pytest.mark.parametrize("mode", ["vel", "att"])
def test_stable_hover_without_position_hold_passes_still_air_fails_gust(mode):
    b = load_body("toy_quadrotor")
    assert run_episode(b, "hover_gust", params={"gust_frac": 0.0}, controller_factory=_fac(b, mode))["ok"]
    assert not run_episode(b, "hover_gust", controller_factory=_fac(b, mode))["ok"]


def test_full_hover_passes_gust():
    b = load_body("toy_quadrotor"); assert run_episode(b, "hover_gust", controller_factory=_fac(b, "full"))["ok"]
