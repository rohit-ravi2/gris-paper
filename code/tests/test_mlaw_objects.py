"""objects layer: specs and affordances read from the existing scene objects' own compiled models, the object-blind spec, grip
squeeze from the actuators' force laws, and the landing-roll prediction against a MuJoCo spinning-ball drop."""
import numpy as np
import pytest
from movement_law import objects as O
from movement_law.scene import Scene
from movement_law.spec import load_body


def _scene():
    sc = Scene(load_body("toy_arm"))
    sc.add_ball("ball", (0.4, 0.0, 0.03), 0.03, mass=0.05)
    sc.add_tray("tray", (0.4, 0.3, 0.01), (0.06, 0.05))
    sc.add_scoop("scoop", (0.3, -0.3, 0.0))
    sc.add_rake("rake", (0.5, -0.2, 0.0))
    sc.add_lever("lever", (0.2, 0.4, 0.05))
    sc.add_slider("slider", (0.6, 0.3, 0.05), (0.02, 0.02, 0.02))
    return sc


@pytest.fixture(scope="module")
def model():
    import mujoco
    m = _scene().compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d); return m, d


def test_ball_spec_and_spin(model):
    m, d = model; s = O.extract(m, "ball", d)
    assert abs(s.mass - 0.05) < 1e-9 and abs(s.radius - 0.03) < 1e-9
    assert abs(s.kappa - 0.4) < 0.02                               # solid sphere, from its own inertia
    assert {"roll", "spin"} <= set(s.affordances) and s.affordances["spin"]["source"] == "derived"


def test_container_and_tools(model):
    m, d = model
    assert {"contain", "pour"} <= set(O.extract(m, "tray", d).affordances)
    assert "scoop" in O.extract(m, "scoop", d).affordances
    assert "hook" in O.extract(m, "rake", d).affordances
    assert "lever" in O.extract(m, "lever", d).affordances
    assert "slide" in O.extract(m, "slider", d).affordances


def test_declared_is_fallback_and_marked(model):
    m, d = model; s = O.extract(m, "ball", d, declared={"bounce": "rubber ball (not derivable from geometry)", "roll": "also said"})
    assert s.affordances["bounce"]["source"] == "declared"
    assert s.affordances["roll"]["source"] == "derived" and "also_declared" in s.affordances["roll"]


def test_unaware_spec_is_massless(model):
    m, d = model; u = O.extract(m, "ball", d).unaware()
    assert u.mass == 0.0 and not np.any(u.inertia)


def test_landing_roll_matches_mujoco():
    """A solid ball dropped with backspin onto a high-friction floor: the measured rolling speed after the slip ends matches
    (v_t + kappa r (w x n)) / (1 + kappa) from the ball's own spec."""
    import mujoco
    sc = Scene(load_body("toy_arm")); sc.add_ball("ball", (1.2, 1.2, 0.06), 0.03, mass=0.05, friction=(1.5, 0.0, 0.0))
    m = sc.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    s = O.extract(m, "ball", d); j = m.joint(m.body("ball").jntadr[0]).dofadr[0]
    v0, w0 = np.array([0.8, 0.0, 0.0]), np.array([0.0, -20.0, 0.0])    # forward + backspin
    d.qvel[j:j + 3] = v0; d.qvel[j + 3:j + 6] = w0
    for _ in range(3000): mujoco.mj_step(m, d)
    pred = O.ballistics.landing_roll(s, v0, w0)
    assert abs(d.qvel[j] - pred[0]) < 0.05 * max(abs(pred[0]), 0.1), (d.qvel[j], pred)
