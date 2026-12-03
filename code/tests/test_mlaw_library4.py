"""library4 (aerial / wheeled / planar-base cells): each passes one nominal episode on its toy body; perch and dock refuse vacuous wins."""
import pytest
from movement_law.runner import run_episode
from movement_law.certify.vacuity import vacuity

CELLS = [("toy_quadrotor", s) for s in ("track_point", "hover_gust", "carry_payload", "perch", "push_wall")] + \
        [("toy_diffdrive", s) for s in ("park", "follow_line", "dock", "climb_ramp")] + \
        [("toy_planar", s) for s in ("glide_park", "glide_dock", "glide_push")]


@pytest.mark.parametrize("body,skill", CELLS)
def test_cell_passes_on_toy(body, skill):
    r = run_episode(body, skill); assert r["ok"], r["reasons"]


@pytest.mark.parametrize("body,skill", [("toy_quadrotor", "perch"), ("toy_diffdrive", "dock")])
def test_cell_is_non_vacuous(body, skill):
    assert vacuity(body, skill)["non_vacuous"]
