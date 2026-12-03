"""Hook construction: loop detection from part lists, UNSUPPORTED reasons, determinism, flat outputs. No long simulation."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from engine import hook_grasp as HG


def box_pts(x, y, z):
    return [[a, b, c] for a in np.linspace(*x, 5) for b in np.linspace(*y, 3) for c in np.linspace(*z, 3)]


# a synthetic Dex3-like hand (mm, hand frame): distal phalanx 17.7 thick x 26 wide, proximal ends at x 175
HAND = dict(
    fingers=dict(
        index=dict(j0_x=119.2, j1_x=165.0, prox_end_x=175.0, prox_thick=27.3, prox_width=25.7, tip_x=217.0, z_c=28.4, z_inner=15.4,
                   distal=box_pts((158.0, 217.0), (-13.5, 4.2), (15.4, 41.4))),
        middle=dict(j0_x=119.2, j1_x=165.0, prox_end_x=175.0, prox_thick=27.3, prox_width=25.7, tip_x=217.0, z_c=-28.6, z_inner=-15.6,
                    distal=box_pts((158.0, 217.0), (-13.5, 4.2), (-41.6, -15.6)))),
    rating={f"right_hand_{f}_{j}_joint": 1.4 for f in ("index", "middle") for j in (0, 1)},
    others_zmax=43.9, others_zmin=-43.9, thumb_reach_x=77.0)


def mug_like(gap=0.025, strut_gap=0.036, top_strut=True, side=(-1.0, 0.0)):
    """Cylinder body r 35 mm x 80 mm and a D handle on `side`: bar 7 x 14 mm, two struts closing the loop."""
    r = 0.035; bx = r + gap + 0.0035; s = np.array(side, float)
    def at(d): return (float(s[0]*d), float(s[1]*d))
    ht = 0.5*strut_gap + 0.0035                              # strut centre height (object frame) for the requested opening
    half_bar = (0.0035, 0.007, 0.025) if s[1] == 0 else (0.007, 0.0035, 0.025)
    half_strut = (0.5*gap, 0.007, 0.0035) if s[1] == 0 else (0.007, 0.5*gap, 0.0035)
    parts = [dict(kind="cylinder", size=(r, 0.04, 0), pos=(0, 0, 0), mass=0.135),
             dict(kind="box", size=half_bar, pos=at(bx) + (0.0,), mass=0.006),
             dict(kind="box", size=half_strut, pos=at(r + 0.5*gap) + (-ht,), mass=0.0045)]
    if top_strut:
        parts.append(dict(kind="box", size=half_strut, pos=at(r + 0.5*gap) + (ht,), mass=0.0045))
    return dict(kind="cylinder", size=(r, 0.04, 0), mass=0.15, h=0.08, width=0.07, parts=parts,
                feature=dict(xy=at(bx), half=half_bar, bottom=0.015, top=0.065))


def test_handle_with_room_is_supported():
    L = HG.detect_loop(mug_like(), HAND)
    assert L["supported"], L["reason"]
    assert abs(L["gap_mm"] - 25.0) < 1e-6 and abs(L["opening_h_mm"] - 36.0) < 1e-6
    assert abs(L["radial_margin_mm"] - 0.5*(25.0 - 17.7)) < 1e-6
    assert L["binding"] == "radial_mm" and L["thumb_can_brace"] is False
    assert L["flex_n"] == -1.0                       # the centre of mass is on the body side, opposite n (body -> bar)
    assert L["press_cap_N"] > L["press_req_N"] > 0


def test_narrow_opening_is_unsupported_with_reason():
    L = HG.detect_loop(mug_like(gap=0.018), HAND)
    assert not L["supported"] and "narrower than the finger" in L["reason"], L["reason"]
    assert L["radial_margin_mm"] < 1000*HG.C_MIN


def test_short_opening_is_unsupported_with_reason():
    L = HG.detect_loop(mug_like(strut_gap=0.025), HAND)
    assert not L["supported"] and "shorter than the finger" in L["reason"], L["reason"]


def test_no_loop_single_primitive():
    cube = dict(kind="box", size=(0.02, 0.02, 0.02), mass=0.15, h=0.04, width=0.04)
    L = HG.detect_loop(cube, HAND)
    assert not L["supported"] and L["reason"].startswith("no loop")


def test_open_topped_gap_has_nothing_to_hang_on():
    L = HG.detect_loop(mug_like(top_strut=False), HAND)
    assert not L["supported"] and "nothing for a hook to bear on" in L["reason"], L["reason"]


def test_rotated_handle_same_margins():
    a = HG.detect_loop(mug_like(), HAND); b = HG.detect_loop(mug_like(side=(0.0, 1.0)), HAND)
    assert b["supported"]
    for k in ("gap_mm", "opening_h_mm", "radial_margin_mm", "below_mm", "above_mm", "partner_over_top_mm", "z_f_mm"):
        assert abs(a[k] - b[k]) < 1e-6, k


def test_deterministic_and_flat():
    a = HG.detect_loop(mug_like(), HAND); b = HG.detect_loop(mug_like(), HAND)
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)
    flat = HG._flat_loop(a)
    assert all(isinstance(v, (bool, int, float, str)) for v in flat.values()), flat


def test_heldout_shapes_unsupported_without_simulation():
    from engine import h5a_heldout  # noqa: F401
    from engine import precision_pinch as PP
    for n in ("sphere15", "cube4", "cyl2x8", "plate_slot", "block"):
        r = HG.run_one(n, 0.001)
        assert r["reasons"] == ["UNSUPPORTED"] and r["unsupported"] and r["loop"]["reason"].startswith("no loop"), (n, r)
        assert all(isinstance(v, (bool, int, float, str, list, dict, type(None))) for v in r.values())
    m = HG.detect_loop(PP.OBJECTS["mug"], HG.hand_geometry_cached())
    assert m["supported"] and m["binding"] == "radial_mm" and abs(m["radial_margin_mm"] - 3.65) < 0.05


def test_window_segment_deterministic():
    import mujoco
    from engine import h5a_heldout  # noqa: F401
    from engine import precision_pinch as PP, world as W
    hg = HG.hand_geometry_cached(); L = HG.detect_loop(PP.OBJECTS["mug"], hg)
    hand = PP.Hand(mujoco.MjModel.from_xml_path(W.BASE["G1H"]))
    for q0 in HG.Q0S:
        a = HG.window_segment(hand, hg, L, "index", q0); b = HG.window_segment(hand, hg, L, "index", q0)
        assert all(np.allclose(a[k], b[k]) for k in a)
        assert abs(np.linalg.norm(a["axis"]) - 1) < 1e-9 and abs(float(a["axis"] @ a["thick"])) < 1e-9


def test_rrt_route_runs_start_to_goal():
    valid = lambda q: not (abs(q[0]) < 0.2 and q[1] < 0.8)          # a wall the route must go around
    for sd in range(6):
        W = HG.rrt_route(valid, np.array([-1.0, 0.0]), np.array([1.0, 0.0]), np.array([-2.0, -2.0]), np.array([2.0, 2.0]), seed=sd, step=0.2, res=0.02)
        assert W is not None and np.allclose(W[0], [-1, 0]) and np.allclose(W[-1], [1, 0])
        assert all(valid(a + s*(b - a)) for a, b in zip(W[:-1], W[1:]) for s in np.linspace(0, 1, 50))
    assert HG.rrt_route(valid, np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([-2.0, -2.0]), np.array([2.0, 2.0])) is None   # invalid start


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            n += 1
    print(f"{n} passed")
