"""Unit tests for the W3 (nleg) and H5b (second_hand) ports. No rollouts here: the single-episode identity/smoke runs are
tests/bodies/run_nleg_port.py, run_hands_port.py, run_hands_identity2.py (results in tests/bodies/ports/)."""
import glob, json, os
import numpy as np, pytest
from bodyspec.adapters import nleg as AN, hands as AH, spec as SP
from engine import nleg as NL, second_hand as SH

HERE = os.path.dirname(os.path.abspath(__file__))


def test_go2_portable_and_plant_identical():
    assert AN.requirements("unitree_go2") == []
    AN.register("unitree_go2")
    a, b = NL.load("Go2", 0.001), NL.load("unitree_go2", 0.001)
    for La, Lb in zip(a["legs"], b["legs"]):
        for k in ("name", "names", "jnt", "dof", "aid", "sag", "geom"): assert La[k] == Lb[k]
        for k in ("tau", "om", "rng"): assert np.array_equal(La[k], Lb[k])
    assert a["key"] == b["key"] and a["M"] == b["M"] and b["converted"] == [] and b["no_rated_speed"] == []
    assert np.array_equal(a["m"].actuator_ctrlrange, b["m"].actuator_ctrlrange)


def test_legacy_route_still_dispatches():
    AN.register("unitree_go2"); assert NL.load("Go2", 0.001)["robot"] == "Go2"


def test_servo_bodies_converted_and_speed_gate_disclosed():
    AN.register("unitree_go1"); S = NL.load("unitree_go1", 0.001)                  # strict now passes: CITED unitree_ros speeds
    assert len(S["converted"]) == 12 and S["no_rated_speed"] == [] and sorted(set(S["om"])) == [20.06, 30.1]
    with pytest.raises(ValueError): AN.register("boston_dynamics_spot")           # strict: no CITED speed
    AN.register("boston_dynamics_spot", allow_missing_speed=True); S = NL.load("boston_dynamics_spot", 0.001)
    assert len(S["no_rated_speed"]) == 12 and np.all(S["om"] == AN.OM_OFF)
    S = NL.load("unitree_go1", 0.001); m = S["m"]; assert all(m.actuator_biastype[a] == 0 and m.actuator_gainprm[a][0] == 1 for a in S["aids"])


def test_leg_labels_from_geometry():
    AN.register("boston_dynamics_spot", allow_missing_speed=True); S = NL.load("boston_dynamics_spot", 0.001)
    assert sorted(L["name"] for L in S["legs"]) == ["FL", "FR", "RL", "RR"]
    assert {L["src_name"]: L["name"] for L in S["legs"]}["fl_lleg"] == "FL"


@pytest.mark.parametrize("bid,why", [("anybotics_anymal_c", "no keyframe"), ("anybotics_anymal_b", "no keyframe"), ("google_barkour_vb", "sphere")])
def test_unportable_quadrupeds_say_why(bid, why):
    assert any(why in u for u in AN.requirements(bid, allow_missing_speed=True))


def test_shadow_entry_matches_h5b():
    H, applied = AH.entry("shadow_hand_right"); L = SH.HANDS["shadow"]
    assert applied == {} and os.path.islink(H["xml"]) and os.path.realpath(H["xml"]) != os.path.realpath(L["xml"])
    assert open(H["xml"], "rb").read() == open(L["xml"], "rb").read()
    assert {k: H[k] for k in ("palm", "wrist_pitch", "root", "distal")} == {k: L[k] for k in ("palm", "wrist_pitch", "root", "distal")}


def test_rated_torque_derived_copy_only_changes_forcerange():
    import mujoco
    for bid, val in (("leap_hand_right", 0.28325), ("wonik_allegro_right", 0.70)):
        H, applied = AH.entry(bid); assert set(applied.values()) == {val} and len(applied) == 16
        m0 = mujoco.MjModel.from_xml_path(AH.hand_xml(SP.get(bid))); m1 = mujoco.MjModel.from_xml_path(H["xml"])
        for k in ("body_mass", "body_inertia", "jnt_range", "geom_size", "actuator_gainprm", "actuator_biasprm", "dof_damping"):
            assert np.array_equal(getattr(m0, k), getattr(m1, k)), k
        assert m1.actuator_forcelimited.all() and np.allclose(m1.actuator_forcerange[:, 1], val)


def test_vendored_tree_untouched_by_scenes():
    assert not glob.glob(os.path.join(SP.VENDORED, "*", "scene_h5b_*.xml"))


def test_hand_requirements():
    assert AH.requirements("shadow_hand_right") == [] and AH.requirements("wonik_allegro_right") == []
    assert AH.requirements("leap_hand_right") == []          # A9 declared tip axis (Rohit 2026-11-23 15:27 EST); was a NaN pad profile


def test_a9_tip_axis_only_affects_declared_hands():
    import numpy as np
    from engine import second_hand as SH
    AH.register("leap_hand_right")
    ms = SH.hand_model("shadow"); rs = SH.Reg(ms, "shadow"); a, pa = SH.pad_profile(ms, rs); b, pb = AH._ORIG_PAD(ms, rs)
    for f in a:
        for e in (0.001, 0.005, 0.02):
            assert np.array_equal(pa(f, e)[0], pb(f, e)[0]) and np.array_equal(pa(f, e)[1], pb(f, e)[1])
    m = SH.hand_model("leap_hand_right"); r = SH.Reg(m, "leap_hand_right"); P, pad = SH.pad_profile(m, r)
    for f in ("thumb", "index", "middle"):
        assert P[f]["tip_ax"] == 1 and P[f]["tsg"] == -1.0
        p, n = pad(f, 0.005); assert np.all(np.isfinite(p)) and np.all(np.isfinite(n)) and p[1] < 0


def test_recorded_identity_results():
    n = json.load(open(sorted(glob.glob(f"{HERE}/ports/nleg/nleg_port_20261123_144657.json"))[0]))["identity"]
    assert n["plant_equal"] and n["body_spec_equal"] and n["predict_equal_legacy"] and n["predict_equal_committed_W3"]
    assert all(v["equal"] for v in n["replay_s6"].values())
    h = json.load(open(f"{HERE}/ports/hands/hands_identity2_20261123_150703.json"))
    assert h["scene_identical_to_legacy_cached"] and all(v["equal"] for v in h["replay_committed_plans"].values())
    p = json.load(open(f"{HERE}/ports/hands/hands_identity3_predict_h5b_venv.json"))
    assert all(p["prediction_equal"].values()) and all(v for k, v in p["plans_equal"].items() if k != "peg")
