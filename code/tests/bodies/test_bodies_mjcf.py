"""Model-derived body facts (bodyspec.adapters.mjcf) on the vendored models: compile on the repo MuJoCo, names, base type,
actuator classes and the gear-aware rating rule. Compile only, no stepping (~20 s for all bodies)."""
import os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
mujoco = pytest.importorskip("mujoco")
from bodyspec.adapters import spec as S, mjcf as X, smoke as SM

import functools
IDS = S.ids()


@functools.lru_cache(maxsize=2)      # NOT unbounded: caching all ~45 models (meshes) OOM-killed the 3G-capped suite, 2026-11-23 14:40
def model(bid):
    return mujoco.MjModel.from_xml_path(S.get(bid).mjcf)


def test_mujoco_pin():
    assert mujoco.__version__ == "3.2.7"


@pytest.mark.parametrize("bid", IDS)
def test_compiles_names_and_base(bid):
    b = S.get(bid); m = model(bid)
    assert SM.names_check(b, m) == []
    base = X.base_of(m, X.nid(m, "BODY", b.root_body))
    assert base == b.base_type or (b.base_type == "mounted" and base == "fixed"), (base, b.base_type)
    if b.support_mode == "wheeled":
        for j in b.ext["wheels"]:
            a = [a for a in range(m.nu) if X.transmission(m, a) == "joint" and int(m.actuator_trnid[a][0]) == X.nid(m, "JOINT", j)]
            assert a and X.actuator_kind(m, a[0]) in ("velocity", "torque"), j


def test_gear_aware_rating_cassie():
    m = model("agility_cassie"); rows = {r["name"]: r for r in (X.actuator_row(m, a) for a in range(m.nu))}
    r = rows["left-hip-roll"]
    assert r["gear"][0] == 25 and abs(r["rated"] - 4.5*25) < 1e-9 and abs(r["legacy_stock"] - 4.5) < 1e-9
    assert any(f.startswith("gear_mismatch") for f in r["flags"])


def test_gear_one_bodies_match_legacy_rule():
    for bid in ("unitree_go2", "unitree_h1", "unitree_g1"):
        m = model(bid)
        for a in range(m.nu):
            r = X.actuator_row(m, a)
            assert r["rated"] is not None and abs(r["rated"] - r["legacy_stock"]) < 1e-9, (bid, r["name"])


def test_transmissions_and_kinds():
    m = model("franka_emika_panda"); kinds = [X.actuator_row(m, a) for a in range(m.nu)]
    assert [k["transmission"] for k in kinds].count("tendon") == 1 and kinds[7]["name"] == "actuator8"
    m = model("skydio_x2"); rows = [X.actuator_row(m, a) for a in range(m.nu)]
    assert all(r["kind"] == "thrust" and r["unidirectional"] for r in rows) and abs(rows[0]["rated_force"] - 13.0) < 1e-9
    m = model("bitcraze_crazyflie_2"); ks = sorted(X.actuator_kind(m, a) for a in range(m.nu))
    assert ks == ["thrust", "wrench", "wrench", "wrench"]
    m = model("pal_tiago"); assert {X.actuator_kind(m, a) for a in range(m.nu)} == {"position", "velocity"}
    m = model("leap_hand_right"); assert all(X.actuator_row(m, a)["rated"] is None for a in range(m.nu))   # no declared limit, flagged


def test_derive_is_json_and_stable():
    import json
    d1 = X.derive(model("unitree_go2"), "base"); d2 = X.derive(model("unitree_go2"), "base")
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)
    assert d1["base"] == "floating" and d1["nu"] == 12 and d1["actuator_kinds"] == {"torque": 12}
