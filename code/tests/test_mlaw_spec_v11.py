"""Spec v1.1 additions (all optional, additive): keyframe by index, muscle actuators, gear-aware ratings, unidirectional thrust,
equality-coupled joints, multi-root bodies, planar bases, passive contacts, palm-rooted hands, two-foot static stance."""
import os, glob, pytest
from movement_law.spec.derive import Body
from movement_law.spec.schema import validate

V1 = "movement-law/body-spec/v1"


def _body(tmp_path, xml, **spec):
    p = tmp_path / "m.xml"; p.write_text(xml)
    raw = dict(schema=V1, name="t", model=dict(mjcf=str(p), license="test"), base=dict(type="fixed", root_body="a"), support=dict(mode="fixed_base"))
    for k, v in spec.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict): raw[k] = {**raw[k], **v}
        else: raw[k] = v
    assert validate(raw) == [], validate(raw)
    return Body(raw)


ARM = """<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="a" pos="0 0 .1"><geom type="box" size=".05 .05 .05"/>
 <body name="l1" pos="0 0 .1"><joint name="j1" axis="0 0 1"/><geom type="capsule" size=".02" fromto="0 0 0 0 0 .2"/>
  <body name="l2" pos="0 0 .2"><joint name="j2" axis="0 1 0"/><geom type="capsule" size=".02" fromto="0 0 0 .2 0 0"/>
   <body name="l3" pos=".2 0 0"><joint name="j3" axis="0 1 0"/><geom type="capsule" size=".02" fromto="0 0 0 .1 0 0"/></body></body></body></body>
%s</worldbody>%s<actuator><motor joint="j1" gear="16" forcerange="-10 10" forcelimited="true"/><motor joint="j2"/><motor joint="j3" ctrlrange="-1 1" ctrllimited="true"/>%s</actuator>
<keyframe><key name="k0" qpos="0 0 0 %s"/><key qpos=".3 0 0 %s"/></keyframe></mujoco>"""


def _arm(extra_world="", extra_eq="", extra_act="", extra_q=""):
    return ARM % (extra_world, extra_eq, extra_act, extra_q, extra_q)


def test_keyframe_by_index(tmp_path):
    b = _body(tmp_path, _arm(), keyframes=["#1"]); m = b.fresh_model()
    assert b.key_id(m) == 1 and abs(b.initial_qpos(m)[0] - 0.3) < 1e-12
    raw = dict(schema=V1, name="t", model=dict(mjcf="x", license="x"), base=dict(type="fixed", root_body="a"), support=dict(mode="fixed_base"), keyframes=["#x"])
    assert any("#i" in e for e in validate(raw))


def test_gear_aware_rating(tmp_path):
    b = _body(tmp_path, _arm()); r = {x.target: x for x in b.actuators()}
    assert abs(r["j1"].rated - 160.0) < 1e-9 and "|gear| 16" in r["j1"].rated_src
    assert r["j2"].rated is None


def test_muscle_actuator(tmp_path):
    xml = _arm(extra_act='<muscle name="mus" joint="j2" force="50" lengthrange="-1.5 1.5"/>')
    b = _body(tmp_path, xml); r = {x.name: x for x in b.actuators()}
    assert r["mus"].type == "muscle" and "actuator:muscle" in b.capabilities()


def test_coupled_joints_drive_chain(tmp_path):
    xml = _arm(extra_eq='<equality><joint joint1="j3" joint2="j2" polycoef="0 0.5 0 0 0"/></equality>')
    b = _body(tmp_path, xml, end_effectors=dict(tip=dict(kind="tool", body="l3")))
    m = b.fresh_model(); c = b.coupled_joints(m)
    assert len(c) == 1 and abs(list(c.values())[0][1] - 0.5) < 1e-12
    r = {x.target: x for x in b.actuators(m)}
    assert r["j2"].coupled and r["j2"].coupled[0][0] == "j3"
    assert "coupled_transmission" in b.capabilities(m)


def test_multi_root(tmp_path):
    world2 = """<body name="b" pos="1 0 .1"><geom type="box" size=".05 .05 .05"/><body name="m1" pos="0 0 .1"><joint name="k1" axis="0 0 1"/>
      <geom type="capsule" size=".02" fromto="0 0 0 0 0 .2"/></body></body>
      <body name="obj" pos=".5 .5 .05"><freejoint/><geom type="box" size=".02 .02 .02"/></body>"""
    xml = _arm(extra_world=world2, extra_act='<motor joint="k1"/>', extra_q="0 .5 .5 .05 1 0 0 0")
    b = _body(tmp_path, xml); m = b.fresh_model()
    assert len(b.roots(m)) == 2 and "multi_root" in b.capabilities(m)
    import mujoco as mj
    assert mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "obj") not in b.robot_bodies(m)


PLANAR = """<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="a" pos="0 0 .05"><joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/><joint name="th" axis="0 0 1"/>
 <geom type="box" size=".2 .2 .05"/><body name="caster" pos=".15 0 -.04"><joint name="cj" axis="0 1 0"/><geom name="cw" type="sphere" size=".012"/></body></body>
</worldbody><actuator><position joint="x" kp="100"/><position joint="y" kp="100"/><position joint="th" kp="100"/></actuator></mujoco>"""


def test_planar_base_and_passive_contacts(tmp_path):
    b = _body(tmp_path, PLANAR, base=dict(planar_joints=["x", "y", "th"]), support=dict(passive_contacts="root_low"))
    m = b.fresh_model(); caps = b.capabilities(m)
    assert {"planar_base", "mobile_base", "stable_base"} <= caps
    assert all(r.role == "locomotion" for r in b.actuators(m))
    import mujoco as mj
    assert mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "cw") in b.passive_contact_geoms(m)


def test_planar_base_from_ext_base(tmp_path):
    b = _body(tmp_path, PLANAR, ext_base=dict(type="planar", planar_joints=["x", "y", "th"]))
    assert b.is_planar_base()


HAND = """<mujoco><worldbody><body name="palm" pos="0 0 .3"><geom type="box" size=".04 .04 .01"/>
 <body name="f1" pos=".03 0 0"><joint name="f1a" axis="0 1 0"/><geom type="capsule" size=".008" fromto="0 0 0 0 0 -.05"/></body>
 <body name="f2" pos="-.03 0 0"><joint name="f2a" axis="0 1 0"/><geom type="capsule" size=".008" fromto="0 0 0 0 0 -.05"/></body></body>
</worldbody><actuator><position joint="f1a" kp="1"/><position joint="f2a" kp="1"/></actuator></mujoco>"""


def test_palm_rooted_hand_has_effector(tmp_path):
    b = _body(tmp_path, HAND, base=dict(root_body="palm"), end_effectors=dict(hand=dict(kind="dex_hand", body="palm")))
    caps = b.capabilities(); assert {"effector", "dex_hand", "fingers_actuated:2"} <= caps and "arm" not in caps


def _biped(foot):
    return f"""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="a" pos="0 0 .5"><freejoint/><geom type="box" size=".05 .1 .05" mass="5"/>
 <body name="lf" pos="0 .08 -.45"><joint name="l" axis="0 1 0"/>{foot}</body>
 <body name="rf" pos="0 -.08 -.45"><joint name="r" axis="0 1 0"/>{foot}</body></body>
</worldbody><actuator><motor joint="l"/><motor joint="r"/></actuator></mujoco>"""


def test_two_flat_feet_are_a_static_stance(tmp_path):
    spec = dict(base=dict(type="floating", root_body="a"), support=dict(mode="legged", contacts=[dict(body="lf"), dict(body="rf")]))
    flat = _body(tmp_path, _biped('<geom type="box" size=".08 .04 .01" pos="0 0 -.04"/>'), **spec)
    caps = flat.capabilities(); assert {"biped", "flat_feet", "statically_stable_stance"} <= caps
    pt = _body(tmp_path, _biped('<geom type="sphere" size=".01" pos="0 0 -.04"/>'), **spec)
    caps = pt.capabilities(); assert "biped" in caps and "statically_stable_stance" not in caps


MEN = os.path.join(os.path.dirname(__file__), "..", "models", "menagerie")


@pytest.mark.skipif(not os.path.isdir(MEN), reason="Menagerie models not fetched (models/fetch_menagerie.sh)")
def test_menagerie_specs_load_and_derive():
    from movement_law.spec import load_body
    specs = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "spec", "bodies", "*", "body.yaml")))
    assert len(specs) >= 44
    stance = []
    for p in specs:
        b = load_body(p); m = b.fresh_model(); caps = b.capabilities(m); b.actuators(m)
        if "biped" in caps and "statically_stable_stance" in caps: stance.append(b.name)
    assert len(stance) >= 6, stance


def test_unidirectional_thrust_on_toy_quadrotor():
    from movement_law.spec import load_body
    rows = [r for r in load_body("toy_quadrotor").actuators() if r.type == "thrust"]
    assert rows and all(r.unidirectional == (r.ctrlrange is not None and r.ctrlrange[0] >= 0) for r in rows)


@pytest.mark.skipif(not os.path.isdir(MEN), reason="Menagerie models not fetched (models/fetch_menagerie.sh)")
def test_geom_contacts_resolve_to_feet():
    """v0 foot_geoms (contacts naming a geom, not a body) resolve to one foot per geom, each restricted to that geom."""
    p = os.path.join(os.path.dirname(__file__), "..", "spec", "bodies", "unitree_go2", "body.yaml")
    from movement_law.spec.derive import load_body
    b = load_body(p); m = b.model(); sf = b.support_feet(m)
    assert len(sf) == 4 and all(len(gs) == 1 for _, gs in sf)
    assert len({bid for bid, _ in sf}) == 4
