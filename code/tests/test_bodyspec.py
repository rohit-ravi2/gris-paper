"""Body-spec layer (portability groundwork, 2026-11-23). Fast tests, toy models only, except test_scene_cache_* which compile
the stock G1 scene twice (no stepping).

Legacy identity: every registry/constant the engine used to hold as a literal is rebuilt from spec/bodies/*.yaml; the frozen
copies below are the literals as they were at 150b335d, and each test asserts exact equality (values, types, key order).
usage: python -m pytest -q tests/test_bodyspec.py"""
import os, sys, json
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from movement_law.paths import REPO_S as _REPO, MODELS_S as _MODELS

MEN = f"{_MODELS}/mujoco_menagerie"; ROOT = _REPO
SPEC = f"{ROOT}/spec/g1.yaml"; MJCF = f"{MEN}/unitree_g1/scene_mjx.xml"
# ---- frozen copy of branch_i.ROBOTS as of 150b335d (verbatim)
LEGACY_ROBOTS = {
    "G1": dict(mjcf=MJCF, spec=SPEC, foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
               keyframes=("knees_bent", "home")),
    # G1H (J20, 2026-10-11): the G1 with Dex3 hands (menagerie g1_with_hands + a palm site + the knees_bent keyframe mapped by
    # joint name; spec/g1_hands_palm/). Same body spec as the G1; the 14 finger joints are held (position servos) unless a task drives them.
    "G1H": dict(mjcf=f"{MEN}/unitree_g1/scene_hands_palm.xml", spec=SPEC, foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
                keyframes=("knees_bent", "pregrasp", "ready", "stand")),   # "knees_bent" (arms at the hips, hand front x 0.15): the 2026-10-11 J27 wrap scene has a 0.76 m counter from x 0.25 and the "pregrasp"/"ready" hands (bottom 0.70 m, x to 0.33/0.56) started inside it; the side-approach reach lifts the hand itself
    "H1": dict(mjcf=f"{MEN}/unitree_h1/scene.xml", spec=f"{ROOT}/spec/h1.yaml",
               foot_bodies=("left_ankle_link", "right_ankle_link"), keyframes=("home",),
               # hold stiffness cap: saturate only at 0.05 rad deflection. Uncapped I_eff/dt^2 at
               # H1's dt=2 ms gave 26k-133k N m/rad and bang-bang chatter at the torque limits.
               hold_sat_rad=0.05,
               # contact time constant = 2 x dt (MuJoCo's stability floor; G1's MJX model uses the
               # same rule, 0.008 s at dt 4 ms). H1's default 0.02 s let a rigid statue sink ~3.4 mm
               # unevenly and roll over a 2.4 cm heel margin (Phase 9 H1 diagnosis).
               geom_solref=(0.004, 1.0),
               # settle servos pre-loaded with the static-certificate torques (target offset tau/kp),
               # so the certified holding torque is delivered at ZERO deflection; without it the
               # capped holds let knees/ankles sag ~0.01 rad and the COM crosses the 2.4 cm heel margin
               settle_feedforward=True),
    # HELD-OUT EMBODIMENTS (2026-10-16, src/heldout_onboard.py): derived copies of the menagerie Apollo / Booster T1 with joint and
    # body names mapped to the project convention (registration only); ratings and their sources in spec/apollo.yaml, spec/t1.yaml.
    "Apollo": dict(mjcf=f"{ROOT}/results/heldout/models/scene_apollo_heldout.xml", spec=f"{ROOT}/spec/apollo.yaml",
                   foot_bodies=("left_foot_link", "right_foot_link"), keyframes=("stand_level", "stand")),
    "T1": dict(mjcf=f"{ROOT}/results/heldout/models/scene_t1_heldout.xml", spec=f"{ROOT}/spec/t1.yaml",
               foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"), keyframes=("home",)),
}
LEGACY_SCENE_DIRS = {"G1": f"{MEN}/unitree_g1", "G1H": f"{MEN}/unitree_g1", "H1": f"{MEN}/unitree_h1"}
LEGACY_BASE = {"G1": f"{LEGACY_SCENE_DIRS['G1']}/scene_mjx.xml", "G1H": f"{LEGACY_SCENE_DIRS['G1']}/scene_hands_palm.xml", "H1": f"{LEGACY_SCENE_DIRS['H1']}/scene_palm.xml"}
LEGACY_HAND = {"G1": "right_wrist_yaw_link", "G1H": "right_wrist_yaw_link", "H1": "right_elbow_link"}
LEGACY_FINGER_JOINTS = ("right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint", "right_hand_index_0_joint", "right_hand_index_1_joint", "right_hand_middle_0_joint", "right_hand_middle_1_joint")
LEGACY_FINGER_OPEN = {"right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.3, "right_hand_thumb_2_joint": 0.0, "right_hand_index_0_joint": 0.0, "right_hand_index_1_joint": 0.0, "right_hand_middle_0_joint": 0.0, "right_hand_middle_1_joint": 0.0}
LEGACY_FINGER_CLOSE = {"right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.3, "right_hand_thumb_2_joint": -1.0, "right_hand_index_0_joint": 1.2, "right_hand_index_1_joint": 1.3, "right_hand_middle_0_joint": 1.2, "right_hand_middle_1_joint": 1.3}
LEGACY_JN = {"G1": dict(ap=("left_ankle_pitch_joint", "right_ankle_pitch_joint"), ar=("left_ankle_roll_joint", "right_ankle_roll_joint"),
                        kn=("left_knee_joint", "right_knee_joint"), hp=("left_hip_pitch_joint", "right_hip_pitch_joint"),
                        hr=("left_hip_roll_joint", "right_hip_roll_joint"), wp=("waist_pitch_joint",)),
             "H1": dict(ap=("left_ankle", "right_ankle"), ar=(), kn=("left_knee", "right_knee"), hp=("left_hip_pitch", "right_hip_pitch"),
                        hr=("left_hip_roll", "right_hip_roll"), wp=())}
LEGACY_CROUCH = {"G1": {"kn": 1.0, "hp": -0.75, "ap": -0.45}, "H1": {"kn": 1.0, "hp": -0.54, "ap": -0.45}}
RES = f"{ROOT}/results"
LEGACY_LANDING = {"G1": f"{RES}/phase14/balance_tuning.json", "G1H": f"{RES}/phase14/balance_tuning.json", "H1": f"{RES}/phase14/balance_tuning_h1.json"}
LEGACY_H1_START = f"{RES}/phase9/h1_start_soleflat.npy"
_G1_CFG = dict(hand_site="right_palm",
               driven=["left_hip_pitch_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
                       "right_hip_pitch_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint",
                       "waist_yaw_joint", "waist_pitch_joint",
                       "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                       "right_elbow_joint", "right_wrist_pitch_joint",
                       "left_shoulder_pitch_joint", "left_shoulder_roll_joint"],
               groups={"legs": ["hip", "knee", "ankle"], "trunk": ["waist"], "shoulder": ["right_shoulder"],
                       "elbow": ["right_elbow"], "wrist": ["right_wrist"], "counter_arm": ["left_shoulder"]},
               segments=["pelvis", "torso_link", "right_shoulder_yaw_link", "right_elbow_link", "right_wrist_yaw_link"])
LEGACY_CFG = {"G1": _G1_CFG,
              "H1": dict(hand_site="right_palm", mjcf=f"{_MODELS}/mujoco_menagerie/unitree_h1/scene_palm.xml",
                         driven=["left_hip_pitch", "left_hip_yaw", "left_knee", "left_ankle",
                                 "right_hip_pitch", "right_hip_yaw", "right_knee", "right_ankle",
                                 "torso",
                                 "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
                                 "left_shoulder_pitch", "left_shoulder_roll"],
                         groups={"legs": ["hip", "knee", "ankle"], "trunk": ["torso"], "shoulder": ["right_shoulder"],
                                 "elbow": ["right_elbow"], "wrist": ["right_wrist"], "counter_arm": ["left_shoulder"]},
                         segments=["pelvis", "torso_link", "right_shoulder_yaw_link", "right_elbow_link"]),
              "G1H": dict(_G1_CFG, mjcf=f"{_MODELS}/mujoco_menagerie/unitree_g1/scene_hands_palm.xml",
                          driven=_G1_CFG["driven"] + ["right_wrist_roll_joint", "right_wrist_yaw_joint"])}
LEGACY_ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
              "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
LEGACY_CONTACT_LINK = {"thumb": "right_hand_thumb_2_link", "index": "right_hand_index_1_link", "middle": "right_hand_middle_1_link"}


def _same(a, b):
    """Exact equality including types (tuple vs list), float values and dict key order."""
    assert type(a) is type(b), (type(a), type(b), a, b)
    if isinstance(a, dict):
        assert list(a) == list(b), (list(a), list(b))
        for k in a: _same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), (a, b)
        for x, y in zip(a, b): _same(x, y)
    else:
        assert a == b, (a, b)


# ------------------------------------------------------------------ schema and loader
def test_all_specs_valid():
    import bodyspec as BS
    assert set(BS.names()) >= {"G1", "G1H", "H1", "Apollo", "T1"}
    for n in BS.names():
        b = BS.get(n); assert b.legacy and b.legged and b.floating, b


def test_schema_rejects_bad():
    import bodyspec as BS
    ok = dict(schema=BS.SCHEMA_ID, name="X", model=dict(mjcf="a.xml", license="MIT"), base=dict(type="fixed", root_body="link0"),
              support=dict(mode="fixed_base"))
    assert BS.validate(ok) == []
    assert any("legged" in e for e in BS.validate(dict(ok, support=dict(mode="legged"))))          # legged needs floating + feet
    assert any("support.mode" in e for e in BS.validate(dict(ok, support=dict(mode="hover"))))
    assert any("mount" in e for e in BS.validate(dict(ok, base=dict(type="mounted", root_body="p"), support=dict(mode="mounted"))))
    bad_rt = dict(ok, actuators=[dict(name="a1", rated_torque=dict(value=87.0))])                   # provenance rule: src required
    assert any("src" in e for e in BS.validate(bad_rt))
    with pytest.raises(ValueError): BS.BodySpec(dict(ok, model=dict(mjcf="a.xml")))                 # license required


# ------------------------------------------------------------------ legacy identity (names moved into spec files)
def test_registry_identical():
    import bodyspec as BS, branch_i as BI
    _same(BS.robots_registry(), LEGACY_ROBOTS); _same(BI.ROBOTS, LEGACY_ROBOTS)
    # the settle-tau cache key hashes ROBOTS["G1H"] via json(sort_keys): must be byte-identical
    assert json.dumps(BI.ROBOTS["G1H"], sort_keys=True, default=str) == json.dumps(LEGACY_ROBOTS["G1H"], sort_keys=True, default=str)


def test_world_constants_identical():
    from engine import world as W
    _same(W.SCENE_DIRS, LEGACY_SCENE_DIRS); _same(W.BASE, LEGACY_BASE); _same(W.HAND, LEGACY_HAND)
    _same(W.FINGER_JOINTS, LEGACY_FINGER_JOINTS); _same(W.FINGER_OPEN, LEGACY_FINGER_OPEN); _same(W.FINGER_CLOSE, LEGACY_FINGER_CLOSE)
    assert W.SCENE_DIR == LEGACY_SCENE_DIRS["G1"]


def test_balance_core_throw_identical():
    import balance as B, throw as T
    from engine import core
    for r in ("G1", "H1", "G1H"): _same(B.JN[r], LEGACY_JN["G1" if r == "G1H" else r]); _same(B.CROUCH_DIR[r], LEGACY_CROUCH["G1" if r == "G1H" else r])
    _same(core.LANDING_PAR, LEGACY_LANDING); assert core.H1_START == LEGACY_H1_START
    for r in ("G1", "H1", "G1H"): _same(T.CFG[r], LEGACY_CFG[r])
    assert list(T.CFG)[:3] == ["G1", "G1H", "H1"]
    assert json.dumps(T.CFG["G1H"], sort_keys=True, default=str) == json.dumps(LEGACY_CFG["G1H"], sort_keys=True, default=str)


def test_pinch_constants_identical():
    from engine import precision_pinch as PP, object_path as OP
    if PP.SIDE != "right": pytest.skip("PINCH_SIDE=left in the environment")
    assert PP.TOP == 0.64 and type(PP.TOP) is float and PP.OBJ_XY == (0.30, -0.24) and PP.HAND == "right_hand"
    _same(PP.ARM, LEGACY_ARM); _same(PP.FJ, list(LEGACY_FINGER_JOINTS)); _same(OP.CONTACT_LINK, LEGACY_CONTACT_LINK)


def test_attitude_and_root_names():
    import bodyspec as BS
    for n in ("G1", "G1H", "H1", "Apollo", "T1"):
        b = BS.get(n); assert (b.root_body, b.attitude_body) == ("pelvis", "torso_link"), n   # every legacy literal
    g = BS.get("G1"); assert g.foot_sites == {"left_ankle_roll_link": "left_foot", "right_ankle_roll_link": "right_foot"}


# ------------------------------------------------------------------ tendon actuators + fixed-base support mode (toy arm)
ARM_XML = """<mujoco model="toyarm"><option timestep="0.001"/><compiler angle="radian"/>
<worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="link0" pos="0 0 0.1"><geom type="cylinder" size=".05 .05" mass="2"/>
 <body name="link1" pos="0 0 .1"><joint name="j1" axis="0 1 0" range="-2 2" damping="1"/><geom type="capsule" fromto="0 0 0 0 0 .3" size=".03" mass="1"/>
  <body name="hand" pos="0 0 .3"><joint name="j2" axis="0 1 0" range="-2 2" damping="1"/><geom type="box" size=".03 .05 .02" mass=".3"/>
   <body name="left_finger" pos="0 .02 .04"><joint name="f1" type="slide" axis="0 1 0" range="0 .04" damping="5"/><geom type="box" size=".01 .01 .02" mass=".05"/></body>
   <body name="right_finger" pos="0 -.02 .04"><joint name="f2" type="slide" axis="0 -1 0" range="0 .04" damping="5"/><geom type="box" size=".01 .01 .02" mass=".05"/></body>
  </body></body></body></worldbody>
<tendon><fixed name="split" range="0 .08" limited="true"><joint joint="f1" coef=".5"/><joint joint="f2" coef=".5"/></fixed></tendon>
<equality><joint joint1="f1" joint2="f2"/></equality>
<actuator><general name="a1" joint="j1" gainprm="100" biasprm="0 -100 -10" biastype="affine" forcerange="-20 20" forcelimited="true"/>
<general name="a2" joint="j2" gainprm="50" biasprm="0 -50 -5" biastype="affine" forcerange="-5 5" forcelimited="true"/>
<general name="grip" tendon="split" gainprm="200" biasprm="0 -200 -20" biastype="affine" forcerange="-30 30" forcelimited="true" ctrlrange="0 .08" ctrllimited="true"/></actuator>
<keyframe><key name="home" qpos="0.3 -0.5 0.01 0.01"/></keyframe></mujoco>"""

ARM_RATINGS = """joints:
  j1: {tau_max_peak: {value: 20.0, tag: CITED, src: toy}, omega_max: {value: 3.0, tag: CITED, src: toy}}
  j2: {tau_max_peak: {value: 5.0, tag: CITED, src: toy}, omega_max: {value: 3.0, tag: CITED, src: toy}}
"""


@pytest.fixture
def toyarm(tmp_path):
    import bodyspec as BS
    (tmp_path / "toyarm.xml").write_text(ARM_XML); (tmp_path / "toyarm.yaml").write_text(ARM_RATINGS)
    b = BS.register(dict(schema=BS.SCHEMA_ID, name="ToyArm", model=dict(mjcf=str(tmp_path / "toyarm.xml"), license="test"),
                         ratings=str(tmp_path / "toyarm.yaml"), base=dict(type="fixed", root_body="link0", attitude_body="link0"),
                         support=dict(mode="fixed_base"), keyframes=["home"],
                         end_effectors=dict(gripper=dict(kind="parallel_jaw", body="hand", pads=dict(left="left_finger", right="right_finger"))),
                         actuators=[dict(name="grip", transmission="tendon", role="finger", tg_class="descriptive",
                                         rated_torque=dict(value=30.0, src="toy forcerange"))]))
    yield b
    BS.unregister("ToyArm")


def test_tendon_helpers(toyarm):
    import mujoco, branch_i as BI
    from bodyspec import actuators as BA
    m = mujoco.MjModel.from_xml_path(toyarm.mjcf)
    assert [BA.transmission(m, a) for a in range(m.nu)] == ["joint", "joint", "tendon"]
    assert BA.joint_of(m, 2) == -1 and BA.dof_of(m, 2) == -1 and BA.tendon_of(m, 2) == 0
    assert BI.stock_tau(m, 0) == 20.0 and BI.stock_tau(m, 2) == 30.0          # tendon: actuator forcerange, not a joint's
    rows = BA.actuator_table(m, toyarm)
    assert rows[2]["transmission"] == "tendon" and rows[2]["tg_class"] == "descriptive" and rows[2]["rated"] == 30.0
    assert rows[0]["tg_class"] == "graded" and rows[0]["rated"] == 20.0 and rows[0]["rated_src"] == "stock MJCF"
    assert BA.check_against_model(toyarm, m) == []


def test_fixed_base_plant_with_tendon(toyarm):
    """BI._build + settle on a fixed-base body with a tendon actuator: no feet, no ground drop, the tendon actuator is held by a
    servo on tendon length with tendon-Jacobian inertia, and apply_dt rebuilds it."""
    import mujoco, branch_i as BI
    S = BI._build(None, {}, "ToyArm"); m = S["m"]
    assert S["foot_geoms"] == set() and S["act_dof"][2] == -1
    assert [h[0] for h in S["held_tendon"]] == [2] and all(h[0] != 2 for h in S["held"])
    a, tid, tau, kp, kv, ieff = S["held_tendon"][0]
    d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM); J = d.ten_J[0]
    assert ieff == pytest.approx(1.0/(J @ np.linalg.inv(Mf) @ J), rel=1e-9) and tau == 30.0
    assert list(m.actuator_ctrlrange[2]) == [0.0, 0.08] and m.actuator_biasprm[2][1] == pytest.approx(-kp)
    q0 = np.array(S["q0"]); BI.settle(S)
    assert np.allclose(S["q_settled"][:2], q0[:2], atol=0.05)                # held near the keyframe (fixed base, nothing dropped)
    BI.apply_dt(S, 0.0005)                                                  # rebuilds holds (tendon too) and re-settles
    assert S["held_tendon"][0][3] == pytest.approx(ieff/0.0005**2) and "q_settled" in S


def test_robotbody_fixed_base(toyarm):
    import robot_bound as R
    rb = R.RobotBody(toyarm.mjcf, toyarm.ratings, body=toyarm)
    assert rb.foot_geoms == [] and rb.foot_bodies == []
    q = rb.d.qpos.copy(); rb.drop_to_ground(); assert np.array_equal(q, rb.d.qpos)   # no free base: no-op
    assert -1.0 <= rb.upright() <= 1.0


def test_chain_joints(toyarm):
    import mujoco
    from bodyspec import kinematics as K
    m = mujoco.MjModel.from_xml_path(toyarm.mjcf)
    assert K.chain_joints(m, "left_finger") == ["j1", "j2", "f1"]
    assert K.chain_joints(m, "left_finger", root_body="link1") == ["j2", "f1"]


def test_point_foot_extent():
    import mujoco
    from bodyspec import support as SUP
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 .5"><freejoint/><geom name="FL" type="sphere" size=".022"/>'
                                       '<geom name="b" type="box" size=".1 .05 .02" pos="0 0 .1"/></body></worldbody></mujoco>')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    assert SUP.foot_extent(m, d, 0) == (0.0, 0.0)
    ex, ey = SUP.foot_extent(m, d, 1); assert ex == pytest.approx(0.1) and ey == pytest.approx(0.05)
    assert SUP.keyframe_fallback(7, None)[3] == 1.0
    assert SUP.stability_ok(None, 0.9, 0.7, 1.0, False) and not SUP.stability_ok(None, 0.8, 0.7, 1.0, False)


# ------------------------------------------------------------------ scene cache (compiles the stock G1 scene; no stepping)
def _model_fingerprint(path):
    import mujoco, hashlib
    m = mujoco.MjModel.from_xml_path(path); h = hashlib.sha256()
    for f in ("body_mass", "body_inertia", "body_pos", "body_quat", "geom_size", "geom_pos", "geom_type", "jnt_range",
              "actuator_gainprm", "actuator_forcerange", "mesh_vert", "mesh_face", "key_qpos", "eq_data", "opt.timestep"):
        o = m
        for part in f.split("."): o = getattr(o, part)
        h.update(np.ascontiguousarray(np.asarray(o)).tobytes())
    return h.hexdigest(), m.nbody, m.ngeom, m.nmesh


def test_scene_cache_compiles_identical(tmp_path, monkeypatch):
    """A scene written into the cache dir (absolute asset paths) compiles to the same model as the stock file it came from;
    build_scene with MOVEMENT_LAW_SCENE_CACHE set writes there and never into the Menagerie folder."""
    import mujoco
    from engine import world as W
    from bodyspec import scene_cache as SC
    # legacy write = next to the assets with relative paths; emulated in a symlinked copy of the Menagerie folder so the test
    # never writes into the real one. (A to_xml round trip itself perturbs fitted geom sizes ~1e-8 vs the stock file; that is
    # the same on both paths, so the comparison is legacy round trip vs cache round trip.)
    base = W.BASE["G1"]; src = os.path.dirname(base); leg = tmp_path / "legacy" / "unitree_g1"; leg.mkdir(parents=True)
    for n in os.listdir(src): os.symlink(os.path.join(src, n), leg / n)
    lb = str(leg / os.path.basename(base))
    legacy = SC.write_scene(mujoco.MjSpec.from_file(lb), lb, str(leg / "scene_rt.xml"))
    out = tmp_path / "cache" / "unitree_g1"; out.mkdir(parents=True)
    cached = SC.write_scene(mujoco.MjSpec.from_file(lb), lb, str(out / "scene_rt.xml"))
    assert 'meshdir="/' in open(cached).read() and 'meshdir="/' not in open(legacy).read()
    assert _model_fingerprint(legacy) == _model_fingerprint(cached)
    before = set(os.listdir(W.SCENE_DIRS["G1"]))
    monkeypatch.setenv("MOVEMENT_LAW_SCENE_CACHE", str(tmp_path))
    p = W.build_scene("G1", [W.obj("ball", pos=(0.5, -0.2, 0.46))], tag="bodyspec_test")
    p = p[0] if isinstance(p, tuple) else p
    assert p.startswith(str(tmp_path)) and set(os.listdir(W.SCENE_DIRS["G1"])) == before
    mujoco.MjModel.from_xml_path(p)


def test_scene_cache_default_for_new_bodies(toyarm, tmp_path, monkeypatch):
    from bodyspec import scene_cache as SC
    monkeypatch.delenv("MOVEMENT_LAW_SCENE_CACHE", raising=False)
    import bodyspec as BS
    assert SC.scene_dir_for("/x/unitree_g1", BS.get("G1")) == "/x/unitree_g1"          # legacy: unchanged
    monkeypatch.setattr(SC, "default_cache_dir", lambda: str(tmp_path))
    assert SC.scene_dir_for("/x/toyarm_dir", toyarm) == os.path.join(str(tmp_path), "toyarm_dir")
