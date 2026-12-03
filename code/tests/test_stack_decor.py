"""PINCH_STACK_DECOR=1 (2026-11-23, written before the code): equal boxes stacked exactly aligned are a MuJoCo box-box degeneracy; at dt
1e-3 such a column can collapse at t ~ 0.02 s from floating-point-scale differences (the raised probe's cube25 level 3 collapsed in 5 of 5
dt 1e-3 runs on rohit-pc and stood in 5 of 5 on the Mac, same code and plan; a column-only bench reproduced it on the Mac from a 1e-7 m
jitter). With the flag, precision_pinch.scene yaws every box that carries another box (a generator-fresh start: no measured yaw) by
+-STACK_DECOR_DEG alternating up the column; the object is untouched. Off: every scene file and hash unchanged. Column-only stepping
(no robot) for the stability check. No plant."""
import xml.etree.ElementTree as ET
import importlib.util, os
import numpy as np
import mujoco
import pytest
from engine import precision_pinch as PP, world as W

HERE = os.path.dirname(os.path.abspath(__file__))


def _rp():
    s = importlib.util.spec_from_file_location("raised_probe_t", os.path.join(HERE, "..", "results", "v101", "grasp", "raised_probe.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


RP = _rp()
L3 = RP.entry("cube25", ("cube", "cube25"))[1]        # cube on the table, cube25 on it, the object (cube25) on top
L2 = RP.entry("cube25", ("cube25",))[1]


def test_yaws_alternate_up_the_column_and_skip_the_top_and_measured():
    d3 = PP.stack_decor(L3); d2 = PP.stack_decor(L2)
    a = np.deg2rad(PP.STACK_DECOR_DEG)
    assert d3 == pytest.approx([a, -a]) and d2 == pytest.approx([a])
    side = dict(L2, extras=L2["extras"] + [dict(kind="box", size=(0.02, 0.02, 0.02), mass=0.1, dxy=(0.0, 0.12))])      # on the table, carries nothing
    assert PP.stack_decor(side) == pytest.approx([a, 0.0])
    meas = dict(L2, extras=[dict(L2["extras"][0], yaw=0.3)])                                                        # measured yaw: left as measured
    assert PP.stack_decor(meas) == [0.0]
    cyl = dict(L2, extras=[dict(L2["extras"][0], kind="cylinder")])
    assert PP.stack_decor(cyl) == [0.0]
    assert PP.stack_decor(PP.OBJECTS["cube3"]) == []


def build(tmp_path, monkeypatch, name, ent, on):
    monkeypatch.setattr(PP, "STACK_DECOR", on); monkeypatch.setitem(W.SCENE_DIRS, "G1H", str(tmp_path)); PP.OBJECTS[name] = ent
    try: return PP.scene(name)
    finally: PP.OBJECTS.pop(name, None)


@pytest.mark.parametrize("name, ent, fname", [("t_l3", L3, "scene_h2pinch_b32730539b.xml"), ("t_l2", L2, "scene_h2pinch_056a158742.xml"),
                                               ("cube3_stack", None, "scene_h2pinch_d16d380b81.xml")])
def test_off_and_unstacked_scene_names_unchanged(name, ent, fname, monkeypatch):
    """Golden names from the code before the flag (2026-11-23). Off: unchanged; on: unchanged where nothing is stacked (cube3_stack)."""
    monkeypatch.setitem(W.SCENE_DIRS, "G1H", "/nonexistent"); monkeypatch.setattr(os.path, "exists", lambda p: True)      # the path only, no build
    if ent is not None: monkeypatch.setitem(PP.OBJECTS, name, ent)
    for on in ((False, True) if ent is None else (False,)):
        monkeypatch.setattr(PP, "STACK_DECOR", on); assert os.path.basename(PP.scene(name)) == fname


def test_on_yaws_the_supports_in_the_scene(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    p_off = build(tmp_path / "a", monkeypatch, "t_l3", L3, False); p_on = build(tmp_path / "b", monkeypatch, "t_l3", L3, True)
    assert os.path.basename(p_off) != os.path.basename(p_on)          # its own cache entry
    B = {b.get("name"): b for b in ET.parse(p_on).getroot().iter("body")}          # the XML only (its meshes resolve next to the assets)
    def yaw(b):
        q = [float(v) for v in (B[b].get("quat") or "1 0 0 0").split()]; return 2.0*float(np.arctan2(q[3], q[0]))
    a = np.deg2rad(PP.STACK_DECOR_DEG)
    assert yaw("extra_0") == pytest.approx(a, abs=1e-6) and yaw("extra_1") == pytest.approx(-a, abs=1e-6) and yaw("obj") == pytest.approx(0.0, abs=1e-9)


def column(ent, decor, jit, seed, dt=1e-3, T=1.0):
    """The column alone (no robot): placed as scene() places it, the plant's solver options. Largest xy drift of any box (m)."""
    rng = np.random.default_rng(seed); C, TC, TOP = PP.CONTACT, PP.TABLE_CONTACT, PP.TOP
    s = mujoco.MjSpec(); s.option.timestep = dt; s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; s.option.noslip_iterations = PP.NOSLIP
    s.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    t = s.worldbody.add_body(pos=[0.45, -0.15, TOP - 0.02]); g = t.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.3, 0.02]); g.solref = list(TC["solref"]); g.solimp = list(TC["solimp"])
    dec = PP.stack_decor(ent) if decor else [0.0]*len(ent["extras"])
    parts = [(ex["size"], ex["mass"], TOP + ex.get("z", ex["size"][2]) + 1e-4, dec[i]) for i, ex in enumerate(ent["extras"])]
    parts.append((ent["size"], ent["mass"], TOP + ent["z0"] + ent["h"]/2 + 1e-4, 0.0)); names = []
    for i, (sz, ms, z, yw) in enumerate(parts):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], yw + float(rng.normal(0, 100*jit)))
        b = s.worldbody.add_body(name=f"b{i}", pos=[0.45 + rng.normal(0, jit), -0.15 + rng.normal(0, jit), z], quat=q.tolist()); b.add_freejoint()
        gg = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(sz), mass=ms)
        gg.condim = C["condim"]; gg.friction = list(C["friction"]); gg.solref = list(C["solref"]); gg.solimp = list(C["solimp"]); gg.priority = C["priority"]; names.append(f"b{i}")
    m = s.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d); p0 = {n: d.body(n).xpos[:2].copy() for n in names}; mx = 0.0
    for k in range(int(T/dt)):
        mujoco.mj_step(m, d)
        if k % 10 == 0: mx = max(mx, max(float(np.linalg.norm(d.body(n).xpos[:2] - p0[n])) for n in names))
    return mx


@pytest.mark.parametrize("ent", [L3, L2], ids=["level3", "level2"])
def test_decorrelated_columns_stand_still_under_tiny_jitters(ent):
    drift = [column(ent, True, jit, sd) for jit in (1e-9, 1e-7) for sd in range(6)]
    assert max(drift) < 2e-4, max(drift)


def test_env_key_recorded():
    from engine import v1
    assert "PINCH_STACK_DECOR" in open(v1.__file__).read()
