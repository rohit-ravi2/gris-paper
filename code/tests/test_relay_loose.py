"""task_wide LOOSE RELAYS (WIDE_RELAY_LOOSE) + SQUARE-UP hop (WIDE_SQUARE_UP) + offset-aware first hops, and wide_plan.square_up_spot /
fold_yaw_deg / yaw_risks(loose). The executed path of run_wide is driven by engine.wide_kin with a deterministic landing (no plant)."""
import os, subprocess, sys
import numpy as np
import pytest
from engine import task_wide as TW, wide_plan as WP, wide_kin as K

NOM = TW.nominal("right")
ST_RELAY = dict(executor="place", obj="p0", onto="@relay", relay_xy=[0.3, -0.1], pred=["relay", "p0"])


class FixedKin(K.Kin):
    """A rotated pick (folded yaw > 33 deg) lands +21 mm along the carry, any other +8 mm; the pinch leaves the object at yaw 0."""
    def __init__(self, rot_off=0.021):
        super().__init__(model=dict(landing={}, setdown=dict(mu=[0.0, 0.008], sd=[0.0, 0.0], delta=0.0011, eps=0.0)), seed=0, eps=0.0, walk_sd=0.0)
        self.rot_off = rot_off; self.picks = []
    def landing(self, cls, yaw_deg, dt, side="right"):
        rot = abs((yaw_deg + 45.0) % 90.0 - 45.0) > WP.YAW_PLACE_MAX_DEG; self.picks.append((cls, round(float(yaw_deg), 1)))
        return np.array([0.0, self.rot_off if rot else 0.008]), 0.0


def run(spec, kin=None, loose=False, square=False, monkeypatch=None):
    monkeypatch.setattr(TW, "RELAY_LOOSE", loose); monkeypatch.setattr(TW, "SQUARE_UP", square); monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False)
    kin = kin or FixedKin()
    with K.patched(kin): r = TW.run_wide(spec, 1e-3, seed=0, verbose=False)
    return r, kin


FAR = {"name": "t_far", "shape": "carry_far", "world": "wide", "scene": {"objects": [{"id": "p0", "kind": "cube2", "xy": [0.0, -0.29], "yaw": 40.8},
       {"id": "base", "kind": "cube4", "xy": [0.0, 0.40]}]}, "goal": [["on", "p0", "base"]]}
NEAR = {"name": "t_near", "shape": "carry_far", "world": "wide", "scene": {"objects": [{"id": "p0", "kind": "block42", "xy": [0.0, -0.08], "yaw": 40.0},
        {"id": "base", "kind": "cube4", "xy": [0.0, 0.08]}]}, "goal": [["on", "p0", "base"]]}


# ---------------------------------------------------------------- pure pieces
def test_relay_accept():
    from engine import precision_pinch as PP
    L = lambda dy, dz=0.0, dx=0.0: np.array([0.3 + dx, -0.1 + dy, PP.TOP + 0.01 + dz])
    acc = lambda st=ST_RELAY, rs=("place_err>=2cm",), l=None, others=None, taken=(): TW.relay_accept(st, list(rs), L(0.021) if l is None else l, [0.3, -0.1], others or {}, 0.01, list(taken), NOM)
    ok, d = acc(); assert ok and d["off_mm"] == pytest.approx(21.0) and d["clear_mm"] is None
    assert not acc(rs=("place_err>=2cm", "tipped"))[0] and not acc(rs=())[0] and not acc(rs=("dropped",))[0]
    assert not acc(l=L(0.041))[0] and acc(l=L(0.039))[0]                                     # RELAY_SLACK 4 cm
    assert not acc(l=L(0.021, dz=0.02))[0]                                                    # standing on something, not the table
    assert not acc(l=L(0.021, dx=-0.1))[0]                                                    # x < TABLE_X_MIN
    assert not acc(others={"q": [0.3, -0.04, 0.0]})[0] and acc(others={"q": [0.3, 0.0, 0.0]})[0]     # 5 cm rule at the landing
    assert not acc(taken=[[0.3, -0.06]])[0]                                                   # a reserved spot (SPOT_GAP)
    for st in (dict(ST_RELAY, onto="base"), dict(ST_RELAY, pred=["on", "p0", "base"])): assert not acc(st=st)[0]
    for p in ("clear", "park", "table"): assert acc(st=dict(ST_RELAY, pred=[p, "p0"], onto="@park" if p != "clear" else "@relay"))[0]
    ok, d = TW.relay_accept(ST_RELAY, ["place_err>=2cm"], L(0.021), [0.3, -0.1], {}, 0.01, [], NOM, clear_fn=lambda c: -0.001)
    assert not ok and "clearance" in d["refused"]


def test_pending_relays():
    q = [dict(ST_RELAY), dict(ST_RELAY), dict(executor="place", obj="p0", onto="base", pred=["on", "p0", "base"]), dict(ST_RELAY)]
    assert TW.pending_relays(q, "p0") == 2 and TW.pending_relays(q, "p1") == 0 and TW.pending_relays([dict(ST_RELAY, pred=["clear", "p0"])], "p0") == 0


def test_expected_offset():
    assert WP.expected_offset(0.0) == WP.expected_offset(-15.0) == pytest.approx(0.008) and WP.expected_offset(45.0) == WP.expected_offset(-37.5) == pytest.approx(WP.SQUARE_OFFSET)
    assert WP.expected_offset(30.0) == pytest.approx(0.008 + 0.013*15/22.5) and 0.010 < WP.expected_offset(19.0) < 0.011


def test_fold_yaw():
    assert WP.fold_yaw_deg(71.0, ("box", (0.01, 0.01, 0.01))) == pytest.approx(-19.0) and WP.fold_yaw_deg(-45.0, ("box", (0.01, 0.01, 0.01))) == pytest.approx(-45.0)
    assert WP.fold_yaw_deg(100.0, ("box", (0.01, 0.02, 0.01))) == pytest.approx(-80.0) and WP.fold_yaw_deg(40.0, ("cylinder", (0.01, 0.01, 0))) == 0.0


def test_square_up_spot():
    free = lambda c: 1.0
    c = WP.square_up_spot([0.3, -0.1], [0.3, 0.06], NOM, free, 0.17); assert c is not None and min(np.linalg.norm(c - [0.3, -0.1]), np.linalg.norm(c - [0.3, 0.06])) >= 0.06 - 1e-9
    assert WP.square_up_spot([0.3, -0.1], [0.3, 0.01], NOM, free, 0.17) is None                   # two hops of >= HOP_MIN do not fit
    wall = lambda c: float(np.linalg.norm(np.asarray(c) - [0.3, 0.08])) - 0.05                   # an object at the target (the base)
    c = WP.square_up_spot([0.3, -0.08], [0.3, 0.08], NOM, wall, 0.17)
    assert c is not None and wall(c) >= 0 and wall(c + [0.0, WP.SQUARE_OFFSET]) >= 0               # clear where the offset landing stands
    assert WP.square_up_spot([0.3, -0.04], [0.3, 0.08], NOM, wall, 0.17) is None


def test_yaw_risks_loose_exempts_relay_first_moves():
    spec = dict(scene=dict(objects=[dict(id="p0", kind="cube2", yaw=40.0)]))
    res = dict(plan=[dict(step=1, obj="p0", onto="@relay", station=[0, 0], pick=[0.3, -0.5], setdown=[0.3, -0.34])])
    assert WP.yaw_risks(res, spec, aligned=lambda *a: False, loose=False) and not WP.yaw_risks(res, spec, aligned=lambda *a: False, loose=True)
    res["plan"][0]["onto"] = "base"; assert WP.yaw_risks(res, spec, aligned=lambda *a: False, loose=True)


def test_square_up_needs_loose():
    env = dict(os.environ, WIDE_SQUARE_UP="1", PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src")); env.pop("WIDE_RELAY_LOOSE", None)
    p = subprocess.run([sys.executable, "-c", "import engine.task_wide"], env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "needs WIDE_RELAY_LOOSE=1" in p.stderr


# ---------------------------------------------------------------- run_wide, executed (kinematic stand-in)
@pytest.mark.parametrize("planner", ["1", "2"])
def test_rotated_relay_fails_without_and_passes_with_loose(monkeypatch, planner):
    monkeypatch.setenv("WIDE_PLAN", planner)
    r, _ = run(FAR, loose=False, monkeypatch=monkeypatch)
    f = K.first_fail(r); assert not r["ok"] and f["pred"] == ["relay", "p0"] and f["reasons"] == ["place_err>=2cm"]
    r, kin = run(FAR, loose=True, monkeypatch=monkeypatch)
    assert r["ok"], K.first_fail(r)
    lo = [s for s in r["steps"] if s.get("relay_loose")]; assert lo and lo[0]["ok"] and lo[0]["gate_reasons"] == ["place_err>=2cm"] and lo[0]["relay_loose"]["off_mm"] == pytest.approx(21.0, abs=0.5)
    assert kin.picks[0][1] == pytest.approx(40.8) and all(y == 0.0 for _, y in kin.picks[1:])        # every later pick is squared
    assert any(p.get("offset_aware") for p in r["plan"])


def test_loose_relay_replans_the_rest_of_the_chain(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "1")
    far2 = dict(FAR, scene=dict(objects=[dict(FAR["scene"]["objects"][0], xy=[0.0, -0.45]), FAR["scene"]["objects"][1]]))
    r, _ = run(far2, loose=True, monkeypatch=monkeypatch)
    rp = [p for p in r["plan"] if "replan_from" in p]
    assert r["ok"] and rp and rp[0]["obj"] == "p0" and rp[0]["dropped_relays"]
    assert sum(1 for p in r["plan"] if p.get("hops")) >= 2                                       # the chain was planned again from the landing


def test_flag_off_leaves_the_executed_path_unchanged(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "1")
    unrot = dict(FAR, scene=dict(objects=[dict(FAR["scene"]["objects"][0], yaw=10.0), FAR["scene"]["objects"][1]]))
    a, _ = run(unrot, loose=False, monkeypatch=monkeypatch); b, _ = run(unrot, loose=True, square=True, monkeypatch=monkeypatch)
    strip = lambda r: [{k: v for k, v in p.items()} for p in r["plan"]]
    assert a["ok"] and b["ok"] and strip(a) == strip(b) and not any(s.get("relay_loose") for s in b["steps"])    # unrotated: nothing differs


def test_square_up_takes_the_offset_off_a_precision_set_down(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "1")
    r, _ = run(NEAR, loose=True, square=False, monkeypatch=monkeypatch)
    f = K.first_fail(r); assert not r["ok"] and f["pred"] == ["on", "p0", "base"] and "place_err>=2cm" in f["reasons"]
    r, kin = run(NEAR, loose=True, square=True, monkeypatch=monkeypatch)
    sq = [p for p in r["plan"] if "square_up" in p]
    assert r["ok"], K.first_fail(r)
    assert sq and sq[0]["square_up"] is not None and abs(sq[0]["yaw_fold"]) == pytest.approx(40.0)
    assert [s["pred"][0] for s in r["steps"]] == ["relay", "on"] and kin.picks[1][1] == 0.0


def test_ab_s98_relay_needs_the_offset_aware_spot(monkeypatch):
    """wide98_8 (column A/B seed 98; replays miss this relay by 20.6-22.9 mm): p0 (cube, 35.5 deg) relays at y -0.103, 6.4 cm before its
    reserved bin spot, so the rotated pick's +21 mm landing sits 4.3 cm from that spot (< SPOT_GAP) and the loose rule refuses it. With
    loose relays the planner moves the relay back until the landing keeps SPOT_GAP."""
    monkeypatch.setenv("WIDE_PLAN", "1"); spec = TW.GENERATORS["wide"](8, 98)
    def steps(loose):
        monkeypatch.setattr(TW, "RELAY_LOOSE", loose); r = TW.run_wide(spec, plan_only=True, verbose=False)
        st = [p for p in r["plan"] if "station" in p and p["obj"] == "p0"]; return np.array(st[0]["setdown"]), np.array(st[1]["setdown"])
    (rel0, bin0), (rel1, bin1) = steps(False), steps(True)
    assert np.allclose(bin0, bin1)
    gap = lambda rel: float(np.linalg.norm(rel + [0.0, WP.SQUARE_OFFSET] - bin0))
    assert gap(rel0) < TW.SPOT_GAP <= gap(rel1) and rel1[1] < rel0[1]


# ---------------------------------------------------------------- the stand-in itself
def test_kin_place_tips_off_a_narrow_top_and_patched_restores():
    from engine import wide_iso as WI, object_path as OP, precision_pinch as PP
    saved = (WI.place, WI.walk_to, OP.load_plan, OP.OUT)
    k = FixedKin(rot_off=0.015)
    with K.patched(k): assert WI.place == k.place and OP.load_plan("x") == {}
    assert (WI.place, WI.walk_to, OP.load_plan, OP.OUT) == saved
    PP.OBJECTS["kin_t"] = dict(PP.OBJECTS["cube2"], extras=[dict(kind="box", size=(0.01, 0.01, 0.01), mass=0.02, dxy=(0.0, 0.10), z=0.01)])
    os.environ["PLACE"] = "0.0,0.10"
    try:
        r = k.place("kin_t", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=0.0), None, cls="cube2"); assert r["ok"]                      # +8 mm on a 2 cm top: inside 10 - 1.1
        r = k.place("kin_t", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=np.radians(40.0)), None, cls="cube2"); assert r["reasons"] == ["tipped"]           # 15 mm: overlaps the top, centre beyond 10 - 1.1
        k.rot_off = 0.021; r = k.place("kin_t", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=np.radians(40.0)), None, cls="cube2")
        assert r["reasons"] == ["place_err>=2cm"] and r["world"]["obj"]["pos"][2] == pytest.approx(PP.TOP + 0.01)     # 21 mm: misses the top, lands beside it
    finally: os.environ.pop("PLACE", None); PP.OBJECTS.pop("kin_t", None)


def test_kin_stack_com():
    """The support holds the placed object, but the combined centre of mass leaves the base: tipped (static stack criterion)."""
    from engine import precision_pinch as PP
    k = FixedKin(); k.rot_off = 0.0
    PP.OBJECTS["kin_s"] = dict(PP.OBJECTS["cube2"], extras=[dict(kind="box", size=(0.0125, 0.0125, 0.0125), mass=0.04, dxy=(0.0, 0.10), z=0.0125),
                                                             dict(kind="box", size=(0.01, 0.01, 0.01), mass=0.02, dxy=(0.0, 0.104), z=0.035)])
    os.environ["PLACE"] = "0.0,0.104"
    try:
        assert k.place("kin_s", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=0.0), None, cls="cube2")["ok"]                              # COM 8 mm off the base: inside 12.5 - 1.1
        os.environ["PLACE"] = "0.0,0.108"; PP.OBJECTS["kin_s"]["extras"][1]["dxy"] = (0.0, 0.108)     # COM 12 mm off: outside
        r = k.place("kin_s", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=0.0), None, cls="cube2"); assert "tipped" in r["reasons"]
    finally: os.environ.pop("PLACE", None); PP.OBJECTS.pop("kin_s", None)


def test_kin_support_is_the_top_under_the_footprint():
    """Column aim targets the base's axis; the object rests on the support above it when its footprint overlaps that support's top."""
    from engine import precision_pinch as PP
    k = FixedKin()
    PP.OBJECTS["kin_c"] = dict(PP.OBJECTS["cube2"], extras=[dict(kind="box", size=(0.02, 0.02, 0.02), mass=0.12, dxy=(0.0, 0.10), z=0.02),
                                                             dict(kind="box", size=(0.0125, 0.0125, 0.0125), mass=0.04, dxy=(0.0, 0.108), z=0.0525)])
    os.environ["PLACE"] = "0.0,0.10"
    try:
        r = k.place("kin_c", {}, 1e-3, 0, dict(dx=0.0, dy=0.0, yaw=0.0), None, cls="cube2")
        assert r["ok"] and r["world"]["obj"]["pos"][2] == pytest.approx(PP.TOP + 0.065 + 0.01)                              # on the upper cube, not the base
    finally: os.environ.pop("PLACE", None); PP.OBJECTS.pop("kin_c", None)


def test_kin_reproduces_goal_checks_not_only_steps(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "1"); monkeypatch.setattr(TW, "RELAY_LOOSE", True)
    r = K.run(TW.GENERATORS["wide"](3, 99), 1e-3, seed=0, eps=0.0)
    assert all(s["ok"] for s in r["steps"]) and r["ok"] and all(c["ok"] for c in r["checks"])


def test_nearest_row_and_model_file():
    cells = {"-45": [], "0": [], "30": [], "37.5": [], "45": []}
    assert K.nearest_row(cells, 40.0) == ("37.5", False) and K.nearest_row(cells, -30.0) == ("30", True) and K.nearest_row(cells, -44.0) == ("-45", False)
    assert K.nearest_row(cells, 5.0) == ("0", False) and K.nearest_row(cells, -5.0) == ("0", False)
    b = K.bracket(cells, 18.75); assert [(k, round(w, 3), m) for k, w, m in b] == [("0", 0.375, False), ("30", 0.625, False)]
    assert K.bracket(cells, -30.0) == [("-45", pytest.approx(2/3), False), ("0", pytest.approx(1/3), False)] and K.bracket(cells, 50.0) == [("45", 1.0, False)]
    assert K.bracket({"0": [], "30": []}, -30.0) == [("30", 1.0, True)]                         # past every same-sign row: the mirror
    m = K.load(); assert set(m["landing"]) == {"block32", "block42", "cube3", "cube2", "cube25", "cube35"} and m["setdown"]["delta"] == pytest.approx(0.0011)
    if os.path.exists(K.PROBE): assert K.fit() == m                                               # the committed model is the fit of the records
