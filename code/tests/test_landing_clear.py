"""WIDE_LANDING_CLEAR (opt-in): relay spots keep a footprint gap at the EXPECTED LANDING (the spot plus the hand's landing offset, plus a
rotated pick's extra along the carry on a first hop), not only 5 cm between centres at the spot. Kinematic stand-in, chain+recover
arm: 21 of the 22 remaining tips were relay landings 34-46 mm from a 4 cm base whose spot sat exactly at the 5 cm rule's edge; the
landing moved 8-16 mm along the carry onto the base's edge. Written before the code (2026-11-22). No plant."""
import json
import numpy as np
import pytest
from engine import task_wide as TW, stack_stab as SS, wide_plan as WP, wide_kin as WK, task_rearrange  # noqa: F401

TOP = 0.64
TIPPED = [("wide", 92, 3), ("wide", 92, 9), ("wide", 97, 4), ("wide", 99, 1), ("wide", 99, 6), ("wide3", 92, 11), ("wide3", 97, 5),
          ("wide3", 98, 5), ("wide3", 98, 9), ("wide3", 99, 0), ("wide3", 99, 10)]
DEV = [(g, s, k) for g in ("wide", "wide3") for s in (92, 97, 98, 99) for k in range(12)]


def B(i, xy, size, shape="box", yaw=0.0, z=None):
    hz = size[2] if shape == "box" else size[1]
    return dict(id=i, xy=np.array(xy, float), zc=TOP + hz if z is None else z, hz=hz, shape=shape, size=size, yaw_deg=yaw, mass=0.05)


@pytest.fixture(autouse=True)
def v1(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False); monkeypatch.setattr(TW, "STACK_CHECK", False); monkeypatch.setattr(TW, "RELAY_LOOSE", False)
    monkeypatch.setattr(TW, "RECOVER", False); monkeypatch.setattr(TW, "CHAIN_SEARCH", False)


# ---------------------------------------------------------------- the gap (pure)
def test_landing_gap_against_a_base():
    base = B("base", [0.30, 0.0], (0.02, 0.02, 0.02)); a = B("a", [0.30, -0.2], (0.015, 0.015, 0.015), yaw=30.0)
    g = lambda y: SS.landing_gap([base, a], "a", np.array([0.30, y]))
    assert g(-0.050) == pytest.approx(0.050 - 0.020 - 0.015 - SS.LAND_R, abs=1e-9)          # 9 mm: the spot at the 5 cm edge, landed there
    assert g(-0.050 + 0.014) < 0                                                              # landed 14 mm along the carry: on the base's edge
    assert g(-0.2) > 0.1 and SS.landing_gap([a], "a", np.array([0.3, 0.0])) == np.inf      # nothing else on the table


def test_landing_gap_squares_the_object_and_respects_neighbour_yaw():
    a = B("a", [0.0, 0.0], (0.015, 0.015, 0.015), yaw=40.0); nb = B("n", [0.0, 0.06], (0.015, 0.015, 0.015), yaw=45.0)
    gap = SS.landing_gap([a, nb], "a", np.array([0.0, 0.0]))
    assert gap == pytest.approx(0.06 - 0.015 - 0.015*np.sqrt(2) - SS.LAND_R, abs=1e-6)        # a lands square; the neighbour's corner faces it


def test_expected_landing_offset():
    # right hand carrying +y: the hand's bias; a first hop from a rotated, unaligned pick adds the extra offset along the carry
    o_plain = TW.landing_offset_for(0.0, ("box", (0.015, 0.015, 0.015)), "cube", +1.0, first=True, side="right")
    o_rot = TW.landing_offset_for(37.5, ("box", (0.015, 0.015, 0.015)), "cube", +1.0, first=True, side="right")
    o_later = TW.landing_offset_for(37.5, ("box", (0.015, 0.015, 0.015)), "cube", +1.0, first=False, side="right")
    assert np.allclose(o_plain, WP.landing_offset("right")) and np.allclose(o_later, o_plain)
    assert o_rot[1] - o_plain[1] == pytest.approx(WP.expected_offset(37.5) - WP.OFFSET_NOMINAL, abs=1e-9)


# ---------------------------------------------------------------- run_wide wiring (plan level)
def plan(spec, flag, monkeypatch):
    monkeypatch.setattr(TW, "LANDING_CLEAR", flag); r = TW.run_wide(spec, plan_only=True, verbose=False)
    return r, json.dumps(dict(plan=r["plan"], steps=r["steps"], seq=r.get("sequence"), walks=r.get("walk_plan")), default=float, sort_keys=True)


def first_fail(r): return next((x for x in r["steps"] if not x["ok"]), None)


def test_flag_off_never_calls_the_gap(monkeypatch):
    monkeypatch.setattr(SS, "landing_gap", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    for g, s, k in TIPPED[:4]: plan(TW.GENERATORS[g](k, s), False, monkeypatch)


def test_flag_on_relay_spots_keep_the_gap(monkeypatch):
    """Independent recomputation: every relay of a chain chosen under the flag (not landing_fallback) keeps LAND_GAP at its expected
    landing from every 4 cm base (bases never move, so their footprints are the spec's)."""
    n = 0
    for g, s, k in TIPPED:
        spec = TW.GENERATORS[g](k, s); r, _ = plan(spec, True, monkeypatch); objs = {o["id"]: o for o in spec["scene"]["objects"]}
        nom = TW.nominal("right"); moved = {gg[1] for gg in spec["goal"]}
        bases = [B(o["id"], nom + np.array(o["xy"]), TW.geom(o["kind"])[1], TW.geom(o["kind"])[0]) for o in spec["scene"]["objects"]
                 if o["id"] not in moved and "size" in TW.CATALOG[o["kind"]]]
        P = r["plan"]
        for i, e in enumerate(P):
            if not e.get("hops") or (i > 0 and P[i - 1].get("landing_fallback") and P[i - 1]["obj"] == e["obj"]): continue
            a = e["obj"]; p0 = np.array(next(q["pick"] for q in P[i + 1:] if q.get("obj") == a and "pick" in q)); sg = 1.0 if e["hops"][-1][1] >= p0[1] else -1.0
            ab = B(a, p0, TW.geom(objs[a]["kind"])[1], TW.geom(objs[a]["kind"])[0], yaw=objs[a].get("yaw", 0.0))
            for h in e["hops"]:
                h = np.array(h); first = np.linalg.norm(h - p0) <= TW.HOP_MAX + 1e-9
                off = TW.landing_offset_for(objs[a].get("yaw", 0.0), TW.geom(objs[a]["kind"]), objs[a]["kind"], sg, first, "right" if sg > 0 else "left")
                if bases: assert SS.landing_gap(bases + [ab], a, h + off) >= TW.LAND_GAP - 1e-6, (spec["name"], a, h.tolist()); n += 1
    assert n >= 10


def test_flag_on_moves_the_tipping_spots(monkeypatch):
    changed = 0
    for g, s, k in TIPPED:
        spec = TW.GENERATORS[g](k, s); _, a = plan(spec, False, monkeypatch); _, b = plan(spec, True, monkeypatch); changed += a != b
    assert changed >= 9


def test_flag_on_never_plans_less(monkeypatch):
    for g, s, k in DEV:
        spec = TW.GENERATORS[g](k, s); r0, _ = plan(spec, False, monkeypatch)
        if first_fail(r0) is None:
            r1, _ = plan(spec, True, monkeypatch); assert first_fail(r1) is None, (spec["name"], first_fail(r1))


def test_fallback_is_flagged(monkeypatch):
    """Where no chain keeps the landing gap, the plain chain is used and flagged (the check never plans less)."""
    monkeypatch.setattr(SS, "landing_gap", lambda *a, **k: -1.0)
    r, _ = plan(TW.GENERATORS["wide"](3, 92), True, monkeypatch)
    assert first_fail(r) is None and any(p.get("landing_fallback") for p in r["plan"])


def test_kin_tips_drop(monkeypatch):
    """Kinematic stand-in (record only, optimistic), chain+recover arm on the tipped tasks: the flag removes most relay tips."""
    monkeypatch.setattr(TW, "CHAIN_SEARCH", True); monkeypatch.setattr(TW, "RECOVER", True); M = WK.load(); tips = {}
    for flag in (False, True):
        monkeypatch.setattr(TW, "LANDING_CLEAR", flag); n = 0
        for g, s, k in TIPPED:
            spec = TW.GENERATORS[g](k, s)
            for d in range(4):
                r = WK.run(spec, 1e-3, seed=1000*k + d, model=M); f = WK.first_fail(r); n += bool(f and "tipped" in (f["reasons"] or []))
        tips[flag] = n
    assert tips[False] >= 15 and tips[True] <= tips[False]//3, tips


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_LANDING_CLEAR" in open(v1.__file__).read()
