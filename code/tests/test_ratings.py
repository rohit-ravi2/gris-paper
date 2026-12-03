"""Regression (H1_RATINGS_FIX.md, 2026-10-20): every robot's RUNTIME torque limit, for every actuator (driven torque motors AND
held position servos), equals the limit the stock MJCF declares, or the documented published-rating override (engine.boxjump
apply_ratings = min(stock, spec/Unitree/vendor rating table)). The bug this guards: held joints used `jnt_actfrcrange or 25.0`,
and the stock H1 declares its limits only as motor ctrlrange, so 9 held H1 joints ran at an invented 25 N m.
Run: python tests/test_ratings.py  (or pytest)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
import branch_i as BI, throw as T


def _stock(path):
    return mujoco.MjModel.from_xml_path(path)


def _check(S, stock, label):
    m = S["m"]; bad = []
    held = {int(h[0]): float(h[3]) for h in S["held"]}
    drv = {int(a): float(t) for a, t in zip(S["jarr"]["aid"], S["jarr"]["tau"])}
    for a in range(m.nu):
        want = BI.stock_tau(stock, a); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0]))
        got = [float(m.actuator_forcerange[a][1])] + ([held[a]] if a in held else []) + ([drv[a]] if a in drv else [])
        if not np.allclose(got, want): bad.append((jn, want, got))
    assert not bad, f"{label}: runtime limits != stock declared limits: {bad}"


def test_branch_i_plants_match_stock_limits():
    for r, cfg in BI.ROBOTS.items():
        S = BI._build(None, {}, r); stock = _stock(cfg["mjcf"])
        _check(S, stock, f"branch_i {r}")
        BI.apply_dt(S, 0.0005); _check(S, stock, f"branch_i {r} dt 0.5 ms")


def test_throw_plants_match_stock_limits():
    for r in BI.ROBOTS:
        S = T.setup(r, ball=False, mass=0.0)
        _check(S, _stock(T.CFG[r].get("mjcf") or BI.ROBOTS[r]["mjcf"]), f"throw {r}")


def test_published_override_is_min_of_stock_and_rating_table():
    from engine import boxjump as BJ
    for r in ("G1", "H1"):
        S = BI._build(None, {}, r); stock = _stock(BI.ROBOTS[r]["mjcf"]); rt = BJ.rating_table(r)
        BJ.apply_ratings(S, r); m = S["m"]; held = {int(h[0]): float(h[3]) for h in S["held"]}
        for a in range(m.nu):
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0]))
            want = min(BI.stock_tau(stock, a), rt.get(jn, np.inf))
            assert np.isclose(float(m.actuator_forcerange[a][1]), want), (r, jn, want, float(m.actuator_forcerange[a][1]))
            if a in held: assert np.isclose(held[a], want), (r, jn, want, held[a])


def test_no_silent_fallback():
    m = _stock(BI.ROBOTS["H1"]["mjcf"]); m.actuator_ctrllimited[0] = 0
    try: BI.stock_tau(m, 0)
    except ValueError: return
    raise AssertionError("an actuator with no declared limit must raise, not fall back")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("PASS", k)
