"""Fast unit tests for engine.reach_motion (S1d). Run: PYTHONPATH=src .venv/bin/python tests/test_reach_motion.py
Kinematic only, on S1c's planning plant (built once): the dense path check, the robot-level requirements, the arm-clearing phase,
the execution threshold and refusal, determinism of the plan, the sealed draw. About 1 min (most of it the plant build and one
reach solve twice)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import reach_motion as RM, stance as ST, wholebody as WB, wholebody_balance as WBB


def _P():
    return ST._planner_model()


_POST = {}


def _post_step():
    """The planned standing posture after one toe-out 0.9 rad step of the right foot, 4 cm outward (an S1c grid candidate; S1c
    executed it on sealed): the hip-yaw/roll links turn toward the hanging right thumb."""
    if "q" not in _POST:
        P = _P(); m = P["m"]; d = mujoco.MjData(m); d.qpos[:] = P["q0"]; mujoco.mj_forward(m, d); frame = ST.stance_frame(P["feet"], d)
        ev = ST.eval_candidate(m, P["kin"], P["feet"], P["q0"], [("right", 0.0, 0.04, 0.9)], [], frame, reach=False)
        _POST["q"] = np.array(ev["q_stance"])
    return _POST["q"]


def _sweep(q0, kin, droll, dpitch):
    q = q0.copy(); q[kin.jq("right_shoulder_roll_joint")] += droll; q[kin.jq("right_shoulder_pitch_joint")] += dpitch; return q


def test_path_check_flags_straight_sweep_through_hip_and_accepts_tucked_path():
    """Right arm adducted by 0.1 rad: pitch -0.6 and +0.3 rad are both clear, but the straight sweep between them passes the hand
    through the hip (pitch 0: ~33 mm inside the requirement). The dense check must flag it; the same move done abducted (tuck:
    abduct, swing, adduct) must pass. Endpoint-only checking (S1's) would accept both."""
    P = _P(); m = P["m"]; q0 = P["q0"]; kin = RM.reach_kin(m, q0, RM.R_HOLD); reqs = [p[2] for p in RM.motion_pairs(kin)]
    qa = _sweep(q0, kin, 0.1, -0.6); qb = _sweep(q0, kin, 0.1, 0.3)
    d = mujoco.MjData(m); pairs = RM.motion_pairs(kin)
    for q in (qa, qb):   # precondition: both endpoints satisfy the requirement
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); assert (RM.clearance(m, kin, d, pairs) - np.array(reqs)).min() >= 0
    straight = RM.check_segment(m, kin, [qa, qb], [0.0, 1.0], reqs)
    assert (not straight["ok"]) and straight["worst_excess_mm"] < -20 and ("hip" in straight["pair"] or "knee" in straight["pair"]), straight
    tucked = [qa, _sweep(q0, kin, -0.2, -0.6), _sweep(q0, kin, -0.2, 0.3), qb]
    c = RM.check_segment(m, kin, tucked, [0.0, 1/3, 2/3, 1.0], reqs)
    assert c["ok"], c


def test_path_check_flags_a_reference_that_leaves_the_balance_envelope():
    """Added after dev r1 (a projected waypoint had put the reference CoM outside the support polygon): a path through a 0.35 rad
    backward trunk lean (beyond TRUNK_BACK_MAX) is flagged even though no arm pair comes near the body."""
    P = _P(); m = P["m"]; q0 = P["q0"]; kin = RM.reach_kin(m, q0, RM.R_HOLD); reqs = [p[2] for p in RM.motion_pairs(kin)]
    qb = q0.copy(); qb[kin.jq("waist_pitch_joint")] -= 0.35
    c = RM.check_segment(m, kin, [q0, qb, q0], [0.0, 0.5, 1.0], reqs)
    assert not c["ok"] and c["envelope_fail_samples"] > 0 and c["worst_excess_mm"] >= 0, c
    assert RM.check_segment(m, kin, [q0, q0], [0.0, 1.0], reqs)["ok"]


def test_requirements_are_the_robots_not_the_start_postures():
    """S1c's mechanism: Kin built at a posture where the thumb sits near the hip caps the thumb-hip requirement at half that distance.
    reach_kin keeps the full requirement for hand pairs and caps only structural shoulder pairs (at the factory stance)."""
    P = _P(); m = P["m"]; q1 = _post_step()
    k_s1 = WB.Kin(m, q1); k_rm = RM.reach_kin(m, q1, RM.R_MOTION)
    nm = lambda p: RM.pair_name(m, k_s1, p)
    hand_hip = [(p, q) for p, q in zip(k_s1.pairs[:k_s1.n_arm_pairs], k_rm.pairs[:k_rm.n_arm_pairs]) if nm(p).startswith("right_hand_thumb") and "|right_hip" in nm(p)]
    assert hand_hip and min(p[2] for p, _ in hand_hip) < 0.010, [(nm(p), p[2]) for p, _ in hand_hip]   # S1's Kin: capped below 1 cm
    assert all(abs(q[2] - RM.R_MOTION) < 1e-12 for _, q in hand_hip)                                    # S1d: the full motion requirement
    sh = [q for q in k_rm.pairs[:k_rm.n_arm_pairs] if nm(q).startswith("right_shoulder_roll_link|torso")]
    assert sh and min(q[2] for q in sh) < RM.R_MOTION                                                   # structural shoulder pair: capped


def test_clear_arms_moves_only_the_arms_out_of_the_requirement():
    P = _P(); m = P["m"]; q1 = _post_step()
    kin = RM.reach_kin(m, q1, RM.R_MOTION); path, worst = RM.clear_arms(m, kin, q1)
    assert len(path) > 1 and worst >= -1e-4, worst
    arm_q = set(sum((kin.arm_q[s] for s in RM.SIDES), []))
    moved = [i for i in range(m.nq) if abs(path[-1][i] - q1[i]) > 1e-12]
    assert moved and set(moved) <= arm_q, moved


def test_execution_threshold_is_the_pose_gate():
    base = dict(cons_ok=True, torque_ok=True, residual_pos=[0.0049], residual_rot=[np.radians(2.9)])
    assert RM.executable(base)
    assert not RM.executable(dict(base, residual_pos=[0.0051]))
    assert not RM.executable(dict(base, residual_rot=[np.radians(3.1)]))
    assert not RM.executable(dict(base, cons_ok=False)) and not RM.executable(dict(base, torque_ok=False))
    # S1/S1c would execute a 7.7-14.7 mm plan (REFUSE_POS 2 cm); S1d does not
    assert WB.REFUSE_POS > 0.0147 and not RM.executable(dict(base, residual_pos=[0.0077]))
    # a non-executable plan is handed to S1b's run_target in a form its own refusal rule refuses (the robot does not move)
    sol = RM._refused_sol(dict(base, feasible=True, residual_pos=[0.0077]))
    refused = bool(not sol["feasible"] and (not sol["cons_ok"] or not sol["torque_ok"] or max(sol["residual_pos"]) > WB.REFUSE_POS or max(sol["residual_rot"]) > WB.REFUSE_ROT))
    assert refused


def test_better_prefers_executable_then_feasible_then_residual():
    a = dict(executable=True, feasible=False, residual_pos=[0.004], residual_rot=[0.0])
    b = dict(executable=False, feasible=True, residual_pos=[0.0001], residual_rot=[0.0])
    c = dict(executable=True, feasible=True, residual_pos=[0.0009], residual_rot=[0.0])
    assert RM._better(a, b) is a and RM._better(a, c) is c and RM._better(None, a) is a


def test_plan_motion_is_deterministic():
    """Same start, same targets -> the identical plan (every waypoint, residual, check)."""
    P = _P(); m = P["m"]; q0 = P["q0"]
    tg = [t for t in RM.dev_targets() if t["id"] == "s101_table_0"][0]
    a = RM.plan_motion_checked(m, q0.copy(), tg["hands"]); b = RM.plan_motion_checked(m, q0.copy(), tg["hands"])
    assert a["executable"] and a["seg_phase"] == b["seg_phase"]
    assert len(a["path"]) == len(b["path"]) and all(np.array_equal(x, y) for x, y in zip(a["path"], b["path"]))
    assert a["residual_pos"] == b["residual_pos"] and a["path_check"] == b["path_check"]


def test_sealed_draw_is_new_and_sized():
    assert RM.SEALED_SEED not in (101, 202, 303, 404)
    tg = RM.sealed_targets(); c = {}
    for t in tg: c[RM.subclass(t)] = c.get(RM.subclass(t), 0) + 1
    assert c.get("floor") == 20 and c.get("floor_pair") == 10 and c.get("table", 0) + c.get("low", 0) >= 10, c
    assert not ({t["id"] for t in tg} & {t["id"] for t in RM.dev_targets()})


if __name__ == "__main__":
    t0 = time.time(); fails = 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        t1 = time.time()
        try:
            fn(); print(f"PASS {name} ({time.time() - t1:.1f} s)", flush=True)
        except Exception as ex:
            import traceback; fails += 1; print(f"FAIL {name}: {ex!r}"); traceback.print_exc()
    print(f"{'ALL PASS' if not fails else f'{fails} FAILED'} in {time.time() - t0:.1f} s")
    sys.exit(1 if fails else 0)
