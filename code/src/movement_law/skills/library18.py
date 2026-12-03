"""Generic skills, eighteenth set (step 5; legged whole-body postures, engineering only: no gait, no P-B2 overlap).
Same batch layout (builder + register + tests/test_mlaw_library18.py).
  sit_down  support:posture:sit       whole_body  lower the rear onto the haunches/trunk with the front feet planted, hold
  stand_up  support:posture:stand_up  whole_body  from that sit (settled on the body at build time), rise to the stance and hold
The sit posture is searched on the body: the smallest rear-down pitch (with drop and rearward shift) whose feet-fixed IK closes
and puts the seat (non-foot robot geoms) press_frac x standing height below the floor (so it bears weight); a body that cannot reach it refuses."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init, _key_id


def _mj():
    import mujoco
    return mujoco


def _seat_low(m, q, seat):
    """Lowest world z of the seat geoms (robot geoms that are not support feet) at configuration q (AABB corners)."""
    mj = _mj(); d = mj.MjData(m); d.qpos[:] = q; mj.mj_forward(m, d); best = np.inf
    S = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in seat:
        c = m.geom_aabb[g][:3]; h = m.geom_aabb[g][3:]; R = d.geom_xmat[g].reshape(3, 3)
        best = min(best, float(np.min((d.geom_xpos[g] + (c + S * h) @ R.T)[:, 2])))
    return best


def _settled(body, p):
    from movement_law.construct.stance import Stance
    mj = _mj(); m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); st0 = Stance(body, m0, d0, compliance=p["compliance"])
    for _ in range(int(0.5 / m0.opt.timestep)): st0(m0, d0); mj.mj_step(m0, d0)
    return m0, d0


def sit_posture(body, m0, d0, p, press):
    """(q_sit, pitch, drop_frac, dx): the smallest rear-down pitch (with drop and rearward shift) whose feet-fixed IK closes and puts
    the seat (non-foot robot geoms) `press` below the floor. None when the body cannot reach a sit."""
    from movement_law.construct.stance import posture_q
    mj = _mj(); q_set = np.array(d0.qpos); zb = float(q_set[2])
    att = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.attitude_body)
    hs = 1.0 if float(d0.xmat[att].reshape(3, 3)[0, 0]) >= 0 else -1.0     # the body faces +x or -x (e.g. ANYmal faces -x): rear = -hs * x
    feet = body.support_feet(m0); fx = np.array([d0.xpos[b][0] - q_set[0] for b, _ in feet])
    seat = sorted(set(body.robot_geoms(m0)) - set(body.contact_geoms(m0)) - set(body.passive_contact_geoms(m0)))
    seat = [g for g in seat if m0.geom_contype[g] or m0.geom_conaffinity[g]]
    for ang in np.arange(p["pitch_min"], p["pitch_max"] + 1e-9, 0.05):
        for frac in (0.4, 0.45, 0.5, 0.55):
            for dxf in (0.3, 0.4, 0.5, 0.6):
                dx = -hs * dxf * float(np.max(np.abs(fx)))               # shift rearward by a fraction of the hip-to-foot half length
                q, err = posture_q(body, m0, q_set, dz=-frac * zb, pitch=-hs * ang, dx=dx)   # about world +y: lowers the rear end
                if err <= 5e-3 and _seat_low(m0, q, seat) <= -press: return q, float(ang), float(frac), float(dx)
    return None


def build_sit(body, p, dt, seed, pert):
    from movement_law.construct.stance import Stance
    from movement_law.construct.traj import minjerk
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settled(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    att = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.attitude_body); R0 = d0.xmat[att].reshape(3, 3); pitch0 = float(np.arcsin(np.clip(-R0[2, 0], -1, 1)))
    pick = sit_posture(body, m0, d0, p, p["press_frac"] * float(d0.qpos[2]))     # press scales with the body's standing height
    if pick is None: raise RuntimeError("no feet-fixed sit posture puts the seat on the ground")
    q_goal, ang, frac, dx = pick
    def ctl(m, d):
        st = Stance(body, m, d, compliance=p["compliance"]); qa = st.qadr; q_from = np.array(d.qpos[qa]); q_to = q_goal[qa]
        c_from = np.array(d.subtree_com[root][:2])
        def f(m_, d_):
            s = np.clip((d_.time - p["t_move"]) / p["move_s"], 0.0, 1.0); st.q_des = q_from + (q_to - q_from) * minjerk(s)
            if st.Jb is not None: st.com_ref = c_from + (c_goal - c_from) * minjerk(min(1.0, s / p["balance_until"]))
            st(m_, d_)
        return f
    dg = mj.MjData(m0); dg.qpos[:] = q_goal; mj.mj_forward(m0, dg); c_goal = np.array(dg.subtree_com[root][:2])
    goal = G.Sitting(pitch0=pitch0, rear_down_min=p["rear_down_min"], load_frac=p["load_frac"], min_feet=2, hold_s=p["hold_s"])
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(pitch=float(ang), drop_frac=float(frac), dx=float(dx), pitch0=pitch0))


register(Skill("sit_down", "support:posture:sit", "whole_body", frozenset({"legged", "legs:4", "statically_stable_stance"}), build_sit,
               "lower the rear (feet-fixed posture searched on the body: the smallest rear-down pitch that rests the trunk on the ground), keep the front feet planted, and hold the sit",
               "resting, waiting low and stable, lowering the body to load or unload",
               defaults=dict(pitch_min=0.3, pitch_max=0.8, press_frac=0.11, rear_down_min=0.15, load_frac=0.15, t_move=0.5, move_s=2.5, balance_until=0.6,
                             hold_s=1.0, settle_s=1.2, compliance=0.15, noise_rad=0.01),
               perturbations=("nominal", "init_noise"),
               ranges=dict(press_frac=(0.09, 0.15), move_s=(2.0, 3.0))))


# ------------------------------------------------------------------ stand up from a sit
def build_stand_up(body, p, dt, seed, pert):
    from movement_law.construct.stance import Stance
    from movement_law.construct.traj import minjerk
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settled(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    att = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.attitude_body); R0 = d0.xmat[att].reshape(3, 3)
    pitch0 = float(np.arcsin(np.clip(-R0[2, 0], -1, 1))); roll0 = float(np.arctan2(R0[2, 1], R0[2, 2])); z_stand = float(d0.subtree_com[root][2])
    pick = sit_posture(body, m0, d0, p, p["press_frac"] * float(d0.qpos[2]))     # press scales with the body's standing height
    if pick is None: raise RuntimeError("no feet-fixed sit posture on this body to start from")
    q_sit = pick[0]
    # the start: sit down on the body itself (same controller as sit_down) and keep the settled state
    ds = mj.MjData(m0); ds.qpos[:] = q_set; mj.mj_forward(m0, ds); st = Stance(body, m0, ds, compliance=p["compliance"]); qa = st.qadr
    qf = np.array(ds.qpos[qa]); T = p["sit_s"]; n = int((T + 1.0) / m0.opt.timestep)
    for i in range(n):
        s_ = min(1.0, i * m0.opt.timestep / T); st.q_des = qf + (q_sit[qa] - qf) * minjerk(s_); st(m0, ds); mj.mj_step(m0, ds)
    q_seat = np.array(ds.qpos); hinge = [int(m0.jnt_qposadr[j]) for j in range(m0.njnt) if int(m0.jnt_type[j]) in (2, 3)]
    def init(m, d):
        d.qpos[:] = q_seat; d.qvel[:] = 0.0
        if p["_noise"]: d.qpos[hinge] += rng.normal(0.0, p["_noise"], len(hinge))
        mj.mj_forward(m, d)
    def ctl(m, d):
        st2 = Stance(body, m, d, compliance=p["compliance"]); qa2 = st2.qadr; q_from = np.array(d.qpos[qa2]); q_to = q_set[qa2]
        c_from = np.array(d.subtree_com[root][:2])
        def f(m_, d_):
            s = np.clip((d_.time - p["t_move"]) / p["move_s"], 0.0, 1.0); st2.q_des = q_from + (q_to - q_from) * minjerk(s)
            if st2.Jb is not None: st2.com_ref = c_from + (c_goal - c_from) * minjerk(s)
            st2(m_, d_)
        return f
    c_goal = np.array(d0.subtree_com[root][:2])
    goal = G.StoodUp(z_stand=z_stand, pitch=pitch0, roll=roll0, tol=p["tol"], att_tol=p["att_tol"], hold_s=p["hold_s"])
    return Episode(lambda: Scene(body).compile(dt), init, Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(sit_pitch=float(pick[1]), seat_com_z=float(ds.subtree_com[root][2]), stand_com_z=z_stand))


register(Skill("stand_up", "support:posture:stand_up", "whole_body", frozenset({"legged", "legs:4", "statically_stable_stance"}), build_stand_up,
               "from a sit settled on the body (the sit_down posture), rise back to the settled stance height and attitude and hold it",
               "getting up after resting, rising before walking",
               defaults=dict(pitch_min=0.3, pitch_max=0.8, press_frac=0.11, sit_s=2.5, t_move=0.3, move_s=2.5, hold_s=1.0, settle_s=1.2,
                             tol=0.015, att_tol=0.05, compliance=0.15, noise_rad=0.01),
               perturbations=("nominal", "init_noise"),
               ranges=dict(press_frac=(0.09, 0.15), move_s=(2.0, 3.0))))
