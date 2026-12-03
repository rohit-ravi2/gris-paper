"""Generic skills, ninth set: arm skills on a legged body (form legged_arm). One wrapper turns an arm skill into its legged-arm
cell: the legs (and every other joint actuator) run the Stance controller (support-force feedforward, posture hold, capture-point
balance on two feet); the arm skill's own controller then overwrites the arm and gripper actuators. The arm plan is made from
the model at the start pose exactly as on a fixed base; the stance keeps the base where the plan assumes it."""
import dataclasses
import numpy as np
from .base import Lazy, register, get

WRAPPED = ("reach", "trace_path", "track_target", "hold_payload", "pick_place", "lift_hold", "push_object", "press", "turn_lever", "stack", "wipe", "slide_rail", "open_door")


# form-specific parameter overrides (data, not code: a skill factory can add rows). wipe: a floating base slides under the friction
# reaction of a deep press, so press shallower (press_depth still raises it to reach 2 * f_min from the measured stiffness).
LEGGED_DEFAULTS = {"wipe": dict(depth=0.005)}

_SETTLED = {}


def settled(body, compliance=0.15, T=1.0, dz=0.0, pitch=0.0):
    """A copy of the body whose start keyframe is its stance settled under the Stance controller for T s (cached per body): plans
    made at the start pose then match the pose the body actually holds. dz / pitch (humanize.body_use): the stance is first moved to
    that crouch / hip hinge with the feet fixed (posture_q), and the Stance holds it (b._stance_qdes)."""
    import copy
    import numpy as np
    from movement_law.scene import Scene
    from movement_law.construct.stance import Stance, posture_q
    from .library import _key_id, _mj
    key = (body.name, compliance, T, round(dz, 4), round(pitch, 4), tuple(sorted((n, e.get("chain_root")) for n, e in body.end_effectors.items())))
    if key not in _SETTLED:
        mj = _mj(); m = Scene(body).compile(); d = mj.MjData(m); k = _key_id(m, body)
        if k >= 0: mj.mj_resetDataKeyframe(m, d, k)
        mj.mj_forward(m, d); qdes = None
        if dz or pitch:
            st0 = Stance(body, m, d, compliance=compliance); qp, _ = posture_q(body, m, np.array(d.qpos), dz=dz, pitch=pitch)
            d.qpos[:] = qp; d.qvel[:] = 0; mj.mj_forward(m, d); qdes = np.array(qp[st0.qadr])
        st = Stance(body, m, d, compliance=compliance, q_des=qdes)
        for _ in range(int(T / m.opt.timestep)): st(m, d); mj.mj_step(m, d)
        q = np.array(d.qpos); _SETTLED[key] = (q, qdes)
    b = copy.copy(body); b._key_override, b._stance_qdes = _SETTLED[key]; return b


class BaseComp:
    """G1-PORT-01 (2026-11-27). On a two-footed body the stance's capture-point balance moves the base under the arm, so an arm plan
    made at the settled pose lands off target in the world (G1: 2.4 cm on reach). Each step this measures, at the arm's CURRENT
    chain angles, where the effector frame would be with the base and legs at the settled pose versus where it is now, and adds the
    damped-least-squares chain correction for that difference (position + orientation) to the chain's position commands. It sees
    only the base motion (both poses use the same chain angles, less the correction already applied), so it never fights a press,
    a contact or the arm's own lag. The residual is integrated into the correction (time constant 20 ms).
    Position actuators only (other types unchanged)."""
    def __init__(self, body, m, d, q_settled, lam=0.02, w_rot=0.3):
        from .manip import Manip
        mj = _mj9(); self.mp = Manip(body, m, d); self.mj = mj
        self.rows = [r for r in self.mp.chain_rows if r.type == "position"]
        self.idx = [r.index for r in self.rows]; self.dof = np.array([r.dof for r in self.rows], int); self.qa = np.array([m.jnt_qposadr[r.joint_id] for r in self.rows], int)
        self.qs = np.array(q_settled); self.dn = mj.MjData(m); self.lam = lam
        self.lo = np.array([r.ctrlrange[0] if r.ctrlrange else -np.inf for r in self.rows]); self.hi = np.array([r.ctrlrange[1] if r.ctrlrange else np.inf for r in self.rows])
        self.w_rot = w_rot; self.jp = np.zeros((3, m.nv)); self.jr = np.zeros((3, m.nv)); self.dq = np.zeros(len(self.rows))

    def _pose(self, m, d):
        b = self.mp.eb; return self.mp.point_pos(d), np.array(d.xmat[b]).reshape(3, 3)

    def __call__(self, m, d):
        if not self.rows: return
        mj = self.mj; dn = self.dn; nq = min(len(self.qs), m.nq)
        dn.qpos[:nq] = self.qs[:nq]; dn.qpos[nq:] = d.qpos[nq:]
        dn.qpos[self.mp.qa_all] = d.qpos[self.mp.qa_all]; dn.qpos[self.qa] -= self.dq; mj.mj_kinematics(m, dn)   # the arm as if uncorrected
        pn, Rn = self._pose(m, dn); pa, Ra = self._pose(m, d)
        ep = pn - pa; Re = Rn @ Ra.T; er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        mj.mj_jac(m, d, self.jp, self.jr, pa, self.mp.eb)
        J = np.vstack([self.jp[:, self.dof], self.w_rot * self.jr[:, self.dof]]); e = np.r_[ep, self.w_rot * er]
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam ** 2 * np.eye(6), e); a_ = min(1.0, m.opt.timestep / 0.02)
        self.dq = self.dq + a_ * dq
        for i, a in enumerate(self.idx): d.ctrl[a] = float(np.clip(d.ctrl[a] + self.dq[i], self.lo[i], self.hi[i]))


def _mj9():
    import mujoco
    return mujoco


def _wrap_build(inner_build, compliance, effect=None):
    def build(body, p, dt, seed, pert):
        # whole-body recruitment (humanize.body_use): p["whole_body"] = True (the effect's rule), a rule dict, or False (arm only)
        wb = p.get("whole_body", True)
        if wb is True:
            from movement_law.humanize.body_use import synergy_for
            wb = synergy_for(effect)
        if wb:
            from movement_law.humanize.body_use import whole_body
            body = whole_body(body, waist=wb.get("waist", False))
        body = settled(body, p.get("stance_compliance", compliance), dz=(wb or {}).get("dz", 0.0), pitch=(wb or {}).get("pitch", 0.0))
        ep = inner_build(body, p, dt, seed, pert); arm = ep.controller
        def factory(m, d):
            from movement_law.construct.stance import Stance
            st = Stance(body, m, d, compliance=p.get("stance_compliance", compliance), q_des=getattr(body, "_stance_qdes", None))
            biped = len(st.feet) == 2
            cop = p.get("stance_cop")
            if cop is None: cop = biped                         # two feet: ankle (CoP) balance, no hip shift: the base holds still under the arm
            if cop: st.enable_cop(k_xi=p.get("cop_k", 3.0), margin=p.get("cop_margin", 0.02), kb=0.0)
            comp = p.get("base_comp")
            if comp is None: comp = biped and not cop          # base re-aim only when the hip shift is on; >= 3-footed cells are unchanged
            bc = None
            if comp:
                bc = BaseComp(body, m, d, body._key_override, w_rot=p.get("base_comp_rot", 0.3))
                bc.mp.qa_all = np.array([m.jnt_qposadr[j] for j in bc.mp.joints], int)
            def f(m_, d_):
                st(m_, d_); arm(m_, d_)
                if bc is not None: bc(m_, d_)
            return f
        return dataclasses.replace(ep, controller=Lazy(factory), info=dict(ep.info, legged_wrapper=True, whole_body=wb or None))
    return build


def legged(name, compliance=0.15):
    sk = get(name); req = (set(sk.requires) - {"stable_base"}) | {"legged", "statically_stable_stance", "arm"}
    return dataclasses.replace(sk, name=f"{name}_legged", requires=frozenset(req), build=_wrap_build(sk.build, compliance, effect=getattr(sk, "effect", None)),
                               description=sk.description + " (on a legged body: the legs hold the stance under the arm's reaction)",
                               defaults=dict(sk.defaults, stance_compliance=compliance, **LEGGED_DEFAULTS.get(name, {})))


for _n in WRAPPED:
    try: register(legged(_n))
    except KeyError: pass
