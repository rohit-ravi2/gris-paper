"""Generic skills, set 48 (2026-11-30, BEHAVIOR campaign): hang a part on a peg by a CAGE grasp on its handle bar. MIT licence.

Why: the parallel-jaw ring_over_peg cannot be planned on the G1 (no reachable nut / peg layout at the derived surface; IK misses by
1.0 m at higher stands: the jaws-across pose is not a Dex3 pose), and it blocked every BEHAVIOR `attached` literal (lights, posters,
pictures, blinds, smoke detectors, cameras on tripods; 19 of the first 500 activities). The G1's working grasp on a free part is the
palm-down cage on a horizontal bar (hammer, shovel, bag handles). So the attach proxy here is a hanger: a flat frame with a square
hole and a carry bar on two posts above it. The right hand cages the bar, lifts the frame clear of the peg top, carries it over a
fixed vertical peg, lowers it until the frame rests on the peg's stand with the peg through the hole, lets go, hand up.

Goal: the frame's centre within the hole clearance of the peg axis AND resting at stand height (engaged around the peg, not perched
on its top), at rest, released. Nothing is welded; the peg is static scene geometry; real actuator limits; free-standing base."""
import numpy as np
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register


def _mj():
    import mujoco
    return mujoco


class _HangerScene(Scene):
    def __init__(self, body, H):
        super().__init__(body); self._H = H

    def spec(self):
        mj = _mj(); s = super().spec(); H = self._H
        yaw = H["yaw"]; q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]                       # local y = the bar axis
        b = s.worldbody.add_body(name="hanger", pos=list(H["pos"])); b.quat = q; b.add_freejoint(name="hanger_free")
        ax, ay, c, t = H["out_x"], H["out_y"], H["hole"], H["t"]; m4 = H["mass"] * 0.15; fr = [1.0, 0.02, 0.001]
        parts = [((0, (c + ay) / 2, 0), (ax, (ay - c) / 2, t)), ((0, -(c + ay) / 2, 0), (ax, (ay - c) / 2, t)),
                 (((c + ax) / 2, 0, 0), ((ax - c) / 2, c, t)), ((-(c + ax) / 2, 0, 0), ((ax - c) / 2, c, t))]
        for i, (p_, h) in enumerate(parts):
            g = b.add_geom(name=f"hanger_{i}", type=mj.mjtGeom.mjGEOM_BOX, size=list(h), pos=list(p_), mass=m4, rgba=[0.7, 0.55, 0.3, 1], friction=fr)
            g.condim = 4
        hb = H["bar_h"]; L = H["bar_half"]; r = H["bar_r"]; py = L - 0.006
        for k, sy in enumerate((-1, 1)):                                                       # posts at the bar ends (clear of the hand)
            b.add_geom(name=f"hanger_post{k}", type=mj.mjtGeom.mjGEOM_BOX, size=[0.004, 0.004, hb / 2], pos=[0, sy * py, t + hb / 2],
                       mass=H["mass"] * 0.1, rgba=[0.5, 0.5, 0.55, 1])
        g = b.add_geom(name="hanger_bar", type=mj.mjtGeom.mjGEOM_CAPSULE, size=[r, L, 0], pos=[0, 0, t + hb], quat=[np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0],
                       mass=H["mass"] * 0.2, rgba=[0.75, 0.75, 0.8, 1], friction=fr)
        g.condim = 4
        for nm, (xy, hf, ht) in H["stands"]:
            sb = s.worldbody.add_body(name=nm, pos=[xy[0], xy[1], ht / 2])
            sb.add_geom(name=nm, type=mj.mjtGeom.mjGEOM_BOX, size=[hf, hf, ht / 2], rgba=[0.5, 0.5, 0.52, 1], friction=[0.8, 0.02, 0.001])
        pb = s.worldbody.add_body(name="peg", pos=list(H["peg_pos"]))
        pb.add_geom(name="peg", type=mj.mjtGeom.mjGEOM_BOX, size=list(H["peg_half"]), rgba=[0.4, 0.4, 0.45, 1], friction=[0.6, 0.02, 0.001])
        for key in s.keys:
            key.qpos = list(key.qpos) + list(H["pos"]) + q
            if len(key.qvel): key.qvel = list(key.qvel) + [0.0] * 6
        return s


def build_cage_hang(body, p, dt, seed, pert, unhang=False):
    from movement_law import goals as G
    from .library import perturb, _key_id, _ik_plan
    from .library9 import settled
    from .library40 import _pregrasp_init
    from .library46 import two_handed, _cage, _grip_dir, _chain_ok, two_hand_factory, HANDS
    from movement_law.construct.traj import Plan
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    b2 = settled(two_handed(body), p["stance_compliance"]); mj = _mj()
    m0 = Scene(b2).compile(); d0 = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, d0, _key_id(m0, b2)); mj.mj_forward(m0, d0)
    mp, _, _ = _cage(b2, m0, d0, "right_hand", p["bar_r"])
    c = np.array(d0.xpos[m0.body(b2.root_body).id][:2]); t = p["thick"] / 2; bar_up = t + p["bar_h"]        # frame centre -> bar centre
    lift = p["peg_h"] + p["over"]; pick = None; why = []
    for zh in p["bar_z"]:                                                                        # bar height while the frame rests
        for r in p["r_bar"]:
            for a in p["a_bar"]:
                for da, ax in ((x, y) for y in p["bar_axis"] for x in p["da"]):
                    # carry along the arc; the bar axis is radial (the carry is ACROSS the bar: carried along its own axis the bar slid
                    # through the closed cage, hang_diag 2026-11-30), tangential as the fallback
                    u = np.array([np.cos(a), np.sin(a)]); w = u if ax == "radial" else np.array([-u[1], u[0]])
                    s0 = np.r_[c + u * r, zh]; u1 = np.array([np.cos(a + da), np.sin(a + da)]); t0 = np.r_[c + u1 * r, zh]
                    k = dict(approach=(0.0, 0.0, -1.0), grip_dir=_grip_dir(np.r_[w, 0.0])); cl = np.array([0, 0, p["clear"]]); up = np.array([0, 0, lift])
                    for gd in (k["grip_dir"], tuple(-np.asarray(k["grip_dir"]))):
                        # after letting go the hand slides ACROSS the bar before rising (rising straight up, the thumb hooked the bar
                        # and lifted the frame back off the peg, hang_diag 2026-11-30)
                        pl_ = t0 + np.array([0, 0, p["place_dz"]]); out = pl_ + np.r_[np.asarray(gd[:2]) * p["release_side"] * p["release_out"], 0.0]
                        pts = [s0 + cl, s0, s0 + up, t0 + up, pl_, out, out + cl]
                        kk = dict(k, grip_dir=gd); q = _chain_ok(mp, mp.chain_q(d0), pts, kk)
                        if q is not None: break
                    if q is None: why.append(f"z {zh} r {r} a {a:+.2f} da {da:+.2f} {ax}"); continue
                    pick = (zh, r, a, da, w, s0, t0, pts, kk, ax); break
                if pick: break
            if pick: break
        if pick: break
    if pick is None: raise RuntimeError(f"no reachable hanger / peg layout (cage orientation): tried {len(why)}")
    zh, r, a, da, w, s0, t0, pts, kk, ax = pick
    dxy = np.r_[p["_dxy"], 0.0]; pts = [x + dxy for x in pts]; s0 = s0 + dxy
    zs = zh - bar_up - t                                                                          # stand top (frame bottom)
    yaw = float(np.arctan2(w[1], w[0])) - np.pi / 2                                               # local y -> w
    H = dict(pos=(s0[0], s0[1], zs + t + 0.0005), yaw=yaw, out_x=p["out_x"], out_y=p["out_y"], hole=p["hole"], t=t, bar_h=p["bar_h"], bar_half=p["bar_half"],
             bar_r=p["bar_r"], mass=p["mass"] * p["_mass_scale"], peg_pos=(t0[0], t0[1], zs + p["peg_h"] / 2), peg_half=(p["peg_half"], p["peg_half"], p["peg_h"] / 2),
             stands=(("stand_start", (s0[:2], p["stand_half"], zs)), ("stand_peg", (t0[:2], p["stand_half"], zs))))
    if unhang:                                                                                    # the frame starts around the peg; it goes to the free stand
        H["peg_pos"] = (s0[0], s0[1], zs + p["peg_h"] / 2); H["stands"] = (("stand_peg", (s0[:2], p["stand_half"], zs)), ("stand_free", (t0[:2], p["stand_half"], zs)))
    def scene(): return _HangerScene(b2, H)
    m1 = scene().compile(dt); d1 = mj.MjData(m1); mj.mj_resetDataKeyframe(m1, d1, _key_id(m1, b2)); mj.mj_forward(m1, d1)
    plans = []; cavs = []; ths = []; joint_q = []; open_act = []; worst = 0.0
    for h in HANDS:
        mp_h, cav_h, th_h = _cage(b2, m1, d1, h, p["bar_r"]); cavs.append(cav_h); ths.append(th_h)
        if h == "right_hand":
            q_pre, _, _ = mp_h.solve(mp_h.chain_q(d1), pts[0], **kk)
            for i, j in enumerate(mp_h.joints): d1.qpos[m1.jnt_qposadr[j]] = q_pre[i]
            mj.mj_forward(m1, d1)
            wps = [(p["settle_s"], None, "open", "settle: the hand open above the carry bar"), (1.0, tuple(pts[1]), "open", "descend: the bar into the cage", kk),
                   (1.4, None, "max", "cage closes (1 s ramp)"), (1.4, tuple(pts[2]), "max", "lift: the frame up off the peg" if unhang else "lift: the frame clear of the peg top", kk),
                   (p["carry_s"], tuple(pts[3]), "max", "carry: to the free stand" if unhang else "carry: the hole over the peg", kk),
                   (1.4, tuple(pts[4]), "max", "lower: the frame onto the free stand" if unhang else "lower: the frame slides down the peg onto its stand", kk), (1.0, None, "open", "let go"),
                   (1.0, tuple(pts[5]), "open", "slide the open hand off the bar, across it", kk), (1.0, tuple(pts[6]), "open", "hand up and clear", kk), (p["hold_s"], None, "open", "hold")]
            pl, wv = _ik_plan(mp_h, d1, wps); worst = max(worst, wv)
            joint_q += [(m1.joint(j).name, float(q_pre[i])) for i, j in enumerate(mp_h.joints)]
        else:
            q0 = mp_h.chain_q(d1); pl = Plan(q0, grip0="open").add(30.0, q0, "open", "left hand holds still")
        open_act += [(m1.actuator(i).name, float(v)) for i, v in mp_h.open_cmd.items()]; plans.append(pl)
    if worst > 3e-3: raise RuntimeError(f"IK misses the hang plan by {worst:.3f} m")
    goal = G.AllOf(G.ObjectAt(obj="hanger", target=(t0[0], t0[1], zs + t), tol=p["tol_free"] if unhang else p["hole"] - p["peg_half"], z_tol=p["z_tol"]), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), _pregrasp_init(b2, rng, p["_noise"], joint_q, open_act),
                   Lazy(two_hand_factory(b2, plans, cavs, ths, compliance=p["stance_compliance"])), goal, plans[0].duration + 0.3, objects=("hanger",),
                   info=dict(bar_z=zh, r=r, a=a, da=da, bar_axis=ax, start=s0[:2].tolist(), peg=(s0 if unhang else t0)[:2].tolist(), stand_top=zs, ik_err=worst, clearance=p["hole"] - p["peg_half"],
                             grip="palm-down cage on the carry bar", proxy="hanger frame with a square hole " + ("lifted off a fixed peg (detach)" if unhang else "over a fixed peg (attach)")))


HANG_DEFAULTS = dict(stance_compliance=0.15, bar_z=(0.85, 0.80, 0.90, 0.75), r_bar=(0.30, 0.33, 0.27, 0.36), a_bar=(-0.35, -0.2, -0.5, 0.0, -0.65),
                     da=(0.35, -0.35, 0.5, -0.5), bar_axis=("radial", "tangential"), thick=0.008, out_x=0.045, out_y=0.065, hole=0.022, bar_h=0.09, bar_half=0.06, bar_r=0.009, mass=0.15,
                     peg_half=0.011, peg_h=0.045, over=0.025, stand_half=0.08, place_dz=0.004, clear=0.08, z_tol=0.01, tol_free=0.03,
                     release_side=-1.0, release_out=0.06, settle_s=0.5, carry_s=2.0, hold_s=1.0, offset_m=0.008, noise_rad=0.01, mass_frac=0.3)

for _un, _nm, _eff, _desc, _cov in ((False, "cage_hang_on_peg_legged", "assemble:hang_on_peg", "cage a part's carry bar palm-down, lift it over a fixed peg and lower it so the peg passes through its hole",
                                     "attach / hang: pictures, lights, hooks, collars onto posts or pegs (G1 cage grasp)"),
                                    (True, "cage_unhang_from_peg_legged", "disassemble:unhang_from_peg", "cage a hung part's carry bar palm-down, lift it up off its peg and set it down on a free stand",
                                     "detach / take down: parts, hooks, collars off posts or pegs (G1 cage grasp)")):
    register(Skill(_nm, _eff, "grasp", frozenset({"legged", "arm", "statically_stable_stance"}),
                   (lambda u: (lambda b, p, dt, s, pe: build_cage_hang(b, p, dt, s, pe, unhang=u)))(_un), _desc, _cov, defaults=dict(HANG_DEFAULTS),
                   perturbations=("nominal", "offset", "init_noise", "mass")))
