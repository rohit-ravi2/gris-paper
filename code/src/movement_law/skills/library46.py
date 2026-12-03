"""Laundry (G1 release-gate demo: carry a bag of towels to a table, take the towels out, fold them, fold the bag). Shared pieces.

Physics: the bag and towels are MuJoCo flex shells (laundry_world fabric values: published areal density, edge-equality stretch,
shell-plugin bending). Rigid bars are sewn to the bag with connect equalities (a tote's handles and its low dump strap): a real
bag's handles are stiff webbing, and the hand grips the bar, never the fabric (the Dex3 fingertip pinch held a lifted garment 0/4
in MuJoCo 3.2.7, LAUNDRY_SPEC). No welds between robot and object, no locked fingers: every grip is the measured cage (fingers at
their stock limits around a bar).

Robot: the stock G1 + Dex3 on its legs (Stance + CoP balance). Two hands: the body spec declares the right hand's open / close
commands; the left hand is the same Dex3 hardware mirrored (joint ranges are exact negatives, checked here, else refused), so its
commands are the right's with the signs flipped. Each hand has its own CageManip and waypoint plan on one shared clock."""
import copy
import numpy as np
from movement_law.scene import Scene
from .library import _key_id, _mj

TOP_MARGIN = 0.004


def _engine():
    from engine import laundry_world as LW
    return LW


# ------------------------------------------------------------------ the left hand, derived from the right (mirrored Dex3)
def two_handed(body, right="right_hand", left="left_hand"):
    """Body copy with both hands declared as cage-capable effectors. The left hand's open / close commands are the right's with
    the joint prefix swapped and the sign flipped; refused unless the model's left finger ranges are the right's negated."""
    mj = _mj(); m = mj.MjModel.from_xml_path(body.mjcf)
    R = dict(body.end_effectors[right]); out = copy.copy(body); ee = dict(body.end_effectors)
    def sw(n): return n.replace("right_", "left_", 1)
    for n in R.get("closing_actuators", []) + list(R.get("open", {})) + list(R.get("close", {})):
        jr, jl = m.joint(n).id, m.joint(sw(n)).id
        if not np.allclose(m.jnt_range[jl], -m.jnt_range[jr][::-1], atol=1e-3):
            raise RuntimeError(f"left hand is not the right mirrored at {sw(n)}: {m.jnt_range[jl]} vs {m.jnt_range[jr]}")
    Lf = dict(R, body=sw(R["body"]))
    Lf.pop("site", None)                                               # no left palm site in the model: the cage cavity is the point
    for k in ("open", "close"):
        if k in R: Lf[k] = {sw(n): -float(v) if abs(float(v)) > 0 else 0.0 for n, v in R[k].items()}
    if "pads" in R: Lf["pads"] = {k: sw(v) for k, v in R["pads"].items()}
    if "closing_actuators" in R: Lf["closing_actuators"] = [sw(n) for n in R["closing_actuators"]]
    Lf["mirrored_from"] = right
    ee[left] = Lf; out.end_effectors = ee; return out


def with_hand(body, name):
    from .library10 import with_effector
    return with_effector(body, name)


# ------------------------------------------------------------------ flex cloth in a robot scene
class ClothScene(Scene):
    """Scene + flex XML. spec(): the robot + rigid items (Scene), written to XML, the cloth / bars XML inserted, re-parsed;
    `sew` connect equalities (rigid body -> flex vertex body) added; keyframes padded with the added dofs' qpos0."""
    def __init__(self, body):
        super().__init__(body); self.world_xml = []; self.sew = []

    def spec(self):
        mj = _mj(); LW = _engine(); s = super().spec()
        if not s.meshdir.startswith("/"): s.meshdir = s.modelfiledir + s.meshdir
        for g in s.geoms:                                              # furniture collision bits (see SEWN_MASK): surfaces touch the robot and
            nm = g.name or ""                                           # cloth (conaffinity 3) but not the sewn bars; pegs touch all (7)
            if nm.startswith(("table", "stool")): g.contype, g.conaffinity = 8, 3
            elif nm.startswith("hook_"): g.contype, g.conaffinity = 8, 7
        s.compile(); xml = LW._insert(s.to_xml(), "".join(self.world_xml), LW.EXT)
        s2 = mj.MjSpec.from_string(xml)
        for e in s2.equalities:
            if e.type == mj.mjtEq.mjEQ_FLEX: e.solref = list(LW.FLEX_EQ["solref"]); e.solimp = list(LW.FLEX_EQ["solimp"])
        for sw in self.sew:
            b1, b2, off = sw[:3]; tc = sw[3] if len(sw) > 3 else 0.004
            e = s2.add_equality(); e.type = mj.mjtEq.mjEQ_CONNECT; e.name1 = b1; e.name2 = b2; e.objtype = mj.mjtObj.mjOBJ_BODY
            e.data[0:3] = list(off); e.solref = [tc, 1.0]; e.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        if len(s2.keys):
            s0 = s2.copy()
            for k in list(s0.keys): k.delete()
            m0 = s0.compile()
            for k in s2.keys:
                if len(k.qpos) < m0.nq: k.qpos = list(k.qpos) + list(m0.qpos0[len(k.qpos):])
                if len(k.qvel) and len(k.qvel) < m0.nv: k.qvel = list(k.qvel) + [0.0] * (m0.nv - len(k.qvel))
                if len(k.ctrl) and len(k.ctrl) < m0.nu: k.ctrl = list(k.ctrl) + [0.0] * (m0.nu - len(k.ctrl))
        return s2

    def compile(self, dt=None):
        m = super().compile(dt)
        LW = _engine(); m.opt.solver = _mj().mjtSolver.mjSOL_CG; m.opt.iterations = LW.CG_ITERS; m.opt.tolerance = 1e-8
        return m


# ------------------------------------------------------------------ bag + towels
BAG = dict(Lx=0.30, Ly=0.20, H=0.25, sp=0.04, density=0.25, arch_h=0.10, stiff_x=1.0, handle="rims", basket_x=0.06)   # light tote, 0.25 kg/m^2
TOWEL = dict(L=0.26, W=0.16, spacing=0.02, areal_density=0.35)                          # hand towel folded once (terry 0.30-0.60)
# spacing 0.02: the 3 cm grids 10x6 / 11x7 blow up (bad qacc) on first table contact in MuJoCo 3.2.7; 11x11 (3 cm) and 14x9 (2 cm) are
# stable (g1_notes laundry 2026-11-28, tabdbg4). Not understood; the finer grid is the stable one.
BAR = 'condim="4" friction="0.8 0.003 0.0001" solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"'
# collision masks: cloth (contype 2, conaffinity 3) touches the robot / furniture (1, 1) and other cloth; the rigid bars SEWN into the
# cloth (contype 4, conaffinity 1) touch the robot and furniture but not cloth: a bar squeezed between cloth layers blew up three
# times (tab dof qacc > 1e9 at the bag's landing, laundry_diag9 / lcarry8 / lcarry13). Nor the table / stool (contype 8, conaffinity 3):
# a tab that passed through the bag's wall onto the table pulled against cloth held behind it (lcarry14). Pegs (8, 7) carry the handle.
# The robot's own geoms are unchanged.
CLOTH_MASK = 'contype="2" conaffinity="3"'
SEWN_MASK = 'contype="4" conaffinity="1"'
ROD_MASK = 'contype="4" conaffinity="3"'     # a hem rod rests on the tote's cloth rims (touches cloth, robot), not the table


def bag_mesh(Lx, Ly, H, sp):
    """Open-top box surface: grid vertices over the bottom + 4 walls (shared edges deduplicated), triangles."""
    nx, ny, nz = int(round(Lx / sp)), int(round(Ly / sp)), int(round(H / sp)); P = {}; tris = []
    def vid(x, y, z):
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in P: P[key] = len(P)
        return P[key]
    xs = np.linspace(-Lx / 2, Lx / 2, nx + 1); ys = np.linspace(-Ly / 2, Ly / 2, ny + 1); zs = np.linspace(0, H, nz + 1)
    def quad(a, b, c, d_): tris.extend([(a, b, c), (a, c, d_)])
    for i in range(nx):
        for j in range(ny): quad(vid(xs[i], ys[j], 0), vid(xs[i + 1], ys[j], 0), vid(xs[i + 1], ys[j + 1], 0), vid(xs[i], ys[j + 1], 0))
    for k in range(nz):
        for i in range(nx):
            for y in (ys[0], ys[-1]): quad(vid(xs[i], y, zs[k]), vid(xs[i + 1], y, zs[k]), vid(xs[i + 1], y, zs[k + 1]), vid(xs[i], y, zs[k + 1]))
        for j in range(ny):
            for x in (xs[0], xs[-1]): quad(vid(x, ys[j], zs[k]), vid(x, ys[j + 1], zs[k]), vid(x, ys[j + 1], zs[k + 1]), vid(x, ys[j], zs[k + 1]))
    V = np.zeros((len(P), 3))
    for key, i in P.items(): V[i] = key
    return V, np.array(tris, int)


def add_bag(sc, org, yaw=0.0, bag=None, towel=None, n_towels=2, handle_y=None, strap_wall="y+", tabs=True, packing="flat"):
    """Tote at org (bottom centre, world) rotated by yaw: two rigid side handles (bars along the bag's x, arch_h above the two long
    rims at y = -+handle_y (default: over the rims, one per hand), each sewn to its rim's top vertices near x = +-8 cm) and a rigid
    dump strap low on one wall (strap_wall "y+" / "y-": a long wall, bar along x; "x+" / "x-": a short wall, bar along y).
    n_towels folded towels inside. Returns a dict of names / geometry (bag frame -> world: R_yaw)."""
    LW = _engine(); b = dict(BAG, **(bag or {})); g = dict(TOWEL, **(towel or {}))
    V, F = bag_mesh(b["Lx"], b["Ly"], b["H"], b["sp"]); c, s_ = np.cos(yaw), np.sin(yaw); R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    area = b["Lx"] * b["Ly"] + 2 * b["H"] * (b["Lx"] + b["Ly"]); mass = b["density"] * area; o = np.asarray(org, float)
    Vw = V @ R.T + o
    pts = " ".join(f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}" for v in Vw); el = " ".join(f"{a} {c_} {e}" for a, c_, e in F)
    si = " ".join(str(v) for v in LW.WORLD_CLOTH_CONTACT["solimp"])
    sc.world_xml.append(
        f'<flexcomp name="bag" type="direct" dim="2" point="{pts}" element="{el}" radius="0.003" mass="{mass:.5f}" rgba="0.3 0.45 0.3 1">'
        f'<edge equality="true"/><contact {CLOTH_MASK} condim="3" friction="0.8 0.003 0.0001" solref="0.004 1" solimp="{si}" priority="2" selfcollide="none"/>'
        f'<plugin plugin="mujoco.elasticity.shell"><config key="young" value="{LW.bend_young(dict(LW.GARMENT)) * 4 * b["stiff_x"]:.6g}"/>'
        f'<config key="poisson" value="0.3"/><config key="thickness" value="0.0006"/></plugin></flexcomp>')
    yaw_q = f'{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}'
    if packing == "upright":          # towels standing across the bag's width, tabs at the top (how laundry is packed to unpack by hand)
        Ru = R @ np.column_stack([[0, 0, -1.0], [1.0, 0, 0], np.cross([0, 0, -1.0], [1.0, 0, 0])])   # u = -z (tab end up), w = +x, n = u x w
        towels = [add_towel(sc, f"towel{i}", tuple(o + R @ np.array([0, (i - (n_towels - 1) / 2) * 0.05, g["L"] / 2 + 0.012])), towel=g, tab=tabs,
                            rgba=(0.85, 0.35 + 0.3 * i, 0.3, 1), R=Ru) for i in range(n_towels)]
    else:
        towels = []
        for i in range(n_towels):
            sg = -1.0 if i % 2 == 0 else 1.0; th = float(np.arcsin(min(0.9, (b["H"] - 0.01) / g["L"])))   # the rod end raised to the rims
            ub = np.array([-sg * np.cos(th), 0.0, np.sin(th)])            # bag frame: long axis from the raised (rod, -L/2) end down to the far end
            ub = np.array([sg * np.cos(th), 0.0, -np.sin(th)]); wb = np.array([0.0, 1.0, 0.0]); nb = np.cross(ub, wb)
            Rw = R @ np.column_stack([ub, wb, nb]); ctr = o + R @ np.array([0.0, 0.0, 0.012 + 0.012 * i + (b["H"] - 0.01) / 2])
            towels.append(add_towel(sc, f"towel{i}", tuple(ctr), towel=g, tab=tabs, rgba=(0.85, 0.35 + 0.3 * i, 0.3, 1), R=Rw))
    top = b["H"]; hz = top + b["arch_h"]; handles = {}
    hy = b["Ly"] / 2 if handle_y is None else float(handle_y)
    if b.get("handle", "rims") == "basket":
        # one rigid basket handle across the mouth (bar along the bag's y at x = basket_x, arch_h above the rims), its ends sewn to the
        # 2 rim vertices nearest each end on both long rims (4 points, not collinear): one hand at its middle holds the bag level
        xh = float(b.get("basket_x", 0.06)); hp = o + R @ np.array([xh, 0.0, hz]); q_ = np.zeros(4); _mj().mju_mat2Quat(q_, (R @ _rz(np.pi / 2)).reshape(-1))
        sc.world_xml.insert(0, f'<body name="bag_handle0" pos="{hp[0]:.5f} {hp[1]:.5f} {hp[2]:.5f}" quat="{q_[0]:.7f} {q_[1]:.7f} {q_[2]:.7f} {q_[3]:.7f}"><freejoint/>'
                            f'<inertial pos="0 0 0" mass="0.008" diaginertia="1e-5 1e-5 1e-5"/>'
                            f'<geom name="bag_handle0" type="capsule" fromto="{-b["Ly"] / 2 - 0.01} 0 0 {b["Ly"] / 2 + 0.01 + b.get("grip_ext", 0.0)} 0 0" size="0.009" mass="0.008" {BAR} {SEWN_MASK} rgba="0.4 0.3 0.2 1"/></body>')   # 8 g: a 20 g bar on 0.5 g rim vertices blew up at release (lcarry14/15)
        handles[0] = hp; tv = np.where(np.isclose(V[:, 2], top))[0]; Rb = _rz(np.pi / 2)                 # bar frame in the bag frame (x along bag y)
        for sy in (-1, 1):
            rim = [i for i in tv if np.isclose(V[i, 1], sy * b["Ly"] / 2)]
            for i in sorted(rim, key=lambda i: abs(V[i, 0] - xh))[:3]:   # 3 per side: the bar's load spread over 6 light rim vertices
                sc.sew.append(("bag_handle0", f"bag_{i}", tuple(Rb.T @ (V[i] - np.array([xh, 0.0, hz])))))
    for k, sy in (((0, -1), (1, 1)) if b.get("handle", "rims") != "basket" else ()):
        hp = o + R @ np.array([0, sy * hy, hz])
        sc.world_xml.insert(0, f'<body name="bag_handle{k}" pos="{hp[0]:.5f} {hp[1]:.5f} {hp[2]:.5f}" quat="{yaw_q}"><freejoint/>'
                            f'<geom name="bag_handle{k}" type="capsule" fromto="-0.06 0 0 0.06 0 0" size="0.009" mass="0.015" {BAR} rgba="0.4 0.3 0.2 1"/></body>')
        handles[k] = hp
        tv = np.where(np.isclose(V[:, 2], top))[0]; xs_ = np.unique(np.round(V[tv, 0], 6))
        xa = [float(xs_[np.argmin(np.abs(xs_ - sx * 0.08))]) for sx in (-1, 1)]
        for i in tv:
            if np.isclose(V[i, 1], sy * b["Ly"] / 2) and any(np.isclose(V[i, 0], x) for x in xa):
                sc.sew.append((f"bag_handle{k}", f"bag_{i}", (V[i, 0], V[i, 1] - sy * hy, V[i, 2] - hz)))
    zr = np.unique(np.round(V[:, 2], 6)); z_low = float(zr[np.argmin(np.abs(zr - 0.04))])
    if strap_wall is None:
        return dict(org=o, R=R, yaw=yaw, bag=b, towels=towels, handle_y=hy, strap_wall=None, towel=g, n_towels=n_towels, handles=handles, mass=mass,
                    towel_mass=sum(LW.garment_mass(g) for _ in range(n_towels)), V=V)
    ax, sg = strap_wall[0], (1.0 if strap_wall[1] == "+" else -1.0); half = b["Lx"] / 2 if ax == "x" else b["Ly"] / 2
    loc = np.array([sg * (half + 0.02), 0, 0.04]) if ax == "x" else np.array([0, sg * (half + 0.02), 0.04])
    sp_ = o + R @ loc; ft = "0 -0.04 0 0 0.04 0" if ax == "x" else "-0.04 0 0 0.04 0 0"
    sc.world_xml.insert(0, f'<body name="bag_strap" pos="{sp_[0]:.5f} {sp_[1]:.5f} {sp_[2]:.5f}" quat="{yaw_q}"><freejoint/>'
                        f'<geom name="bag_strap" type="capsule" fromto="{ft}" size="0.008" mass="0.01" {BAR} rgba="0.4 0.3 0.2 1"/></body>')
    ia, ib = (0, 1) if ax == "x" else (1, 0)
    low = np.where(np.isclose(V[:, ia], sg * half) & np.isclose(V[:, 2], z_low) & (np.abs(V[:, ib]) <= 0.041))[0]
    if not len(low): raise RuntimeError("dump strap: no wall vertices to sew to")
    for i in low: sc.sew.append(("bag_strap", f"bag_{i}", tuple(V[i] - loc)))
    return dict(org=o, R=R, yaw=yaw, bag=b, towels=towels, handle_y=hy, strap_wall=strap_wall, strap_local=loc, towel=g, n_towels=n_towels, handles=handles, strap=sp_, mass=mass,
                towel_mass=sum(LW.garment_mass(g) for _ in range(n_towels)), V=V)


TAB = dict(len=0.05, r=0.008, mass=0.003, out=0.012, sew_tc=0.004, dir="rod", h=0.03, rod_over=0.08, rod_mass=0.008)   # r 8 mm: the cage cavity size (bar_r)   # a towel's hanging tab: stiffened hem loop, 5 cm, 12 mm thick, 3 g
# mass: the tab is sewn to ~0.1 g cloth vertices; 10 g (100x) blew up while hanging still (lcarry7, 2.38 s); 5 g lasted to the set-down
# squeeze (laundry_diag9, 11.08 s). Lighter = better conditioned (a real stiffened hem tab is a few grams).


def _rz(yaw):
    c, s_ = np.cos(yaw), np.sin(yaw); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def _towel_xml(name, g, pos, R, rgba):
    """laundry_world grid garment with an explicit orientation (quat from R: columns = long axis, width axis, normal). euler is
    avoided: its unit follows each file's <compiler angle>, so a robot file (radian) and a bare file (degree) would disagree."""
    LW = _engine(); q = np.zeros(4); _mj().mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    x = LW.garment_xml(name, g, pos=tuple(pos), euler=(0, 0, 0), contact=LW.WORLD_CLOTH_CONTACT, rgba=rgba)
    assert 'euler="0 0 0"' in x and x.count("<contact ") == 1
    return x.replace('euler="0 0 0"', f'quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"').replace("<contact ", f"<contact {CLOTH_MASK} ")


def _grid_xyz(xml):
    """World vertex positions of one grid garment (a compile of that garment alone: no index-order assumption)."""
    LW = _engine(); mj = _mj(); m = mj.MjModel.from_xml_string(f'<mujoco>{LW.EXT}<worldbody>{xml}</worldbody></mujoco>')
    d = mj.MjData(m); mj.mj_forward(m, d); return np.array(d.flexvert_xpos[:m.flex_vertnum[0]])


def add_towel(sc, name, pos, yaw=0.0, towel=None, tab=True, rgba=(0.85, 0.35, 0.3, 1), R=None, tab_dir=None):
    """Grid towel (laundry_world fabric) centred at pos. Orientation R (columns: long axis u, width axis w, normal n); default lying
    flat with u along yaw. tab=True: a stiffened hanging tab (TAB: a rigid bar, the hem loop a hand towel hangs by) sewn at the
    middle of the short edge at -L/2 along u (bar along that edge, TAB['out'] past it). Returns the geometry."""
    LW = _engine(); g = dict(TOWEL, **(towel or {})); R = _rz(yaw) if R is None else np.asarray(R, float)
    u, w, nrm = R[:, 0], R[:, 1], R[:, 2]; xml = _towel_xml(name, g, pos, R, rgba); sc.world_xml.append(xml)
    X = _grid_xyz(xml); s = (X - np.asarray(pos)) @ u
    out = dict(name=name, pos=np.asarray(pos, float), axis=u, R=R, L=g["L"], W=g["W"], X0=X, s0=s, mass=LW.garment_mass(g))
    if tab:
        edge = np.where(np.isclose(s, s.min(), atol=1e-6))[0]; e_ = (X[edge] - np.asarray(pos)) @ w
        near = list(edge[np.argsort(np.abs(e_))[:3]])                                   # the 3 edge vertices around the middle
        s2 = np.unique(np.round(s, 6)); row2 = np.where(np.isclose(s, s2[1], atol=1e-6))[0]  # + 2 of the next row in: off the bar axis
        near += list(row2[np.argsort(np.abs((X[row2] - np.asarray(pos)) @ w))[:2]])        # (collinear sews leave the bar free to spin)
        rc = float(g.get("radius", LW.GARMENT["radius"]))                               # flat: the tab rests on the surface the towel lies on
        if (tab_dir or TAB.get("dir")) == "rod":                       # a stiff rod sewn into the end hem (a towel with a dowel hem): the bar runs
            Lr = g["W"] + TAB["rod_over"]                               # along the edge and overhangs it, so its ends can rest on a tote's rims
            rp = np.mean(X[edge], axis=0) + nrm * (TAB["r"] - rc + 0.0005)
            Rt = R @ _rz(0.0); q = np.zeros(4); _mj().mju_mat2Quat(q, Rt.reshape(-1))           # local y = w (the edge direction)
            sc.world_xml.insert(0, f'<body name="{name}_tab" pos="{rp[0]:.5f} {rp[1]:.5f} {rp[2]:.5f}" quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"><freejoint/>'
                                f'<inertial pos="0 0 0" mass="{TAB["rod_mass"]}" diaginertia="2e-5 2e-5 2e-5"/>'
                                f'<geom name="{name}_tab" type="capsule" fromto="0 {-Lr / 2} 0 0 {Lr / 2} 0" size="{TAB["r"]}" {BAR} {ROD_MASK} rgba="0.55 0.4 0.25 1"/></body>')
            row2b = row2[np.argsort(np.abs((X[row2] - np.asarray(pos)) @ w))[:3]]
            for i in list(edge) + list(row2b): sc.sew.append((f"{name}_tab", f"{name}_{int(i)}", tuple(Rt.T @ (X[i] - rp)), TAB["sew_tc"]))
            out.update(tab=rp, tab_body=f"{name}_tab", tab_kind="rod"); return out
        if (tab_dir or TAB.get("dir")) == "toggle":                    # a stiffened loop that stands off the cloth: a stem through the edge, a
            h = TAB["h"]; e0 = X[near[0]] if False else None              # crossbar at each end (one stands h above whichever face is up)
            cp = np.mean(X[near[:3]], axis=0) + u * 0.012                  # just inside the edge middle
            Rt = np.column_stack([np.cross(u, nrm), u, nrm])               # local y = crossbar axis (along the towel length), local z = normal
            q = np.zeros(4); _mj().mju_mat2Quat(q, Rt.reshape(-1))
            sc.world_xml.insert(0, f'<body name="{name}_tab" pos="{cp[0]:.5f} {cp[1]:.5f} {cp[2]:.5f}" quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"><freejoint/>'
                                f'<inertial pos="0 0 0" mass="{TAB["mass"]}" diaginertia="1e-6 1e-6 1e-6"/>'
                                f'<geom name="{name}_tab" type="capsule" fromto="0 0 {-h} 0 0 {h}" size="0.004" {BAR} {SEWN_MASK} rgba="0.95 0.95 0.9 1"/>'
                                + "".join(f'<geom name="{name}_tab_bar{k}" type="capsule" fromto="0 {-TAB["len"] / 2} {sg * h} 0 {TAB["len"] / 2} {sg * h}" size="{TAB["r"]}" {BAR} {SEWN_MASK} rgba="0.95 0.95 0.9 1"/>'
                                          for k, sg in ((0, 1), (1, -1))) + '</body>')
            for i in near: sc.sew.append((f"{name}_tab", f"{name}_{int(i)}", tuple(Rt.T @ (X[i] - cp)), TAB["sew_tc"]))
            out.update(tab=cp, tab_body=f"{name}_tab", tab_kind="toggle"); return out
        out_ = (tab_dir or TAB.get("dir", "out")) == "out"             # "out": the tab sticks straight out of the edge (a hanging loop),
        tp = np.asarray(pos, float) + u * (s.min() - (TAB["len"] / 2 + 0.004 if out_ else TAB["out"])) + nrm * (TAB["r"] - rc + 0.0005)   # bar along u
        q = np.zeros(4); _mj().mju_mat2Quat(q, (R @ _rz(np.pi / 2)).reshape(-1) if out_ else R.reshape(-1))         # capsule (local y) along u / w
        sc.world_xml.insert(0, f'<body name="{name}_tab" pos="{tp[0]:.5f} {tp[1]:.5f} {tp[2]:.5f}" quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"><freejoint/>'
                            f'<inertial pos="0 0 0" mass="{TAB["mass"]}" diaginertia="1e-6 1e-6 1e-6"/>'   # no near-zero spin axis (lcarry18: tab rot dof blew up)
                            f'<geom name="{name}_tab" type="capsule" fromto="0 {-TAB["len"] / 2} 0 0 {TAB["len"] / 2} 0" size="{TAB["r"]}" mass="{TAB["mass"]}" {BAR} {SEWN_MASK} rgba="0.95 0.95 0.9 1"/></body>')
        Rt = R @ _rz(np.pi / 2) if out_ else R
        for i in near: sc.sew.append((f"{name}_tab", f"{name}_{int(i)}", tuple(Rt.T @ (X[i] - tp)), TAB["sew_tc"]))
        out.update(tab=tp, tab_body=f"{name}_tab")
    return out


def flex_verts(m, d, name):
    f = _mj().mj_name2id(m, _mj().mjtObj.mjOBJ_FLEX, name)
    return np.array(d.flexvert_xpos[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]])


# ------------------------------------------------------------------ two hands on the legs
def two_hand_factory(body, plans, cavs, th_opens, hands=("right_hand", "left_hand"), compliance=0.15, ramp_s=1.0, cop=True):
    """Controller factory: Stance on every non-arm actuator (CoP balance on two feet), then each hand's CageManip follows its plan
    (shared clock; grip changes ramp over ramp_s: a fast close knocks a loose bar out of the cage, shovel trace 2026-11-28)."""
    from movement_law.construct.stance import Stance
    from .library40 import CageManip
    def factory(m, d):
        st = Stance(body, m, d, compliance=compliance, q_des=getattr(body, "_stance_qdes", None))
        if cop and len(st.feet) == 2: st.enable_cop(k_xi=3.0, margin=0.02, kb=0.0)
        mps = [CageManip(with_hand(body, h), m, d, cav=c, thumb_open=t) for h, c, t in zip(hands, cavs, th_opens)]
        def f(m_, d_):
            st(m_, d_)
            for mp, pl in zip(mps, plans):
                q, qd, g, _ = pl.at(d_.time); mp.servo.command(m_, d_, mp.to_servo(q), mp.to_servo(qd)); mp.grip(d_, g or "open", ramp_s=ramp_s)
        return f
    return factory


# ------------------------------------------------------------------ scan: where the slumped bag's bars lie after it settles
_SCAN = {}


def bag_scan(bag, n_towels, dt, T=1.2, top=0.70):
    """Settle the bag (with its towels) alone on a surface at `top` and return each rigid bar's pose RELATIVE to the bag origin
    (pos, unit axis): the robot plans its grip from where the handles actually lie (a person looks before reaching). Cached in
    memory and on disk (results/laundry/scan_*.json): deterministic for (bag, n_towels, dt)."""
    import json, os, hashlib
    mj = _mj(); LW = _engine(); b = dict(BAG, **(bag or {}))
    key = hashlib.sha1(json.dumps([sorted(b.items()), n_towels, dt, T], default=str).encode()).hexdigest()[:12]
    path = os.path.join(LW.RES, f"scan_{key}.json")
    if key in _SCAN: return _SCAN[key]
    if os.path.exists(path): _SCAN[key] = json.load(open(path)); return _SCAN[key]
    class _S: pass
    sc = _S(); sc.world_xml = []; sc.sew = []; org = np.array([0.0, 0.0, top + TOP_MARGIN]); info = add_bag(sc, org, bag=b, n_towels=n_towels)
    xml = (f'<mujoco><option timestep="{dt}" solver="CG" iterations="{LW.CG_ITERS}" tolerance="1e-8"/>{LW.EXT}<worldbody>'
           f'<geom name="surf" type="box" pos="0 0 {top - 0.015}" size="0.45 0.45 0.015" {BAR}/>{"".join(sc.world_xml)}</worldbody></mujoco>')
    s = mj.MjSpec.from_string(xml)
    for e in s.equalities:
        if e.type == mj.mjtEq.mjEQ_FLEX: e.solref = list(LW.FLEX_EQ["solref"]); e.solimp = list(LW.FLEX_EQ["solimp"])
    for b1, b2, off in sc.sew:
        e = s.add_equality(); e.type = mj.mjtEq.mjEQ_CONNECT; e.name1 = b1; e.name2 = b2; e.objtype = mj.mjtObj.mjOBJ_BODY
        e.data[0:3] = list(off); e.solref = [0.004, 1.0]; e.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    m = s.compile(); d = mj.MjData(m)
    for k in range(int(round(T / dt))):
        mj.mj_step(m, d)
        if LW.blew_up(m, d, k + 1): raise RuntimeError("bag scan: the bag model blew up while settling")
    out = {}
    for nm in ("bag_handle0", "bag_handle1", "bag_strap") + tuple(f"towel{i}_tab" for i in range(n_towels)):
        bi = m.body(nm).id; R = d.xmat[bi].reshape(3, 3); ax = R[:, 1] if (nm.endswith("_tab") or (nm == "bag_strap" and info["strap_wall"][0] == "x")) else R[:, 0]   # each capsule's long axis
        out[nm] = dict(pos=(d.xpos[bi] - org).tolist(), axis=(ax / np.linalg.norm(ax)).tolist())
    X = flex_verts(m, d, "bag"); out["bag_top_z"] = float(X[:, 2].max() - org[2]); out["hang_len"] = float(b["H"] + b["arch_h"])
    os.makedirs(LW.RES, exist_ok=True); json.dump(out, open(path, "w"), indent=1); _SCAN[key] = out; return out


# ------------------------------------------------------------------ stage 1: carry the bag of towels from a stool to the table
HANDS = ("right_hand", "left_hand")


def _cage(body, m, d, hand, half, out=0.0):
    """(CageManip, cavity, thumb pre-shape) for one hand around a bar of radius `half` (measured cage frame of that hand).
    out: shift the cavity point `out` m along the finger direction (toward the fingertips; 0 = the measured cage middle)."""
    from .library40 import CageManip, cage_frame
    from .library45 import thumb_clear_open
    from .manip import Manip
    bh = with_hand(body, hand); cf = cage_frame(m, d, Manip(bh, m, d))
    if cf is None: raise RuntimeError(f"{hand}: no cage (fingers do not curl over the palm)")
    xm = (cf["x_lo"] + cf["x_hi"]) / 2 if cf["x_lo"] is not None else cf["x_hi"] - half
    xm += out
    cav = dict(point=(xm * cf["f"] + (cf["face"] + half + 0.002) * cf["n"]).tolist(), n=cf["n"], f=cf["f"])
    th = thumb_clear_open(m, d, CageManip(bh, m, d, cav=cav), cav)
    return CageManip(bh, m, d, cav=cav, thumb_open=th), cav, th


def _grip_dir(axis):
    a = np.asarray(axis, float); a[2] = 0.0; a = a / max(np.linalg.norm(a), 1e-9); return (float(-a[1]), float(a[0]), 0.0)   # fingers across the bar


def _chain_ok(mp, q0, pts, k):
    q = q0
    for x in pts:
        q, e, a = mp.solve(q, np.asarray(x, float), **k)
        if e > 3e-3 or a > 3e-2: return None
    return q


def build_laundry_carry(body, p, dt, seed, pert):
    from movement_law import goals as G
    from .library import perturb, make_init, _key_id
    from .library9 import settled
    from .library40 import _pregrasp_init
    from .base import Episode, Lazy
    from .library import _ik_plan
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    b2 = settled(two_handed(body), p["stance_compliance"], dz=p["dz"], pitch=p["pitch"])
    bag = dict(BAG, **p["bag"]); n_t = p["n_towels"]; scan = bag_scan(bag, n_t, dt)
    if p["_mass_scale"] != 1.0: bag["density"] = bag["density"] * p["_mass_scale"]
    def base_scene(st_c, tb_c):
        sc = ClothScene(b2); sc.add_table("stool", (*st_c, 0), p["stool_top"], half=tuple(p["stool_half"]), rgba=(0.5, 0.4, 0.3, 1))
        sc.add_table("table", (*tb_c, 0), p["table_top"], half=tuple(p["table_half"])); return sc
    mj = _mj(); m0 = Scene(b2).compile(); d0 = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, d0, _key_id(m0, b2)); mj.mj_forward(m0, d0)
    cg = {h: _cage(b2, m0, d0, h, 0.009) for h in HANDS}
    hz_hang = max(p["stool_top"], p["table_top"]) + TOP_MARGIN + scan["hang_len"] + p["hang_clear"]
    hz_place = p["table_top"] + TOP_MARGIN + scan["hang_len"] - p["place_sink"]
    why = []; pick = None
    for sx in p["stool_x"]:
        for sy in p["stool_y"]:
            for tdy in p["table_dy"]:
                org = np.array([sx, sy, p["stool_top"] + TOP_MARGIN]); dst = np.array([sx, sy + tdy, p["table_top"] + TOP_MARGIN])
                W = {}; ok = True
                for h, bar in zip(HANDS, ("bag_handle0", "bag_handle1")):
                    hp = org + np.asarray(scan[bar]["pos"]); k = dict(approach=(0.0, 0.0, -1.0), grip_dir=_grip_dir(scan[bar]["axis"]))
                    up = np.array([hp[0], hp[1], hz_hang]); car = up + (dst - org) * np.array([1, 1, 0]); plc = np.array([car[0], car[1], hz_place])
                    pre = hp + np.array([0, 0, p["clear"]]); pts = [pre, hp, up, car, plc, plc + np.array([0, 0, p["clear"]])]
                    mp = cg[h][0]; q = None
                    for gd in (k["grip_dir"], tuple(-np.asarray(k["grip_dir"]))):
                        k = dict(k, grip_dir=gd); q = _chain_ok(mp, mp.chain_q(d0), pts, k)
                        if q is not None: break
                    if q is None: ok = False; why.append(f"stool ({sx}, {sy}) table dy {tdy}: {h} cannot reach the carry line"); break
                    W[h] = (pts, k)
                if ok: pick = (org, dst, W); break
            if pick: break
        if pick: break
    if pick is None: raise RuntimeError(f"no stool / table layout both hands reach: {why[:6]}")
    org, dst, W = pick; org = org + np.r_[p["_dxy"], 0.0]
    st_c, tb_c = org[:2], dst[:2] + np.r_[p["_dxy"]]
    def scene():
        sc = base_scene(st_c, tb_c); add_bag(sc, org, bag=bag, n_towels=n_t); return sc
    m1 = scene().compile(); d1 = mj.MjData(m1); mj.mj_resetDataKeyframe(m1, d1, _key_id(m1, b2)); mj.mj_forward(m1, d1)
    plans = []; worst = 0.0; th = []; cavs = []; joint_q = []; open_act = []
    for h in HANDS:
        mp, cav, th_o = _cage(b2, m1, d1, h, 0.009); pts, k = W[h]
        q_pre, e0, a0 = mp.solve(mp.chain_q(d1), pts[0], **k)
        joint_q += [(m1.joint(j).name, float(q_pre[i])) for i, j in enumerate(mp.joints)]; open_act += [(m1.actuator(i).name, float(v)) for i, v in mp.open_cmd.items()]
        _apply_q(mp, d1, q_pre)
        wps = [(p["settle_s"], None, "open", "wait: the bag settles; hands open above the handles"),
               (1.0, tuple(pts[1]), "open", "descend: the handle into the cavity", k), (1.4, None, "max", "cage closes (1 s ramp)"),
               (1.8, tuple(pts[2]), "max", "lift: the bag hangs clear", k), (2.2, tuple(pts[3]), "max", "carry over the table", k),
               (1.4, tuple(pts[4]), "max", "set down: the bag stands on the table", k), (1.0, None, "open", "let go"),
               (1.0, tuple(pts[5]), "open", "hands up and clear", k), (p["hold_s"], None, "open", "hold")]
        pl, w = _ik_plan(mp, d1, wps); plans.append(pl); worst = max(worst, w); th.append(th_o); cavs.append(cav)
    if worst > 3e-3: raise RuntimeError(f"IK misses the carry plan by {worst:.3f} m")
    goal = G.BagOnTable(stool_top=p["stool_top"], table_top=p["table_top"], table_c=tuple(tb_c), table_half=tuple(p["table_half"]), n_towels=n_t)
    objs = ("bag_handle0", "bag_handle1", "bag_strap") + tuple(f"towel{i}_tab" for i in range(n_t))
    return Episode(lambda: scene().compile(dt), _pregrasp_init(b2, rng, p["_noise"], joint_q, open_act), Lazy(two_hand_factory(b2, plans, cavs, th, compliance=p["stance_compliance"])),
                   goal, max(pl.duration for pl in plans) + 0.3, objects=objs,
                   info=dict(stool=st_c.tolist(), table=tb_c.tolist(), hang_z=hz_hang, place_z=hz_place, scan=scan, ik_err=worst,
                             grip="palm-down cage on each rigid handle (one per hand); no weld, no locked fingers",
                             substitutions="the bag starts on a stool within reach (walking not solved); the plan reads the settled handle poses"))


def _apply_q(mp, d, q):
    for j, v in zip(mp.joints, q): d.qpos[mp.m.jnt_qposadr[j]] = v
    _mj().mj_forward(mp.m, d)


# ------------------------------------------------------------------ runtime stages: plan each stage from the state it starts in
def waist_index(st, m, name="waist_yaw_joint"):
    """Index of a waist joint in the Stance rows (the waist is the stance's when the arms are rooted at the torso)."""
    for i, r in enumerate(st.rows):
        if (m.joint(r.joint_id).name or "") == name: return i
    return None


def _sched(y):
    """A step's body field: None | yaw (float) | dict(yaw=, crouch=) -> (yaw or None, crouch or None)."""
    if isinstance(y, dict): return y.get("yaw"), y.get("crouch")
    return y, None


def plan_steps(mp, d, steps, hand, yaw_adr=None, max_step=0.05, pose=None, max_jump=0.35):
    """steps [(dur, {hand: (xyz | None, grip, k)}, yaw, label)] -> (Plan, worst IK error). Each xyz is solved from the previous pose
    with the waist yaw at that step's value in the IK reference (the stance turns the torso on the same schedule). Moves longer
    than max_step are split into Cartesian sub-steps (the hand follows the line, not a joint-space bow). pose = (q_stand, q_crouch)
    robot qpos: each step's crouch fraction blends them into the IK reference (the legs bend, the base drops)."""
    from movement_law.construct.traj import Plan
    q = mp.chain_q(d); plan = Plan(q, grip0="open"); worst = 0.0; x_prev = mp.point_pos(d); mp.misses = []
    c_now = 0.0
    for dur, per, body_, lab in steps:
        xyz, grip, k = per.get(hand, (None, None, {})); yaw, cr = _sched(body_)
        if cr is not None: c_now = float(cr)
        if pose is not None:                                              # the whole-body posture (crouch blend) the stance holds then
            q_st, q_cr = pose; n_ = len(q_st); mp.qref[:n_] = q_st + c_now * (q_cr - q_st)
        if yaw_adr is not None and yaw is not None: mp.qref[yaw_adr] = float(yaw)
        if xyz is None: plan.add(dur, q, grip, lab); continue
        k = dict(k); free = k.pop("_free", False)                        # free move (approach through air): endpoint only, joint interpolation
        xyz = np.asarray(xyz, float); n = 1 if free else max(1, int(np.ceil(np.linalg.norm(xyz - x_prev) / max_step)))
        for j in range(1, n + 1):
            xj = x_prev + (xyz - x_prev) * j / n
            qn, ep, ea = mp._solve1(q, xj, **k)                          # warm-started from the previous pose: joint-continuous
            if ep > 3e-3 or ea > 3e-2:                                   # restarts only if they stay near (a far branch = an arm flail)
                qr, epr, ear = mp.solve(q, xj, **k)
                if (epr + ear < ep + ea) and float(np.max(np.abs(np.asarray(qr) - q))) <= max_jump: qn, ep, ea = qr, epr, ear
            if free and (ep > 3e-3 or ea > 3e-2):                         # a free move may take a restart solution (no carried load to fling)
                qr, epr, ear = mp.solve(q, xj, **k)
                if epr + ear < ep + ea: qn, ep, ea = qr, epr, ear
            if not free and ep > 0.03 and float(np.max(np.abs(np.asarray(qn) - q))) > max_jump: qn = q    # a wild miss under load: hold, never fling
            worst = max(worst, ep if ea <= 3e-2 else max(ep, 1.0)); q = qn; plan.add(dur / n, q, grip, lab)
            if ep > 3e-3 or ea > 3e-2: mp.misses.append((lab, j, round(float(ep), 4), round(float(ea), 3)))
        x_prev = xyz
    return plan, worst


class Sequence:
    """Two hands + the stance on one clock, stage by stage. A stage is fn(m, d, ctx) -> (steps, info): it reads the world as it is
    when the stage starts (bar poses from the simulation state: the robot's perception, privileged), and its steps are planned
    for both hands then (plan_steps). The stance's waist yaw follows the steps' yaw schedule (whole-body turn)."""
    def __init__(self, body, stages, cavs, ths, compliance=0.15, ramp_s=1.0, log=None, crouch=(0.10, 0.15)):
        self.body = body; self.stages = stages; self.cavs = cavs; self.ths = ths; self.compliance = compliance; self.ramp_s = ramp_s
        self.crouch = crouch                                              # (dz drop, hip pitch) of the full crouch (posture_q, feet fixed)
        self.log = log if log is not None else []

    def factory(self, m, d):
        from movement_law.construct.stance import Stance
        from .library40 import CageManip
        body = self.body; st = Stance(body, m, d, compliance=self.compliance, q_des=getattr(body, "_stance_qdes", None))
        if len(st.feet) == 2: st.enable_cop(k_xi=3.0, margin=0.02, kb=0.0)
        iy = waist_index(st, m); yaw_adr = int(st.qadr[iy]) if iy is not None else None; yaw0 = float(st.q_des[iy]) if iy is not None else 0.0
        from movement_law.construct.stance import posture_q
        rootq = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == m.body(body.root_body).id][0]
        nqr = max(int(m.jnt_qposadr[j]) + (7 if m.jnt_type[j] == 0 else 1) for j in range(m.njnt) if int(m.body_rootid[m.jnt_bodyid[j]]) == m.body(body.root_body).id)
        q_st = np.array(d.qpos[:nqr]); q_cr, cr_err = posture_q(body, m, np.array(d.qpos), dz=-self.crouch[0], pitch=self.crouch[1]); q_cr = np.array(q_cr[:nqr])
        qd_st = np.array(st.q_des); qd_cr = np.array(q_cr[st.qadr]) if max(st.qadr) < nqr else qd_st
        print(f"LAUNDRY_CROUCH dz {self.crouch[0]} pitch {self.crouch[1]} posture err {cr_err:.4f}", flush=True)
        mps = {h: CageManip(with_hand(body, h), m, d, cav=c, thumb_open=t) for h, c, t in zip(HANDS, self.cavs, self.ths)}
        S = dict(k=-1, t0=0.0, plans=None, yaw=[(0.0, yaw0)], dur=0.0, ctx={}); self.ctx = S["ctx"]
        def start_next(m_, d_):
            S["k"] += 1
            if S["k"] >= len(self.stages): S["dur"] = 1e9; return          # done: the last stage's end pose holds
            S["ctx"]["_mps"] = mps; S["ctx"]["_yaw_adr"] = yaw_adr; S["ctx"]["_pose"] = (q_st, q_cr)
            steps, info = self.stages[S["k"]](m_, d_, S["ctx"])
            plans = {}; worst = 0.0
            c0 = S.get("c", 0.0)
            for h, mp in mps.items():
                mp.qref = np.array(d_.qpos); steps_c = [(steps[0][0], steps[0][1], dict(yaw=_sched(steps[0][2])[0], crouch=_sched(steps[0][2])[1] if _sched(steps[0][2])[1] is not None else c0), steps[0][3])] + list(steps[1:])
                pl, w = plan_steps(mp, d_, steps_c, h, yaw_adr, pose=(q_st, q_cr)); plans[h] = pl; worst = max(worst, w)
            t = 0.0; yaw = [(0.0, float(st.q_des[iy]) if iy is not None else 0.0)]; cr = [(0.0, c0)]
            for dur, _, y, _ in steps:
                t += dur; y_, c_ = _sched(y); yaw.append((t, yaw[-1][1] if y_ is None else float(y_))); cr.append((t, cr[-1][1] if c_ is None else float(c_)))
            S.update(t0=float(d_.time), plans=plans, yaw=yaw, cr=cr, dur=t)
            miss = {h: mp.misses[:4] for h, mp in mps.items() if mp.misses}
            self.log.append(dict(idx=S["k"], t=round(float(d_.time), 3), ik_worst=round(worst, 4), misses=miss, **{k_: v for k_, v in (info or {}).items() if not k_.startswith("_")}))
            if miss: print(f"LAUNDRY_IK_MISS {miss}", flush=True)
            print(f"LAUNDRY_STAGE {S['k']} t={d_.time:.2f} ik_worst={worst:.4f} {info}", flush=True)
        def f(m_, d_):
            if S["k"] < 0 or (S["k"] < len(self.stages) and d_.time - S["t0"] >= S["dur"]): start_next(m_, d_)
            if S["plans"] is not None:
                tt = d_.time - S["t0"]
                def interp(xs):
                    for (ta, ya), (tb, yb) in zip(xs[:-1], xs[1:]):
                        if ta <= tt <= tb: s_ = (tt - ta) / max(tb - ta, 1e-9); s_ = s_ * s_ * (3 - 2 * s_); return ya + (yb - ya) * s_
                    return xs[-1][1]
                c = interp(S["cr"]); S["c"] = c; st.q_des[:] = qd_st + c * (qd_cr - qd_st)
                if iy is not None: st.q_des[iy] = interp(S["yaw"])
            st(m_, d_)
            for h, mp in mps.items():
                pl = S["plans"][h] if S["plans"] is not None else None
                if pl is None: continue
                q, qd, g, _ = pl.at(d_.time - S["t0"]); mp.servo.command(m_, d_, mp.to_servo(q), mp.to_servo(qd)); mp.grip(d_, g or "open", ramp_s=self.ramp_s)
        return f


# ------------------------------------------------------------------ the laundry layout (angles about the waist yaw axis) and stages
def _ang(c, r, a): return np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _quat_z(a): return (float(np.cos(a / 2)), 0.0, 0.0, float(np.sin(a / 2)))


def _rot_about(p, c, a):
    """Rotate world point p about the vertical axis through c (xy) by a."""
    p = np.asarray(p, float); v = p[:2] - c[:2]; ca, sa = np.cos(a), np.sin(a)
    return np.array([c[0] + ca * v[0] - sa * v[1], c[1] + sa * v[0] + ca * v[1], p[2]])


class Layout:
    """Stool / table / spots placed by angle about the waist yaw axis (c: its xy on the settled stance). The torso turns to face each
    one (whole body): the arms then work in the same small envelope in front of the torso (g1_notes/laundry_reach.log)."""
    def __init__(self, c, p):
        self.c = np.asarray(c, float)[:2]; self.p = p; r = p["r"]
        self.a_stool, self.a_table = p["a_stool"], p["a_table"]
        self.stool = _ang(self.c, r, self.a_stool); self.table = _ang(self.c, p.get("r_table", r), self.a_table)
        self.bag_stool = _ang(self.c, p["r_bag"], self.a_stool); self.bag_table = _ang(self.c, p.get("r_bag_table", p["r_bag"]), self.a_table)   # the bag sits nearer than the slab centre
        self.a_fold = p["a_fold"]; self.fold = _ang(self.c, p["r_fold"], self.a_fold)          # a second table to fold on (reach band, hips clear)
        self.spots = [dict(a=self.a_fold + da, xy=_ang(self.c, p["r_spot"], self.a_fold + da)) for da in p["spot_da"]]

    def add_furniture(self, sc):
        """Each surface: a 3 cm top slab plus one post under its FAR edge (knee room: a full box from the floor would sit in the
        robot's legs; laundry_diag1: knees / hips inside the stool and table pushed the robot over)."""
        p = self.p; t = 0.015
        surf = [("table", self.table, self.a_table, p["table_half"], p["table_top"]), ("table_fold", self.fold, self.a_fold, p["fold_half"], p["table_top"])]
        if p.get("start", "hook") == "stool": surf.insert(0, ("stool", self.stool, self.a_stool, p["stool_half"], p["stool_top"]))
        else:                                                         # a hook rack: two posts beside the bag, pegs reaching in under the handle
            a = self.a_stool; u = np.array([np.cos(a), np.sin(a)]); w = np.array([-u[1], u[0]]); zp = p["peg_z"]
            bx = p["bag"].get("basket_x", 0.0); half_t = p["bag"].get("Lx", 0.3) / 2     # bag x runs tangentially (bag yaw = angle + 90 deg)
            # posts on the side AWAY from the carry turn (bag-frame x = +w, the turn direction when the handle is on +w): the hanging bag
            # swung into posts on the handle side (laundry_demo_d7); the pegs reach across, above the rim, to just past the bar
            t_post = -half_t - p["post_gap"] if bx >= 0 else half_t + p["post_gap"]
            for k, dr in enumerate(p["peg_dr"]):                           # both pegs beyond the grip (the forearm trails inward)
                rr = p["r_bag"] + dr; post = self.c + u * rr + w * t_post; tip = bx - np.sign(t_post) * 0.04
                sc.add_wall(f"hook_post{k}", (post[0], post[1], zp / 2 + 0.02), (0.015, 0.015, zp / 2 + 0.02), rgba=(0.45, 0.35, 0.28, 1), quat=_quat_z(a))
                mid = self.c + u * rr + w * (t_post + tip) / 2; Lp = abs(t_post - tip)
                sc.add_wall(f"hook_peg{k}", (mid[0], mid[1], zp), (0.006, Lp / 2, 0.006), rgba=(0.6, 0.6, 0.62, 1), quat=_quat_z(a))
                for j, sg_ in enumerate((-1, 1)):                              # a notch: two lips straddling the bar (it lifts out, cannot slide:
                    lx = self.c + u * rr + w * (bx + sg_ * (0.009 + 0.0045))      # closing fingers swept a resting bar 4 cm along the pegs)
                    sc.add_wall(f"hook_lip{k}{j}", (lx[0], lx[1], zp + 0.012), (0.006, 0.004, 0.012), rgba=(0.6, 0.6, 0.62, 1), quat=_quat_z(a))
        for nm, xy, a, half, top in surf:
            sc.add_wall(nm, (xy[0], xy[1], top - t), (half[0], half[1], t), rgba=(0.55, 0.45, 0.35, 1), quat=_quat_z(a))
            u = np.array([np.cos(a), np.sin(a)]); po = np.asarray(xy) + u * (half[0] - 0.03)
            sc.add_wall(f"{nm}_post", (po[0], po[1], (top - 2 * t) / 2), (0.025, min(0.10, half[1] * 0.6), (top - 2 * t) / 2), rgba=(0.45, 0.35, 0.28, 1), quat=_quat_z(a))

    def table_rect(self, which="table"):
        if which == "fold": return dict(c=tuple(self.fold), half=tuple(self.p["fold_half"]), yaw=self.a_fold)
        return dict(c=tuple(self.table), half=tuple(self.p["table_half"]), yaw=self.a_table)


def _bar(m, d, name):
    """(position, unit long axis) of a sewn rigid bar now (its capsule's long axis)."""
    bi = m.body(name).id; R = d.xmat[bi].reshape(3, 3)
    ax = R[:, 1] if name.endswith("_tab") else R[:, 0]          # handle / strap (long-wall) capsules lie along local x, tabs along local y
    if name.endswith("_tab") and _mj().mj_name2id(m, _mj().mjtObj.mjOBJ_GEOM, name + "_bar0") >= 0:   # toggle: the crossbar that is higher
        g0, g1 = (m.geom(name + f"_bar{k}").id for k in (0, 1)); z0, z1 = d.geom_xpos[g0][2], d.geom_xpos[g1][2]
        if abs(z0 - z1) < 0.02 and _mj().mj_name2id(m, _mj().mjtObj.mjOBJ_FLEX, "bag") >= 0:   # stem lying sideways: the bar away from the bag
            B = flex_verts(m, d, "bag").mean(0); g = g0 if np.linalg.norm(d.geom_xpos[g0][:2] - B[:2]) >= np.linalg.norm(d.geom_xpos[g1][:2] - B[:2]) else g1
        else: g = g0 if z0 >= z1 else g1
        return np.array(d.geom_xpos[g]), ax / np.linalg.norm(ax)
    return np.array(d.xpos[bi]), ax / np.linalg.norm(ax)


def choose_k(ctx, d, hand, xyz, k, yaw=None, crouch=0.0, prefer=None, tilts=None):
    """The finger direction across a bar is two-signed (and the palm-down cage is symmetric about it): solve both from the hand's
    current pose (waist yaw / crouch as the stance will hold them) and keep the one that reaches (lower IK error)."""
    mp = ctx["_mps"][hand]; ya = ctx.get("_yaw_adr"); q_st, q_cr = ctx["_pose"]; best = None
    a0 = np.asarray(k["approach"], float); g0 = np.asarray(k["grip_dir"], float); bar = np.cross(a0, g0); bar = bar / max(np.linalg.norm(bar), 1e-9)
    cands = []
    for th in ((0.0,) + tuple(tilts or ())):                            # palm tilted about the bar axis: the cage only needs palm + fingers
        c, s_ = np.cos(th), np.sin(th)                                   # perpendicular to the bar (reach into a bag from above-behind)
        a_t = a0 * c + np.cross(bar, a0) * s_ + bar * np.dot(bar, a0) * (1 - c); g_t = np.cross(bar, a_t)
        for sg in (1.0, -1.0): cands.append((th, dict(k, approach=tuple(float(x) for x in a_t), grip_dir=tuple(float(x) for x in sg * g_t))))
    for th, kk in cands:
        mp.qref = np.array(d.qpos); mp.qref[:len(q_st)] = q_st + crouch * (q_cr - q_st)
        if ya is not None and yaw is not None: mp.qref[ya] = yaw
        q, e, a = mp._solve1(mp.chain_q(d), np.asarray(xyz, float), **kk); sc = e + 0.05 * a + 0.002 * abs(th)
        if prefer is not None and float(np.dot(kk["grip_dir"], prefer)) < 0: sc += 0.02         # e.g. fingers toward a post, wrist clear of it
        if best is None or sc < best[0]: best = (sc, kk, e, a)
    return best[1], round(best[2], 4), round(best[3], 3)


def _k_down(axis):
    return dict(approach=(0.0, 0.0, -1.0), grip_dir=_grip_dir(axis))


def stage_wait(T):
    def fn(m, d, ctx): return [(T, {}, None, "wait: the cloth settles")], dict(stage="wait")
    return fn


def stage_carry(L_, p):
    """Turn to the stool, both hands palm-down over the handles, cage, lift until the bag hangs clear, turn the torso to the table
    (the hands hold still relative to the torso: the bag travels on an arc about the waist), lower until it stands, let go, up."""
    def fn(m, d, ctx):
        h0, a0 = _bar(m, d, "bag_handle0"); ys, yt = L_.a_stool + p["carry_yaw_off"], L_.a_table + p["carry_yaw_off"]; dy = yt - ys
        if p["bag"].get("handle") == "basket":                        # take the bar at the point r_grip from the waist axis (not its middle)
            v = h0[:2] - L_.c; ar = a0[:2] / max(np.linalg.norm(a0[:2]), 1e-9); r0 = float(v @ ar)
            h0 = h0 + np.r_[ar * float(np.clip(p["r_grip"] - np.linalg.norm(v), -0.12, 0.12)) * np.sign(r0 if abs(r0) > 1e-6 else 1.0), 0.0]
        # carry_yaw_off: the torso turns a little past the bag so the handle sits on the carrying hand's side (a palm-down cage
        # cannot reach the body's midline: laundry_diag13, orientation miss 0.1 -> 0.7 rad toward it); same offset at both ends
        h1, a1 = _bar(m, d, "bag_handle1") if _mj().mj_name2id(m, _mj().mjtObj.mjOBJ_BODY, "bag_handle1") >= 0 else (h0, a0)
        k0, k1 = _k_down(a0), _k_down(a1); cl = np.array([0, 0, p["clear"]])
        base_top = p["stool_top"] if p["start"] == "stool" else p["peg_z"] + 0.03 - p["bag"]["H"] - p["bag"]["arch_h"]   # hook: just lift it off the pegs
        z_hang = max(base_top, p["table_top"]) + TOP_MARGIN + p["bag"]["H"] + p["bag"]["arch_h"] + p["hang_clear"]
        if p["start"] != "stool": z_hang = max(z_hang, h0[2] + p["unhook_lift"])   # the rim (and the towels above it) clear the pegs
        z_place = p["table_top"] + TOP_MARGIN + p["bag"]["H"] + p["bag"]["arch_h"] - p["place_sink"]
        up0, up1 = np.r_[h0[:2], z_hang], np.r_[h1[:2], z_hang]
        t0, t1 = _rot_about(up0, L_.c, dy), _rot_about(up1, L_.c, dy)
        def inward(t_):                                                   # the hand draws in toward the body during the turn (set down within reach)
            v_ = t_[:2] - L_.c; r_ = float(np.linalg.norm(v_)); return np.r_[L_.c + v_ / r_ * min(r_, p["r_place"]), t_[2]]
        t0, t1 = inward(t0), inward(t1)
        def turned(k, extra=0.0): g_ = _rot_about(np.r_[k["grip_dir"][:2], 0.0], np.zeros(2), dy + extra); return dict(k, grip_dir=(float(g_[0]), float(g_[1]), 0.0))
        k0t, k1t = turned(k0), turned(k1)                                # the fingers turn with the torso (no wrist twist)
        use0 = tuple(p["carry_hands"])[0]
        w_ = np.array([-np.sin(L_.a_stool), np.cos(L_.a_stool), 0.0]) * (1.0 if p["bag"].get("basket_x", 0.0) >= 0 else -1.0)   # toward the hook posts
        k0, e_, a_ = choose_k(ctx, d, use0, h0 + cl, k0, yaw=ys, crouch=p["crouch_grab"], prefer=w_ if p["start"] == "hook" else None)
        # the wrist also turns the bag a quarter turn during the carry: the bag hangs 10 cm beyond the grip end along the bar, and with the
        # bar sideways that offset is along the table edge, not away from the body (the towels stay within reach of the unpack)
        k0t = turned(k0, p["carry_wrist_twist"])
        steps = [(1.6, {"right_hand": (None, "open", {})}, dict(yaw=ys, crouch=p["crouch_grab"]), "turn the torso to the bag (arm held)"),
                 (1.2, {"right_hand": (h0 + cl, "open", dict(k0, _free=True)), "left_hand": (h1 + cl, "open", dict(k1, _free=True))}, dict(yaw=ys, crouch=p["crouch_grab"]), "hand open above the handle"),
                 (1.0, {"right_hand": (h0, "open", k0), "left_hand": (h1, "open", k1)}, ys, "descend: each handle into a cage"),
                 (1.4, {"right_hand": (None, "max", {}), "left_hand": (None, "max", {})}, ys, "cages close (1 s ramp)"),
                 (1.8, {"right_hand": (up0, "max", k0), "left_hand": (up1, "max", k1)}, dict(yaw=ys, crouch=0.0), "stand up and lift (legs): the bag hangs clear"),
                 (p["turn_s"], {"right_hand": (t0, "max", k0t), "left_hand": (t1, "max", k1t)}, yt, "turn the torso to the table, bag hanging"),
                 (1.4, {"right_hand": (np.r_[t0[:2], z_place], "max", k0t), "left_hand": (np.r_[t1[:2], z_place], "max", k1t)}, yt, "set down: the bag stands"),
                 (1.8, {"right_hand": (np.r_[L_.c + (t0[:2] - L_.c) * max(0.0, 1 - p["slide_dr"] / np.linalg.norm(t0[:2] - L_.c)), z_place + 0.005], "max", k0t)}, yt,
                  "slide the bag closer along the table (it hangs 10 cm beyond the grip end)"),
                 (1.0, {"right_hand": (None, "open", {}), "left_hand": (None, "open", {})}, yt, "let go"),
                 (1.0, {"right_hand": (np.r_[L_.c + (t0[:2] - L_.c) * max(0.0, 1 - p["slide_dr"] / np.linalg.norm(t0[:2] - L_.c)), z_place] + cl, "open", k0t)}, yt, "hands up and clear")]
        if ctx.get("_keep_hold"):                                      # demo: the carry hand stays on the handle (it pins the bag for the unpack)
            steps = steps[:-2] + [(0.6, {"right_hand": (None, "max", {})}, yt, "keep hold: the bag stays pinned")]
            ctx["holding"] = tuple(p["carry_hands"])[0]
        use = tuple(p["carry_hands"])                                 # one hand carries a light bag (the other handle sinks into the slumped fabric)
        if p["bag"].get("handle") == "basket":                        # the basket handle's one bar: the carrying hand takes it (stored as the right-hand entry)
            steps = [(dur, ({use[0]: per["right_hand"]} if "right_hand" in per else {}), y, lab) for dur, per, y, lab in steps]
        else: steps = [(dur, {h: v for h, v in per.items() if h in use}, y, lab) for dur, per, y, lab in steps]
        return steps, dict(stage="carry", hands=list(use), handles=[np.round(h0, 3).tolist(), np.round(h1, 3).tolist()], z_hang=round(z_hang, 3))
    return fn


def stage_unpack(L_, p, i, puller, pinner, spot):
    """The pinner hand holds the bag down by its handle on its side; the puller grips towel i's tab at the mouth, pulls the towel up
    and out over the rim toward its spot, and lays it flat along the tangential direction (tab end last), then lets go."""
    pin_bar = "bag_handle0" if (pinner == "right_hand" or p["bag"].get("handle") == "basket") else "bag_handle1"
    def fn(m, d, ctx):
        hb, ab = _bar(m, d, pin_bar); tb, at = _bar(m, d, f"towel{i}_tab"); yt = L_.a_table; S = L_.spots[spot]
        tang = np.array([-np.sin(S["a"]), np.cos(S["a"]), 0.0]); sgn = 1.0 if S["a"] > yt else -1.0; tang = tang * sgn   # away from the bag
        Lt = p["towel"].get("L", TOWEL["L"]); cl = np.array([0, 0, p["clear"]]); kb = _k_down(ab); kt = _k_down(at)
        z_out = min(p["z_out_max"], p["table_top"] + p["bag"]["H"] + Lt + 0.04)
        start = np.r_[S["xy"] - tang[:2] * Lt / 2, z_out]; end = np.r_[S["xy"] + tang[:2] * (Lt / 2 + 0.012), p["table_top"] + p["lay_z"]]
        ya = (yt + S["a"]) / 2
        steps = [(1.4, {pinner: (hb + cl, "open", kb), puller: (tb + cl, "open", kt)}, yt, f"towel{i}: hands over the handle and the tab"),
                 (1.0, {pinner: (hb, "open", kb), puller: (tb, "open", kt)}, yt, "descend"),
                 (1.4, {pinner: (None, "max", {}), puller: (None, "max", {})}, yt, "both cages close (pin + tab)"),
                 (1.8, {pinner: (None, "max", {}), puller: (np.r_[tb[:2], z_out], "max", kt)}, yt, "pull the towel up out of the bag"),
                 (3.0, {pinner: (None, "max", {}), puller: (start, "max", kt)}, ya, "carry it over the rim to the spot"),
                 (2.2, {pinner: (None, "max", {}), puller: (end, "max", kt)}, S["a"], "lay it down flat along the table"),
                 (0.9, {pinner: (None, "open", {}), puller: (None, "open", {})}, S["a"], "let go"),
                 (0.9, {pinner: (hb + cl, "open", kb), puller: (end + cl, "open", kt)}, S["a"], "hands up")]
        ctx[f"towel{i}"] = dict(spot=spot, axis=(-tang).tolist(), mid=S["xy"].tolist())        # fold axis: from the tab end back toward the bag
        return steps, dict(stage=f"unpack{i}", tab=np.round(tb, 3).tolist(), spot=spot)
    return fn


def stage_fold(L_, p, i, hand):
    """Fold towel i in half: the hand grips its tab (at the far end of the laid towel), lifts it, carries it back over the towel
    to just short of the near edge (over < 0: the far half slides a little) and lays it down, lets go."""
    def fn(m, d, ctx):
        tb, at = _bar(m, d, f"towel{i}_tab"); X = flex_verts(m, d, f"towel{i}"); kt = _k_down(at); cl = np.array([0, 0, p["clear"]])
        ax0 = ctx.get(f"towel{i}", {}).get("axis")
        u = np.asarray(ax0, float) if ax0 is not None else np.r_[X[:, :2].mean(0), tb[2]] - tb
        u = np.r_[u[:2], 0.0]; u = u / np.linalg.norm(u); s = (X - tb) @ u; Lf = float(s.max() - s.min())
        land = tb + u * (Lf + p["fold_over"]); land[2] = p["table_top"] + p["lay_z"]; hz = p["table_top"] + p["fold_h"]
        a = float(np.arctan2(tb[1] - L_.c[1], tb[0] - L_.c[0]))
        steps = [(1.3, {hand: (tb + cl, "open", kt)}, a, f"towel{i}: hand over the tab"), (1.0, {hand: (tb, "open", kt)}, a, "descend"),
                 (1.4, {hand: (None, "max", {})}, a, "cage closes on the tab"), (1.0, {hand: (np.r_[tb[:2], hz], "max", kt)}, a, "lift the tab"),
                 (2.5, {hand: (np.r_[land[:2], hz], "max", kt)}, a, "carry it over the towel"), (1.0, {hand: (land, "max", kt)}, a, "lay the edge down"),
                 (0.9, {hand: (None, "open", {})}, a, "let go"), (0.9, {hand: (land + cl, "open", kt)}, a, "hand up")]
        ctx[f"fold{i}"] = dict(axis=u.tolist(), mid=(tb + u * Lf / 2).tolist(), X0=X.tolist(), s0=(s - Lf / 2).tolist())
        return steps, dict(stage=f"fold{i}", tab=np.round(tb, 3).tolist(), length=round(Lf, 3))
    return fn


def stage_unpack_fold(L_, p, i, puller="right_hand", pinner="left_hand", spot=0):
    """Towel i out of the bag, laid out and folded in half without ever letting go of its tab (a cage cannot re-take a bar lying on a
    table: the fingers would have to close under it). The pinner holds the bag down by its handle while the puller takes the towel's
    edge tab at the mouth (fingers forward) and pulls it up and out; the pinner lets go; the torso turns to the fold table while the
    wrist turns the tab radial (fingers sideways); a crouch + forward lean (whole body) brings the hand low over the table; the towel
    is laid along the table (the hand moves along it while lowering); still holding, the hand carries the tab end back over the towel
    to just short of the far end, lowers it and lets go."""
    def fn(m, d, ctx):
        hb, ab = _bar(m, d, "bag_handle0"); tb, at = _bar(m, d, f"towel{i}_tab"); S = L_.spots[spot]; cl = np.array([0, 0, p["clear"]])
        Lt = p["towel"].get("L", TOWEL["L"]); tang = np.array([-np.sin(S["a"]), np.cos(S["a"]), 0.0]); yt = L_.a_table
        a_tab = float(np.arctan2(tb[1] - L_.c[1], tb[0] - L_.c[0])); y_grab = a_tab + p["unpack_yaw_off"]
        # the pin point on the handle: its grip end (r_grip from the waist axis)
        v = hb[:2] - L_.c; ar = ab[:2] / max(np.linalg.norm(ab[:2]), 1e-9); r0 = float(v @ ar)
        hp = hb + np.r_[ar * float(np.clip(p["r_grip"] - np.linalg.norm(v), -0.12, 0.12)) * np.sign(r0 if abs(r0) > 1e-6 else 1.0), 0.0]
        kp, _, _ = choose_k(ctx, d, pinner, hp + cl, _k_down(ab), yaw=y_grab)
        c_g = 1.0 if tb[2] < p["table_top"] + 0.15 else 0.0                # a low tab (towel lying in the slumped bag): crouch and lean to it
        kt, et, ea = choose_k(ctx, d, puller, tb + cl, _k_down(at), yaw=y_grab, crouch=c_g, tilts=(0.4, -0.4, 0.8, -0.8))
        z_out = p["z_out_max"]; up = np.r_[tb[:2], z_out]
        inward = np.r_[L_.c - up[:2], 0.0]; inward = inward / max(np.linalg.norm(inward), 1e-9)              # toward the body, over the near rim
        draw = up + inward * p["draw_d"]
        lean = dict(crouch=1.0); ya = S["a"] + p["fold_yaw_off"]
        start = np.r_[S["xy"] - tang[:2] * Lt / 2, z_out]                      # above the near end of the spot
        lay_end = np.r_[S["xy"] + tang[:2] * (Lt / 2 + 0.01), p["table_top"] + p["lay_hz"]]
        fold_end = np.r_[S["xy"] - tang[:2] * (Lt / 2 + p["fold_over"]), p["table_top"] + p["lay_hz"]]
        kf = dict(approach=(0.0, 0.0, -1.0), grip_dir=(float(tang[0]), float(tang[1]), 0.0))   # tab radial: fingers along the table edge
        kf, _, _ = choose_k(ctx, d, puller, start, kf, yaw=ya, crouch=1.0)
        mid_air = np.r_[S["xy"] - tang[:2] * 0.02, p["table_top"] + p["fold_h"]]
        held = ctx.get("holding") == pinner
        pin_a = (None, "max", {}) if held else (hp + cl, "open", kp); pin_b = (None, "max", {}) if held else (hp, "open", kp)
        pin_close = "max"
        if p["pin_mode"] == "press" and not held:                     # an open palm pressed on the bag's near-side top holds it on the table
            Xb = flex_verts(m, d, "bag"); yax = np.array([-np.sin(y_grab), np.cos(y_grab)]); lat = (Xb[:, :2] - L_.c) @ yax
            side = lat < (np.median(lat) - 0.03) if pinner == "right_hand" else lat > (np.median(lat) + 0.03)
            pp = np.r_[Xb[side, :2].mean(0), float(Xb[side, 2].max())]; kpp = dict(approach=(0.0, 0.0, -1.0), grip_dir=(float(np.cos(y_grab)), float(np.sin(y_grab)), 0.0))
            kpp, _, _ = choose_k(ctx, d, pinner, pp + cl, kpp, yaw=y_grab)
            pin_a = (pp + cl, "open", kpp); pin_b = (pp - np.array([0, 0, p["press_depth"]]), "open", kpp); pin_close = "open"; kp = kpp; hp = pp
        if held: y_grab = ctx.get("pin_yaw", L_.a_table + p["carry_yaw_off"])   # the pinning arm holds its pose: the torso stays put
        hi = np.array([0, 0, p["approach_hi"]])                            # reach in from above (a free move toward a point just over the tab
        if pin_a[0] is not None: pin_hi = (pin_a[0] - cl + hi, pin_a[1], dict(pin_a[2], _free=True))   # swept the hand through the bag)
        else: pin_hi = pin_a
        steps = [(1.6, {pinner: pin_hi, puller: (tb + hi, "open", dict(kt, _free=True))}, dict(yaw=y_grab, crouch=c_g), f"towel{i}: hands high over the tab and the bag"),
                 (1.2, {pinner: pin_a, puller: (tb + np.array([0, 0, 0.03]), "open", kt)}, y_grab, "straight down to just above"),
                 (0.8, {pinner: pin_b, puller: (tb, "open", kt)}, y_grab, "onto the tab"),
                 (1.4, {pinner: (None, pin_close, {}), puller: (None, "max", {})}, y_grab, "the tab cage closes (the other hand pins the bag)"),
                 (2.0, {pinner: (None, pin_close, {}), puller: (up, "max", kt)}, dict(yaw=y_grab, crouch=0.0), "stand and pull the towel up out of the bag"),
                 (p["draw_s"], {pinner: (None, pin_close, {}), puller: (draw, "max", kt)}, y_grab, "draw the towel out over the rim (the bag still pinned)"),
                 (1.0, {pinner: (None, "open", {}), puller: (None, "max", {})}, y_grab, "the pin hand lets go"),
                 (0.8, {pinner: (hp + cl * 1.5, "open", dict(kp, _free=True)), puller: (None, "max", {})}, y_grab, "pin hand up"),
                 (3.0, {puller: (start, "max", kf)}, dict(yaw=ya, crouch=0.0), "turn to the fold table; the wrist turns the tab radial"),
                 (1.2, {puller: (np.r_[start[:2], p["table_top"] + p["lay_hz"] + Lt * 0.6], "max", kf)}, dict(yaw=ya, crouch=1.0), "crouch and lean over the table"),
                 (2.4, {puller: (lay_end, "max", kf)}, dict(yaw=ya, crouch=1.0), "lay the towel along the table"),
                 (1.0, {puller: (np.r_[lay_end[:2], p["table_top"] + p["fold_h"]], "max", kf)}, dict(yaw=ya, crouch=1.0), "lift its end"),
                 (2.4, {puller: (mid_air, "max", kf)}, dict(yaw=ya, crouch=1.0), "carry the end back over the towel"),
                 (1.2, {puller: (np.r_[fold_end[:2], p["table_top"] + p["fold_h"]], "max", kf)}, dict(yaw=ya, crouch=1.0), "over the far end"),
                 (1.0, {puller: (fold_end, "max", kf)}, dict(yaw=ya, crouch=1.0), "lay the end down"),
                 (1.0, {puller: (None, "open", {})}, dict(yaw=ya, crouch=1.0), "let go"),
                 (1.2, {puller: (fold_end + cl, "open", kf)}, dict(yaw=ya, crouch=0.0), "hand up, stand")]
        # fold record (goal): the laid towel's axis from its tab end toward the far end; laid = the state at the fold start (planned)
        ctx["holding"] = None
        u = -tang; ctx[f"fold{i}"] = dict(axis=u.tolist(), mid=S["xy"].tolist() + [p["table_top"]], X0=None, s0=None, lazy=True, Lt=Lt)
        return steps, dict(stage=f"unpack_fold{i}", tab=np.round(tb, 3).tolist(), tab_ik=(et, ea), spot=spot)
    return fn


def stage_pin(L_, p, pinner="left_hand"):
    """The pinner takes the bag's handle (palm-down cage) and holds it; the bag settles under the hand before the towel is planned
    (planning the towel grip in the same stage aimed at where the tab was before the pin moved the bag)."""
    def fn(m, d, ctx):
        if ctx.get("holding") == pinner: return [(0.3, {pinner: (None, "max", {})}, None, "already holding the handle")], dict(stage="pin", held=True)
        hb, ab = _bar(m, d, "bag_handle0"); cl = np.array([0, 0, p["clear"]]); v = hb[:2] - L_.c; ar = ab[:2] / max(np.linalg.norm(ab[:2]), 1e-9); r0 = float(v @ ar)
        hp = hb + np.r_[ar * float(np.clip(p["r_grip"] - np.linalg.norm(v), -0.12, 0.12)) * np.sign(r0 if abs(r0) > 1e-6 else 1.0), 0.0]
        y_ = float(np.arctan2(hp[1] - L_.c[1], hp[0] - L_.c[0])) - 0.3
        kp, _, _ = choose_k(ctx, d, pinner, hp + cl, _k_down(ab), yaw=y_, tilts=(0.4, -0.4))
        ctx["holding"] = pinner; ctx["pin_yaw"] = y_
        return [(1.6, {pinner: (hp + cl, "open", dict(kp, _free=True))}, y_, "hand over the bag handle"), (1.0, {pinner: (hp, "open", kp)}, y_, "descend"),
                (1.4, {pinner: (None, "max", {})}, y_, "cage closes: the bag is held"), (1.0, {pinner: (None, "max", {})}, y_, "the bag settles")], dict(stage="pin")
    return fn


def build_laundry(body, p, dt, seed, pert, which="demo"):
    """One builder for the laundry stage skills and the composed demo. Every stage is planned when it starts (Sequence)."""
    from movement_law import goals as G
    from .library import perturb, _key_id
    from .library9 import settled
    from .library40 import _pregrasp_init
    from .base import Episode, Lazy
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    b2 = settled(two_handed(body), p["stance_compliance"], dz=p["dz"], pitch=p["pitch"])
    m0 = Scene(b2).compile(); d0 = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, d0, _key_id(m0, b2)); mj.mj_forward(m0, d0)
    c = np.array(d0.xanchor[m0.joint("waist_yaw_joint").id][:2]); L_ = Layout(c + p["_dxy"] * 0.0, p)
    bag = dict(BAG, **p["bag"]); tw = dict(TOWEL, **p["towel"]); n_t = p["n_towels"]
    if p["_mass_scale"] != 1.0: bag["density"] *= p["_mass_scale"]; tw["areal_density"] *= p["_mass_scale"]
    off = np.r_[p["_dxy"], 0.0]; S0 = {}
    def scene():
        sc = ClothScene(b2); L_.add_furniture(sc)
        if which in ("carry", "demo"):
            if p["start"] == "stool": org = np.r_[L_.bag_stool, p["stool_top"] + TOP_MARGIN]
            else:                                                     # hanging on the pegs: the handle bar rests on them (bar radius + peg half)
                u = np.array([np.cos(L_.a_stool), np.sin(L_.a_stool), 0.0])
                org = np.r_[L_.bag_stool, p["peg_z"] + 0.006 + 0.009 + 0.0015 - bag["H"] - bag["arch_h"]]
            info_ = add_bag(sc, org + off, yaw=L_.a_stool + np.pi / 2, bag=bag, towel=tw, n_towels=n_t, packing=p["packing"], strap_wall=None)
            S0.update({t["name"]: (t["s0"] - (t["s0"].max() + t["s0"].min()) / 2).tolist() for t in info_["towels"]})
        elif which == "unpack":
            info_ = add_bag(sc, np.r_[L_.bag_table, p["table_top"] + TOP_MARGIN] + off, yaw=L_.a_table + np.pi / 2, bag=bag, towel=tw, n_towels=n_t, packing=p["packing"], strap_wall=None)
            S0.update({t["name"]: (t["s0"] - (t["s0"].max() + t["s0"].min()) / 2).tolist() for t in info_["towels"]})
        elif which == "fold":
            S = L_.spots[0]; tang = np.array([-np.sin(S["a"]), np.cos(S["a"]), 0.0]) * (1.0 if S["a"] > L_.a_table else -1.0)
            u = -tang; R = np.column_stack([u, np.cross([0, 0, 1.0], u), [0, 0, 1.0]])
            add_towel(sc, "towel0", np.r_[S["xy"], p["table_top"] + 0.0035] + off, towel=tw, R=R)
        return sc
    cg = {h: _cage(b2, m0, d0, h, p["bar_r"]) for h in HANDS}
    joint_q, open_act = [], []
    for h in HANDS:
        mp = cg[h][0]; q, e, a = mp.solve(mp.chain_q(d0), np.asarray(p["ready"][h], float), down=False)
        if e > 5e-3: raise RuntimeError(f"{h}: ready pose unreachable ({e:.3f} m)")
        joint_q += [(m0.joint(j).name, float(q[i])) for i, j in enumerate(mp.joints)]; open_act += [(m0.actuator(i).name, float(v)) for i, v in mp.open_cmd.items()]
    ctx_log = []
    stages = [stage_wait(p["settle_wait"])]                         # the cloth settles before the first look (the bag slumps)
    if which in ("carry", "demo"): stages.append(stage_carry(L_, p))
    if which in ("unpack", "demo"):
        order = list(range(n_t))[::-1] if p["packing"] == "flat" else list(range(n_t))      # flat stack: the top towel first
        for i in order[:min(n_t, p["unpack_n"] or n_t)]:
            if p["pin_mode"] == "hold": stages.append(stage_pin(L_, p, pinner=p["pinner"]))
            stages.append(stage_unpack_fold(L_, p, i, puller=p["puller"], pinner=p["pinner"], spot=0))   # towel 2 folds onto towel 1
    if which == "fold": stages.append(stage_fold(L_, p, 0, "left_hand"))
    if which == "demo" and p["pin_mode"] == "hold": stages.insert(0, (lambda f0: (lambda m, d, ctx: (ctx.__setitem__("_keep_hold", True), f0(m, d, ctx))[1]))(stages.pop(0)))
    seq = Sequence(b2, stages, [cg[h][1] for h in HANDS], [cg[h][2] for h in HANDS], compliance=p["stance_compliance"], log=ctx_log, crouch=tuple(p["crouch"]))
    tr = L_.table_rect(); com = dict(table_top=p["table_top"], table_c=tr["c"], table_half=tr["half"], table_yaw=tr["yaw"])
    goals = []
    if which == "carry": goals.append(G.BagOnTable(stool_top=p["stool_top"] if p["start"] == "stool" else 0.0, n_towels=n_t, handles=list(("bag_handle0",) if bag.get("handle") == "basket" else ("bag_handle0", "bag_handle1")), **com))
    fr = L_.table_rect("fold"); comf = dict(table_top=p["table_top"], table_c=fr["c"], table_half=fr["half"], table_yaw=fr["yaw"])
    nu = min(n_t, p["unpack_n"] or n_t)
    if which in ("unpack", "demo"):
        done = [f"towel{i}" for i in ((list(range(n_t))[::-1] if p["packing"] == "flat" else list(range(n_t)))[:nu])]
        goals.append(G.TowelsOut(n_towels=nu, names=done, **comf))
        goals.append(G.TowelFolded(towels=None, ctx=None, names=done, crease=p["crease"], near_s0=S0, **comf))
    if which == "fold": goals.append(G.TowelFolded(towels=None, ctx=None, names=["towel0"], crease=p["crease"], **comf))
    goal = goals[0] if len(goals) == 1 else G.AllOf(*goals)
    dur = p["settle_wait"] + {"carry": 15.8, "unpack": 27.0 * nu, "fold": 10.0, "demo": 15.8 + 27.0 * nu}[which]
    hn = ("bag_handle0",) if bag.get("handle") == "basket" else ("bag_handle0", "bag_handle1")
    objs = hn + tuple(f"towel{i}_tab" for i in range(n_t)) if which != "fold" else ("towel0_tab",)
    ep = Episode(lambda: scene().compile(dt), _pregrasp_init(b2, rng, p["_noise"], joint_q, open_act), Lazy(seq.factory), goal, dur + p["settle_s"],
                 objects=objs, info=dict(layout=dict(c=c.tolist(), stool=L_.stool.tolist(), table=L_.table.tolist(), spots=[S["xy"].tolist() for S in L_.spots]),
                                         stages=ctx_log, grip="palm-down cage on rigid bars (bag handles, towel tabs); no weld, no locked fingers",
                                         substitutions="bag starts on a stool within reach (no walking); towels have stiffened hanging tabs; plans read object poses from the sim state"))
    for g_ in goals:                                                    # the fold goal reads the fold line the stage recorded
        if isinstance(g_, G.TowelFolded): g_.params["ctx"] = _SeqCtx(seq)
    return ep


class _SeqCtx(dict):
    """Live view of the running Sequence's shared context (filled by the stages as they start)."""
    def __init__(self, seq): super().__init__(); self.seq = seq
    def get(self, k, default=None): return getattr(self.seq, "ctx", {}).get(k, default)


# bag: a shallow open tote (Rohit 11-29: towels lie flat near the top, their tabs stay reachable)
LAUNDRY_DEFAULTS = dict(stance_compliance=0.15, dz=0.0, pitch=0.0, bag=dict(H=0.10, arch_h=0.05, Lx=0.36, Ly=0.20, stiff_x=3.0, handle="basket", basket_x=0.12, grip_ext=0.10), towel={}, n_towels=2, bar_r=0.008,
                        r=0.31, r_table=0.37, r_bag=0.33, r_bag_table=0.30, a_stool=-1.4, a_table=0.0, a_fold=1.0, r_fold=0.37, fold_half=(0.17, 0.20), r_spot=0.31, spot_da=(0.0,), stool_top=0.68, table_top=0.80,
                        stool_half=(0.15, 0.12), table_half=(0.17, 0.27), ready={"right_hand": (0.16, -0.17, 1.08), "left_hand": (0.16, 0.17, 1.08)},
                        hang_clear=0.04, place_sink=-0.01, clear=0.08, z_out_max=1.04, lay_z=0.012, fold_h=0.10, fold_over=-0.03, crease=0.03,
                        settle_s=0.5, settle_wait=1.0, crouch_grab=0.0, crouch=(0.04, 0.10), unpack_n=0, packing="flat", approach_hi=0.08, draw_d=0.12, draw_s=2.5, unpack_yaw_off=0.25, fold_yaw_off=0.30, lay_hz=0.03, puller="right_hand", pinner="left_hand", pin_mode="hold", press_depth=0.015, carry_hands=("left_hand",), carry_yaw_off=0.0, r_grip=0.225, peg_dr=(-0.02, 0.08), turn_s=3.5, unhook_lift=0.08, r_place=0.30, carry_wrist_twist=0.0, slide_dr=0.10, post_gap=0.16, start="hook", peg_z=0.905, peg_dy=0.075, offset_m=0.01, noise_rad=0.01, mass_frac=0.3)


def _register():
    from .base import Skill, register
    req = frozenset({"legged", "arm", "statically_stable_stance"})
    for which, eff, desc in (("carry", "transfer:object:carry", "two hands lift a bag of towels by its handles off a stool, turn at the waist and set it down on a table"),
                             ("unpack", "transfer:object:unpack", "one hand pins the bag by a handle while the other pulls each towel out by its tab and lays it flat"),
                             ("fold", "deform:cloth:fold", "fold a towel in half: lift its tab and lay it back over the towel"),
                             ("demo", "laundry:carry_unpack_fold", "the laundry demo: carry the bag of towels to the table, take the towels out, fold them")):
        register(Skill(f"laundry_{which}_legged", eff, "bimanual" if which != "fold" else "grasp", req,
                       (lambda w: (lambda b, p, dt, s, pe: build_laundry(b, p, dt, s, pe, which=w)))(which), desc, "G1 release-gate laundry demo",
                       defaults=dict(LAUNDRY_DEFAULTS), perturbations=("nominal", "offset", "init_noise", "mass")))


_register()
