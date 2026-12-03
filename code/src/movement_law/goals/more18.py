"""Effect goals, eighteenth set: laundry (flex cloth). Cloth state is read from the flex vertex positions; the rigid bars sewn to the
cloth (bag handles / strap, towel tabs) are episode objects, so gripping them is not a static-world contact. MIT licence."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts
from .more6 import _r


def _fv(m, d, name):
    import mujoco as mj
    f = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)
    return np.array(d.flexvert_xpos[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]])


def _in_rect(X, c, half, margin=0.0, yaw=0.0):
    ca, sa = np.cos(yaw), np.sin(yaw); dx, dy = X[:, 0] - c[0], X[:, 1] - c[1]; u, v = ca * dx + sa * dy, -sa * dx + ca * dy   # table frame
    return (np.abs(u) <= half[0] + margin) & (np.abs(v) <= half[1] + margin)


class _Laundry(Goal):
    def reset(self):
        self.bad = set(); self.bag_clear_max = 0.0; self.robot_up_min = 1.0; self.pelvis_min = 9.0

    def monitor(self, m, d):
        self.bad |= forbidden_contacts(m, d, self.ctx)
        self.robot_up_min = min(self.robot_up_min, self.ctx.up(d))
        self.pelvis_min = min(self.pelvis_min, float(d.xpos[self.ctx.root][2]))

    def _robot_ok(self, why):
        P = self.params
        if self.bad: why.append(f"robot geoms hit the static world: {sorted(self.bad)[:4]}")
        if self.pelvis_min < P.get("pelvis_min", 0.55): why.append(f"the robot fell (pelvis down to {self.pelvis_min:.2f} m)")

    def _held(self, m, d, names):
        return sum(contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[n])[0] for n in names)


class BagOnTable(_Laundry):
    """transfer:object:carry (bag of towels): the bag starts on a stool; at the end it stands on the table (>= 90 % of its
    vertices over the table top, its lowest point within 3 cm of the top), the towels are still inside it (>= 80 % of each
    towel's vertices inside the bag's bounding box), it was CARRIED (its lowest point rose >= 2 cm above both surfaces at some
    time: not dragged), and the hands have let go (no robot contact with its handles at the end)."""
    effect = "transfer:object:carry"

    def monitor(self, m, d):
        super().monitor(m, d); P = self.params; X = _fv(m, d, "bag")
        self.bag_clear_max = max(self.bag_clear_max, float(X[:, 2].min()) - max(P["stool_top"], P["table_top"]))

    def evaluate(self, m, d, trace):
        P = self.params; why = []; X = _fv(m, d, "bag"); lo, hi = X.min(0), X.max(0)
        on = float(_in_rect(X, P["table_c"], P["table_half"], yaw=P.get("table_yaw", 0.0)).mean()); low = float(X[:, 2].min()) - P["table_top"]
        inside = [float(np.all((T >= lo - 0.005) & (T <= hi + 0.005), axis=1).mean()) for T in (_fv(m, d, f"towel{i}") for i in range(P["n_towels"]))]
        held = self._held(m, d, tuple(P.get("handles", ("bag_handle0", "bag_handle1"))))
        if on < 0.9: why.append(f"bag {on:.0%} over the table (need 90 %)")
        if low > 0.03 or low < -0.01: why.append(f"bag bottom {low:+.3f} m from the table top (need 0..3 cm)")
        if min(inside) < 0.8: why.append(f"towels left the bag (inside fractions {[round(v, 2) for v in inside]})")
        if self.bag_clear_max < 0.02: why.append(f"the bag was never lifted clear (max clearance {self.bag_clear_max:.3f} m)")
        if held > 0: why.append("the hands still hold the handles at the end")
        self._robot_ok(why)
        return not why, dict(bag_on_table=_r(on, 3), bag_bottom_m=_r(low, 3), towels_inside=[_r(v, 3) for v in inside], bag_lift_clear_m=_r(self.bag_clear_max, 3),
                             released=bool(held <= 0), pelvis_min=_r(self.pelvis_min, 3)), why


class TowelsOut(_Laundry):
    """transfer:object:unpack: every towel ends out of the bag and lying on the table: >= 85 % of its vertices over the table top
    within 4 cm of it, and <= 10 % inside the bag's bounding box. The bag stays on the table."""
    effect = "transfer:object:unpack"

    def evaluate(self, m, d, trace):
        P = self.params; why = []; B = _fv(m, d, "bag"); lo, hi = B.min(0), B.max(0); res = []
        for nm_ in (P.get("names") or [f"towel{i}" for i in range(P["n_towels"])]):
            i = nm_[len("towel"):]; T = _fv(m, d, nm_); on = float((_in_rect(T, P["table_c"], P["table_half"], yaw=P.get("table_yaw", 0.0)) & (T[:, 2] < P["table_top"] + 0.04)).mean())
            ins = float(np.all((T >= lo - 0.005) & (T <= hi + 0.005), axis=1).mean()); res.append((on, ins))
            if on < 0.85 or ins > 0.10: why.append(f"towel{i}: {on:.0%} on the table, {ins:.0%} inside the bag")
        if float(_in_rect(B, P["table_c"], P["table_half"], yaw=P.get("table_yaw", 0.0)).mean()) < 0.8: why.append("the bag left the table")
        self._robot_ok(why)
        return not why, dict(towels=[dict(on_table=_r(a, 3), in_bag=_r(b_, 3)) for a, b_ in res]), why


class TowelFolded(_Laundry):
    """deform:cloth:fold (in half across its length): the half that held the tab now lies over the other half: >= 80 % of its
    vertices outside the crease band (farther than `crease` from the fold line at the start: the band is the bend itself) are past
    the fold line (the towel's mid line, measured along its start axis) and on top (above the table by more than the cloth
    thickness); the towel stays on the table; the hand has let go of the tab."""
    effect = "deform:cloth:fold"

    def evaluate(self, m, d, trace):
        P = self.params; why = []; out = {}
        towels = P["towels"]
        if P.get("ctx") is not None:                                    # demo: the fold line is known once the stage has started
            towels = []
            for nm in P["names"]:
                f_ = P["ctx"].get(f"fold{nm[-1]}")
                if f_ is None: why.append(f"{nm}: the fold stage never started"); continue
                s0 = P.get("near_s0", {}).get(nm) if f_.get("s0") is None else f_["s0"]   # the tab half (towel coordinates at build) when not recorded
                towels.append((nm, f_["axis"], f_["mid"], (np.asarray(s0) < -P.get("crease", 0.03)).tolist()))
        for nm, ax, mid, near in towels:
            X = _fv(m, d, nm); u = np.asarray(ax, float); s = (X[:, :2] - np.asarray(mid)[:2]) @ u[:2]; nr = np.asarray(near, bool)
            over = float((s[nr] > 0).mean()); top = float(((s[nr] > 0) & (X[nr, 2] > P["table_top"] + 0.0065)).mean())
            on = float((_in_rect(X, P["table_c"], P["table_half"], yaw=P.get("table_yaw", 0.0)) & (X[:, 2] < P["table_top"] + 0.05)).mean())
            out[nm] = dict(over=_r(over, 3), on_top=_r(top, 3), on_table=_r(on, 3))
            if over < 0.8 or top < 0.8: why.append(f"{nm}: {over:.0%} of the folded half past the fold line, {top:.0%} on top (need 80 %)")
            if on < 0.95: why.append(f"{nm}: {on:.0%} on the table")
        if self._held(m, d, [f"{t[0]}_tab" for t in towels]) > 0: why.append("a hand still holds a tab at the end")
        self._robot_ok(why)
        return not why, out, why


class BagFolded(_Laundry):
    """deform:bag:fold: the empty bag lies flattened and folded on the table: its height above the table <= flat_h and its
    footprint <= frac of the flattened bag's (folded at least once), all on the table; the hands have let go."""
    effect = "deform:bag:fold"

    def evaluate(self, m, d, trace):
        P = self.params; why = []; X = _fv(m, d, "bag"); h = float(X[:, 2].max()) - P["table_top"]
        ij = np.floor(X[:, :2] / 0.01).astype(int); fp = len(set(map(tuple, ij))) * 1e-4
        on = float(_in_rect(X, P["table_c"], P["table_half"], yaw=P.get("table_yaw", 0.0)).mean())
        if h > P["flat_h"]: why.append(f"bag {h:.3f} m high (need <= {P['flat_h']})")
        if fp > P["frac"] * P["flat_area"]: why.append(f"footprint {fp:.3f} m^2 > {P['frac']} x the flattened {P['flat_area']:.3f}")
        if on < 0.95: why.append(f"bag {on:.0%} on the table")
        if self._held(m, d, tuple(P.get("handles", ("bag_handle0", "bag_handle1")))) > 0: why.append("a hand still holds the bag at the end")
        self._robot_ok(why)
        return not why, dict(height_m=_r(h, 3), footprint_m2=_r(fp, 4), on_table=_r(on, 3)), why
