"""Goal base class and the episode Context (ids resolved on the compiled model)."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


class Context:
    """Resolved ids for one compiled scene: robot geoms, support geoms, world-static geoms, objects, effector point."""
    def __init__(self, body, m, objects=(), effector=None):
        mj = _mj(); self.body = body; self.m = m
        self.robot_geoms = body.robot_geoms(m)
        self.support_geoms = body.contact_geoms(m) if body.support_mode in ("legged", "wheeled") else set()
        if body.base_type == "fixed":                          # the fixed base's own geoms may touch the floor
            from movement_law.spec.derive import body_id
            r = body_id(m, body.root_body); self.support_geoms |= {g for g in self.robot_geoms if int(m.geom_bodyid[g]) == r}
        self.support_geoms |= body.passive_contact_geoms(m)    # v1.1: casters / skids are support, not falls
        self.objects = {n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in objects}
        self.object_geoms = {n: {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b} for n, b in self.objects.items()}
        allobj = set().union(*self.object_geoms.values()) if self.object_geoms else set()
        self.world_geoms = {g for g in range(m.ngeom) if g not in self.robot_geoms and g not in allobj}
        self.root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == self.root and int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE)]
        self.base_dof = int(m.jnt_dofadr[fj[0]]) if fj else None
        self.attitude = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.attitude_body)
        self.effector = None; self.effector_geoms = set()
        if effector is not None or any(e.get("kind") not in ("foot", "thruster", "none", "weld") for e in body.end_effectors.values()):
            try:
                e = body.effector(effector); from movement_law.spec.derive import subtree, body_id
                eb = body_id(m, e["body"]); self.effector = e
                self.effector_geoms = {g for g in self.robot_geoms if int(m.geom_bodyid[g]) in subtree(m, eb)}
            except KeyError: pass

    def effector_point(self, d): return self.body.effector_point(self.m, d, self.effector["name"]) if self.effector else None

    def obj_pos(self, d, n): return np.array(d.xpos[self.objects[n]])

    def obj_vel(self, d, n):
        mj = _mj(); v = np.zeros(6); mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_BODY, self.objects[n], v, 0); return v[3:]

    def base_vel(self, d):
        """Linear velocity of a floating base (world frame); a planar base's joint rates; zeros for a fixed base."""
        if self.base_dof is not None: return np.array(d.qvel[self.base_dof:self.base_dof + 3])
        if self.body.is_planar_base():
            mj = _mj(); v = np.zeros(6); mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_BODY, self.root, v, 0); return v[3:]
        return np.zeros(3)

    def up(self, d): return float(d.xmat[self.attitude].reshape(3, 3)[2, 2])


def contacts_between(m, d, A, B):
    """Total normal force between geom sets A and B (N), and the number of contacts."""
    mj = _mj(); f = np.zeros(6); tot = 0.0; n = 0
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in A and g2 in B) or (g1 in B and g2 in A):
            mj.mj_contactForce(m, d, i, f); tot += abs(float(f[0])); n += 1
    return tot, n


def rest_geoms(m, d, ctx):
    """Robot geoms touching the world in the start state. For aerial / floating bodies these are the landing gear: allowed."""
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        for r, o in ((g1, g2), (g2, g1)):
            if r in ctx.robot_geoms and o in ctx.world_geoms: out.add(r)
    return out


def forbidden_contacts(m, d, ctx, allow=()):
    """Robot geoms touching the static world that are not support geoms (or explicitly allowed): falls, scraping, collisions.
    Aerial and unsupported floating bodies may touch the world with whatever touched it at the start (landing gear)."""
    if ctx.body.support_mode in ("aerial", "floating") and getattr(ctx, "_rest", None) is None:
        ctx._rest = rest_geoms(m, d, ctx); ctx.support_geoms = set(ctx.support_geoms) | ctx._rest
    bad = set(); allow = set(allow)
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        for r, o in ((g1, g2), (g2, g1)):
            if r in ctx.robot_geoms and o in ctx.world_geoms and r not in ctx.support_geoms and r not in allow: bad.add(r)
    return bad


class Goal:
    effect = "abstract"

    def __init__(self, **params): self.params = params; self.ctx = None

    def bind(self, ctx): self.ctx = ctx; self.reset(); return self

    def reset(self): pass

    def monitor(self, m, d): pass

    def evaluate(self, m, d, trace):
        raise NotImplementedError

    def describe(self): return dict(effect=self.effect, goal=type(self).__name__, **{k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v) for k, v in self.params.items()})
