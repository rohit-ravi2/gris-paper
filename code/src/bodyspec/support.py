"""Support-mode code paths. Legacy humanoids (legged + floating) take exactly the old branches; everything else is new.

  legged     floating base standing on declared feet (G1, H1, Apollo, T1; Go2 with point feet)
  fixed_base base welded to the world (Panda): no settle drop, no feet, no balance controller
  mounted    a hand on a DECLARED positioning base (H5b A1): treated as fixed for settling and support
  floating   free body with no support (not used yet)
"""
import numpy as np

DEFAULT_STABILITY = dict(up_min=0.85, com_height_min_frac=0.6)


def body_for(robot):
    """BodySpec for a robot name, or None when the robot has no body spec (legacy callers keep their old path)."""
    from . import get
    try: return get(robot)
    except KeyError: return None


def floating(body):
    """True when the base is a free joint that settles onto the ground. None (no spec) -> legacy True."""
    return True if body is None else body.floating


def needs_feet(body):
    return True if body is None else body.legged


def settles_onto_ground(body):
    return floating(body)


def keyframe_fallback(nq, body):
    """qpos used when no keyframe exists: legacy writes an identity quaternion at qpos[3] (free base); fixed bodies don't."""
    q = np.zeros(nq)
    if floating(body) and nq >= 7: q[3] = 1.0
    return q


def foot_extent(m, d, g):
    """Horizontal half-extents of a foot geom for the support polygon. Box/capsule/cylinder as robot_bound always did;
    a SPHERE (point foot, Go2 r 0.022) contacts at one point, so its extent is zero (new branch; it used to raise)."""
    import mujoco
    sz = m.geom_size[g]; Rm = d.geom_xmat[g].reshape(3, 3); t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return (abs(Rm[0, 0])*sz[0] + abs(Rm[0, 1])*sz[1] + abs(Rm[0, 2])*sz[2],
                abs(Rm[1, 0])*sz[0] + abs(Rm[1, 1])*sz[1] + abs(Rm[1, 2])*sz[2])
    if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        return abs(Rm[0, 2])*sz[1], abs(Rm[1, 2])*sz[1]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return 0.0, 0.0
    raise NotImplementedError("support extent for this geom type not implemented; geom_rbound is forbidden")


def stability_ok(body, up, z, z0, forbidden_contact):
    """Generic per-mode stability predicate for new bodies (legacy pass rules keep their own literal code):
    legged: no forbidden contact, attitude up > up_min, COM height > frac x start; fixed/mounted: no forbidden contact."""
    st = dict(DEFAULT_STABILITY, **(body.stability if body is not None else {}))
    if body is not None and body.support_mode in ("fixed_base", "mounted"): return not forbidden_contact
    return (not forbidden_contact) and up > st["up_min"] and z > st["com_height_min_frac"]*z0


def allowed_world_contact_geoms(m, body, foot_geoms):
    """Robot geoms allowed to touch the world: the feet for legged bodies, none for fixed/mounted (the base weld is not a
    contact)."""
    return set(foot_geoms) if needs_feet(body) else set()
