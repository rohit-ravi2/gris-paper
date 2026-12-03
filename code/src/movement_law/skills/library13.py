"""Form wrapper: mobile_manip cells of arm skills on a holonomic (planar-joint) mobile manipulator. The arm skill's builder runs
unchanged; its effector chain includes the planar base joints, so its top-down IK places base and arm together (whole-body), and
the same goal judges the same effect. Like library9/10 wrappers these are cells (form variants), not new behaviours."""
import dataclasses
from .base import register, get

WRAPPED = ("open_door", "sweep")
MM_REQ = frozenset({"arm", "mobile_base", "planar_base"})


def mobile(name):
    sk = get(name); req = (set(sk.requires) - {"stable_base"}) | MM_REQ
    return dataclasses.replace(sk, name=f"mm_{name}", requires=frozenset(req),
                               description=sk.description + " (on a holonomic mobile manipulator: whole-body IK moves base and arm together)")


for _n in WRAPPED:
    try: register(mobile(_n))
    except KeyError: pass
