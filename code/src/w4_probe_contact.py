"""W4: the nominal contact parameters of each pipeline's plant (geom and explicit-pair solref / friction), for the report."""
import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault("SPRINT_LAG", "0.010")
def rep(name, m):
    u = lambda a: sorted({tuple(np.round(r, 5)) for r in np.asarray(a).tolist()})
    print(json.dumps(dict(plant=name, ngeom=m.ngeom, npair=m.npair, geom_solref=u(m.geom_solref), pair_solref=u(m.pair_solref) if m.npair else None,
                          geom_friction=u(m.geom_friction)[:5], pair_friction=u(m.pair_friction) if m.npair else None, timestep=m.opt.timestep)), flush=True)
which = sys.argv[1]
if which == "sprint":
    from engine import sprint as SP; rep("sprint/walk G1", SP.plant("G1", 0.001)["m"])
elif which == "boxjump":
    from engine import boxjump2 as B2; S = B2.make_plant("G1", 0.20, 0.001); rep("boxjump G1", (S["m"] if isinstance(S, dict) else S.S["m"]))
elif which == "k2":
    from engine import headcarry as HC, dynpred_headcarry as D; D.register_objects(); rep("K2 G1H pot", HC.plant("pot", 44.0, 0.001)[0]["m"])
elif which == "h2":
    from engine import precision_pinch as PP; rep("H2 G1H cube3", PP.plant("cube3", 0.001)["m"])
elif which == "h3":
    from engine import peg_in_hole as PH; rep("H3 G1H c05", PH.plant("c05", 0.001, seed=0)["m"])
