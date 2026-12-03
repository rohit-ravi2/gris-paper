"""Example: certify a control trajectory that some OTHER system produced (an optimizer, a teleop log, a learned planner).

The certifier only needs the commands (T x k array, in the model's ctrl units, one row per ctrl_dt) and which actuators the
columns drive. It replays them zero-order-hold against the skill's scene, initial state and perturbations, at both timesteps,
checks the skill's physical goal and records requested vs applied torque (TG-1).

  python examples/framework/certify_external_trajectory.py OUT_DIR
Here the "external" trajectory is simply recorded from the library's own reach controller and saved as ctrl.npz; replace it
with your own file: np.savez("ctrl.npz", ctrl=U, ctrl_dt=0.002, names=np.array(["shoulder_yaw", ...]))."""
import sys, os, numpy as np
from movement_law.runner import run_episode
from movement_law.spec import load_body
from movement_law.certify import certify_trajectory

out = sys.argv[1] if len(sys.argv) > 1 else "cert_external"
os.makedirs(out, exist_ok=True)
r = run_episode("toy_arm", "reach", dt=1e-3, record_every_s=0.002)
U = r["_trace"].arrays()["ctrl"][1:]
names = [a.name for a in load_body("toy_arm").actuators()]
np.savez(os.path.join(out, "ctrl.npz"), ctrl=U, ctrl_dt=0.002, names=np.array(names))

z = np.load(os.path.join(out, "ctrl.npz"))
c = certify_trajectory("toy_arm", "reach", z["ctrl"], float(z["ctrl_dt"]), out, names=[str(n) for n in z["names"]], source="ctrl.npz",
                       seeds=(0,), perturbations=("nominal",))
print("certified:", c["certified"], c["summary"]["n_ok"], "/", c["summary"]["n_runs"], "TG-1:", c["tg1"]["verdicts"])
