"""W3 cinematic: replay found N-leg gaits on FRESH plants at 1 and 0.5 ms (gates re-checked), then render the 0.5 ms trace with the
studio kit (engine/cinematic.py): one segment per speed, tracking side camera, real time then 0.25x, lower third with the measured
speed, the emerged phase pattern and the validity line.
usage (from src/): MUJOCO_GL=egl python engine/nleg_render.py <best json> [<best json> ...]   -> results/demo/cinematic/go2/"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import nleg as NL, nleg_sim as NS, cinematic as CK

OUT = os.path.join(NL.ROOT, "results", "demo", "cinematic", "go2")


def main(paths):
    os.makedirs(OUT, exist_ok=True); segs = []; meta = []
    for p in paths:
        g = json.load(open(p)); C = NS.Ctx(g["robot"]); z = np.asarray(g["best"]["z"])
        rr = {dt: NS.rollout(C, g["v"], z, dt, record=True) for dt in NL.DTS}
        for dt, r in rr.items(): np.save(os.path.join(OUT, f"go2_v{g['v']}_dt{dt*1000:g}ms_qpos.npy"), np.asarray(r["trace"]["qpos"]))
        meta.append(dict(source=p, v=g["v"], **{f"dt{dt*1000:g}ms": {k: r[k] for k in ("valid", "reasons", "v_meas", "label_measured", "phase_measured", "duty_measured", "flight_frac", "cot")} for dt, r in rr.items()}))
        segs.append((g, rr[0.0005]))
    json.dump(meta, open(os.path.join(OUT, "go2_replay.json"), "w"), indent=1, default=float)
    st = CK.Studio(NL.ROBOTS["Go2"]["mjcf"]); wr = CK.Writer(os.path.join(OUT, "go2_gaits_cinematic.mp4"))
    for g, r in segs:
        Q = np.asarray(r["trace"]["qpos"]); tt = np.asarray(r["trace"]["t"]); Tend = tt[-1]
        lab = r["label_measured"][0] if r["label_measured"] else "?"
        ph = " ".join(f"{n} {x:.2f}" for n, x in zip(["FL", "FR", "RL", "RR"], r["phase_measured"]))
        val = f"valid at 1 ms and 0.5 ms (fresh plants)" if all(m_[f"dt{d*1000:g}ms"]["valid"] for m_ in meta if m_["v"] == g["v"] for d in NL.DTS) else f"gates: {r['reasons']}"
        for speed, t0, t1 in ((1.0, 0.0, Tend), (0.25, Tend - 1.2, Tend - 0.6)):
            for t in np.arange(t0, t1, speed/CK.FPS):
                k = min(int(np.searchsorted(tt, t)), len(Q) - 1); q = Q[k]; st.set(q)
                img = st.frame(lookat=[q[0], q[1], 0.22], distance=1.35, azimuth=100, elevation=-8)
                im = CK.finish(img)
                CK.title(im, f"Unitree Go2 (unseen body)  -  commanded {g['v']:.1f} m/s, measured {r['v_meas']:.2f} m/s",
                         sub=f"searched contact schedule emerged: {lab}   (phases {ph}; duty {np.mean(r['duty_measured']):.2f}, flight {r['flight_frac']:.2f})")
                CK.badge(im, speed, t)
                CK.lower_third(im, "Go2  N-leg construction from spec", f"{r['v_meas']:.2f} m/s", val,
                               ["stock MJCF + URDF speed ratings", "10 ms actuator lag", "no gait supplied: phases searched"])
                wr.add(im)
    out, dur = wr.close(); print(out, round(dur, 1), "s")


if __name__ == "__main__":
    main(sys.argv[1:])
