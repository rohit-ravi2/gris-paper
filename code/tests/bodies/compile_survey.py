"""Compile survey: every top-level MJCF in every vendored Menagerie folder, compiled on the repo's MuJoCo (3.2.7).

Records per file: ok / error text, nq nv nu nbody, free joint present, actuator transmission + gain/bias classes, and
whether the model declares force limits. No stepping, no edits to the models. Output JSON to argv[1].
Run capped:  tests/bodies/run_capped.sh 3G "compile only, <1.5 GB" <log> -- .venv/bin/python tests/bodies/compile_survey.py out.json
"""
import os, sys, json, glob, gc, time
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
MEN = os.path.join(REPO, "models", "menagerie")


def classify(m):
    tr = {}
    for a in range(m.nu):
        t = mujoco.mjtTrn(int(m.actuator_trntype[a])).name.replace("mjTRN_", "").lower()
        g = mujoco.mjtGain(int(m.actuator_gaintype[a])).name.replace("mjGAIN_", "").lower()
        b = mujoco.mjtBias(int(m.actuator_biastype[a])).name.replace("mjBIAS_", "").lower()
        k = f"{t}/{g}/{b}"; tr[k] = tr.get(k, 0) + 1
    return tr


def main(out):
    res = dict(mujoco=mujoco.__version__, files={})
    for d in sorted(os.listdir(MEN)):
        p = os.path.join(MEN, d)
        if not os.path.isdir(p) or d in ("assets", "python", "test") or d.startswith("."): continue
        for x in sorted(glob.glob(os.path.join(p, "*.xml"))):
            rel = os.path.relpath(x, MEN); t0 = time.time()
            try:
                m = mujoco.MjModel.from_xml_path(x)
                free = any(int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in range(m.njnt))
                res["files"][rel] = dict(ok=True, nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, ntendon=m.ntendon, nkey=m.nkey,
                                         free=free, act=classify(m), forcelimited=int(sum(m.actuator_forcelimited)),
                                         jnt_actfrclimited=int(sum(m.jnt_actfrclimited)), mass=float(sum(m.body_mass)),
                                         s=round(time.time() - t0, 2))
                del m
            except Exception as e:
                res["files"][rel] = dict(ok=False, error=str(e).splitlines()[0][:300] if str(e) else repr(e))
            gc.collect()
    json.dump(res, open(out, "w"), indent=1)
    ok = sum(v["ok"] for v in res["files"].values()); print(f"{ok}/{len(res['files'])} compiled on mujoco {mujoco.__version__}")


if __name__ == "__main__":
    main(sys.argv[1])
