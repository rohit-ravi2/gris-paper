"""Copy of tools/matrix1/drive.py with --cell-script (stage 2/3 tools; the frozen driver is not edited). MATRIX-1 lane driver (no mujoco import here). Runs the cells of one lane one at a time, each in a fresh process, and appends
one record per cell to <out>/records_lane<k>.jsonl. Resumable only by skipping cells that already have a record.
Exit codes: 0 done; 6 a cell process was killed by a signal (likely memory cap: STOP, diagnose); 8 lane wall budget exceeded.
usage: drive.py <cells.json> <out_dir> <lane> <n_lanes> [--seeds 0,1,2] [--heldout] [--cell-timeout 1500] [--wall 86400] [--limit N] [--dts 1e-3,5e-4] [--pin <commit>]
--pin: refuse to start unless HEAD is that commit and src/, spec/, tools/matrix1/ are clean (prereg K5)."""
import os, sys, json, time, argparse, subprocess, signal

ap = argparse.ArgumentParser()
ap.add_argument("cells"); ap.add_argument("out"); ap.add_argument("lane", type=int); ap.add_argument("n_lanes", type=int)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--heldout", action="store_true")
ap.add_argument("--cell-timeout", type=float, default=1500.0); ap.add_argument("--wall", type=float, default=86400.0)
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--no-nulls", action="store_true"); ap.add_argument("--no-repeat", action="store_true")
ap.add_argument("--dts", default=None); ap.add_argument("--pin", default=None); ap.add_argument("--cell-script", default=None)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
if a.pin:
    root = os.path.dirname(os.path.dirname(here))
    head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "src", "spec", "tools/matrix1"], capture_output=True, text=True).stdout.strip()
    if not head.startswith(a.pin) or dirty:
        print(f"KILL pin check failed: HEAD={head} pin={a.pin} dirty={dirty!r}", flush=True); sys.exit(5)
    print(f"PIN ok {head}", flush=True)
cells = json.load(open(a.cells))["cells"]
mine = [c for i, c in enumerate(cells) if i % a.n_lanes == a.lane]
if a.limit: mine = mine[:a.limit]
os.makedirs(a.out, exist_ok=True)
recf = os.path.join(a.out, f"records_lane{a.lane}.jsonl")
done = set()
if os.path.exists(recf):
    for l in open(recf):
        try: r = json.loads(l); done.add((r["body"], r["skill"]))
        except Exception: pass
t0 = time.time()
for body, skill in mine:
    if (body, skill) in done: continue
    if time.time() - t0 > a.wall:
        print("KILL wall", flush=True); sys.exit(8)
    cdir = os.path.join(a.out, "cells", body, skill)
    cmd = [sys.executable, a.cell_script or os.path.join(here, "..", "matrix1", "cell.py"), body, skill, "--out", cdir, "--seeds", a.seeds] + (["--dts", a.dts] if a.dts else []) + (["--heldout"] if a.heldout else []) + (["--no-nulls"] if a.no_nulls else []) + (["--no-repeat"] if a.no_repeat else [])
    os.makedirs(cdir, exist_ok=True)
    tc = time.time()
    with open(os.path.join(cdir, "stdout.log"), "w") as so, open(os.path.join(cdir, "stderr.log"), "w") as se:
        p = subprocess.Popen(cmd, stdout=so, stderr=se, start_new_session=True)
        timed_out = False
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid: break
            if time.time() - tc > a.cell_timeout:
                timed_out = True; os.killpg(p.pid, signal.SIGKILL); pid, status, ru = os.wait4(p.pid, 0); break
            time.sleep(0.2)
    rss_mb = round(ru.ru_maxrss / 1024.0, 1)
    rec = None
    try:
        lines = [l for l in open(os.path.join(cdir, "stdout.log")).read().splitlines() if l.startswith("{")]
        rec = json.loads(lines[-1]) if lines else None
    except Exception: rec = None
    sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else 0
    if rec is None:
        rec = dict(body=body, skill=skill, status="timeout" if timed_out else ("signal" if sig else "crash"), certified=False,
                   rc=os.WEXITSTATUS(status) if os.WIFEXITED(status) else -sig, wall_s=round(time.time() - tc, 2))
    rec["peak_rss_mb"] = rss_mb
    with open(recf, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"{time.strftime('%H:%M:%S')} {body} {skill} {rec.get('status')} cert={rec.get('certified')} ok={rec.get('n_ok')}/{rec.get('n_runs')} nonvac={rec.get('non_vacuous')} rss={rss_mb}MB wall={rec.get('wall_s')}s", flush=True)
    if sig and not timed_out:
        print(f"KILL cell killed by signal {sig} (memory cap?): STOP and diagnose", flush=True); sys.exit(6)
print("DONE lane", a.lane, flush=True)
