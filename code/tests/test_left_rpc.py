"""logs/run_left_rpc.sh (LEFT_PREREG.md) end to end in a throwaway repo with stand-ins for python, free, flock, meminfo and systemd-run:
the dry listing, the phases and what each is given, phase 2 filtered to the kinds phase 1 certified, plan files collected, refusals
(records, stale left plans, a failed pilot). Written 2026-11-23 before any run. No plant."""
import importlib.util, json, os, re, shutil, subprocess, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPT = os.path.join(HERE, "..", "logs", "run_left_rpc.sh")

PY = r'''#!/bin/bash
if [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec REAL "$@"; fi
GR="$(cd .. && pwd)/results/unified/cycle3/grasp"
case "$1" in
*certify.py)
  shift
  if [ "$CERT_DRY" = "1" ]; then for k in "$@"; do for i in $(seq 1 20); do echo "JOB $PINCH_SIDE $k"; done; done; exit 0; fi
  if [ "$CERT_PILOT" = "1" ]; then echo "PILOTRUN side=$PINCH_SIDE iso=$CERT_ISOLATE plan_iso=$CERT_PLAN_ISOLATE cap=$CERT_CAP_MIB args=$*"; echo "PILOT parent 135 child 850 total 985.0 max 1280.0"; mkdir -p "$GR"; echo "{}" > "$GR/plan_cube2_left.json"; exit ${PILOT_RC:-0}; fi
  echo "CERTRUN side=$PINCH_SIDE iso=$CERT_ISOLATE plan_iso=$CERT_PLAN_ISOLATE gate=$CERT_MEMGATE out=$CERT_OUT args=$*"
  mkdir -p "$CERT_OUT" "$GR"; for c in cube3 cube25 cube2; do echo "{}" > "$GR/plan_${c}_left.json"; done
  echo '{"cube": {"certified": true}, "cube25": {"certified": false}, "cube2": {"certified": true}, "cube35": {"certified": true}}' > "$CERT_OUT/CERTIFIED_left.json"; exit 0;;
*raised_probe.py)
  shift
  if [ "$RAISED_PROBE_DRY" = "1" ]; then for c in "$@"; do for i in $(seq 1 10); do echo "RUN $c"; done; done; exit 0; fi
  echo "RAISEDRUN side=$PINCH_SIDE decor=${PINCH_STACK_DECOR:-unset} cap=$RAISED_CAP_MIB iso=$WIDE_ISOLATE out=$RAISED_OUT args=$*"; mkdir -p "$RAISED_OUT"; echo "{}" > "$RAISED_OUT/raised_probe_left.jsonl"; exit 0;;
esac
exit 0
'''


def repo(tmp_path):
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); (R / "results/v101/grasp").mkdir(parents=True); (R / "results/v101/wide").mkdir(parents=True)
    shutil.copy(SCRIPT, R / "logs"); (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("grasp/certify.py", "grasp/raised_probe.py", "wide/ab_plan2.py", "wide/ab_combo.py"): (R / "results/v101" / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    B = tmp_path / "bin"; B.mkdir(); (B / "py").write_text(PY.replace("REAL", sys.executable))
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"), PINCH_STACK_DECOR="1", PINCH_SIDE="right")
    return R, g("rev-parse", "HEAD"), env


def sh(R, pin, env, *a, **kw):
    return subprocess.run(["bash", str(R / "logs/run_left_rpc.sh"), pin, *a], capture_output=True, text=True, env=dict(env, **kw))


def test_dry_lists_both_phases(tmp_path):
    R, pin, env = repo(tmp_path); p = sh(R, pin, env, "--dry")
    assert p.returncode == 0 and "PREFLIGHT ok (certification 140 runs, raised probe 80" in p.stdout and "DRY done" in p.stdout, p.stdout[-800:]


def test_full_run_phases_and_filter(tmp_path):
    R, pin, env = repo(tmp_path); p = sh(R, pin, env); assert p.returncode == 0, p.stdout[-1200:]
    O = R / "results/v101/grasp/left_rpc"; log = (O / "run.log").read_text()
    pil = [l for l in log.splitlines() if l.startswith("PILOTRUN")]; cert = [l for l in log.splitlines() if l.startswith("CERTRUN")]; rai = [l for l in log.splitlines() if l.startswith("RAISEDRUN")]
    assert len(pil) == 1 and "side=left iso=1 plan_iso=1 cap=1600 args=cube2" in pil[0]
    assert len(cert) == 1 and "side=left iso=1 plan_iso=1 gate=1" in cert[0] and cert[0].endswith("args=cube cube25 cube2 cube35 block32 block42 cyl25")
    assert len(rai) == 1 and "side=left decor=1 cap=1600 iso=1" in rai[0]
    assert rai[0].split("args=")[1].split() == ["cube:cube4", "cube2:cube4", "cube:cube", "cube:cube4/cube", "cube2:cube4/cube25"]     # cube25 not certified
    assert sorted(os.listdir(O / "plans")) == ["plan_cube25_left.json", "plan_cube2_left.json", "plan_cube3_left.json"]
    assert "CERTIFIED_left.json" not in os.listdir(R / "results/v101/grasp")          # the catalog's folder is not written
    p = sh(R, pin, env); assert p.returncode == 3 and "already has records" in p.stdout


def test_stale_left_plan_refused(tmp_path):
    R, pin, env = repo(tmp_path); gr = R / "results/unified/cycle3/grasp"; gr.mkdir(parents=True); (gr / "plan_cube3_left.json").write_text("{}")
    p = sh(R, pin, env, "--dry"); assert p.returncode == 3 and "plan_cube3_left.json" in p.stdout


def test_failed_pilot_stops_before_the_phases(tmp_path):
    R, pin, env = repo(tmp_path); p = sh(R, pin, env, PILOT_RC="7")
    assert p.returncode == 7 and "CERTRUN" not in (R / "results/v101/grasp/left_rpc/run.log").read_text()


def test_combos_are_the_probe_s():
    src = open(SCRIPT).read(); combos = re.search(r'COMBOS="([^"]+)"', src).group(1).split()
    spec = importlib.util.spec_from_file_location("rp_t", os.path.join(HERE, "..", "results", "v101", "grasp", "raised_probe.py"))
    sys.path.insert(0, os.path.join(HERE, "..", "src")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert combos == [f"{o}:{'/'.join(s)}" for o, s in m.COMBOS]
