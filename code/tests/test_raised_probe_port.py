"""The raised-pick probe's portable mode (results/v101/grasp/raised_probe.py; logs/run_raised_rpc.sh): output folder, refusal of an
output with records, the one-run sizing pilot and its exit codes, the platform gate, the dry listing (80 runs). Stubbed place: no plant."""
import importlib.util, json, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "results", "v101", "grasp")


@pytest.fixture
def RP(monkeypatch):
    monkeypatch.chdir(os.path.join(HERE, "..", "src"))
    spec = importlib.util.spec_from_file_location("raised_probe_t", os.path.join(G, "raised_probe.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m, "gate_fn", lambda: (lambda: None)); monkeypatch.setattr(m, "_drop_plant_cache", lambda: None)
    monkeypatch.setattr(m.OP, "load_plan", lambda name: {}); monkeypatch.setattr(m.shutil, "copy", lambda *a: None)
    return m


def fake_place(child):
    def place(name, plan, dt, seed, pert, record, side="right", cls=None):
        return dict(ok=True, reasons=[], world={"extra_0": dict(pos=[0.0, 0.0, 0.0], up=1.0)}, place=dict(err_xy=0.005, res_xy=[0, 0.005]), child_peak_mib=child)
    return place


def test_dry_lists_80_runs(RP, monkeypatch, capsys):
    monkeypatch.setenv("RAISED_PROBE_DRY", "1"); monkeypatch.setattr(sys, "argv", ["x"]); RP.main()
    assert capsys.readouterr().out.count("\nRUN ") + 0 >= 79 and len(RP.runs()) == 80


@pytest.mark.parametrize("child, code", [(700.0, 0), (950.0, 7)])
def test_pilot_one_run_and_exit_code(RP, monkeypatch, tmp_path, child, code):
    monkeypatch.setattr(RP.WI, "place", fake_place(child)); monkeypatch.setenv("RAISED_PILOT", "1"); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x"])
    import types, resource         # the parent's peak is this test process's: pinned at 140 MiB, so tests run before it (scene builds) do not move it
    monkeypatch.setattr(resource, "getrusage", lambda *_: types.SimpleNamespace(ru_maxrss=140*(2**20 if sys.platform == "darwin" else 1024)))
    with pytest.raises(SystemExit) as e: RP.main()
    rows = [json.loads(l) for l in open(tmp_path / "pilot.jsonl")]
    assert e.value.code == code and len(rows) == 1 and not (tmp_path / "raised_probe.jsonl").exists() and not (tmp_path / "raised_cert.json").exists()


def test_full_run_writes_records_and_cert_in_the_folder(RP, monkeypatch, tmp_path):
    monkeypatch.setattr(RP.WI, "place", fake_place(700.0)); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x", "cube:cube4"])
    monkeypatch.setattr(RP, "column_ok", lambda world, sups, pert: (True, [0.0]))
    RP.main(); rows = [json.loads(l) for l in open(tmp_path / "raised_probe.jsonl")]; cert = json.load(open(tmp_path / "raised_cert.json"))
    assert len(rows) == 10 and cert["combos"]["cube:cube4"]["certified"]
    with pytest.raises(SystemExit) as e: RP.main()          # the folder already has records: no second run
    assert e.value.code == 3


def test_gate_by_platform(RP, monkeypatch):
    spec = importlib.util.spec_from_file_location("raised_probe_t2", os.path.join(G, "raised_probe.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m.sys, "platform", "linux"); assert m.gate_fn().__module__ == "ab_combo"
    monkeypatch.setattr(m.sys, "platform", "darwin"); assert m.gate_fn().__module__ == "ab_plan2"


def test_pilot_child_zero_stops(RP, monkeypatch, tmp_path):
    monkeypatch.setattr(RP.WI, "place", fake_place(None)); monkeypatch.setenv("RAISED_PILOT", "1"); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit) as e: RP.main()
    assert e.value.code == 10


def test_pilot_exception_stops(RP, monkeypatch, tmp_path):
    monkeypatch.setattr(RP.WI, "place", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("child died"))); monkeypatch.setenv("RAISED_PILOT", "1")
    monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit) as e: RP.main()
    assert e.value.code == 10


def test_every_run_errors_exits_nonzero(RP, monkeypatch, tmp_path):
    monkeypatch.setattr(RP.WI, "place", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("child died"))); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x", "cube:cube4"])
    with pytest.raises(SystemExit) as e: RP.main()
    assert e.value.code == 11 and (tmp_path / "raised_cert.json").exists()


# ---------------------------------------------------------------- 2026-11-23: cube25 level 3 rerun with PINCH_STACK_DECOR (RAISED_DECOR_PREREG.md)
@pytest.mark.parametrize("cap, child, code", [(None, 850.0, 7), ("1400", 850.0, 0), ("1400", 1000.0, 7)])
def test_pilot_gate_follows_raised_cap(RP, monkeypatch, tmp_path, cap, child, code):
    """RAISED_CAP_MIB sizes the pilot gate (80% of the cap); unset: 1200 -> 960 MiB, as before."""
    import types, resource
    if cap: monkeypatch.setenv("RAISED_CAP_MIB", cap)
    else: monkeypatch.delenv("RAISED_CAP_MIB", raising=False)
    spec = importlib.util.spec_from_file_location("raised_probe_cap", os.path.join(G, "raised_probe.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for k, v in vars(RP).items():
        if k in ("gate_fn", "_drop_plant_cache"): setattr(m, k, v)
    assert m.PILOT_MAX == pytest.approx(0.8*float(cap or 1200))
    monkeypatch.setattr(m.OP, "load_plan", lambda name: {}); monkeypatch.setattr(m.shutil, "copy", lambda *a: None)
    monkeypatch.setattr(m.WI, "place", fake_place(child)); monkeypatch.setenv("RAISED_PILOT", "1"); monkeypatch.setenv("RAISED_OUT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["x", "cube25:cube/cube25"])
    monkeypatch.setattr(resource, "getrusage", lambda *_: types.SimpleNamespace(ru_maxrss=140*(2**20 if sys.platform == "darwin" else 1024)))
    with pytest.raises(SystemExit) as e: m.main()
    assert e.value.code == code


def test_rows_record_the_stack_flag(RP, monkeypatch, tmp_path):
    monkeypatch.setattr(RP.WI, "place", fake_place(700.0)); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x", "cube25:cube/cube25"])
    monkeypatch.setenv("PINCH_STACK_DECOR", "1"); RP.main()
    rows = [json.loads(l) for l in open(tmp_path / "raised_probe.jsonl")]
    assert len(rows) == 10 and all(r["stack_decor"] == "1" for r in rows)


def test_run_raised_decor_rpc_dry_and_arms(tmp_path):
    """The run script end to end in a throwaway repo (stand-ins for python, free, flock, meminfo, systemd-run): --dry stops after the
    preflight; a full run: pilot with the flag, then the decor arm with PINCH_STACK_DECOR=1 and the control arm without it, cap 1400."""
    import shutil, subprocess
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); Gd = R / "results/v101/grasp"; Gd.mkdir(parents=True); (R / "results/v101/wide").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_raised_decor_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n"); (Gd / "raised_probe.py").write_text("# stand-in\n")
    for f in ("ab_plan2.py", "ab_combo.py"): (R / "results/v101/wide" / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'if [ "$RAISED_PROBE_DRY" = "1" ]; then for i in 1 2 3 4 5 6 7 8 9 10; do echo "RUN cube25 cube/cube25"; done; exit 0; fi\n'
                          'echo "ARM out=$RAISED_OUT decor=${PINCH_STACK_DECOR:-off} cap=$RAISED_CAP_MIB pilot=${RAISED_PILOT:-0} args=$*"\n'
                          'if [ "$RAISED_PILOT" = "1" ]; then echo "PILOT parent 140 child 790 total 930 max 1120.0"; fi\n'
                          'mkdir -p "$RAISED_OUT"; echo "{}" > "$RAISED_OUT/raised_probe.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"))
    env.pop("PINCH_STACK_DECOR", None)
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor_rpc.sh"), pin, "--dry"], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and "PREFLIGHT ok (10 runs)" in p.stdout and "DRY done" in p.stdout, p.stdout[-800:]
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor_rpc.sh"), pin], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout[-800:]
    arms = [l for l in open(Gd / "raised_decor_rpc" / "run.log") if l.startswith("ARM")]
    assert len(arms) == 3 and "pilot=1" in arms[0] and "decor=1" in arms[0]
    assert "/decor " in arms[1] and "decor=1" in arms[1] and "/control " in arms[2] and "decor=off" in arms[2]
    assert all("cap=1400" in a and "cube25:cube/cube25" in a for a in arms)
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor_rpc.sh"), pin], capture_output=True, text=True, env=env)
    assert p.returncode == 3 and "already has records" in p.stdout


def test_run_raised_decor7_rpc_dry_and_one_flagged_arm(tmp_path):
    """RAISED_DECOR7_PREREG.md: --dry stops after a 70-run preflight; a full run is the flag-on pilot then ONE flag-on arm over the 7
    other combinations at cap 1400; a second launch refuses (records exist)."""
    import shutil, subprocess
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); Gd = R / "results/v101/grasp"; Gd.mkdir(parents=True); (R / "results/v101/wide").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_raised_decor7_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n"); (Gd / "raised_probe.py").write_text("# stand-in\n")
    for f in ("ab_plan2.py", "ab_combo.py"): (R / "results/v101/wide" / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'if [ "$RAISED_PROBE_DRY" = "1" ]; then n=$(( ($# - 1) * 10 )); for i in $(seq 1 $n); do echo "RUN x"; done; exit 0; fi\n'
                          'echo "ARM out=$RAISED_OUT decor=${PINCH_STACK_DECOR:-off} cap=$RAISED_CAP_MIB pilot=${RAISED_PILOT:-0} args=$*"\n'
                          'if [ "$RAISED_PILOT" = "1" ]; then echo "PILOT parent 140 child 790 total 930 max 1120.0"; fi\n'
                          'mkdir -p "$RAISED_OUT"; echo "{}" > "$RAISED_OUT/raised_probe.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo")); env.pop("PINCH_STACK_DECOR", None)
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor7_rpc.sh"), pin, "--dry"], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and "PREFLIGHT ok (70 runs)" in p.stdout and "DRY done" in p.stdout, p.stdout[-800:]
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor7_rpc.sh"), pin], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout[-800:]
    arms = [l for l in open(Gd / "raised_decor7_rpc" / "run.log") if l.startswith("ARM")]
    assert len(arms) == 2 and "pilot=1" in arms[0] and "/decor " in arms[1] and all("decor=1" in a and "cap=1400" in a for a in arms)
    assert "raised_probe.py cube:cube4 cube25:cube4 cube2:cube4 cube:cube cube25:cube25 cube:cube4/cube cube2:cube4/cube25" in arms[1] and "cube25:cube/cube25" not in arms[1]
    p = subprocess.run(["bash", str(R / "logs/run_raised_decor7_rpc.sh"), pin], capture_output=True, text=True, env=env)
    assert p.returncode == 3 and "already has records" in p.stdout


# ---------------------------------------------------------------- 2026-11-23: the LEFT hand (PINCH_SIDE=left; LEFT_PREREG.md)
@pytest.fixture
def left(RP, monkeypatch, tmp_path):
    """The probe as a PINCH_SIDE=left process would see it: side, y mirror and the mirrored nominal spot; plans in a temporary folder."""
    monkeypatch.setattr(RP.PP, "SIDE", "left"); monkeypatch.setattr(RP.PP, "MIRROR", -1.0); monkeypatch.setattr(RP.PP, "OBJ_XY", (0.30, 0.24))
    g = tmp_path / "grasp"; g.mkdir(); monkeypatch.setattr(RP.OP, "OUT", str(g)); monkeypatch.setattr(RP.shutil, "copy", lambda *a: None)
    for c in ("cube3", "cube25", "cube2"): (g / f"plan_{c}_left.json").write_text("{}")
    return g


def fake_left_place(calls):
    def place(name, plan, dt, seed, pert, record, side="right", cls=None):
        calls.append(dict(name=name, plan=plan, pert=pert, place=os.environ.get("PLACE"), side=side, cls=cls))
        ex = {f"extra_{j}": dict(pos=[0.30 + pert["dx"], 0.24 + pert["dy"], 0.0], up=1.0) for j in range(2)}
        return dict(ok=True, reasons=[], world=ex, place=dict(err_xy=0.005, res_xy=[0, -0.005]), child_peak_mib=700.0)
    return place


def test_left_runs_are_mirrored_and_load_the_left_plan_in_the_child(RP, left, monkeypatch, tmp_path):
    calls = []; monkeypatch.setattr(RP.WI, "place", fake_left_place(calls)); out = tmp_path / "out"
    monkeypatch.setenv("RAISED_OUT", str(out)); monkeypatch.setattr(sys, "argv", ["x", "cube25:cube/cube25"]); RP.main()
    assert len(calls) == 10 and all(c["side"] == "left" and c["plan"] is None and c["cls"] == "cube25" for c in calls)
    assert all(c["place"] == f"0.0,{-RP.D:.4f}" for c in calls)
    assert sorted({c["pert"]["dy"] for c in calls}) == sorted({-p["dy"] for p in RP.PERTS}) and all(c["pert"]["dx"] in (0.0, 0.015, -0.015) for c in calls)
    rows = [json.loads(l) for l in open(out / "raised_probe_left.jsonl")]
    assert len(rows) == 10 and all(r["side"] == "left" and r["column_ok"] for r in rows)
    assert sorted({r["pert"]["dy"] for r in rows}) == sorted({p["dy"] for p in RP.PERTS})          # recorded in the right-hand convention
    c = json.load(open(out / "raised_cert_left.json")); assert c["combos"]["cube25:cube/cube25"]["certified"]
    assert not (out / "raised_probe.jsonl").exists() and not (out / "raised_cert.json").exists()


def test_left_refuses_a_missing_left_plan(RP, left, monkeypatch, tmp_path):
    (left / "plan_cube2_left.json").unlink(); calls = []; monkeypatch.setattr(RP.WI, "place", fake_left_place(calls))
    monkeypatch.setenv("RAISED_OUT", str(tmp_path / "out")); monkeypatch.setattr(sys, "argv", ["x", "cube2:cube4", "cube:cube4"])
    with pytest.raises(SystemExit) as e: RP.main()
    assert e.value.code == 3 and calls == []


def test_right_runs_unchanged(RP, monkeypatch, tmp_path):
    calls = []
    def place(name, plan, dt, seed, pert, record, side="right", cls=None):
        calls.append((side, pert["dy"], os.environ.get("PLACE"))); return fake_place(700.0)(name, plan, dt, seed, pert, record, side, cls)
    monkeypatch.setattr(RP.WI, "place", place); monkeypatch.setenv("RAISED_OUT", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["x", "cube:cube4"]); RP.main()
    assert {c[0] for c in calls} == {"right"} and sorted({c[1] for c in calls}) == sorted({p["dy"] for p in RP.PERTS}) and {c[2] for c in calls} == {f"0.0,{RP.D:.4f}"}
    rows = [json.loads(l) for l in open(tmp_path / "raised_probe.jsonl")]; assert all("side" not in r for r in rows)
