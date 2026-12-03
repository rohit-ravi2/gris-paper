"""COMBO A/B runner (results/v101/wide/ab_combo.py) and judge.judge_combo (BARS['combo']): arms, preflight, the run loop with its kills
(stubbed executor), the Linux memory gate's parsing, and the bar on synthetic rows. No plant."""
import importlib.util, json, os, sys
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


def _load(name, f):
    sys.path.insert(0, WIDE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(WIDE, f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def C(): return _load("ab_combo_t", "ab_combo.py")


@pytest.fixture(scope="module")
def J(): return _load("judge_combo_t", "judge.py")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("WIDE_PLAN", "PLACE_AIM", "WIDE_SQUARE_UP", "WIDE_RELAY_LOOSE", "WIDE_STACK_CHECK"): monkeypatch.delenv(k, raising=False)
    for k in ("CHAIN_SEARCH", "LANDING_CLEAR", "RECOVER", "STACK_CHECK", "RELAY_LOOSE"): monkeypatch.setattr(TW, k, False)
    yield


def test_set_arm(C):
    C.set_arm("combo"); assert TW.CHAIN_SEARCH and TW.LANDING_CLEAR and TW.RECOVER and all(os.environ[k] == "1" for k in C.FLAGS)
    C.set_arm("default"); assert not (TW.CHAIN_SEARCH or TW.LANDING_CLEAR or TW.RECOVER) and all(os.environ[k] == "0" for k in C.FLAGS)


def test_preflight_stage1_ok(C):
    bad, info = C.preflight(97)
    assert bad == [] and len(info) == 24 and sum(not v["default"]["plannable"] for v in info.values()) == 2 and all(v["combo"]["plannable"] for v in info.values())
    assert not TW.CHAIN_SEARCH          # left on the default arm


@pytest.mark.parametrize("seed, frag", [(150, "not a dev seed"), (92, "not a stage")])
def test_preflight_refuses(C, seed, frag, monkeypatch):
    monkeypatch.setattr(C, "tasks", lambda s: [])
    bad, _ = C.preflight(seed); assert any(frag in b for b in bad)


def test_preflight_refuses_other_flags(C, monkeypatch):
    monkeypatch.setattr(C, "tasks", lambda s: []); monkeypatch.setenv("WIDE_RELAY_LOOSE", "1")
    bad, _ = C.preflight(97); assert any("WIDE_RELAY_LOOSE" in b for b in bad)


def test_linux_mem_parsing(C, monkeypatch, tmp_path):
    p = tmp_path / "meminfo"; p.write_text("MemTotal: 65000000 kB\nMemAvailable: 8388608 kB\nSwapTotal: 8388608 kB\nSwapFree: 7340032 kB\n")
    real = open
    monkeypatch.setattr(C.sys, "platform", "linux"); monkeypatch.setattr("builtins.open", lambda f, *a, **k: real(p) if f == "/proc/meminfo" else real(f, *a, **k))
    ok, used, det = C.mem(); assert ok and used == pytest.approx(1024.0) and "8.0 GB" in det


def stub(C, monkeypatch, outcome, child=700.0):
    """Replace physics: run_wide(spec, dt, ...) returns outcome(task, arm); plan_info is stubbed too."""
    monkeypatch.setattr(C, "preflight", lambda s: ([], {f"t{i}": dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False) for i in range(4)}))
    monkeypatch.setattr(C, "tasks", lambda s: [dict(name=f"t{i}", shape="x") for i in range(4)])
    monkeypatch.setattr(C, "wait_mem", lambda: C._SWAP0.append(0.0) if not C._SWAP0 else None); monkeypatch.setattr(C, "mem", lambda: (True, 0.0, ""))
    monkeypatch.setattr(C, "_drop_plant_cache", lambda: None)
    real = TW.run_wide
    def fake(spec, dt=1e-3, seed=0, verbose=True, plan_only=False, **k):
        if plan_only: return real(spec, plan_only=True, verbose=False)
        ok = outcome(spec["name"], "combo" if TW.RECOVER else "default")
        return dict(ok=ok, steps=[dict(step=1, pred=["on", "a", "b"], ok=ok, reasons=[] if ok else ["tipped"], child_peak_mib=child)], plan=[])
    monkeypatch.setattr(C.TW, "run_wide", fake)


def test_run_loop_rows(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: a == "combo" or t == "t0"); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)])
    C.main(); rows = [json.loads(l) for l in open(tmp_path / "combo_s97.jsonl")]
    assert [r["task"] for r in rows] == ["t0", "t1", "t2", "t3"] and all(set(r["runs"]) == {"default", "combo"} for r in rows)
    assert [r["runs"]["default"]["ok"] for r in rows] == [True, False, False, False] and all(r["runs"]["combo"]["ok"] for r in rows)


def test_run_loop_kills_at_three_losses(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: a == "default"); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)])
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 3 and len(open(tmp_path / "combo_s97.jsonl").readlines()) == 3


def row(task, seed, d, c, plannable=True, changed=False, recover=()):
    return dict(combo_run=True, task=task, seed=seed, plan=dict(default=dict(plannable=plannable), combo=dict(plannable=True), changed=changed),
                runs=dict(default=dict(ok=d, fail=None), combo=dict(ok=c, fail=None if c else dict(step=2), recover=[dict(kind=k) for k in recover], landing_fallback=0)))


def test_judge_combo_bar(J):
    rows = [row(f"wide97_{k}", 97, False, True, plannable=k > 0, recover=("retry",) if k == 1 else ()) for k in range(4)] + \
           [row(f"wide97_{k}", 97, True, True) for k in range(4, 12)] + [row(f"wide3_97_{k}", 97, k < 6, k < 6) for k in range(12)]
    v = J.judge_combo(rows)
    assert v["pairs"] == 24 and v["pooled"] == dict(default=14, combo=18) and len(v["gains"]) == 4 and v["losses"] == []
    assert v["gain_mechanism"]["wide97_0"] == "default_unplannable" and v["gain_mechanism"]["wide97_1"] == "recovered" and v["gain_mechanism"]["wide97_2"] == "none"
    assert v["adopt_combo_candidate"] and v["stage2_allowed"] and not v["killed"] and v["recover_events"] == {"retry": 1}


def test_judge_combo_losses(J):
    rows = [row(f"wide97_{k}", 97, True, False) for k in range(3)] + [row(f"wide97_{k}", 97, False, True) for k in range(3, 12)] + \
           [row(f"wide3_97_{k}", 97, False, False) for k in range(12)]
    v = J.judge_combo(rows)
    assert len(v["losses"]) == 3 and v["killed"] and not v["stage2_allowed"] and not v["adopt_combo_candidate"]
    assert J.judge_combo(rows[:10])["stage2_allowed"] is False        # stage 1 incomplete


def test_pilot_runs_one_default_run_and_sizes_it(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setenv("COMBO_PILOT", "1")
    monkeypatch.setattr(C, "peak", lambda: 133.0)
    with pytest.raises(SystemExit) as e: C.main()
    rows = [json.loads(l) for l in open(tmp_path / "pilot.jsonl")]
    assert e.value.code == 0 and len(rows) == 1 and list(rows[0]["runs"]) == ["default"] and not (tmp_path / "combo_s97.jsonl").exists()
    monkeypatch.setattr(C, "peak", lambda: C.PILOT_MAX + 1.0); (tmp_path / "pilot.jsonl").unlink()
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 7


# ---------------------------------------------------------------- harness exits and the ops gate (2026-11-22, Rohit)
def test_pilot_child_zero_stops(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True, child=None); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setenv("COMBO_PILOT", "1")
    monkeypatch.setattr(C, "peak", lambda: 133.0)            # the stub's steps record no child_peak_mib: child 0
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 10


def test_pilot_exception_stops(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setenv("COMBO_PILOT", "1")
    real = C.TW.run_wide
    monkeypatch.setattr(C.TW, "run_wide", lambda spec, dt=1e-3, plan_only=False, **k: real(spec, plan_only=True, verbose=False) if plan_only else (_ for _ in ()).throw(RuntimeError("child died")))
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 10


def test_stage_where_every_run_errors_exits_nonzero(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)])
    real = C.TW.run_wide
    monkeypatch.setattr(C.TW, "run_wide", lambda spec, dt=1e-3, plan_only=False, **k: real(spec, plan_only=True, verbose=False) if plan_only else (_ for _ in ()).throw(RuntimeError("child died")))
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 11 and len(open(tmp_path / "combo_s97.jsonl").readlines()) == 2      # stopped after the first two tasks


def test_resume_keeps_finished_pairs_and_counts_their_losses(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: a == "default" and t in ("t0", "t1")); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)])
    p = tmp_path / "combo_s97.jsonl"
    p.write_text("".join(json.dumps(dict(combo_run=True, task=f"t{i}", runs=dict(default=dict(ok=True, wall_s=10.0), combo=dict(ok=False, wall_s=10.0)))) + "\n" for i in range(2)))
    with pytest.raises(SystemExit) as e: C.main()              # no resume: refused
    assert e.value.code == 3
    monkeypatch.setenv("COMBO_RESUME", "1"); C.main()             # 2 losses kept; t2, t3 pass under combo: no third loss
    rows = [json.loads(l) for l in open(p)]
    assert [r["task"] for r in rows] == ["t0", "t1", "t2", "t3"]


def test_resume_third_loss_still_kills(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: a == "default"); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setenv("COMBO_RESUME", "1")
    (tmp_path / "combo_s97.jsonl").write_text("".join(json.dumps(dict(combo_run=True, task=f"t{i}", runs=dict(default=dict(ok=True, wall_s=1.0), combo=dict(ok=False, wall_s=1.0)))) + "\n" for i in range(2)))
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 3 and len(open(tmp_path / "combo_s97.jsonl").readlines()) == 3


def fake_cgroup(tmp_path, swap_max="0", swap_cur=0, oom=0):
    d = tmp_path / "cg" / "user.slice" / "run-1.scope"; d.mkdir(parents=True, exist_ok=True)
    (d / "memory.swap.max").write_text(swap_max + "\n"); (d / "memory.swap.current").write_text(f"{swap_cur}\n")
    (d / "memory.events").write_text(f"low 0\nhigh 0\nmax 3\noom 0\noom_kill {oom}\n")
    pc = tmp_path / "proc_cgroup"; pc.write_text("0::/user.slice/run-1.scope\n"); return d, pc


def linux(C, monkeypatch, tmp_path, avail_kb=8388608, swap_used_kb=4 * 2**20):
    mi = tmp_path / "meminfo"; mi.write_text(f"MemAvailable: {avail_kb} kB\nSwapTotal: {8 * 2**20} kB\nSwapFree: {8 * 2**20 - swap_used_kb} kB\n")
    real = open
    monkeypatch.setattr(C.sys, "platform", "linux"); monkeypatch.setattr("builtins.open", lambda f, *a, **k: real(mi) if f == "/proc/meminfo" else real(f, *a, **k))


def test_scope_gate_reads_the_scope_not_system_swap(C, monkeypatch, tmp_path):
    d, pc = fake_cgroup(tmp_path); linux(C, monkeypatch, tmp_path)
    monkeypatch.setattr(C, "CGROUP_ROOT", str(tmp_path / "cg")); monkeypatch.setattr(C, "PROC_CGROUP", str(pc)); C._OOM0.clear()
    ok, used, det = C.mem(); assert ok and used == 0.0 and "scope swap 0 MB" in det and "system swap 4096 MB (not gated)" in det
    (d / "memory.events").write_text("oom_kill 1\n"); assert C.oom_kills() == 1


def test_no_scope_falls_back_to_system_swap(C, monkeypatch, tmp_path):
    d, pc = fake_cgroup(tmp_path, swap_max="max"); linux(C, monkeypatch, tmp_path)
    monkeypatch.setattr(C, "CGROUP_ROOT", str(tmp_path / "cg")); monkeypatch.setattr(C, "PROC_CGROUP", str(pc))
    ok, used, det = C.mem(); assert C.scope() is None and used == pytest.approx(4096.0) and C.oom_kills() == 0


def test_run_combo_rpc_stops_on_pilot_exit_10_and_refuses_resume_without_exit_6(tmp_path):
    """End to end on the shell script, in a throwaway repo with stand-ins for python, free, flock and meminfo."""
    import shutil, subprocess
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); (R / "results/v101/wide").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_combo_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n"); (R / "results/v101/wide/ab_combo.py").write_text("# stand-in\n"); (R / "results/v101/wide/judge.py").write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'if [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; exit 0; fi\n'
                          'if [ "$COMBO_PILOT" = "1" ]; then echo "PILOT parent 133 child 0.0 total 133 max 960"; echo "PILOT fail: no step child recorded (child 0)"; exit 10; fi\nexit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"))
    p = subprocess.run(["bash", str(R / "logs/run_combo_rpc.sh"), "1", pin], capture_output=True, text=True, env=env)
    assert p.returncode == 10 and "STOP" in p.stdout and "pilot rc 10" in p.stdout
    p = subprocess.run(["bash", str(R / "logs/run_combo_rpc.sh"), "1", pin, "--resume"], capture_output=True, text=True, env=env)
    assert p.returncode == 3 and "--resume needs" in p.stdout


# ---------------------------------------------------------------- 2026-11-23: COMBO s97 cap kill (in-process grasp planning in the parent)
def test_preflight_refuses_a_missing_grasp_plan(C, monkeypatch, tmp_path):
    from engine import object_path as OP
    monkeypatch.setattr(OP, "OUT", str(tmp_path))          # no plan files at all
    bad, _ = C.preflight(97); assert any("grasp plan" in b and "missing" in b for b in bad)


def test_all_stage_plans_exist_in_the_repo(C):
    """Every class the stages draw has its certified plan file committed (a fresh worktree at the pin must not plan in-process)."""
    import subprocess
    from engine import object_path as OP, task_ir as TI
    for s in (97, 98):
        for t in C.tasks(s):
            for o in t["scene"]["objects"]:
                cls = TI.PINCH_CLASS.get(o["kind"])
                if cls:
                    p = os.path.join(OP.OUT, f"plan_{cls}.json"); assert os.path.exists(p), p
                    assert subprocess.run(["git", "ls-files", "--error-unmatch", p], capture_output=True, cwd=os.path.dirname(p)).returncode == 0, f"{p} not committed"


def test_parent_growth_stops_the_stage(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setattr(C, "peak", lambda: 530.5)
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 12 and len(open(tmp_path / "combo_s97.jsonl").readlines()) == 1


def test_pilot_gate_follows_the_cap(C, monkeypatch):
    assert C.PILOT_MAX == pytest.approx(0.8*C.CAP_MIB)
    spec = importlib.util.spec_from_file_location("ab_combo_cap", os.path.join(WIDE, "ab_combo.py")); m = importlib.util.module_from_spec(spec)
    monkeypatch.setenv("COMBO_CAP_MIB", "1600"); spec.loader.exec_module(m); assert m.PILOT_MAX == pytest.approx(1280.0)


def test_resume_moves_partial_run_files_aside(C, monkeypatch, tmp_path):
    stub(C, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "97", str(tmp_path)]); monkeypatch.setenv("COMBO_RESUME", "1")
    (tmp_path / "combo_s97.jsonl").write_text(json.dumps(dict(combo_run=True, task="t0", runs=dict(default=dict(ok=True, wall_s=1.0), combo=dict(ok=True, wall_s=1.0)))) + "\n")
    (tmp_path / "t1_default.json").write_text('{"partial": true}')
    C.main()
    att = [d for d in tmp_path.iterdir() if d.name.startswith("_attic_resume_")]
    assert len(att) == 1 and json.load(open(att[0] / "t1_default.json")) == {"partial": True}


def test_run_combo_rpc_resume_after_capkill_needs_the_acknowledgement(tmp_path):
    import shutil, subprocess
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_combo_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n"); (W / "ab_combo.py").write_text("# stand-in\n"); (W / "judge.py").write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    out = W / "ab_combo_rpc" / "s97"; out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(dict(phases=[dict(phase="pilot", rc=0), dict(phase="stage", rc=143)])))
    (out / "combo_s97.jsonl").write_text('{"task": "wide97_0"}\n')
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\nif [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; fi\necho "cap $COMBO_CAP_MIB resume $COMBO_RESUME"\nexit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"))
    p = subprocess.run(["bash", str(R / "logs/run_combo_rpc.sh"), "1", pin, "--resume"], capture_output=True, text=True, env=env)
    assert p.returncode == 3 and "RESUME_AFTER_CAPKILL=1" in p.stdout
    p = subprocess.run(["bash", str(R / "logs/run_combo_rpc.sh"), "1", pin, "--resume"], capture_output=True, text=True, env=dict(env, RESUME_AFTER_CAPKILL="1"))
    assert p.returncode == 0, p.stdout[-600:]
    assert "cap 1600 resume 1" in open(out / "run.log").read()



# ---------------------------------------------------------------- 2026-11-23: left-hand plans (REL s97 exit 5)
def test_preflight_refuses_a_missing_left_plan(C, monkeypatch, tmp_path):
    """A task with a left-hand step needs plan_<cls>_left.json before the stage (a step child would derive it: REL s97 exit 5)."""
    from engine import object_path as OP, task_rearrange  # noqa: F401
    spec = TW.GENERATORS["wide4"](5, 92)                  # sussman: left-hand cube25 steps
    monkeypatch.setattr(C, "tasks", lambda s: [spec]); monkeypatch.setattr(C, "STAGES", {1: 97}); monkeypatch.setattr(OP, "OUT", str(tmp_path))
    for c in ("cube3", "cube25", "cube2"): (tmp_path / f"plan_{c}.json").write_text("{}")
    bad, info = C.preflight(97)
    assert info[spec["name"]]["left_classes"] == ["cube25"] and [b for b in bad if "left-hand grasp plan" in b] == [f"{spec['name']}: left-hand grasp plan {tmp_path}/plan_cube25_left.json missing (a step child would derive it)"]
    (tmp_path / "plan_cube25_left.json").write_text("{}")
    assert not [b for b in C.preflight(97)[0] if "left-hand" in b]
