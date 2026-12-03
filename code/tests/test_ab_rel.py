"""ab_rel.py (the COMBO run loop on generator wide5) and judge.judge_rel (BARS['rel']); logs/run_rel_rpc.sh syntax. No plant."""
import importlib.util, os, subprocess, sys
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


def _load(name, f):
    sys.path.insert(0, WIDE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(WIDE, f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("WIDE_PLAN", "PLACE_AIM", "WIDE_SQUARE_UP", "WIDE_RELAY_LOOSE", "WIDE_STACK_CHECK"): monkeypatch.delenv(k, raising=False)
    for k in ("CHAIN_SEARCH", "LANDING_CLEAR", "RECOVER", "STACK_CHECK", "RELAY_LOOSE"): monkeypatch.setattr(TW, k, False)


def test_task_set_and_preflight():
    AR = _load("ab_rel_t", "ab_rel.py"); C = AR.C
    assert C.GENS == ("wide5",) and C.N == 24 and C.STAGES == {1: 97, 2: 98}
    ts = C.tasks(97); assert len(ts) == 24 and all(t["name"].startswith("wide5_97_") for t in ts)
    from engine import object_path as OP
    bad, info = C.preflight(97); assert all(v["default"]["plannable"] and v["combo"]["plannable"] for v in info.values())
    want = [] if os.path.exists(os.path.join(OP.OUT, "plan_cube25_left.json")) else ["wide5_97_10: left-hand grasp plan"]     # s97's one left-hand task
    assert [b[:len(w)] for b, w in zip(bad, want)] == want and len(bad) == len(want), bad
    assert C.preflight(92)[0]                    # not a stage


def test_judge_rel_cells_and_shapes():
    J = _load("judge_rel_t", "judge.py")
    rows = [dict(combo_run=True, task=f"wide5_97_{k}", shape=("row3" if k % 2 else "at_spot"), seed=97,
                 plan=dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False),
                 runs=dict(default=dict(ok=k < 12, fail=None), combo=dict(ok=k < 16, fail=None, recover=[dict(kind="retry")] if 12 <= k < 16 else [], landing_fallback=0))) for k in range(24)]
    v = J.judge_rel(rows)
    assert v["cells"] == {"s97 wide5": dict(default=12, combo=16, n=24)} and len(v["gains"]) == 4 and v["adopt_combo_candidate"] and v["stage2_allowed"]
    assert v["default_by_shape"] == {"at_spot": dict(n=12, passed=6), "row3": dict(n=12, passed=6)}


def test_combo_cells_keep_their_labels():
    J = _load("judge_rel_t2", "judge.py")
    rows = [dict(combo_run=True, task=t, seed=97, plan=dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False),
                 runs=dict(default=dict(ok=True, fail=None), combo=dict(ok=True, fail=None, recover=[], landing_fallback=0))) for t in ("wide97_3", "wide3_97_1")]
    assert set(J.judge_combo(rows)["cells"]) == {"s97 wide", "s97 wide3"}


def test_run_script_syntax():
    assert subprocess.run(["bash", "-n", os.path.join(HERE, "..", "logs", "run_rel_rpc.sh")]).returncode == 0


# ---------------------------------------------------------------- 2026-11-23: REL s97 harness stop (exit 4, MjSpec.body on mujoco 3.2.7)
def test_run_rel_rpc_resume_after_harness_stop_needs_the_acknowledgement(tmp_path):
    """--resume after exit 4 only with RESUME_AFTER_HARNESS=1 (the fix committed at a new pin); after exit 4 without it, and never
    after another harness exit (11), it refuses."""
    import json, shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_rel_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("ab_rel.py", "ab_combo.py", "judge.py"): (W / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    out = W / "ab_rel_rpc" / "s97"; out.mkdir(parents=True); (out / "combo_s97.jsonl").write_text('{"task": "wide5_97_0"}\n')
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\nif [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; fi\necho "cap $COMBO_CAP_MIB resume $COMBO_RESUME"\nexit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"))
    sh = lambda **kw: subprocess.run(["bash", str(R / "logs/run_rel_rpc.sh"), "1", pin, "--resume"], capture_output=True, text=True, env=dict(env, **kw))
    (out / "manifest.json").write_text(json.dumps(dict(phases=[dict(phase="pilot", rc=0), dict(phase="stage", rc=11)])))
    p = sh(RESUME_AFTER_HARNESS="1"); assert p.returncode == 3 and "--resume needs" in p.stdout
    (out / "manifest.json").write_text(json.dumps(dict(phases=[dict(phase="pilot", rc=0), dict(phase="stage", rc=4)])))
    p = sh(); assert p.returncode == 3 and "RESUME_AFTER_HARNESS=1" in p.stdout
    p = sh(RESUME_AFTER_HARNESS="1"); assert p.returncode == 0, p.stdout[-600:]
    assert "cap 1600 resume 1" in open(out / "run.log").read()


def test_run_rel_rpc_resume_after_sizing_stop_needs_the_acknowledgement(tmp_path):
    """--resume after exit 5 (a step child above 900 MiB) only with RESUME_AFTER_SIZING=1; RESUME_AFTER_HARNESS does not stand in for it."""
    import json, shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_rel_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("ab_rel.py", "ab_combo.py", "judge.py"): (W / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    out = W / "ab_rel_rpc" / "s97"; out.mkdir(parents=True); (out / "combo_s97.jsonl").write_text('{"task": "wide5_97_0"}\n')
    (out / "manifest.json").write_text(json.dumps(dict(phases=[dict(phase="pilot", rc=0), dict(phase="stage", rc=4), dict(phase="stage_resume", rc=5)])))
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\nif [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; fi\necho "cap $COMBO_CAP_MIB resume $COMBO_RESUME"\nexit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"))
    sh = lambda **kw: subprocess.run(["bash", str(R / "logs/run_rel_rpc.sh"), "1", pin, "--resume"], capture_output=True, text=True, env=dict(env, **kw))
    p = sh(RESUME_AFTER_HARNESS="1"); assert p.returncode == 3 and "RESUME_AFTER_SIZING=1" in p.stdout
    p = sh(RESUME_AFTER_SIZING="1"); assert p.returncode == 0, p.stdout[-600:]
    assert "cap 1600 resume 1" in open(out / "run.log").read()


# ---------------------------------------------------------------- 2026-11-23: stage 2's left plans (ops amendment 5)
def _rel_repo(tmp_path):
    import shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True); (R / "results/v101/grasp").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_rel_rpc.sh"), R / "logs"); (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("wide/ab_rel.py", "wide/ab_combo.py", "wide/judge.py", "grasp/derive_left_plans.py", "grasp/certify.py"): (R / "results/v101" / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'GR="$(cd .. && pwd)/results/unified/cycle3/grasp"\n'
                          'case "$1" in *derive_left_plans.py) out=$2; shift 2; echo "DERIVERUN side=$PINCH_SIDE"; mkdir -p "$GR"\n'
                          '  for c in "$@"; do [ -e "$GR/plan_${c}_left.json" ] && { echo "STOP: left plan files exist"; exit 3; }; done\n'
                          '  for c in "$@"; do echo "{}" > "$GR/plan_${c}_left.json"; echo "{\\"cls\\": \\"$c\\", \\"pin\\": \\"$DERIVE_PIN\\", \\"feasible\\": true}" >> "$out"; done; exit 0;;\n'
                          '*judge.py) echo "{}"; exit 0;; esac\n'
                          'echo "ABREL side=${PINCH_SIDE:-unset} decor=${PINCH_STACK_DECOR:-unset} table=${WIDE_TABLE_TRUE:-unset} preflight=${COMBO_PREFLIGHT:-0} pilot=${COMBO_PILOT:-0}"\n'
                          'if [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; exit 0; fi\n'
                          'if [ "$COMBO_PILOT" = "1" ]; then echo "PILOT parent 140 child 790 total 930.0 max 1280.0"; exit 0; fi\n'
                          'mkdir -p "$3"; echo "{}" >> "$3/combo_s98.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"),
               PINCH_SIDE="left", PINCH_STACK_DECOR="1", WIDE_TABLE_TRUE="1")
    return R, g("rev-parse", "HEAD"), env


def test_stage2_derives_left_plans_before_the_preflight_then_keeps_them(tmp_path):
    R, pin, env = _rel_repo(tmp_path); sh = lambda *a: subprocess.run(["bash", str(R / "logs/run_rel_rpc.sh"), "2", pin, *a], capture_output=True, text=True, env=env)
    p = sh("--dry"); assert p.returncode == 0, p.stdout[-800:]
    log = (R / "results/v101/wide/ab_rel_rpc/s98/run.log").read_text().splitlines()
    i_d = next(i for i, l in enumerate(log) if l.startswith("DERIVERUN")); i_p = next(i for i, l in enumerate(log) if l.startswith("PREFLIGHT ok"))
    assert i_d < i_p and log[i_d] == "DERIVERUN side=left" and "PLANS derived: 3 records" in p.stdout
    assert all(l == "ABREL side=unset decor=unset table=unset preflight=1 pilot=0" for l in log if l.startswith("ABREL"))      # stray flags unset; only the plans run is left
    p = sh(); assert p.returncode == 0, p.stdout[-800:]
    assert "PLANS ok: left plans of cube3 cube25 cube2 derived at this pin earlier" in p.stdout and p.stdout.count("DERIVERUN") == 0


def test_stage2_refuses_left_plans_it_did_not_derive(tmp_path):
    R, pin, env = _rel_repo(tmp_path); gr = R / "results/unified/cycle3/grasp"; gr.mkdir(parents=True); (gr / "plan_cube25_left.json").write_text("{}")
    p = subprocess.run(["bash", str(R / "logs/run_rel_rpc.sh"), "2", pin, "--dry"], capture_output=True, text=True, env=env)
    assert p.returncode == 3 and "use a fresh worktree" in p.stdout


def test_stage1_has_no_plans_step(tmp_path):
    R, pin, env = _rel_repo(tmp_path)
    p = subprocess.run(["bash", str(R / "logs/run_rel_rpc.sh"), "1", pin, "--dry"], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and "DERIVERUN" not in (R / "results/v101/wide/ab_rel_rpc/s97/run.log").read_text()


def test_derive_left_plans_script(tmp_path, monkeypatch):
    import importlib, json as js
    G = os.path.join(HERE, "..", "results", "v101", "grasp"); monkeypatch.syspath_prepend(G)
    C = importlib.import_module("certify"); D_ = importlib.import_module("derive_left_plans")
    monkeypatch.setattr(C.PP_, "SIDE", "left"); monkeypatch.setattr(C.OP, "plan_file", lambda c: str(tmp_path / f"plan_{c}_left.json")); monkeypatch.setenv("DERIVE_PIN", "abc")
    def derive(c):
        (tmp_path / f"plan_{c}_left.json").write_text("{}"); return dict(feasible=c != "bad"), dict(kind_plan=c, feasible=c != "bad", plan_rss_mb=480.0, isolated=True)
    monkeypatch.setattr(C, "derive", derive); out = tmp_path / "p.jsonl"
    monkeypatch.setattr(sys, "argv", ["x", str(out), "cube25", "cube2"])
    with pytest.raises(SystemExit) as e: D_.main()
    assert e.value.code == 0 and [r["cls"] for r in map(js.loads, open(out))] == ["cube25", "cube2"] and all(r["pin"] == "abc" for r in map(js.loads, open(out)))
    with pytest.raises(SystemExit) as e: D_.main()
    assert e.value.code == 3                                                    # the files exist now
    monkeypatch.setattr(sys, "argv", ["x", str(out), "bad"])
    with pytest.raises(SystemExit) as e: D_.main()
    assert e.value.code == 1


def test_derive_left_plans_uses_committed_plans(tmp_path, monkeypatch):
    """2026-11-23 (Rohit): later pins use the committed left plans (LEFT_PREREG's, results/unified/cycle3/grasp/plan_<cls>_left.json):
    a tracked, unmodified file is recorded as source=committed and not derived; an untracked or modified one is still refused."""
    import importlib, json as js
    G = os.path.join(HERE, "..", "results", "v101", "grasp"); monkeypatch.syspath_prepend(G)
    C = importlib.import_module("certify"); D_ = importlib.import_module("derive_left_plans")
    monkeypatch.setattr(C.PP_, "SIDE", "left"); monkeypatch.setattr(C.OP, "plan_file", lambda c: str(tmp_path / f"plan_{c}_left.json")); monkeypatch.setenv("DERIVE_PIN", "p2")
    (tmp_path / "plan_cube3_left.json").write_text(js.dumps(dict(feasible=True))); (tmp_path / "plan_cube25_left.json").write_text(js.dumps(dict(feasible=True)))
    derived = []
    monkeypatch.setattr(C, "derive", lambda c: derived.append(c) or ((tmp_path / f"plan_{c}_left.json").write_text("{}"), (dict(feasible=True), dict(kind_plan=c, feasible=True)))[1])
    monkeypatch.setattr(D_, "committed", lambda f: f.endswith(("plan_cube3_left.json", "plan_cube25_left.json")))
    out = tmp_path / "p.jsonl"; monkeypatch.setattr(sys, "argv", ["x", str(out), "cube3", "cube25", "cube2"])
    with pytest.raises(SystemExit) as e: D_.main()
    recs = [js.loads(l) for l in open(out)]
    assert e.value.code == 0 and derived == ["cube2"] and [(r["cls"], r["source"]) for r in recs] == [("cube3", "committed"), ("cube25", "committed"), ("cube2", "derived")]
    assert all(r["pin"] == "p2" and r["feasible"] for r in recs)
    monkeypatch.setattr(D_, "committed", lambda f: False); monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "q.jsonl"), "cube3"])
    with pytest.raises(SystemExit) as e: D_.main()
    assert e.value.code == 3


def test_committed_check_on_the_real_repo():
    import importlib
    G = os.path.join(HERE, "..", "results", "v101", "grasp"); sys.path.insert(0, G); D_ = importlib.import_module("derive_left_plans")
    gr = os.path.join(HERE, "..", "results", "unified", "cycle3", "grasp")
    assert D_.committed(os.path.join(gr, "plan_cube25_left.json")) and not D_.committed(os.path.join(gr, "plan_not_there_left.json"))
