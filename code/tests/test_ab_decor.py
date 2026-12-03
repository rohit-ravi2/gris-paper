"""ab_decor.py (PINCH_STACK_DECOR off vs on, wide4r seed 96; the COMBO run loop) and judge.judge_decor (BARS['decor']); the run script
logs/run_decor_rpc.sh end to end with stand-ins. Written 2026-11-23 before any run (DECOR_WIDE4R_PREREG.md). No plant."""
import importlib.util, json, os, subprocess, sys
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


@pytest.fixture
def D(monkeypatch):
    """ab_decor loaded against its own copy of ab_combo (it patches the module it imports; the REL tests share the other copy)."""
    monkeypatch.syspath_prepend(WIDE); saved = sys.modules.pop("ab_combo", None)
    try:
        spec = importlib.util.spec_from_file_location("ab_decor_t", os.path.join(WIDE, "ab_decor.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        if saved is not None: sys.modules["ab_combo"] = saved
        else: sys.modules.pop("ab_combo", None)
    return m


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ("WIDE_PLAN", "PINCH_STACK_DECOR", "WIDE_RECOVER", "WIDE_CHAIN_SEARCH", "WIDE_LANDING_CLEAR"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WIDE_RAISED_PICK", "1")
    for k in ("CHAIN_SEARCH", "LANDING_CLEAR", "RECOVER", "STACK_CHECK", "RELAY_LOOSE"): monkeypatch.setattr(TW, k, False)


def J():
    spec = importlib.util.spec_from_file_location("judge_decor_t", os.path.join(WIDE, "judge.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_task_set_and_arm_switch(D):
    C = D.C
    assert C.GENS == ("wide4r",) and C.N == 24 and C.STAGES == {1: 96} and C.LOSS_MAX == 2
    ts = C.tasks(96); assert len(ts) == 24 and all(t["name"].startswith("wide4r_96_") for t in ts)
    C.set_arm("combo"); assert os.environ["PINCH_STACK_DECOR"] == "1" and not (TW.RECOVER or TW.CHAIN_SEARCH or TW.LANDING_CLEAR)
    C.set_arm("default"); assert "PINCH_STACK_DECOR" not in os.environ


def test_preflight_ok_and_raised_records(D):
    bad, info = D.C.preflight(96); assert bad == [], bad
    assert len(info) == 24 and all(v["default"]["plannable"] and v["combo"]["plannable"] and not v["changed"] for v in info.values())
    r = [x for v in info.values() for x in v["raised"]]
    assert len(r) == 39 and sum(not x["cert_off"] for x in r) == 2 and all(x["cert_on"] for x in r)
    assert {k for k, v in info.items() if any(not x["cert_off"] for x in v["raised"])} == {"wide4r_96_0", "wide4r_96_3"}


@pytest.mark.parametrize("case, frag", [("raised", "WIDE_RAISED_PICK"), ("flag", "PINCH_STACK_DECOR is set"), ("recover", "WIDE_RECOVER=1")])
def test_preflight_refuses(D, monkeypatch, case, frag):
    if case == "raised": monkeypatch.delenv("WIDE_RAISED_PICK")
    if case == "flag": monkeypatch.setenv("PINCH_STACK_DECOR", "1")
    if case == "recover": monkeypatch.setenv("WIDE_RECOVER", "1")
    monkeypatch.setattr(D, "_preflight", lambda s: ([], {}))
    assert any(frag in b for b in D.C.preflight(96)[0])


def stub(C, monkeypatch, outcome, child=700.0):
    monkeypatch.setattr(C, "preflight", lambda s: ([], {f"t{i}": dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False, raised=[]) for i in range(4)}))
    monkeypatch.setattr(C, "tasks", lambda s: [dict(name=f"t{i}", shape="x") for i in range(4)])
    monkeypatch.setattr(C, "wait_mem", lambda: C._SWAP0.append(0.0) if not C._SWAP0 else None); monkeypatch.setattr(C, "mem", lambda: (True, 0.0, ""))
    monkeypatch.setattr(C, "_drop_plant_cache", lambda: None)
    def fake(spec, dt=1e-3, seed=0, verbose=True, plan_only=False, **k):
        ok = outcome(spec["name"], "combo" if os.environ.get("PINCH_STACK_DECOR") == "1" else "default")      # the arm as the children see it
        return dict(ok=ok, steps=[dict(step=1, pred=["on", "a", "b"], ok=ok, reasons=[] if ok else ["tipped"], child_peak_mib=child)], plan=[])
    monkeypatch.setattr(C.TW, "run_wide", fake)


def test_run_loop_sets_the_flag_per_arm(D, monkeypatch, tmp_path):
    stub(D.C, monkeypatch, lambda t, a: a == "combo" or t == "t0"); monkeypatch.setattr(sys, "argv", ["x", "96", str(tmp_path)])
    D.C.main(); rows = [json.loads(l) for l in open(tmp_path / "combo_s96.jsonl")]
    assert [r["runs"]["default"]["ok"] for r in rows] == [True, False, False, False] and all(r["runs"]["combo"]["ok"] for r in rows)
    assert "PINCH_STACK_DECOR" not in os.environ          # the loop ends on the default arm


def test_run_loop_kills_at_two_losses(D, monkeypatch, tmp_path):
    stub(D.C, monkeypatch, lambda t, a: a == "default"); monkeypatch.setattr(sys, "argv", ["x", "96", str(tmp_path)])
    with pytest.raises(SystemExit) as e: D.C.main()
    assert e.value.code == 3 and len(open(tmp_path / "combo_s96.jsonl").readlines()) == 2


def row(k, off, on, raised=()):
    run = lambda ok: dict(ok=ok, fail=None if ok else dict(step=1, pred=["on", "a", "b"], reasons=["tipped"]), recover=[])
    return dict(combo_run=True, task=f"wide4r_96_{k}", seed=96, runs=dict(default=run(off), combo=run(on)), plan=dict(raised=list(raised)))


def test_judge_decor_bar():
    j = J(); nc = dict(kind="cube25", level=3, cert_off=False, cert_on=True)
    rows = [row(k, k % 3 != 0, k % 3 != 0 or k == 0, raised=[nc] if k in (0, 3) else []) for k in range(24)]
    v = j.judge_decor(rows)
    assert v["complete"] and v["gains"] == ["wide4r_96_0"] and v["losses"] == [] and v["adopt_default_candidate"] and not v["killed"]
    assert v["off_cert_refused_tasks"] == ["wide4r_96_0", "wide4r_96_3"] and v["off_cert_refused_passes"] == dict(off=0, on=1) and v["on_cert_refused_tasks"] == []
    one = [row(k, True, k != 5) for k in range(24)]; assert not j.judge_decor(one)["adopt_default_candidate"] and not j.judge_decor(one)["killed"]
    two = [row(k, True, k not in (5, 6)) for k in range(24)]; assert j.judge_decor(two)["killed"]
    assert not j.judge_decor(rows[:23])["complete"] and not j.judge_decor(rows[:23])["adopt_default_candidate"]


def test_run_decor_rpc_dry_resume_and_env(tmp_path):
    """The run script in a throwaway repo (stand-ins for python, free, flock, meminfo, systemd-run): --dry stops after the preflight;
    a full run exports WIDE_RAISED_PICK=1 and leaves PINCH_STACK_DECOR to the runner; a relaunch refuses; --resume needs its exit."""
    import shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True); (R / "results/v101/grasp").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_decor_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("ab_decor.py", "ab_combo.py", "judge.py"): (W / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'if [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; exit 0; fi\n'
                          'case "$1" in *judge.py) echo "{}"; exit 0;; esac\n'
                          'echo "RUNNER raised=$WIDE_RAISED_PICK decor=${PINCH_STACK_DECOR:-unset} cap=$COMBO_CAP_MIB pilot=${COMBO_PILOT:-0} resume=${COMBO_RESUME:-0} args=$*"\n'
                          'if [ "$COMBO_PILOT" = "1" ]; then echo "PILOT parent 150 child 790 total 940.0 max 1280.0"; exit 0; fi\n'
                          'mkdir -p "$3"; echo "{}" >> "$3/combo_s96.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"), PINCH_STACK_DECOR="1")
    run = lambda *a, **kw: subprocess.run(["bash", str(R / "logs/run_decor_rpc.sh"), pin, *a], capture_output=True, text=True, env=dict(env, **kw))
    p = run("--dry"); assert p.returncode == 0 and "PREFLIGHT ok" in p.stdout and "DRY done" in p.stdout, p.stdout[-800:]
    p = run(); assert p.returncode == 0, p.stdout[-800:]
    log = open(W / "ab_decor_rpc" / "s96" / "run.log").read(); lines = [l for l in log.splitlines() if l.startswith("RUNNER")]
    assert len(lines) == 2 and all("raised=1" in l and "decor=unset" in l and "cap=1600" in l for l in lines)        # the script unsets a stray flag
    assert "pilot=1" in lines[0] and "resume=0" in lines[1] and "ab_decor.py 96" in lines[1]
    p = run(); assert p.returncode == 3 and "already has records" in p.stdout
    p = run("--resume"); assert p.returncode == 3 and "--resume needs" in p.stdout
