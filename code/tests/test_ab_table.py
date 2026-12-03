"""ab_table.py (WIDE_TABLE_TRUE off vs on, wide + wide3 seed 89; the COMBO run loop) and judge.judge_table (BARS['table']); the run
script logs/run_table_rpc.sh end to end with stand-ins. Written 2026-11-23 before any run (TABLE_PREREG.md). No plant."""
import importlib.util, json, os, subprocess, sys
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


@pytest.fixture
def D(monkeypatch):
    """ab_table loaded against its own copy of ab_combo (it patches the module it imports; other tests share the other copy)."""
    monkeypatch.syspath_prepend(WIDE); saved = sys.modules.pop("ab_combo", None)
    try:
        spec = importlib.util.spec_from_file_location("ab_table_t", os.path.join(WIDE, "ab_table.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        if saved is not None: sys.modules["ab_combo"] = saved
        else: sys.modules.pop("ab_combo", None)
    return m


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ("WIDE_PLAN", "WIDE_TABLE_TRUE", "PINCH_STACK_DECOR", "WIDE_RECOVER", "WIDE_CHAIN_SEARCH", "WIDE_LANDING_CLEAR", "WIDE_RAISED_PICK"): monkeypatch.delenv(k, raising=False)
    for k in ("CHAIN_SEARCH", "LANDING_CLEAR", "RECOVER", "STACK_CHECK", "RELAY_LOOSE"): monkeypatch.setattr(TW, k, False)


def J():
    spec = importlib.util.spec_from_file_location("judge_table_t", os.path.join(WIDE, "judge.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_task_set_and_arm_switch(D):
    C = D.C
    assert C.GENS == ("wide", "wide3") and C.N == 12 and C.STAGES == {1: 89} and C.LOSS_MAX == 2
    ts = C.tasks(89); assert len(ts) == 24 and [t["name"] for t in ts] == [f"wide89_{k}" for k in range(12)] + [f"wide3_89_{k}" for k in range(12)]
    C.set_arm("combo"); assert os.environ["WIDE_TABLE_TRUE"] == "1" and not (TW.RECOVER or TW.CHAIN_SEARCH or TW.LANDING_CLEAR)
    C.set_arm("default"); assert "WIDE_TABLE_TRUE" not in os.environ


def test_preflight_ok_and_exposure_records(D):
    bad, info = D.C.preflight(89); assert bad == [], bad
    assert len(info) == 24 and all(v["default"]["plannable"] and v["combo"]["plannable"] and not v["changed"] and v["left_classes"] == [] for v in info.values())
    assert all(v["exposed"] == sum(x > 5.0 for x in v["stance_x_mm"]) for v in info.values())
    assert sum(1 for v in info.values() if v["exposed"]) >= 18                      # 21 of 24 at plan level (2026-11-23)


@pytest.mark.parametrize("case, frag", [("flag", "WIDE_TABLE_TRUE is set"), ("recover", "WIDE_RECOVER=1"), ("side", "PINCH_SIDE=left")])
def test_preflight_refuses(D, monkeypatch, case, frag):
    if case == "flag": monkeypatch.setenv("WIDE_TABLE_TRUE", "1")
    if case == "recover": monkeypatch.setenv("WIDE_RECOVER", "1")
    if case == "side": monkeypatch.setenv("PINCH_SIDE", "left")
    monkeypatch.setattr(D, "_preflight", lambda s: ([], {}))
    assert any(frag in b for b in D.C.preflight(89)[0])


def stub(C, monkeypatch, outcome, child=700.0):
    monkeypatch.setattr(C, "preflight", lambda s: ([], {f"t{i}": dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False, exposed=0, stance_x_mm=[]) for i in range(4)}))
    monkeypatch.setattr(C, "tasks", lambda s: [dict(name=f"t{i}", shape="x") for i in range(4)])
    monkeypatch.setattr(C, "wait_mem", lambda: C._SWAP0.append(0.0) if not C._SWAP0 else None); monkeypatch.setattr(C, "mem", lambda: (True, 0.0, ""))
    monkeypatch.setattr(C, "_drop_plant_cache", lambda: None)
    def fake(spec, dt=1e-3, seed=0, verbose=True, plan_only=False, **k):
        ok = outcome(spec["name"], "combo" if os.environ.get("WIDE_TABLE_TRUE") == "1" else "default")      # the arm as the children see it
        return dict(ok=ok, steps=[dict(step=1, pred=["on", "a", "b"], ok=ok, reasons=[] if ok else ["tipped"], child_peak_mib=child)], plan=[])
    monkeypatch.setattr(C.TW, "run_wide", fake)


def test_run_loop_sets_the_flag_per_arm(D, monkeypatch, tmp_path):
    stub(D.C, monkeypatch, lambda t, a: a == "combo" or t == "t0"); monkeypatch.setattr(sys, "argv", ["x", "89", str(tmp_path)])
    D.C.main(); rows = [json.loads(l) for l in open(tmp_path / "combo_s89.jsonl")]
    assert [r["runs"]["default"]["ok"] for r in rows] == [True, False, False, False] and all(r["runs"]["combo"]["ok"] for r in rows)
    assert "WIDE_TABLE_TRUE" not in os.environ          # the loop ends on the default arm


def test_run_loop_kills_at_two_losses(D, monkeypatch, tmp_path):
    stub(D.C, monkeypatch, lambda t, a: a == "default"); monkeypatch.setattr(sys, "argv", ["x", "89", str(tmp_path)])
    with pytest.raises(SystemExit) as e: D.C.main()
    assert e.value.code == 3 and len(open(tmp_path / "combo_s89.jsonl").readlines()) == 2


def row(task, off, on, exposed=0):
    run = lambda ok: dict(ok=ok, fail=None if ok else dict(step=1, pred=["on", "a", "b"], reasons=["tipped"]), recover=[])
    return dict(combo_run=True, task=task, seed=89, runs=dict(default=run(off), combo=run(on)), plan=dict(exposed=exposed))


def test_judge_table_bar():
    j = J(); names = [f"wide89_{k}" for k in range(12)] + [f"wide3_89_{k}" for k in range(12)]
    rows = [row(t, i % 4 != 0, i % 4 != 0 or i == 0, exposed=1 if i < 18 else 0) for i, t in enumerate(names)]
    v = j.judge_table(rows)
    assert v["complete"] and v["gains"] == ["wide89_0"] and v["losses"] == [] and v["adopt_default_candidate"] and not v["killed"]
    assert v["by_generator"] == dict(wide=dict(n=12, off=9, on=10), wide3=dict(n=12, off=9, on=9)) and v["exposed_tasks"] == 18 and v["gains_exposed"] == ["wide89_0"]
    one = [row(t, True, t != "wide3_89_11") for t in names]; vo = j.judge_table(one)
    assert not vo["adopt_default_candidate"] and not vo["killed"] and vo["differ_unexposed"] == ["wide3_89_11"]
    assert j.judge_table([row(t, True, t not in ("wide89_1", "wide89_2")) for t in names])["killed"]
    assert not j.judge_table(rows[:23])["complete"]
    dec = [dict(r, seed=96, task=f"wide4r_{96}_{i}") for i, r in enumerate(rows)]; assert j.judge_decor(dec)["gains"] == [f"wide4r_{96}_0"]      # judge_decor unchanged


def test_run_table_rpc_dry_resume_and_env(tmp_path):
    """The run script in a throwaway repo (stand-ins for python, free, flock, meminfo, systemd-run): --dry stops after the preflight;
    a full run leaves WIDE_TABLE_TRUE to the runner (a stray one is unset) and sets no WIDE_RAISED_PICK; a relaunch refuses; --resume needs its exit."""
    import shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True); (R / "results/v101/grasp").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_table_rpc.sh"), R / "logs")
    (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("ab_table.py", "ab_combo.py", "judge.py"): (W / f).write_text("# stand-in\n")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'if [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; exit 0; fi\n'
                          'case "$1" in *judge.py) echo "{}"; exit 0;; esac\n'
                          'echo "RUNNER raised=${WIDE_RAISED_PICK:-unset} table=${WIDE_TABLE_TRUE:-unset} cap=$COMBO_CAP_MIB pilot=${COMBO_PILOT:-0} resume=${COMBO_RESUME:-0} args=$*"\n'
                          'if [ "$COMBO_PILOT" = "1" ]; then echo "PILOT parent 150 child 790 total 940.0 max 1280.0"; exit 0; fi\n'
                          'mkdir -p "$3"; echo "{}" >> "$3/combo_s89.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"), WIDE_TABLE_TRUE="1", WIDE_RAISED_PICK="1")
    run = lambda *a, **kw: subprocess.run(["bash", str(R / "logs/run_table_rpc.sh"), pin, *a], capture_output=True, text=True, env=dict(env, **kw))
    p = run("--dry"); assert p.returncode == 0 and "PREFLIGHT ok" in p.stdout and "DRY done" in p.stdout, p.stdout[-800:]
    p = run(); assert p.returncode == 0, p.stdout[-800:]
    log = open(W / "ab_table_rpc" / "s89" / "run.log").read(); lines = [l for l in log.splitlines() if l.startswith("RUNNER")]
    assert len(lines) == 2 and all("raised=unset" in l and "table=unset" in l and "cap=1600" in l for l in lines)        # the script unsets stray flags
    assert "pilot=1" in lines[0] and "resume=0" in lines[1] and "ab_table.py 89" in lines[1]
    p = run(); assert p.returncode == 3 and "already has records" in p.stdout
    p = run("--resume"); assert p.returncode == 3 and "--resume needs" in p.stdout
