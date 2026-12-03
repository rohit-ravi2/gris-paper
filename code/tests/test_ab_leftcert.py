"""ab_leftcert.py (WIDE_LEFT_CERT off vs on, wide2 + wide5 seed 96; the COMBO run loop, each arm on the task its generator draws) and
judge.judge_leftcert (BARS['leftcert']); logs/run_leftcert_rpc.sh end to end with stand-ins. Written 2026-11-23 before any run
(LEFTCERT_PREREG.md). No plant."""
import importlib.util, json, os, subprocess, sys
import pytest
from engine import task_wide as TW, catalog_ext as CX

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


@pytest.fixture
def L(monkeypatch):
    """ab_leftcert loaded against its own copy of ab_combo (it patches the module it imports; other tests share the other copy)."""
    monkeypatch.syspath_prepend(WIDE); saved = sys.modules.pop("ab_combo", None)
    try:
        spec = importlib.util.spec_from_file_location("ab_leftcert_t", os.path.join(WIDE, "ab_leftcert.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        if saved is not None: sys.modules["ab_combo"] = saved
        else: sys.modules.pop("ab_combo", None)
    yield m
    TW.left_catalog(False); os.environ.pop("WIDE_LEFT_CERT", None)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ("WIDE_PLAN", "WIDE_LEFT_CERT", "WIDE_TABLE_TRUE", "PINCH_STACK_DECOR", "WIDE_RECOVER", "WIDE_CHAIN_SEARCH", "WIDE_LANDING_CLEAR", "WIDE_RAISED_PICK", "PINCH_SIDE"): monkeypatch.delenv(k, raising=False)
    for k in ("CHAIN_SEARCH", "LANDING_CLEAR", "RECOVER", "STACK_CHECK", "RELAY_LOOSE"): monkeypatch.setattr(TW, k, False)


def J():
    spec = importlib.util.spec_from_file_location("judge_leftcert_t", os.path.join(WIDE, "judge.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_task_set_variants_and_arm_switch(L):
    C = L.C; assert C.GENS == ("wide2", "wide5") and C.N == 12 and C.STAGES == {1: 96} and C.LOSS_MAX == 2
    ts = C.tasks(96); assert [t["name"] for t in ts] == [f"wide2_96_{k}" for k in range(12)] + [f"wide5_96_{k}" for k in range(12)]
    assert all(t["_on"] for t in ts[:12]) and not any(t["_on"] for t in ts[12:])            # wide2's draws change, wide5's do not
    assert all(t["_on"]["name"] == t["name"] for t in ts[:12])
    C.set_arm("combo"); assert os.environ["WIDE_LEFT_CERT"] == "1" and TW.LEFT_CERT and CX.CERTIFIED_LEFT and L.variant(ts[0]) == {k: v for k, v in ts[0]["_on"].items()}
    C.set_arm("default"); assert "WIDE_LEFT_CERT" not in os.environ and not TW.LEFT_CERT and CX.CERTIFIED_LEFT == [] and "_on" not in L.variant(ts[0])


def test_preflight_ok_and_records(L):
    bad, info = L.C.preflight(96); assert bad == [], bad
    assert len(info) == 24 and all(v["default"]["plannable"] and v["combo"]["plannable"] for v in info.values())
    assert sum(v["specs_differ"] for v in info.values()) == 12 and all(not info[f"wide5_96_{k}"]["changed"] for k in range(12))
    assert sum(v["left"]["default"]["steps"] for v in info.values()) > 0 and sum(v["left"]["combo"]["steps"] for v in info.values()) > 0


@pytest.mark.parametrize("case, frag", [("flag", "WIDE_LEFT_CERT is set"), ("table", "WIDE_TABLE_TRUE=1"), ("side", "PINCH_SIDE=left")])
def test_preflight_refuses(L, monkeypatch, case, frag):
    monkeypatch.setenv({"flag": "WIDE_LEFT_CERT", "table": "WIDE_TABLE_TRUE", "side": "PINCH_SIDE"}[case], "left" if case == "side" else "1")
    monkeypatch.setattr(L, "_preflight", lambda s: ([], {})); monkeypatch.setattr(L, "tasks", lambda s: [])
    assert any(frag in b for b in L.C.preflight(96)[0])


def stub(L, monkeypatch, outcome):
    C = L.C; specs = [dict(name=f"wide2_96_{i}", shape="x", scene=dict(objects=[]), _on=dict(name=f"wide2_96_{i}", shape="x", scene=dict(objects=[]), drawn="v2")) for i in range(2)] \
        + [dict(name=f"wide5_96_{i}", shape="y", scene=dict(objects=[]), _on=None) for i in range(2)]
    monkeypatch.setattr(C, "preflight", lambda s: ([], {s_["name"]: dict(default=dict(plannable=True), combo=dict(plannable=True), changed=False, specs_differ=bool(s_["_on"]), left={}) for s_ in specs}))
    monkeypatch.setattr(C, "tasks", lambda s: specs)
    monkeypatch.setattr(C, "wait_mem", lambda: C._SWAP0.append(0.0) if not C._SWAP0 else None); monkeypatch.setattr(C, "mem", lambda: (True, 0.0, "")); monkeypatch.setattr(C, "_drop_plant_cache", lambda: None)
    ran = []
    def fake(spec, dt=1e-3, seed=0, verbose=True, plan_only=False, **k):
        arm = "combo" if os.environ.get("WIDE_LEFT_CERT") == "1" else "default"; ran.append((spec["name"], arm, spec.get("drawn"), "_on" in spec)); ok = outcome(spec["name"], arm)
        return dict(ok=ok, steps=[dict(step=1, pred=["on", "a", "b"], ok=ok, reasons=[] if ok else ["tipped"], child_peak_mib=700.0)], plan=[])
    monkeypatch.setattr(TW, "run_wide", fake)
    return ran


def test_loop_runs_each_arm_on_its_variant(L, monkeypatch, tmp_path):
    ran = stub(L, monkeypatch, lambda t, a: True); monkeypatch.setattr(sys, "argv", ["x", "96", str(tmp_path)]); L.C.main()
    assert [(n, a, d) for n, a, d, _ in ran] == [("wide2_96_0", "default", None), ("wide2_96_0", "combo", "v2"), ("wide2_96_1", "default", None), ("wide2_96_1", "combo", "v2"),
                                                ("wide5_96_0", "default", None), ("wide5_96_0", "combo", None), ("wide5_96_1", "default", None), ("wide5_96_1", "combo", None)]
    assert not any(has for *_, has in ran) and "WIDE_LEFT_CERT" not in os.environ and not TW.LEFT_CERT


def test_loop_kills_at_two_losses(L, monkeypatch, tmp_path):
    stub(L, monkeypatch, lambda t, a: a == "default"); monkeypatch.setattr(sys, "argv", ["x", "96", str(tmp_path)])
    with pytest.raises(SystemExit) as e: L.C.main()
    assert e.value.code == 3 and len(open(tmp_path / "combo_s96.jsonl").readlines()) == 2


def row(task, off, on, differ=False, left=(0, 0)):
    run = lambda ok: dict(ok=ok, fail=None if ok else dict(step=1, pred=["on", "a", "b"], reasons=["tipped"]), recover=[])
    return dict(combo_run=True, task=task, seed=96, runs=dict(default=run(off), combo=run(on)), plan=dict(specs_differ=differ, left=dict(default=dict(steps=left[0]), combo=dict(steps=left[1]))))


def test_judge_leftcert_bar():
    j = J(); w2 = [f"wide2_96_{k}" for k in range(12)]; w5 = [f"wide5_96_{k}" for k in range(12)]
    rows = [row(t, k != 3, True, differ=True, left=(2, 2)) for k, t in enumerate(w2)] + [row(t, True, True) for t in w5]
    v = j.judge_leftcert(rows)
    assert v["complete"] and v["gains"] == ["wide2_96_3"] and v["losses"] == [] and v["adopt_default_candidate"] and v["control_clean"] and not v["killed"]
    assert v["by_generator"] == dict(wide2=dict(n=12, off=11, on=12), wide5=dict(n=12, off=12, on=12)) and v["specs_differ"] == 12 and v["left_steps_planned"] == dict(default=24, combo=24)
    side = rows[:23] + [row(w5[-1], True, False)]; vs = j.judge_leftcert(side)
    assert vs["wide5_control_differs"] == [w5[-1]] and not vs["control_clean"] and vs["losses"] == [w5[-1]] and not vs["adopt_default_candidate"]
    assert j.judge_leftcert([row(t, True, t not in w2[:2]) for t in w2 + w5])["killed"] and not j.judge_leftcert(rows[:23])["complete"]


def test_run_leftcert_rpc_dry_and_plan_check(tmp_path):
    import shutil
    R = tmp_path / "repo"; (R / "logs").mkdir(parents=True); (R / "src").mkdir(); W = R / "results/v101/wide"; W.mkdir(parents=True)
    (R / "results/v101/grasp/catalog_left_v2").mkdir(parents=True); (R / "results/unified/cycle3/grasp").mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "..", "logs", "run_leftcert_rpc.sh"), R / "logs"); (R / "src" / "x.py").write_text("x = 1\n")
    for f in ("ab_leftcert.py", "ab_combo.py", "judge.py"): (W / f).write_text("# stand-in\n")
    (R / "results/v101/grasp/catalog_left_v2/CERTIFIED_left.json").write_text("{}"); (R / "results/unified/cycle3/grasp/plan_cube3_left.json").write_text("{}")
    g = lambda *a: subprocess.run(["git", "-C", str(R), *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"); pin = g("rev-parse", "HEAD")
    B = tmp_path / "bin"; B.mkdir(); real_py = sys.executable
    (B / "py").write_text(f'#!/bin/bash\nif [ "$1" = "-" ] || [ "$1" = "-c" ]; then exec {real_py} "$@"; fi\n'
                          'case "$1" in *judge.py) echo "{}"; exit 0;; esac\n'
                          'echo "RUNNER left=${WIDE_LEFT_CERT:-unset} side=${PINCH_SIDE:-unset} cap=$COMBO_CAP_MIB pilot=${COMBO_PILOT:-0} args=$*"\n'
                          'if [ "$COMBO_PREFLIGHT" = "1" ]; then echo "PREFLIGHT ok 24 tasks"; exit 0; fi\n'
                          'if [ "$COMBO_PILOT" = "1" ]; then echo "PILOT parent 150 child 790 total 940.0 max 1280.0"; exit 0; fi\n'
                          'mkdir -p "$3"; echo "{}" >> "$3/combo_s96.jsonl"; exit 0\n')
    (B / "free").write_text("#!/bin/sh\necho fake\n"); (B / "flock").write_text("#!/bin/sh\nexit 0\n"); (B / "systemd-run").write_text('#!/bin/bash\nwhile [ $# -gt 0 ] && [ ! -x "$1" ]; do shift; done\nexec "$@"\n')
    for f in B.iterdir(): f.chmod(0o755)
    (tmp_path / "meminfo").write_text("MemAvailable: 9000000 kB\n")
    env = dict(os.environ, PATH=f"{B}:{os.environ['PATH']}", PY=str(B / "py"), LOCK=str(tmp_path / "lock"), MEMINFO=str(tmp_path / "meminfo"), WIDE_LEFT_CERT="1", PINCH_SIDE="left")
    run = lambda *a: subprocess.run(["bash", str(R / "logs/run_leftcert_rpc.sh"), pin, *a], capture_output=True, text=True, env=env)
    (R / "results/unified/cycle3/grasp/plan_wd_x_left.json").write_text("{}")          # a per-step copy (untracked) is allowed
    p = run("--dry"); assert p.returncode == 0 and "DRY done" in p.stdout, p.stdout[-800:]
    p = run(); assert p.returncode == 0, p.stdout[-800:]
    lines = [l for l in open(W / "ab_leftcert_rpc/s96/run.log") if l.startswith("RUNNER")]
    assert len(lines) == 4 and all("left=unset side=unset cap=1600" in l for l in lines) and "ab_leftcert.py 96" in lines[-1]      # stray flags unset; the runner sets WIDE_LEFT_CERT per arm
    (R / "results/unified/cycle3/grasp/plan_cube3_left.json").write_text('{"changed": 1}')
    p = subprocess.run(["bash", str(R / "logs/run_leftcert_rpc.sh"), pin, "--resume"], capture_output=True, text=True, env=env)
    assert p.returncode != 0 and "committed grasp plans modified" in p.stdout
