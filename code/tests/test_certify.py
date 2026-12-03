"""results/v101/grasp/certify.py pure parts (jobs, mirror, verdict) and the left-hand path through them: no plan, no physics."""
import importlib.util, json, os, subprocess, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); CERT = os.path.join(HERE, "..", "results", "v101", "grasp", "certify.py")


@pytest.fixture(scope="module")
def C():
    spec = importlib.util.spec_from_file_location("certify_t", CERT); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_jobs_cover_every_offset_at_both_dt(C):
    J = C.jobs("cube35")
    assert len(J) == 4*len(C.PERTS)
    assert [j[0] for j in J] == ["pick"]*10 + ["place"]*10 and {j[1] for j in J} == {1e-3, 5e-4}
    assert all(j[3] is None for j in J[:10]) and all(j[3] == "0.0,0.16" for j in J[10:])
    assert len(C.jobs("cube35", with_place=False)) == 10


def test_mirror_left_flips_y_only(C):
    p, pl = C.mirror(dict(dx=0.015, dy=-0.035, yaw=0.2), "0.0,0.16", -1.0)
    assert p == dict(dx=0.015, dy=0.035, yaw=-0.2) and pl == "0.0,-0.16"
    p, pl = C.mirror(dict(dx=0.0, dy=-0.05, yaw=0.0), None, 1.0)
    assert p == dict(dx=0.0, dy=-0.05, yaw=0.0) and pl is None


def _recs(C, fail=()):
    return [dict(pert=pt, ok=(i, "pick") not in fail) for d in (0, 1) for i, pt in enumerate(C.PERTS)], \
           [dict(pert=pt, ok=(i, "place") not in fail) for d in (0, 1) for i, pt in enumerate(C.PERTS)]


def test_verdict_all_pass(C):
    v = C.verdict(True, *_recs(C))
    assert v["certified"] and v["band"] == [-0.05, 0.0] and v["passed"] == 10 and v["place_passed"] == 10


def test_verdict_band_from_partial(C):
    # dy=-0.05 fails a place: the remaining band -0.03..0.0 is 3 cm and holds -0.035? no, but it is contiguous and >= 3 cm: certified with it
    v = C.verdict(True, *_recs(C, {(2, "place")}))
    assert v["certified"] and v["band"] == [-0.03, 0.0]
    # a dx offset failing kills the band
    assert not C.verdict(True, *_recs(C, {(3, "place")}))["certified"]


def test_verdict_cube15_record(C):
    """cube15's stored certificate (8/10 picks, 6/10 places: uncertified) is reproduced from its records."""
    recs = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "v101", "grasp", "certify.jsonl"))]
    r = [x for x in recs if x["kind"] == "cube15"]; picks = [x for x in r if x.get("stage") != "place"][-10:]; places = [x for x in r if x.get("stage") == "place"][-10:]
    stored = json.load(open(os.path.join(HERE, "..", "results", "v101", "grasp", "CERTIFIED.json")))["cube15"]
    v = C.verdict(True, picks, places, stored["reason"], stored["grasp_type"])
    assert v == stored


def test_dry_run_left(tmp_path):
    """PINCH_SIDE=left CERT_DRY=1 lists the mirrored jobs and writes nothing."""
    src = os.path.join(HERE, "..", "src"); before = sorted(os.listdir(os.path.dirname(CERT)))
    out = subprocess.run([sys.executable, CERT, "block42"], cwd=src, env=dict(os.environ, PINCH_SIDE="left", CERT_DRY="1"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    jobs = [l.split() for l in out.stdout.splitlines() if l.startswith("JOB")]
    assert len(jobs) == 20 and all(j[1] == "left" and j[-1] == "certify_left.jsonl" for j in jobs)
    assert any(j[3] == "place" and "0.0,-0.16" in j for j in jobs)
    assert sorted(os.listdir(os.path.dirname(CERT))) == before


def test_tagged_run_never_feeds_the_catalog():
    """CERT_TAG output files are not the ones catalog_ext loads (a bias measurement on cube2 must not certify it for the generator)."""
    src = os.path.join(HERE, "..", "src")
    out = subprocess.run([sys.executable, CERT, "cube2"], cwd=src, env=dict(os.environ, CERT_TAG="aimchk", CERT_DRY="1", PINCH_SIDE="right"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert all(l.split()[-1] == "certify_aimchk.jsonl" for l in out.stdout.splitlines() if l.startswith("JOB"))
    from engine import catalog_ext as CX
    assert "aimchk" not in CX.CERT_FILE and not CX.CERT_FILE.endswith("_aimchk.json")


# ---------------------------------------------------------------- 2026-11-23: plans derived in their own child (CERT_PLAN_ISOLATE=1)
def test_plan_file_names_follow_the_side():
    from engine import object_path as OP, precision_pinch as PP
    assert OP.plan_file("cube25") == f"{OP.OUT}/plan_cube25{'' if PP.SIDE == 'right' else '_' + PP.SIDE}.json"


class _Pool:
    """Stands in for a spawned pool: runs the function here (the plumbing, not the isolation, is under test)."""
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def apply(self, fn, args): return fn(*args)


@pytest.mark.parametrize("isolate", [False, True])
def test_derive_records_the_plan_and_its_peak(C, monkeypatch, tmp_path, isolate):
    f = tmp_path / "plan_cube2.json"; calls = []
    monkeypatch.setattr(C.OP, "plan_file", lambda nm: str(tmp_path / f"plan_{nm}.json"))
    def load(nm, force=False):
        calls.append(nm)
        if not f.exists(): f.write_text(json.dumps(dict(feasible=True, grasp_type="pinch")))
        return json.loads(f.read_text())
    monkeypatch.setattr(C.OP, "load_plan", load)
    if isolate: monkeypatch.setenv("CERT_PLAN_ISOLATE", "1")
    else: monkeypatch.delenv("CERT_PLAN_ISOLATE", raising=False)
    import multiprocessing as mp
    monkeypatch.setattr(mp, "get_context", lambda *_: type("Ctx", (), dict(Pool=_Pool))())
    P, info = C.derive("cube2")
    assert P["feasible"] and info["existed"] is False and info["feasible"] and info["isolated"] is isolate and info["plan_rss_mb"] > 0
    P, info = C.derive("cube2"); assert info["existed"] is True


def test_derive_reports_a_failed_plan(C, monkeypatch, tmp_path):
    monkeypatch.setattr(C.OP, "plan_file", lambda nm: str(tmp_path / f"plan_{nm}.json"))
    def boom(nm, force=False): raise RuntimeError("no node")
    monkeypatch.setattr(C.OP, "load_plan", boom); monkeypatch.delenv("CERT_PLAN_ISOLATE", raising=False)
    P, info = C.derive("cube2"); assert P["feasible"] is False and "no node" in P["reason"] and info["feasible"] is False


# ---------------------------------------------------------------- 2026-11-23: portable (CERT_OUT) and the platform's memory gate
def test_cert_out_writes_one_folder_and_refuses_records(C, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "OD", str(tmp_path)); monkeypatch.setattr(C, "CF", str(tmp_path / f"CERTIFIED{C.SFX}.json")); monkeypatch.setenv("CERT_OUT", str(tmp_path))
    monkeypatch.setattr(C, "derive", lambda nm: (dict(feasible=True, grasp_type="pinch"), dict(kind_plan=nm, side="right", existed=True, isolated=True, feasible=True, plan_rss_mb=500.0)))
    monkeypatch.setattr(C, "run", lambda kind, nm, dt, pt, pl=None: (True, [], 0.008 if pl else None, 700.0, [0.0, 0.008] if pl else None))
    for k in ("CERT_DRY", "CERT_YAW", "CERT_YAW_ALIGN", "CERT_YAW_HALF"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "argv", ["x", "cube2"]); C.main()
    names = sorted(os.listdir(tmp_path)); assert names == sorted([f"CERTIFIED{C.SFX}.json", f"certify{C.SFX}.jsonl", f"plans{C.SFX}.jsonl"])
    cert = json.load(open(tmp_path / f"CERTIFIED{C.SFX}.json"))["cube2"]; assert cert["certified"] and cert["plan"]["plan_rss_mb"] == 500.0
    assert len(open(tmp_path / f"certify{C.SFX}.jsonl").readlines()) == 20
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 3


def test_gate_is_the_platform_s(C, monkeypatch):
    seen = []
    monkeypatch.setenv("CERT_MEMGATE", "1"); monkeypatch.setattr(C, "_wait_fn", lambda: (lambda: seen.append(1))); C._gate(); assert seen == [1]
    src = open(C.__file__).read(); assert '"ab_combo.py"' in src and 'sys.platform == "darwin"' in src


# ---------------------------------------------------------------- 2026-11-23: the sizing pilot (CERT_PILOT=1; LEFT_PREREG.md)
@pytest.mark.parametrize("plan_rss, run_rss, cap, code", [(500.0, 800.0, "1600", 0), (500.0, 1200.0, "1600", 7), (500.0, 0.0, "1600", 10), (500.0, 800.0, None, 0)])
def test_pilot_sizes_one_place_run(C, monkeypatch, tmp_path, capsys, plan_rss, run_rss, cap, code):
    monkeypatch.setattr(C, "OD", str(tmp_path)); monkeypatch.setenv("CERT_PILOT", "1"); monkeypatch.setenv("CERT_ISOLATE", "1"); monkeypatch.setenv("CERT_PLAN_ISOLATE", "1")
    if cap: monkeypatch.setenv("CERT_CAP_MIB", cap)
    else: monkeypatch.delenv("CERT_CAP_MIB", raising=False)
    for k in ("CERT_DRY", "CERT_YAW", "CERT_YAW_ALIGN", "CERT_YAW_HALF"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(C, "derive", lambda nm: (dict(feasible=True), dict(kind_plan=nm, feasible=True, plan_rss_mb=plan_rss, existed=False, isolated=True)))
    seen = []
    monkeypatch.setattr(C, "run", lambda kind, nm, dt, pt, pl=None: seen.append((kind, nm, dt, pt, pl)) or (True, [], 0.006, run_rss, [0.0, 0.006]))
    monkeypatch.setattr(C, "_rss", lambda: 135.0); monkeypatch.setattr(sys, "argv", ["x", "cube2", "cube35"])
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == code and seen == [("cube2", "cube2", 1e-3, dict(C.PERTS[0], yaw=0.0), "0.0,0.16")]
    rec = json.loads(open(tmp_path / f"pilot{C.SFX}.jsonl").read()); assert rec["child_mib"] == max(plan_rss, run_rss) and rec["parent_mib"] == 135.0
    assert f"max {0.8*float(cap or 1200)}" in capsys.readouterr().out          # the gate is read from CERT_CAP_MIB at run time


def test_pilot_needs_isolation(C, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "OD", str(tmp_path)); monkeypatch.setenv("CERT_PILOT", "1"); monkeypatch.delenv("CERT_PLAN_ISOLATE", raising=False); monkeypatch.setenv("CERT_ISOLATE", "1")
    monkeypatch.setattr(sys, "argv", ["x", "cube2"])
    with pytest.raises(SystemExit) as e: C.main()
    assert e.value.code == 10
