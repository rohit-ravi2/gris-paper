"""The left certificates as a VERSIONED catalog (2026-11-23, Rohit: the frozen catalog is never changed in place). results/v101/grasp/
catalog_left_v2/ holds LEFT_PREREG's certificates unchanged; catalog_ext reads them only with WIDE_LEFT_CERT=1 (with it: wide2's two-way
kinds, the left-step gate, the left raised-pick certificate). Off: the left side is empty and the generator hash is the frozen v1
(425a47c84031385b); on: the recorded v2_left hash. Written before the code. No plant."""
import hashlib, json, os, subprocess, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "src"); G = os.path.join(HERE, "..", "results", "v101", "grasp")
PROBE = ("from engine import task_wide as TW, catalog_ext as CX, v1 as V; import json; "
         "print(json.dumps(dict(left=sorted(CX.CERTIFIED_LEFT), two_way=TW.two_way_kinds(), hash=V.generator_hash_wide(), version=V.generator_version(), "
         "gate=TW.LEFT_CERT, raised_l3=TW.raised_certified('cube25', 3, side='left'), raised_cyl=TW.raised_certified('cyl25', 2, side='left'))))")


def state(on):
    env = {k: v for k, v in os.environ.items() if k != "WIDE_LEFT_CERT"}
    if on: env["WIDE_LEFT_CERT"] = "1"
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=SRC, env=dict(env, PYTHONPATH=SRC), capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


LEFT6 = ["block32", "block42", "cube", "cube2", "cube25", "cube35"]


def test_off_is_the_frozen_catalog():
    s = state(False)
    assert s == dict(left=[], two_way=[], hash="425a47c84031385b", version="v1", gate=False, raised_l3=False, raised_cyl=False)


def test_on_reads_the_versioned_catalog():
    from engine import v1 as V
    s = state(True)
    assert s["left"] == LEFT6 and s["two_way"] == LEFT6 and s["gate"] is True and s["raised_l3"] is True and s["raised_cyl"] is False
    assert s["version"] == "v2_left" and s["hash"] == V.WIDE_HASHES["v2_left"] != V.WIDE_HASHES["v1"] == "425a47c84031385b"


def test_versioned_files_are_the_graded_certificates_unchanged():
    C = os.path.join(G, "catalog_left_v2"); ver = json.load(open(os.path.join(C, "VERSION.json")))
    for f, src in (("CERTIFIED_left.json", "left_rpc/cert/CERTIFIED_left.json"), ("raised_cert_left.json", "left_rpc/raised/raised_cert_left.json")):
        a, b = open(os.path.join(C, f), "rb").read(), open(os.path.join(G, src), "rb").read()
        assert a == b and ver["files"][f]["sha256"] == hashlib.sha256(a).hexdigest() and ver["files"][f]["source"] == f"results/v101/grasp/{src}"
    assert ver["source_pin"].startswith("53f5d714") and ver["generator_hash"] == "v2_left"
    assert not os.path.exists(os.path.join(G, "CERTIFIED_left.json")) and not os.path.exists(os.path.join(G, "raised_cert_left.json"))      # never in place


def test_runtime_switch_matches_a_fresh_process(monkeypatch):
    """TW.left_catalog(on) (the A/B's arm switch in its parent) gives what a process started with or without the flag gives."""
    from engine import task_wide as TW, catalog_ext as CX, v1 as V
    for on in (True, False):
        TW.left_catalog(on); s = state(on)
        assert sorted(CX.CERTIFIED_LEFT) == s["left"] and TW.two_way_kinds() == s["two_way"] and V.generator_hash_wide() == s["hash"] and TW.LEFT_CERT is on
        assert TW.raised_certified("cube25", 3, side="left") is s["raised_l3"]
    assert os.environ.get("WIDE_LEFT_CERT") in (None, "0")          # the switch does not touch the environment (the A/B sets it for children)
