"""The left hand's certificates in run_wide (2026-11-23, written before the code; LEFT_PREREG.md). (1) A raised pick is checked against
the certificate of the HAND that makes it: a left-hand raised pick needs raised_cert_left.json (before: the right hand's certificate
passed it). (2) WIDE_LEFT_CERT=1 (opt-in): a left-hand step whose kind the left certification (CERTIFIED_left.json) does not certify is
refused in physics, as an uncertified raised pick is; off, nothing changes. Plan-only runs are unchanged either way. Scripted kinematic
stand-in (exact landings); no plant."""
import json
import numpy as np
import pytest
from engine import task_wide as TW, wide_kin as WK, catalog_ext as CX, task_rearrange  # noqa: F401


class Exact(WK.Kin):
    def __init__(self): super().__init__(seed=0, eps=0.0)
    def landing(self, cls, yaw_deg, dt, side="right"): return np.zeros(2), float(yaw_deg)


SWAP9 = TW.GENERATORS["wide4"](9, 92)          # swap_tops: its one left-hand step is a raised pick of a cube at level 2
SUSS5 = TW.GENERATORS["wide4"](5, 92)          # sussman: left-hand steps that are not raised picks (cube25)


def cert(path, combos):
    path.write_text(json.dumps(dict(combos={f"{k}:x{i}": dict(kind=k, level=l, n=10, passed=10, certified=c) for i, (k, l, c) in enumerate(combos)}))); return str(path)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.delenv("WIDE_PLAN", raising=False); monkeypatch.delenv("WIDE_RAISED_PICK", raising=False)
    for k in ("STACK_CHECK", "RELAY_LOOSE", "CHAIN_SEARCH", "LANDING_CLEAR", "DROP_CHECK", "RELEASE_CHECK", "RECOVER", "RESEAT", "RECOVER_REARR", "LEFT_CERT"): monkeypatch.setattr(TW, k, False)
    every = [(k, l, True) for k in ("cube", "cube25", "cube2") for l in (2, 3)]
    monkeypatch.setattr(TW, "RAISED_CERT", cert(tmp_path / "right.json", every)); monkeypatch.setattr(TW, "RAISED_CERT_LEFT", str(tmp_path / "none.json"))
    monkeypatch.setattr(CX, "CERTIFIED_LEFT", [])


def run(spec):
    with WK.patched(Exact()): return TW.run_wide(spec, 1e-3, seed=0, verbose=False)


def first_fail(r): return next((s for s in r["steps"] if not s["ok"]), None)


def test_raised_certified_reads_the_hand_s_certificate(tmp_path, monkeypatch):
    assert TW.raised_certified("cube", 2) and not TW.raised_certified("cube", 2, side="left")
    monkeypatch.setattr(TW, "RAISED_CERT_LEFT", cert(tmp_path / "left.json", [("cube", 2, True), ("cube25", 2, False)]))
    assert TW.raised_certified("cube", 2, side="left") and not TW.raised_certified("cube25", 2, side="left") and not TW.raised_certified("cube", 3, side="left")


def test_a_left_raised_pick_needs_the_left_certificate(tmp_path, monkeypatch):
    f = first_fail(run(SWAP9)); assert f is not None and "raised pick not certified" in f["reasons"][0] and "left hand" in f["reasons"][0]
    monkeypatch.setattr(TW, "RAISED_CERT_LEFT", cert(tmp_path / "left.json", [("cube", 2, True)]))
    r = run(SWAP9); assert r["ok"], first_fail(r)


def test_the_dev_override_still_runs_it(monkeypatch):
    monkeypatch.setenv("WIDE_RAISED_PICK", "1"); r = run(SWAP9); assert r["ok"], first_fail(r)


def test_left_cert_gate_is_opt_in():
    r = run(SUSS5); assert r["ok"], first_fail(r)                                # off: left steps run without a left certificate


def test_left_cert_gate_refuses_an_uncertified_left_step(monkeypatch):
    monkeypatch.setattr(TW, "LEFT_CERT", True)
    r = run(SUSS5); f = first_fail(r)
    assert not r["ok"] and f["reasons"][0].startswith("left hand not certified for cube25") and all(s["ok"] for s in r["steps"][:-1])
    monkeypatch.setattr(CX, "CERTIFIED_LEFT", ["cube25"]); r = run(SUSS5); assert r["ok"], first_fail(r)


def test_plan_only_unchanged(monkeypatch, tmp_path):
    out = []
    for on in (False, True):
        monkeypatch.setattr(TW, "LEFT_CERT", on); r = TW.run_wide(SWAP9, plan_only=True, verbose=False)
        out.append(json.dumps(dict(plan=r["plan"], steps=r["steps"]), default=float, sort_keys=True))
    assert out[0] == out[1]


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_LEFT_CERT" in open(v1.__file__).read()
