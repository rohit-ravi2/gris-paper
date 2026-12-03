"""Vacuity screen: a goal that a null controller also satisfies certifies nothing."""
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.skills import evidence as E, catalog as C


def test_reach_is_non_vacuous():
    r = vacuity("toy_arm", "reach")
    assert r["skill_ok"] and r["non_vacuous"] and r["verified"] and set(r["nulls"]) == set(NULLS)


def test_land_v2_requires_being_airborne():
    r = vacuity("toy_quadrotor", "land")
    assert r["verified"], r
    assert any("never airborne" in x for x in r["null_reasons"]["ctrl0"])


def test_vacuous_goal_is_flagged():
    """stand_push on toy_quad: a stiff joint hold also survives the push (flagged, not hidden)."""
    r = vacuity("toy_quad", "stand_push")
    assert r["skill_ok"] and r["nulls"]["hold"] and not r["verified"]


def test_evidence_covers_every_movement_law_skill():
    ev = E.load()
    for s in S.list_skills():
        if s.backend != "movement_law" or not getattr(s.build, "__module__", "").startswith("movement_law."): continue
        assert E.status(s, ev) in ("verified", "vacuous", "fails"), (s.name, E.status(s, ev))


def test_catalog_reports_evidence():
    s = C.summary()
    assert s["verified"] + s["vacuous"] <= s["implemented"]
    for e in C.entries():
        if e.status == "implemented" and e.evidence in ("verified", "vacuous"): assert e.evidence_body
