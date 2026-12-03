"""Skill catalog: >= 150 distinct cells, every registered skill is a distinct implemented cell, the generated doc is current."""
import collections, os
from movement_law import skills as S
from movement_law.skills import catalog as C


def test_catalog_size_and_uniqueness():
    es = C.entries(); assert len(es) >= 150
    assert not [k for k, v in collections.Counter(e.key() for e in es).items() if v > 1]
    assert not [k for k, v in collections.Counter(e.id for e in es).items() if v > 1]
    assert all(e.form in C.FORMS for e in es)


def test_registered_skills_are_distinct_implemented_cells():
    keys = collections.Counter((s.effect, s.contact_mode, C.form_of(s)) for s in S.list_skills()
                               if getattr(s.build, "__module__", "").startswith("movement_law.") or s.backend != "movement_law")
    assert not [k for k, v in keys.items() if v > 1], keys
    impl = {e.skill for e in C.entries() if e.status == "implemented"}
    bundled = [s.name for s in S.list_skills() if getattr(s.build, "__module__", "").startswith("movement_law.") or s.backend != "movement_law"]
    assert set(bundled) <= impl, set(bundled) - impl


def test_generated_doc_is_current():
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "framework", "SKILL_CATALOG.md")
    assert open(p).read() == C.markdown(), "regenerate: mlaw catalog --markdown > docs/framework/SKILL_CATALOG.md"


def test_cli_catalog(capsys):
    from movement_law.mlaw import main
    assert main(["catalog"]) == 0
    assert "catalog cells" in capsys.readouterr().out
