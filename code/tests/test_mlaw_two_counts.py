"""The catalog always reports cells AND distinct behaviours together (Rohit, 2026-11-23: S1-S3 counting rules unsettled)."""
from movement_law.skills import catalog as C


def test_two_counts_consistent():
    s = C.summary(); es = C.entries()
    assert s["behaviours_implemented"] + s["variant_cells"] == s["implemented"]
    assert s["behaviours_verified"] <= s["verified"] and s["behaviours_implemented"] <= s["behaviours_total"] <= s["total"]
    for e in es:
        if e.skill.endswith(("_legged", "_dual")): assert e.variant_of, e.id      # wrappers never count as new behaviours


def test_both_counts_in_cli_and_markdown():
    line = C.counts_line(); md = C.markdown()
    for txt in (line, md):
        assert "catalog cells" in txt and "distinct behaviours" in txt
