"""movement_law.spec is the canonical model reader. This cross-check keeps the bodies lane's adapter derivation
(src/bodyspec/adapters/mjcf.py, to be retired) in agreement with it on every merged Menagerie spec: same actuator set,
same DERIVED rating (force limit x |gear|, min with the joint actuatorfrcrange)."""
import os, glob, pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
MEN = os.path.join(ROOT, "models", "menagerie")


@pytest.mark.skipif(not os.path.isdir(MEN), reason="Menagerie models not fetched (models/fetch_menagerie.sh)")
def test_derived_ratings_agree_with_bodies_adapter():
    from movement_law.spec import load_body
    from bodyspec.adapters import mjcf as A
    bad = []
    for p in sorted(glob.glob(os.path.join(ROOT, "spec", "bodies", "*", "body.yaml"))):
        b = load_body(p); m = b.fresh_model()
        mine = {r.index: r for r in b.actuators(m)}
        assert len(mine) == m.nu
        for a in range(m.nu):
            row = A.actuator_row(m, a); r = mine[a]
            if row.get("transmission") != "joint" or r.rated_tag != "DERIVED": continue
            theirs = row.get("rated")
            if theirs is None or r.rated is None:
                if (theirs is None) != (r.rated is None): bad.append((b.name, r.name, r.rated, theirs))
            elif abs(theirs - r.rated) > 1e-9 * max(1.0, theirs): bad.append((b.name, r.name, r.rated, theirs))
    assert not bad, bad[:20]
