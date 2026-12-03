"""Body spec v1: schema, derivation, capabilities, drafting from a bare MJCF."""
import os, pytest
from pathlib import Path

TOYS = ["toy_arm", "toy_quad", "toy_quadrotor", "toy_diffdrive"]


def test_toys_are_on_the_search_path_and_valid():
    from movement_law.spec import list_specs, get_spec, validate
    names = {n for n, _ in list_specs()}
    for t in TOYS:
        assert t in names
        assert validate(get_spec(t)[0]) == [], t


@pytest.mark.parametrize("name,base,support,caps", [
    ("toy_arm", "fixed", "fixed_base", {"arm", "effector", "grasp", "fixed_support", "actuator:position"}),
    ("toy_quad", "floating", "legged", {"legged", "legs:4", "statically_stable_stance", "actuator:torque"}),
    ("toy_quadrotor", "floating", "aerial", {"aerial", "actuator:thrust"}),
    ("toy_diffdrive", "floating", "wheeled", {"wheeled", "actuator:velocity"}),
])
def test_derived_body(name, base, support, caps):
    from movement_law.spec import load_body
    b = load_body(name); m = b.fresh_model(1e-3)
    assert b.check(m) == []
    assert (b.base_type, b.support_mode) == (base, support)
    assert caps <= b.capabilities(m)
    rows = b.actuators(m)
    assert len(rows) == m.nu and all(r.rated is None or r.rated > 0 for r in rows)
    assert abs(m.opt.timestep - 1e-3) < 1e-15


def test_actuator_types_classified():
    from movement_law.spec import load_body
    t = {n: {r.type for r in load_body(n).actuators()} for n in TOYS}
    assert t["toy_arm"] == {"position"} and t["toy_quad"] == {"torque"} and t["toy_quadrotor"] == {"thrust"} and t["toy_diffdrive"] == {"velocity"}


@pytest.mark.parametrize("name", TOYS)
def test_draft_from_bare_mjcf_recovers_the_form_factor(name):
    from movement_law.spec import load_body, draft_spec
    b = load_body(name); raw = draft_spec(b.mjcf)
    d = load_body(b.mjcf)                         # a bare XML path loads as an in-memory draft
    assert d.draft and raw["base"]["type"] == b.base_type and raw["support"]["mode"] == b.support_mode


def test_write_draft_never_overwrites_silently(tmp_path):
    from movement_law.spec import load_body, write_draft
    xml = load_body("toy_arm").mjcf; out = tmp_path / "arm" / "body.yaml"
    write_draft(xml, out)
    assert out.read_text().startswith("# body spec DRAFT")
    with pytest.raises(FileExistsError): write_draft(xml, out)
    write_draft(xml, out, overwrite=True)
    att = list((out.parent / "_attic").iterdir())
    assert len(att) == 1 and out.exists()       # the old draft was moved, not deleted


def test_spec_path_env(tmp_path, monkeypatch):
    from movement_law.spec import load_body, write_draft, list_specs
    xml = load_body("toy_quad").mjcf
    write_draft(xml, tmp_path / "mydog" / "body.yaml", name="mydog")
    monkeypatch.setenv("MOVEMENT_LAW_SPEC_PATH", str(tmp_path))
    assert "mydog" in {n for n, _ in list_specs()}
    assert load_body("mydog").support_mode == "legged"


def test_v0_humanoid_specs_still_validate():
    from movement_law.spec import list_specs, get_spec, validate
    for n, p in list_specs():
        if p.endswith(".yaml") and "/spec/bodies/" in p:
            assert validate(get_spec(n)[0]) == [], n


def test_check_flags_initial_self_contact(tmp_path):
    """the toy arm once shipped with its base cylinder overlapping the turret: check() must catch that class of error."""
    from movement_law.spec import load_body
    src = Path(load_body("toy_arm").mjcf).read_text()
    bad = src.replace('<geom type="cylinder" size="0.05 0.015"', '<geom type="cylinder" size="0.05 0.06"')
    assert bad != src
    (tmp_path / "model.xml").write_text(bad)
    y = Path(load_body("toy_arm").spec_file).read_text()
    (tmp_path / "body.yaml").write_text(y)
    probs = load_body(str(tmp_path / "body.yaml")).check()
    assert any("initial self-contact" in p for p in probs), probs


def test_invented_numbers_only_in_drafts():
    from movement_law.spec import validate, get_spec
    import copy
    raw = copy.deepcopy(get_spec("toy_quad")[0])
    raw["actuators"] = [dict(name="fl_knee", rated_torque=dict(value=10, src="guess", tag="INVENTED"))]
    assert any("INVENTED" in p for p in validate(raw))
    raw["draft"] = {"derived_by": "test"}
    assert validate(raw) == []
