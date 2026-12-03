"""Extended body specs (spec/bodies/<id>/body.yaml): structure, provenance and core-loader compatibility. Pure Python, no mujoco."""
import os, sys, json, glob
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
from bodyspec.adapters import spec as S
import bodyspec as BS

IDS = S.ids()
REQUIRED_CATEGORIES = {"humanoid", "quadruped", "biped", "arm", "dual_arm", "mobile_manipulator", "hand", "gripper", "wheeled", "aerial"}


def test_index_covers_every_form_factor():
    cats = {S.get(i).category for i in IDS}
    assert cats == REQUIRED_CATEGORIES, cats
    assert len(IDS) >= 40


def test_core_index_untouched():
    """The lead's loader indexes only spec/bodies/*.yaml: none of the new bodies may leak into it."""
    BS.clear_cache()
    assert set(BS.names()) == {"G1", "G1H", "H1", "Apollo", "T1"}


@pytest.mark.parametrize("bid", IDS)
def test_spec_valid_and_projects_to_v0(bid):
    b = S.get(bid)
    assert S.validate_ext(b.file_raw) == []
    assert BS.validate(S.project_v0(b.raw)) == []          # v0 projection is valid for the core BodySpec
    assert b.core.name == bid
    assert os.path.exists(b.mjcf), b.mjcf
    assert b.raw["tuned"] == {}
    assert b.raw["smoke"]["expect"] in S.SMOKE_EXPECT


@pytest.mark.parametrize("bid", IDS)
def test_license_recorded(bid):
    b = S.get(bid); lic = json.load(open(os.path.join(S.REPO, "models", "licenses.json")))
    rows = {r["folder"]: r for r in lic["rows"]}
    folder = b.raw["model"]["menagerie_folder"]
    assert folder in rows
    assert rows[folder]["license"] in b.raw["model"]["license"]
    assert "NON-COMMERCIAL" not in " ".join(rows[folder]["flags"])


def test_rated_speed_provenance_and_lookup():
    go2 = S.get("unitree_go2")
    assert go2.speed_for("FL_calf_joint")["value"] == 15.70
    assert go2.speed_for("RR_hip_joint")["tag"] == "CITED"
    assert S.get("franka_emika_panda").speed_for("joint1")["value"] == 2.175 and "franka_ros@" in S.get("franka_emika_panda").speed_for("joint1")["src"]
    assert S.get("boston_dynamics_spot").speed_for("fl_kn") is None     # uncited: OVERSPEED gate disclosed off
    for i in S.ids():                                                   # every body states its speed provenance
        st = S.get(i).file_raw.get("rated_speed_status", ""); assert st.startswith(("CITED", "UNCITED")), i


def test_ext_validation_rejects_bad_specs():
    raw = dict(S.get("unitree_go2").raw)
    bad = dict(raw, support={"mode": "wheeled"}); assert any("wheels" in e for e in S.validate_ext(bad))
    bad = dict(raw, category="aerial"); assert any("aerial" in e for e in S.validate_ext(bad))
    bad = dict(raw, tuned={"x": 1}); assert any("tuned" in e for e in S.validate_ext(bad))
    bad = dict(raw, rated_speed={"hip": {"value": 1}}); assert any("provenance" in e for e in S.validate_ext(bad))


def test_vendored_menagerie_pinned_and_clean():
    import subprocess
    men = os.path.join(S.REPO, "models", "menagerie")
    pin = open(os.path.join(S.REPO, "models", "MENAGERIE_PIN")).read().split()[0]
    assert subprocess.check_output(["git", "-C", men, "rev-parse", "HEAD"], text=True).strip() == pin
    assert subprocess.check_output(["git", "-C", men, "status", "--porcelain"], text=True).strip() == ""
