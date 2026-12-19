# SPDX-License-Identifier: Apache-2.0
"""The gpuwm versions this release supports are one file, and the code and the pages say the same thing.

THE BREAKAGE THIS PREVENTS: 0.7.7 stated its engine in five places that had drifted apart. The manual said it described
"gpuwm 3.0.14" while 3.0.15 was published, the reference chapter said an engine not yet measured "is never resolved
onto" while the range took any 3.x, and the two features that need a newer gpuwm than the minimum were named in none.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from hexcore import doctor, engine_pin, init_sources

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REFERENCE = ROOT / "docs" / "manual" / "09-reference.md"


def _page(path: Path) -> str:
    if not path.is_file():
        pytest.skip(f"{path.name} is not in this tree")
    return path.read_text(encoding="utf-8")


def test_the_minimum_the_range_and_the_list_agree():
    tested = engine_pin.supported_versions()
    assert engine_pin.GPUWM_INSTALL_MINIMUM == engine_pin.ENGINE_SUPPORT["install_minimum"] == tested[0]
    assert list(tested) == sorted(tested, key=engine_pin._key)
    assert engine_pin.gpuwm_requirement().startswith(f"gpuwm>={tested[0]},<")
    ceiling = engine_pin._key(engine_pin.gpuwm_ceiling())
    for version in (*tested, "3.0.99", "3.1.0"):   # no 3.x is shut out
        assert engine_pin._key(version) < ceiling
    for row in engine_pin.ENGINE_SUPPORT["features"]:
        assert engine_pin._key(tested[0]) < engine_pin._key(row["needs"]) <= engine_pin._key(tested[-1]), row["id"]


@pytest.mark.parametrize("path", [README, REFERENCE], ids=["README", "manual 9.6"])
def test_the_pages_quote_the_sentence(path):
    assert engine_pin.support_sentence() in re.sub(r"\s+", " ", _page(path))


def test_the_manual_quotes_the_feature_table():
    assert engine_pin.support_table() in _page(REFERENCE)


def test_every_check_that_names_a_version_takes_it_from_the_file(monkeypatch):
    needs = engine_pin.feature_needs
    rows = [row for row in init_sources.load_table()["sources"] if row.get("ruc_soil_needs_gpuwm")]
    assert rows and {row["ruc_soil_needs_gpuwm"] for row in rows} == {needs("icon-ruc-soil")}

    import importlib.util

    from hexcore.cuda_suite_physics_v841 import unnumbered_convective_ice
    from hexcore.ensemble_products import _percentiles_absent

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "gpuwm.core.fed_numbers" else real(name, *a))
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "3.0.15")
    for text, feature in ((unnumbered_convective_ice({"mp_physics": 50, "cu_physics": 3}), "p3-convective-number"),
                          (_percentiles_absent(), "ensemble-percentiles")):
        assert f"gpuwm {needs(feature)} or later" in text and "this install has gpuwm 3.0.15" in text
    with pytest.raises(KeyError):
        needs("no-such-feature")


def test_the_file_is_true_of_the_installed_engine():
    """On each engine the suite runs on: what the file calls missing is missing, and what it calls present is there."""
    from importlib.util import find_spec

    installed = engine_pin.installed_version()
    if installed is None:
        pytest.skip("no gpuwm distribution is installed")
    from gpuwm.ensemble import batch_products

    land = find_spec("gpuwm.core.noahmp_gfs")
    present = {"p3-convective-number": find_spec("gpuwm.core.fed_numbers") is not None,
               "gfs-v17-land-heat": land is not None and "def land_heat(" in Path(land.origin).read_text(encoding="utf-8"),
               "ensemble-percentiles": hasattr(batch_products, "PERCENTILE_LEVELS"),
               "roster-patterns": find_spec("gpuwm.ensemble.roster") is not None}
    missing = {row["id"] for row in engine_pin.features_missing_on(installed)}
    assert {name for name, there in present.items() if not there} == missing & set(present), installed


@pytest.mark.parametrize("version, words, features", [
    ("3.0.14", "tested with this release; 5 features need a newer gpuwm",
     {"p3-convective-number", "gfs-v17-land-heat", "ensemble-percentiles", "icon-ruc-soil", "roster-patterns"}),
    ("3.0.15", "tested with this release; 3 features need a newer gpuwm",
     {"p3-convective-number", "gfs-v17-land-heat", "ensemble-percentiles"}),
    ("3.0.16", "tested with this release.", set()),
    ("3.0.17", "tested with this release.", set()),
    ("3.0.16+local.1", "tested with this release.", set()),
    ("3.1.0", "nothing is refused for that", set()),
])
def test_doctor_says_what_the_installed_engine_is_too_old_for(version, words, features):
    finding = doctor._check_engine_support(version)
    assert finding.status == doctor.INFO and not finding.required
    assert words in finding.detail, finding.detail
    assert set(finding.evidence["too_old_for"]) == features
    assert bool(finding.remedy) is bool(features)


def test_doctor_names_an_engine_under_the_minimum():
    assert f"older than this release's minimum, {engine_pin.gpuwm_floor()}" in doctor._check_engine_support("3.0.13").detail


def test_the_file_is_the_schema_the_reader_expects():
    document = json.loads(engine_pin.SUPPORT_FILE.read_text(encoding="utf-8"))
    assert document["schema"] == "gpuwm-hex.engine-support/v1"
    assert all(set(row) == {"version", "published"} for row in document["supported"])
    assert all(set(row) == {"id", "feature", "needs", "older"} for row in document["features"])


def test_every_published_engine_it_supports_is_a_measured_row():
    """THE BREAKAGE (0.7.8 final pass, HX3, 15 Dec 2026): the support file named published gpuwm 3.0.15 while the
    measured table stopped at 3.0.14, so the release check found no measurement for the engine pip installs by
    default, and doctor could not name its moved seam files."""
    for row in engine_pin.ENGINE_SUPPORT["supported"]:
        if row["published"]:
            measured = engine_pin.engine(row["version"])
            assert measured is not None and measured.on_pypi, row["version"]


def test_an_installed_published_engine_is_named_by_its_row():
    installed = engine_pin.installed_version()
    published = {row["version"] for row in engine_pin.ENGINE_SUPPORT["supported"] if row["published"]}
    if installed not in published:
        pytest.skip(f"gpuwm {installed} is not a published engine this release lists")
    inspection = engine_pin.inspect_seam(engine_pin.installed_root())
    row = engine_pin.engine(installed)
    assert inspection.absent == () and inspection.moved == row.moved
    assert engine_pin.version_from_moved(inspection.moved) in (installed, None)
    record = engine_pin.measured_row_record(inspection)
    assert record["declared_engine_version"] == installed and record["moved_from_pin"] == list(row.moved)
