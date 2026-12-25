"""Hex asks the installed gpuwm where its programs are: gpuwm 3.0.20 moves them out of its own package folder."""
import sys
import types

import pytest

from hexcore import engines


def program(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("#!/bin/sh\n")
    (folder / name).chmod(0o755)
    return folder / name


@pytest.fixture
def moved(tmp_path, monkeypatch):
    """A gpuwm whose package holds no program: they lie in a package of their own, and gpuwm.bridges says where."""
    package, native = tmp_path / "site/gpuwm", tmp_path / "site/gpuwm_native/bin"
    for name in ("grib2_inventory", "grib2_dump", "rw_wrfbatch", "rw_mpas_static"):
        program(native, name)
    known = ("grib2_inventory", "grib2_dump")

    def find_bridge(name):
        if name not in known:
            raise ValueError(f"unknown bridge executable {name!r}")
        return native / name

    bridges = types.ModuleType("gpuwm.bridges")
    bridges.find_bridge, bridges.packaged_bridge_dir = find_bridge, lambda: native
    monkeypatch.setitem(sys.modules, "gpuwm.bridges", bridges)
    monkeypatch.setattr(engines, "_gpuwm_package_dir", lambda: package)
    monkeypatch.delenv("GPUWM_BRIDGE_DIR", raising=False)
    return package, native


def test_every_reader_finds_a_program_that_moved(moved):
    from hexcore import hrrr_surface_carry
    from hexcore.hillclimb import bench_truth
    package, native = moved
    assert hrrr_surface_carry.bridge("grib2_dump") == native / "grib2_dump"
    assert bench_truth.bridges() == {"inventory": native / "grib2_inventory", "dump": native / "grib2_dump"}
    assert engines.gpuwm_program("rw_wrfbatch") == native / "rw_wrfbatch"          # no row in gpuwm's ladder
    assert engines.gpuwm_program("no_such_program") is None
    for spec in (engines.STATIC, engines.INIT_RRFS):
        assert native / engines.executable_name(spec.name) in engines._directory_candidates(spec)


def test_the_comparator_is_found_where_gpuwm_keeps_it(moved, monkeypatch):
    from hexcore import verify_mpas
    _, native = moved
    (native / "rw_mpas_static").write_text(f"#!/bin/sh\necho '{verify_mpas.ABI}'\n")
    monkeypatch.setattr(verify_mpas, "__file__", str(native / "none/verify_mpas.py"))
    assert verify_mpas.installed_comparator() == native / "rw_mpas_static"


def test_an_older_gpuwm_is_read_where_it_keeps_them(tmp_path, monkeypatch):
    package = tmp_path / "site/gpuwm"
    old = program(package / "libexec/bridges", "rw_wrfbatch")
    bridges = types.ModuleType("gpuwm.bridges")
    bridges.find_bridge = lambda name: (_ for _ in ()).throw(ValueError(name))
    monkeypatch.setitem(sys.modules, "gpuwm.bridges", bridges)
    monkeypatch.setattr(engines, "_gpuwm_package_dir", lambda: package)
    assert engines.gpuwm_program("rw_wrfbatch") == old
    assert engines.gpuwm_program_dirs() == (package / "libexec/bridges", package.parent / "libexec/bridges")


def test_no_gpuwm_means_no_folder(monkeypatch):
    monkeypatch.setattr(engines, "_gpuwm_package_dir", lambda: None)
    assert engines.gpuwm_program_dirs() == ()
