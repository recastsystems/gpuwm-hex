"""0.7.4: a plain global run from a GFS start runs gfs_v17; from any other start it keeps the mesh's suite and says why."""
import pytest

from hexcore import global_door
from hexcore.cli import build_parser


def _plan(tmp_path, monkeypatch, *extra, row="global-60km"):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    args = build_parser().parse_args(["global", "--row", row, "--cycle", "2024-05-21T00",
                                      "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"),
                                      "--stage", "plan", *extra])
    return args, global_door.plan(args)


def _suite(value):
    forecast = value["commands"]["forecast"]
    named = [item.split("=", 1)[1] for item in forecast if str(item).startswith("--physics-suite=")]
    named += [forecast[i + 1] for i, item in enumerate(forecast) if item == "--physics-suite"]
    return named[-1] if named else None


@pytest.mark.parametrize("source", ["gfs"])
def test_a_plain_run_from_a_gfs_start_runs_gfs_v17(tmp_path, monkeypatch, capsys, source):
    extra = () if source == "gfs" else ("--source", source)
    _, value = _plan(tmp_path, monkeypatch, *extra)
    assert _suite(value) == "gfs_v17"
    err = capsys.readouterr().err
    assert "physics gfs_v17" in err and "GPUWM_FWD_SPEED=1" in err


def test_a_plain_run_from_another_start_keeps_the_mesh_suite_and_says_why(tmp_path, monkeypatch, capsys):
    _, value = _plan(tmp_path, monkeypatch, "--source", "era5")
    assert _suite(value) != "gfs_v17"
    err = capsys.readouterr().err
    assert "the mesh's default" in err and "--source era5" in err and "sfcanl" in err


def test_a_named_suite_is_never_replaced(tmp_path, monkeypatch, capsys):
    _, value = _plan(tmp_path, monkeypatch, "--forecast-arg=--physics-suite=convection_permitting")
    assert _suite(value) == "convection_permitting"
    assert "physics gfs_v17" not in capsys.readouterr().err


def test_a_row_that_names_its_physics_is_kept(tmp_path, monkeypatch, capsys):
    _, value = _plan(tmp_path, monkeypatch, row="global-60km-morrison")
    assert _suite(value) != "gfs_v17"
    assert "physics gfs_v17" not in capsys.readouterr().err
