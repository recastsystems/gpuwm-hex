# SPDX-License-Identifier: Apache-2.0
"""``gpuwm-hex hillclimb edit``'s noise twin: the one-ulp start, the within-noise marks, the envelope, and when the
twin runs.  CPU only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from hexcore.hillclimb import edit as door
from hexcore.hillclimb import edit_noise, edit_products, edit_spec

CELLS, LEVELS = 40, 12


def start_file(path: Path, theta_type: str = "f4") -> Path:
    """A start with the fields the twin and its site read, and a few beside them that must keep their bytes."""
    rng = np.random.default_rng(3)
    lat = np.radians(np.linspace(-80.0, 80.0, CELLS))
    lon = np.radians(np.linspace(-170.0, 170.0, CELLS))
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for name, size in (("Time", None), ("nCells", CELLS), ("nVertLevels", LEVELS), ("maxEdges", 2)):
            d.createDimension(name, size)
        d.config_start_time = "2026-12-16_12:00:00"
        d.createVariable("latCell", "f8", ("nCells",))[:] = lat
        d.createVariable("lonCell", "f8", ("nCells",))[:] = lon
        # a chain: each cell's neighbours are the cells beside it
        coc = np.array([[c, c + 2] for c in range(CELLS)])             # 1-based: c-1+1 and c+1+1
        coc[0, 0] = 0                                                  # no neighbour before the first
        coc[-1, 1] = 0                                                 # nor after the last
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = np.full(CELLS, 2)
        d.createVariable("theta", theta_type, ("Time", "nCells", "nVertLevels"))[:] = \
            (290.0 + rng.normal(0, 5, (1, CELLS, LEVELS)))
        d.createVariable("qv", "f4", ("Time", "nCells", "nVertLevels"))[:] = rng.uniform(0, 0.01, (1, CELLS, LEVELS))
        d.createVariable("surface_pressure", "f4", ("Time", "nCells"))[:] = rng.uniform(9.5e4, 1.02e5, (1, CELLS))
    return path


def values(path: Path) -> dict[str, np.ndarray]:
    with netCDF4.Dataset(path) as d:
        d.set_auto_maskandscale(False)
        return {name: np.asarray(v[...]) for name, v in d.variables.items()}


def spec(members: int, **extra) -> dict:
    edit = {"kind": "thermal", "region": {"circle": {"lat": 30.0, "lon": -90.0, "radius_km": 400}},
            "layer": {"bottom_hpa": 850, "top_hpa": 500}, "delta_t_k": 1.0}
    return {"schema": edit_spec.SCHEMA_ID, "base": {"cycle": "2026-12-16T12", "hours": 24},
            "members": [{"name": f"warm-{i}", "edits": [edit]} for i in range(members)], **extra}


# ------------------------------------------------------------------------------------------------ the twin
def test_the_twin_differs_from_the_control_by_exactly_one_ulp_in_one_value(tmp_path):
    control = start_file(tmp_path / "control.nc")
    record = edit_noise.make_twin(control, tmp_path / "twin.nc", cell=17, level=10)
    a, b = values(control), values(tmp_path / "twin.nc")
    assert a.keys() == b.keys()
    differing = {name: int(np.count_nonzero(a[name] != b[name])) for name in a}
    assert {k: v for k, v in differing.items() if v} == {"theta": 1}
    before, after = a["theta"][0, 17, 10], b["theta"][0, 17, 10]
    assert after.dtype == np.float32 and after == np.nextafter(before, np.float32(np.inf))
    assert int(after.view(np.uint32)) - int(before.view(np.uint32)) == 1
    assert record["float32_bits"][1] - record["float32_bits"][0] == 1 and record["values_changed"] == 1
    assert (tmp_path / "twin.nc").stat().st_size == control.stat().st_size      # no attribute, no other byte


def test_a_float64_start_takes_the_next_float32_value_the_forecast_reads(tmp_path):
    control = start_file(tmp_path / "control64.nc", theta_type="f8")
    edit_noise.make_twin(control, tmp_path / "twin64.nc", cell=3, level=2)
    a, b = values(control)["theta"], values(tmp_path / "twin64.nc")["theta"]
    assert np.count_nonzero(a != b) == 1
    assert np.float32(b[0, 3, 2]) == np.nextafter(np.float32(a[0, 3, 2]), np.float32(np.inf))


def test_the_twin_sits_at_the_members_edits_on_level_ten(tmp_path):
    start = start_file(tmp_path / "start.nc")
    site = edit_noise.twin_site(start, {"warm": np.array([30, 31, 32])})
    assert site["cell"] == 31 and site["level"] == edit_noise.TWIN_LEVEL
    assert edit_noise.twin_site(start, {})["cell"] == 0


# ------------------------------------------------------------------------------------------------ the marks
def test_a_cell_is_within_noise_at_or_under_the_twins_difference():
    diff = np.array([0.5, 1.0, 1.5, -1.0, -1.01, 0.0])
    twin = np.ones(6)
    assert edit_noise.within_noise(diff, twin).tolist() == [True, True, False, True, False, True]
    # the envelope reaches the twin's largest |difference| a ring away
    near = np.array([[6, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]])     # a chain; 6 is no neighbour
    twin_abs = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    assert edit_noise.envelope(twin_abs, near, 0).tolist() == twin_abs.tolist()
    assert edit_noise.envelope(twin_abs, near, 1).tolist() == [0.0, 2.0, 2.0, 2.0, 0.0, 0.0]
    assert edit_noise.envelope(twin_abs, near, 2).tolist() == [2.0, 2.0, 2.0, 2.0, 2.0, 0.0]
    edit = np.array([0.0, 1.5, 3.0, 2.0, 0.1, 0.5])
    within, numbers = edit_noise.marks(edit, edit_noise.envelope(twin_abs, near, 1), twin_abs, np.ones(6),
                                       np.array([False, True, True, True, False, False]))
    assert within.tolist() == [True, True, False, True, False, False]
    assert numbers["within_noise_area_fraction"]["globe"] == pytest.approx(3 / 6)
    assert numbers["within_noise_area_fraction"]["window"] == pytest.approx(2 / 3)
    assert numbers["within_noise_cell_by_cell_area_fraction"]["globe"] == pytest.approx(1 / 6)
    assert numbers["beyond_noise"]["window"] == {"cells": 1, "max_abs": 3.0, "rms": 3.0}
    assert numbers["beyond_noise_area_in_window_fraction"] == pytest.approx(1 / 3)


def test_the_neighbours_come_from_the_meshs_own_cells(tmp_path):
    near = edit_noise.neighbours(start_file(tmp_path / "start.nc"))
    assert near.shape == (CELLS, 2) and near[0].tolist() == [CELLS, 1] and near[5].tolist() == [4, 6]


def test_the_numbers_table_carries_the_noise_columns(tmp_path):
    row = {"member": "warm", "lead_hours": 6.0, "noise": {"rings": 2, "mslp": {
        "within_noise_area_fraction": {"globe": 0.9, "window": 0.2},
        "within_noise_cell_by_cell_area_fraction": {"globe": 0.5},
        "beyond_noise": {"globe": {"cells": 4, "max_abs": 1.5, "rms": 0.7}}}}}
    edit_products._numbers_csv([row], tmp_path / "numbers.csv")
    header = (tmp_path / "numbers.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "noise.mslp.within_noise_area_fraction.window" in header
    assert "noise.mslp.beyond_noise_max_abs.globe" in header


# ------------------------------------------------------------------------------------------------ when it runs
def test_the_twin_runs_beside_two_members_and_a_flag_turns_it_off(monkeypatch):
    assert not edit_spec.noise_runs(edit_spec.check_spec(spec(1)))
    assert edit_spec.noise_runs(edit_spec.check_spec(spec(2)))
    assert edit_spec.noise_runs(edit_spec.check_spec(spec(1, noise={"member": "on"})))
    assert not edit_spec.noise_runs(edit_spec.check_spec(spec(3, noise={"member": "off"})))
    assert edit_spec.forecast_names(edit_spec.check_spec(spec(2))) == ["control", "warm-0", "warm-1", "noise"]
    monkeypatch.setattr(door, "plan_base", lambda spec, out: {"producer": "test"})
    checked = door.run_edit_set(spec(2), None, check=True)
    assert checked["forecasts"][-1] == "noise" and checked["noise"]["runs"] is True
    off = door.run_edit_set(spec(2), None, check=True, noise="off")
    assert "noise" not in off["forecasts"] and off["noise"]["runs"] is False
    parser = __import__("argparse").ArgumentParser()
    door.add_parsers(parser.add_subparsers())
    assert parser.parse_args(["edit", "--spec", "s.json", "--no-noise"]).no_noise is True


def test_investigates_edit_set_quote_counts_the_twin():
    from hexcore.hillclimb import investigate_plan
    step = {"kind": "edit_set", "row": "global-60km", "hours": 24.0, "members": [{"name": "m1"}]}
    one = investigate_plan.quote_step(step, "32gb")["card_s"]            # the control and one member
    two = investigate_plan.quote_step({**step, "members": [{"name": "m1"}, {"name": "m2"}]}, "32gb")["card_s"]
    assert two == pytest.approx(2 * one, abs=1)                          # control, two members and the twin


def test_a_member_named_noise_is_refused_while_the_twin_runs():
    named = spec(2)
    named["members"][1]["name"] = "noise"
    with pytest.raises(edit_spec.EditRefusal, match="name of the noise twin"):
        edit_spec.check_spec(named)
    edit_spec.check_spec({**named, "noise": {"member": "off"}})


def test_the_door_makes_the_twins_start_and_never_checks_its_balance(tmp_path):
    start = start_file(tmp_path / "init.nc")
    (tmp_path / "init-source-receipt.json").write_text("{}\n", encoding="utf-8")
    full = edit_spec.check_spec(spec(2))
    run = door.EditSetRun(spec(2), full, tmp_path / "run", forecast_prefix=None, keep_history=True, products=False)
    run.out.mkdir()
    run.base = {"init": str(start)}
    np.savez(run.out / door.REGIONS_FILE, **{"warm-0": np.array([20, 21]), "warm-1": np.array([22])})
    run.rows = {"control": {"name": "control", "edits": [], "outcome": "pending"}}
    run._plan_twin()
    assert run.receipt["noise"]["runs"] and run.receipt["noise"]["site"]["cell"] == 21
    full["members"] = []                       # the members' own edits are tested in test_hillclimb_edit
    run._start_edits()
    twin = Path(run.rows["noise"]["paths"]["start"])
    assert twin == run.out / "members" / "noise" / "init.nc" and (twin.parent / "init-source-receipt.json").is_file()
    assert np.count_nonzero(values(start)["theta"] != values(twin)["theta"]) == 1
    assert json.loads((twin.parent / "edits.json").read_text())["cell"] == 21
    run.rows["noise"]["outcome"] = "ran"
    run._balance("noise")
    assert run.rows["noise"]["balance"]["verdict"] == "not checked" and run.rows["noise"]["outcome"] == "ran"


def test_each_forecast_has_a_scratch_tree_of_its_own(tmp_path):
    from types import SimpleNamespace as NS
    run = NS(base={"forecast_argv": ["forecast", "--mesh", "m", "--scratch", "s"]}, out=tmp_path,
             _member_dir=lambda name: tmp_path / "members" / name)
    trees = {door._flag(door.EditSetRun._argv(run, name, None, []), "--scratch") for name in ("control", "a", "noise")}
    assert trees == {str(tmp_path / "scratch" / name) for name in ("control", "a", "noise")}


def test_a_hrrrv5_set_takes_a_global_row_base():
    # the global door names the producer suite to its init (global_door.producer_init_flags), so no refusal stands
    hrrr = spec(2)
    hrrr["base"]["suite"] = "hrrrv5"
    hrrr["members"] = [{"name": "drag", "edits": [{"kind": "physics", "multipliers": {"flow_blocking_cd": 2.0}}]},
                       {"name": "mixing", "edits": [{"kind": "physics", "multipliers": {"mynn_qke_dissipation_b1": 1.25}}]}]
    assert edit_spec.noise_runs(edit_spec.check_spec(hrrr))


def test_a_forecast_refused_at_admission_for_card_memory_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(door, "ADMISSION_WAITS", (0.0, 0.0))
    out, scratch = tmp_path / "members" / "control" / "forecast", tmp_path / "scratch" / "control"
    log = tmp_path / "forecast-control.log"
    tries = []

    def once(self, watch=None, append=False):
        tries.append(append)
        out.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)
        refused = len(tries) == 1
        with log.open("a" if append else "w") as stream:
            stream.write("gpuwm-hex: Not enough GPU memory for hex-x1.163842-native ... short by 462.8 MiB\n"
                         if refused else "RECEIPT done\n")
        return {"returncode": 2 if refused else 0, "wall_seconds": 2.0, "log": str(log), "stopped": None}

    monkeypatch.setattr(door.Forecast, "_once", once)
    job = door.Forecast("control", ["forecast", "--out", str(out), "--scratch", str(scratch)], {}, log)
    result = job.run()
    assert result["returncode"] == 0 and tries == [False, True]
    assert result["admission_retries"] == [{"after_seconds": 2.0, "waited_seconds": 0.0}]
    assert "Not enough GPU memory" in log.read_text() and "trying again" in log.read_text()


def test_other_failures_are_not_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(door, "ADMISSION_WAITS", (0.0, 0.0))
    log = tmp_path / "forecast-a.log"
    tries = []

    def once(self, watch=None, append=False):
        tries.append(append)
        log.write_text("FileExistsError: cache root must be absent\n")
        return {"returncode": 2, "wall_seconds": 2.0, "log": str(log), "stopped": None}

    monkeypatch.setattr(door.Forecast, "_once", once)
    assert door.Forecast("a", ["forecast"], {}, log).run()["returncode"] == 2 and tries == [False]
    log.write_text("gpuwm-hex: Not enough GPU memory for x\n")
    tries.clear()

    def refused(self, watch=None, append=False):
        tries.append(append)
        return {"returncode": 2, "wall_seconds": 2.0, "log": str(log), "stopped": None}

    monkeypatch.setattr(door.Forecast, "_once", refused)
    result = door.Forecast("a", ["forecast"], {}, log).run()
    assert result["returncode"] == 2 and len(tries) == 3 and len(result["admission_retries"]) == 2


def test_the_beyond_noise_view_is_the_edits_window():
    bounds = [float(v) for v in edit_noise.window_bounds({"lat": 28.0, "lon": -94.0, "radius_km": 2000.0}).split(",")]
    assert bounds[0] < -94.0 < bounds[1] and bounds[2] < 28.0 < bounds[3]
    assert bounds[3] - bounds[2] == pytest.approx(2 * 0.7 * 2000.0 / 111.2, rel=1e-3)
    assert (bounds[1] - bounds[0]) * math.cos(math.radians(28.0)) == pytest.approx(2 * 2000.0 / 111.2, rel=1e-3)
