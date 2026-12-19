# SPDX-License-Identifier: Apache-2.0
"""The aim of ``gpuwm-hex hillclimb edit``: where an edit of a given size most changes a chosen measure.

The engine's own ``gpuwm-hex sensitivity`` door (the adjoint of a scalar forecast measure, a mean over a circle and
levels at the end of a window of model steps) is run on the base start; nothing here differentiates anything.  Its
gradient with respect to the start's modified potential temperature (``dJ_dtheta_m``) or vapour (``dJ_dqv``) is then
read against the edit's own shape: for each candidate centre, the first-order change of the measure is
sum over cells and levels of dJ/dx times the edit's increment there (the temperature edit's theta_m change, or the
vapour edit's), and the candidate with the largest change (or the largest increase or decrease) is proposed as an
edit, ready to run as a member.  The mass rebuild and the balanced wind an edit adds are not in the prediction; the
member's own run is the answer, the prediction the pointer.

The gradient is taken on ``aim.mesh`` (a global row; default the base's), whose start is built by the global door
from the same source and cycle: a 60 km gfs_v17 gradient needs more than a 32 GB card (the door's own price), so a
120 km gradient is the way to aim a 60 km run on one.  The proposal is a place and a sign, which do not depend on
the mesh.  Experimental, off by default.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .edit_spec import EditRefusal, edit_with_defaults


def _sensitivity_argv(aim: Mapping[str, Any], mesh: str, init: Path, out: Path, suite: str) -> list[str]:
    m = aim["measure"]
    argv = ["sensitivity", "--suite", suite, "--mesh", mesh, "--init", str(init), "--metric", str(m["metric"]),
            "--circle", f"{float(m['lat'])},{float(m['lon'])},{float(m['radius_km'])}", "--out", str(out), "--no-map"]
    if m.get("levels") and m["metric"] != "ps":
        argv += ["--levels", str(m["levels"])]
    if m.get("steps"):
        argv += ["--steps", str(int(m["steps"]))]
    return argv


def _read_gradient(path: Path, name: str, n_cells: int) -> np.ndarray:
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    with NETCDF, Dataset(path) as ds:
        if name not in ds.variables:
            raise EditRefusal(f"the sensitivity door wrote no {name} in {path} (fields: {', '.join(ds.variables)})")
        values = np.asarray(ds[name][...], np.float64)
    values = np.squeeze(values)
    if values.shape[0] != n_cells and values.ndim == 2 and values.shape[1] == n_cells:
        values = values.T
    if values.shape[0] != n_cells:
        raise EditRefusal(f"{name} has shape {values.shape}; the start has {n_cells} cells")
    return values                    # (cells, levels)


def propose(aim: Mapping[str, Any], gradient_file: Path, start: Path) -> dict[str, Any]:
    """The proposed edit from a sensitivity file on ``start``'s mesh."""
    from .edit_apply import StartState, layer_weight, saturation_qv
    from .edit_geometry import KM
    edit = edit_with_defaults(aim["edit"])
    state = StartState(start)
    geom = state.geom
    n = geom.n_cells
    circle = (edit.get("region") or {}).get("circle")
    if circle is None:
        raise EditRefusal("aim.edit needs a circle region: the aim moves its centre")
    radius, width = float(circle["radius_km"]) * KM, float(circle.get("taper_km", 0.5 * circle["radius_km"])) * KM
    layer = layer_weight(state.p, edit["layer"])
    if edit["kind"] == "thermal":
        g = _read_gradient(gradient_file, "dJ_dtheta_m", n)
        # A temperature change dT at fixed height is theta_m change dT (1 + Rv/Rd qv) / Exner.
        unit = float(edit["delta_t_k"]) * (1.0 + 461.6 / 287.0 * state.qv) / state.exner(state.p)
    else:
        g = _read_gradient(gradient_file, "dJ_dqv", n)
        qv, t = state.qv, state.temperature()
        if "scale" in edit:
            unit = qv * (float(edit["scale"]) - 1.0)
        elif "delta_rh" in edit:
            unit = float(edit["delta_rh"]) * saturation_qv(state.p, t)
        else:
            unit = np.full_like(qv, float(edit["delta_g_per_kg"]) / 1000.0)
    column = np.sum(g * unit * layer, axis=1)            # each cell's change of J per unit horizontal weight
    search = aim.get("search") or {"circle": {"lat": float(aim["measure"]["lat"]), "lon": float(aim["measure"]["lon"]),
                                              "radius_km": 3000.0, "taper_km": 0.0}}
    candidates = np.flatnonzero(geom.region_weight(search) > 0)
    tree = geom.tree()
    reach = (radius + width) / geom.radius
    chord = 2.0 * math.sin(0.5 * reach)
    predicted = np.zeros(candidates.size)
    from .edit_geometry import great_circle, taper
    for i, c in enumerate(candidates):
        cells = np.asarray(tree.query_ball_point(geom.cell_xyz[c], chord), np.int64)
        d = great_circle(geom.cell_xyz[cells], np.broadcast_to(geom.cell_xyz[c], (cells.size, 3))) * geom.radius
        predicted[i] = float(np.sum(taper(d, radius, width) * column[cells]))
    goal = aim.get("goal", "largest")
    if goal == "increase":
        best = int(np.argmax(np.abs(predicted)))
        sign = 1.0 if predicted[best] >= 0 else -1.0
    elif goal == "decrease":
        best = int(np.argmax(np.abs(predicted)))
        sign = -1.0 if predicted[best] >= 0 else 1.0
    else:
        best, sign = int(np.argmax(np.abs(predicted))), 1.0
    lat, lon = geom.lat_lon_deg(geom.cell_xyz[candidates[best]])
    proposed = json.loads(json.dumps(aim["edit"]))
    proposed["region"] = {"circle": {**circle, "lat": round(float(lat), 3), "lon": round(float(lon), 3)}}
    amount = {"thermal": "delta_t_k", "moisture": next((k for k in ("delta_g_per_kg", "delta_rh") if k in edit),
                                                       None)}.get(edit["kind"])
    if sign < 0:
        if amount is None:
            raise EditRefusal("the aim's goal needs the opposite sign of a scale moisture edit; give delta_rh or "
                              "delta_g_per_kg to aim a moisture edit at an increase or a decrease")
        proposed[amount] = -float(edit[amount])
    order = np.argsort(-np.abs(predicted))[:5]
    top = []
    for i in order:
        a, o = geom.lat_lon_deg(geom.cell_xyz[candidates[i]])
        top.append({"lat": round(float(a), 3), "lon": round(float(o), 3), "predicted_change": float(predicted[i])})
    return {"proposed_edit": proposed, "predicted_change": float(predicted[best] * sign), "goal": goal,
            "candidates": int(candidates.size), "top": top,
            "prediction": "first order: sum of dJ/dx times the edit's theta_m or vapour increment (no mass rebuild, "
                          "no balanced wind); the member's run is the answer"}


def run_aim(run, aim: Mapping[str, Any]) -> dict[str, Any]:
    """Build the gradient mesh's start, run the sensitivity door on it (a card job, under the run's forecast
    prefix), and propose the edit."""
    from .edit import Forecast, _global_argv, _logged
    out = run.out / "aim"
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    base = dict(run.spec["base"])
    mesh_row = aim.get("mesh") or (base["mesh"] if isinstance(base["mesh"], str) else None)
    if mesh_row is None:
        raise EditRefusal("aim on a mesh-plan base needs aim.mesh, a global row to take the gradient on")
    record: dict[str, Any] = {"mesh": mesh_row}
    if mesh_row == base["mesh"]:
        init, forecast, rows = Path(run.base["init"]), run.base["forecast_argv"], run.base.get("mesh_rows")
    else:
        work = out / "base"
        argv = [*_global_argv({**base, "mesh": mesh_row, "hours": 1, "history_every_hours": 1}, work),
                "--skip", "forecast", "--skip", "products", "--skip", "export", "--skip", "score"]
        rc = _logged([sys.executable, "-m", "hexcore.cli", *argv], run.out / "logs" / "aim-base.log", dict(os.environ))
        if rc:
            raise EditRefusal(f"the aim's start on {mesh_row} exited {rc}; log logs/aim-base.log")
        plan = json.loads((work / "global-plan.json").read_text(encoding="utf-8"))
        init, rows = Path(plan["paths"]["init"]), plan["paths"]["mesh_rows"]
        forecast = plan["commands"]["forecast"]
    # The sensitivity door is given the start's own grid file: the global door keeps it as <cache>/meshes/x1.N/,
    # which the door's mesh search (a name hex-x1.N-native) does not reach.  THE BREAKAGE THIS PREVENTS (96 GB box,
    # 18 Dec 2026): "--mesh hex-x1.40962-native: no grid file found ... Nothing ran".
    mesh_name = (forecast[forecast.index("--grid") + 1] if "--grid" in forecast
                 else forecast[forecast.index("--mesh") + 1])
    env = {**os.environ, "GPUWM_HEX_MESH_ROWS": os.pathsep.join(filter(None, [rows, os.environ.get(
        "GPUWM_HEX_MESH_ROWS")]))}
    argv = _sensitivity_argv(aim, mesh_name, init, out / "sensitivity", base["suite"])
    record["sensitivity_argv"] = argv
    # A card job of its own: under the forecast prefix, or under the one-lease command when the set runs that way
    # (the forecasts' single lease starts after the aim has chosen its member).
    result = Forecast("aim", argv, env, run.out / "logs" / "aim-sensitivity.log", run.prefix or run.one_lease).run()
    record["sensitivity"] = result
    gradient = out / "sensitivity" / "sensitivity.nc"
    if not gradient.is_file():
        tail = Path(result["log"]).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
        raise EditRefusal(f"the sensitivity door wrote no gradient (exit {result['returncode']}): "
                          + " | ".join(tail))
    receipt = out / "sensitivity" / "receipt.json"
    if receipt.is_file():
        try:
            doc = json.loads(receipt.read_text(encoding="utf-8"))
            record["sensitivity_verdict"] = doc.get("verdict") or doc.get("status")
        except ValueError:
            pass
    record.update(propose(aim, gradient, init))
    record["seconds"] = round(time.monotonic() - started, 1)
    (out / "aim.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return record


__all__ = ["run_aim", "propose"]
