"""Prepare an a priori two-component seam-wind perturbation and endpoint loss domain."""
import json
import os
from pathlib import Path

import netCDF4
import numpy as np

work = Path(os.environ.get("SEAM_WORK_ROOT", Path(__file__).resolve().parent))
out = work / "input"
out.mkdir(parents=True, exist_ok=True)
case = Path(os.environ.get("SEAM_CASE", work / "case"))
grid = next((case / "mesh").glob("*-cull.grid.nc"))
part_prefix = grid.name.removesuffix(".grid.nc")
part_dir = Path(os.environ.get("SEAM_PARTITION_DIR", work / "layout"))
part = part_dir / (part_prefix + ".graph.info.part.2")
layout = part_dir / (part_prefix + ".part2.K3.npz")
if not (part.is_file() and layout.is_file()):
    from hexcore.drivers.samehost_layouts_v841 import build_assets
    part_dir.mkdir(parents=True, exist_ok=True)
    build_assets(grid, ranks=2, output_dir=part_dir)
owner = np.loadtxt(part, np.int32)
with netCDF4.Dataset(grid) as ds:
    pair = np.asarray(ds["cellsOnEdge"][:], np.int32) - 1
    valid = (pair >= 0).all(axis=1)
    interior = np.asarray(ds["bdyMaskEdge"][:]) == 0
    seam = valid & interior & (owner[pair[:, 0]] != owner[pair[:, 1]])
    angle = np.asarray(ds["angleEdge"][:], np.float64)
    assert len(owner) == len(ds.dimensions["nCells"]) == 5548
    cells = np.unique(pair[seam])
    edges = np.flatnonzero(seam)
    feature_u = np.zeros((59, len(owner)), np.float32)
    feature_v = np.zeros_like(feature_u)
    for k in range(8):
        taper = (8 - k) / 8
        feature_u[k, cells] = taper / 300.0
        feature_v[k, cells] = 0.6 * taper / 300.0
    levels = np.arange(6, dtype=np.int32)
    np.savez_compressed(out / "features.npz", u=feature_u, v=feature_v)
    np.savez_compressed(out / "objective.npz", edge=edges, level=levels, cell=cells,
                        projected_feature=np.cos(angle[edges]) + 0.6 * np.sin(angle[edges]))
assert len(cells) > 5 and len(edges) > 5
with np.load(layout) as ranks:
    ownership = {}
    for rank in (0, 1):
        prefix = f"p{rank}."
        local_cells = ranks[prefix + "cell_l2g"][:int(ranks[prefix + "n_owned_cells"])]
        local_edges = ranks[prefix + "edge_l2g"][:int(ranks[prefix + "n_owned_edges"])]
        assert np.all(owner[local_cells] == rank)
        ownership[rank] = {"objective_edges_owned":int(np.isin(edges, local_edges).sum()),
                           "nonzero_tendency_cells_owned":int(np.isin(cells, local_cells).sum())}
    assert sum(r["objective_edges_owned"] for r in ownership.values()) == len(edges)
(out / "owner-check.json").write_text(json.dumps(ownership, indent=2) + "\n")
spec = {"weight_units": "m s^-1", "baseline": 0.2, "central_difference_h": [0.2, 0.1, 0.05],
        "steps": 2, "dt": 150, "start": "2024-05-21T14:00:00Z", "valid": "2024-05-21T14:05:00Z",
        "table": "u=w*features.u, v=w*features.v, at each step. Features float32 [level,global cell].",
        "feature": "Constant east + 0.6 north on cells adjacent to interior-rank-seam edges, normalized by 300 s; lowest eight levels taper linearly to zero above them.",
        "loss": "0.5*mean((u_end - u_target)^2) over edge x level in objective.npz. Native edge-normal wind. Each edge and level counted once.",
        "state_units": "m s^-1", "cells": int(len(cells)), "edges": int(len(edges)), "levels": levels.tolist(),
        "grid_file": str(grid), "partition_file": str(part)}
(out / "protocol.json").write_text(json.dumps(spec, indent=2) + "\n")
print(json.dumps(spec))
