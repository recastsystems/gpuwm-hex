"""Build the valid-time edge-wind reference from this row's two analysis files."""
import argparse
import hashlib
import json
from pathlib import Path

import netCDF4
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case_root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    root = a.case_root
    a.output.mkdir(parents=True, exist_ok=True)
    files = [root / f"a-2024-05-21T{h}" / "analysis.nc" for h in (14, 15)]
    wind, time, mesh = [], [], []
    for path in files:
        with netCDF4.Dataset(path) as ds:
            wind.append(np.asarray(ds["u"][0], dtype="float64"))
            time.append(bytes(ds["xtime"][0].filled(b" ")).decode().strip("\x00 "))
            mesh.append([np.array(ds[k][:]) for k in ("latEdge", "lonEdge", "cellsOnEdge", "indexToEdgeID")])
    assert time == ["2024-05-21_14:00:00", "2024-05-21_15:00:00"], time
    assert all(np.array_equal(x, y) for x, y in zip(*mesh))
    assert wind[0].shape == wind[1].shape == (16854, 59)
    assert all(np.isfinite(w).all() for w in wind)
    output = a.output / "target.npz"
    np.savez_compressed(output, u_target=wind[0] + (wind[1]-wind[0]) / 12.0,
                        latEdge=mesh[0][0], lonEdge=mesh[0][1])
    evidence = {"valid_utc":"2024-05-21T14:05:00Z", "hours_utc":time,
                "source":"regional staged HRRR/GFS blended analyses on identical MPAS mesh",
                "field":"u, native edge-normal wind, m/s", "formula":"u14 + (u15 - u14) / 12, float64",
                "shape":list(wind[0].shape), "mesh_equivalence":"latEdge, lonEdge, cellsOnEdge, indexToEdgeID exact",
                "inputs":[{"path":str(f), "sha256":digest(f)} for f in files],
                "target_sha256":digest(output)}
    (a.output / "target-receipt.json").write_text(json.dumps(evidence, indent=2)+"\n")


if __name__ == "__main__":
    main()
