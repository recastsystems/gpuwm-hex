import argparse
import os
import json
from pathlib import Path

import netCDF4
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("arm", type=Path)
ap.add_argument("weight", type=float)
args = ap.parse_args()
work = Path(os.environ.get("SEAM_WORK_ROOT", Path(__file__).resolve().parent))
filename = args.arm / "history.2024-05-21_14.05.00.nc"
with np.load(work / "input/objective.npz") as obj, np.load(work / "target.npz") as target:
    edge, level = obj["edge"], obj["level"]
    with netCDF4.Dataset(filename) as ds:
        state = np.asarray(ds["u"][0], np.float64)
    wind = state[np.ix_(edge, level)].T
    reference = target["u_target"][np.ix_(edge, level)].T
    difference = (wind - reference).T
    np.save(args.arm / "scored_wind.npy", wind)
    np.save(args.arm / "scored_target.npy", reference)
np.savez_compressed(args.arm / "endpoint.npz", u=state, residual=difference)
d = {"valid": "2024-05-21T14:05:00Z", "wind_half_mse": float(0.5 * np.mean(difference ** 2)),
     "wind_rmse": float(np.sqrt(np.mean(difference ** 2))), "count": difference.size,
     "mean_bias": float(difference.mean()), "history": str(filename)}
seed = np.zeros((state.shape[1], state.shape[0]), np.float32)
seed[np.ix_(level, edge)] = (difference.T / difference.size).astype(np.float32)
np.save(args.arm / "seed.npy", seed)
(args.arm / "objective.json").write_text(json.dumps({"loss": d["wind_half_mse"], "weight": args.weight,
    "seed": str(args.arm / "seed.npy"), "seed_shape": list(seed.shape), "units": "m2 s^-2"}, indent=2) + "\n")
(args.arm / "score.json").write_text(json.dumps(d, indent=2) + "\n")
print(json.dumps(d))
