import argparse
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("weight", type=float)
ap.add_argument("steps", type=int)
ap.add_argument("out", type=Path)
p = ap.parse_args()
with np.load(Path(os.environ.get("SEAM_WORK_ROOT", Path(__file__).resolve().parent)) / "input/features.npz") as fs:
    arrays = {}
    for name in ("u", "v"):
        rate = np.asarray(fs[name] * np.float32(p.weight), dtype=np.float32)
        arrays[name] = np.broadcast_to(rate, (p.steps, *rate.shape))
    # Match the four-slot recording shape. The other two rates are identically zero.
    for name in ("theta", "qv"):
        arrays[name] = np.broadcast_to(np.float32(0), arrays["u"].shape)
    np.savez_compressed(p.out, **arrays)
