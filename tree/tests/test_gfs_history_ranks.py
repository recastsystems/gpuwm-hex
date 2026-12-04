"""The GFS-format stream on several ranks (gpuwm-hex 0.7.4): each rank folds its owned cells, the coordinator gathers.

THE BREAKAGE THIS PREVENTS (gfs_v17, two ranks at 60 km and two cards at 30 km, 1 Dec 2026): a run on several ranks
wrote every model history frame and no gfs-sfcf file.  These tests hold the gather to the one-card stream's words.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hexcore import gfs_history  # noqa: E402

N = 37
FIELD_NAMES = ("t2", "q2", "u10", "v10", "hfx", "lh", "qfx", "tsk", "pblh", "swdown", "glw", "xland", "xice",
               "swupb", "swdnb", "lwupb", "lwdnb", "rainc", "rainnc")


def _fields(rng, step):
    out = {name: rng.standard_normal(N).astype(np.float32) * 10 + 280 for name in FIELD_NAMES}
    out["xland"] = np.where(np.arange(N) % 3 == 0, 2.0, 1.0).astype(np.float32)
    out["xice"] = (np.arange(N) % 5 == 0).astype(np.float32) * 0.5
    out["rainc"] = np.full(N, 0.1 * step, dtype=np.float32) + np.arange(N, dtype=np.float32) * 1e-3
    out["rainnc"] = np.full(N, 0.2 * step, dtype=np.float32)
    out["precip_total"] = out["rainc"].astype(np.float64) + out["rainnc"]
    out["wind10m"] = np.sqrt(out["u10"] * out["u10"] + out["v10"] * out["v10"])
    return out


def _run(streams_and_ids, steps=4, dt=90.0):
    rng = np.random.default_rng(7)
    history = [_fields(rng, step) for step in range(steps + 1)]
    for stream, ids in streams_and_ids:
        stream.seed({k: v[ids] for k, v in history[0].items()}, t_seconds=0.0)
    for step in range(1, steps + 1):
        for stream, ids in streams_and_ids:
            stream.update({k: v[ids] for k, v in history[step].items()}, t_seconds=step * dt, dt_seconds=dt)


def test_rank_rows_gathered_equal_the_one_card_rows_value_for_value():
    one = gfs_history.GfsHistory(np, n_cells=N)
    # two ranks: owned cells first in each rank's local order, then halo cells owned by the other rank
    owned = [np.arange(0, 20), np.arange(20, N)]
    halos = [np.arange(20, 24), np.arange(16, 20)]
    local = [np.concatenate([owned[r], halos[r]]) for r in range(2)]
    ranks = [gfs_history.GfsHistory(np, n_cells=len(owned[r])) for r in range(2)]
    _run([(one, np.arange(N))] + [(ranks[r], local[r]) for r in range(2)])
    t = 4 * 90.0
    want, _ = one.take(t)
    per_rank = [gfs_history.rank_take({"gfs_history": ranks[r]}, t) for r in range(2)]
    assert all(item["error"] is None for item in per_rank)

    def assemble(layouts, mappings, *, kinds, native_pads):
        out = {}
        for name in mappings[0]:
            whole = np.zeros(N, dtype=mappings[0][name].dtype)
            for r, mapping in enumerate(mappings):
                whole[owned[r]] = np.asarray(mapping[name])[: len(owned[r])]
            out[name] = whole
        return out

    stream = gfs_history.RanksStream()
    job = gfs_history.ranks_frame_job(stream, [None, None], per_rank, assemble, Path("/tmp"), "2026-12-03_06.00.00",
                                      4, 90.0, {"qv": np.zeros((3, N), np.float32), "other": np.zeros(N)})
    assert job is not None and stream.error is None
    assert set(job["rows"]) == set(want)
    for name, value in want.items():
        assert job["rows"][name].tobytes() == np.asarray(value, dtype=np.float32).tobytes(), name
    assert job["found"] == {k: v for k, v in one.found.items() if k in job["found"]}
    assert set(job["arrays"]) == {"qv"}                 # only the frame sources the file reads
    assert job["path"].endswith("gfs-sfcf.2026-12-03_06.00.00.nc")
    assert job["steps"] == one.steps == 4


def test_a_failed_rank_stream_stops_the_gathered_stream_and_says_which_rank():
    stream = gfs_history.RanksStream()
    job = gfs_history.ranks_frame_job(stream, [None, None], [{"error": None, "rows": {}, "found": {}, "settings": {},
                                                               "steps": 0}, {"error": "step fields: boom"}],
                                      lambda *a, **k: {}, Path("/tmp"), "2026-12-03_06.00.00", 1, 90.0, {})
    assert job is None
    assert "rank 1" in stream.error and "boom" in stream.error


def test_rank_take_is_none_when_the_stream_is_off():
    assert gfs_history.rank_take({}, 0.0) is None
    assert gfs_history.rank_take({"gfs_history": None}, 0.0) is None
