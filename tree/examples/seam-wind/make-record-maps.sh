#!/usr/bin/env bash
# Build the fresh one-to-two-rank wind map; run only after both physical records seal.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
source "$example/forward/environment.sh"
native=$WORK/records/r1/plan
prefix=$WORK/records/r2/plan
out=$WORK/cpu-maps
mkdir -p "$out/layout"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -B -m hexcore.ad.rank_map --native-plan "$native" --rank-prefix "$prefix" --ranks 2 \
    --grid "$GRID" --cache-dir "$out/layout" --layout "$PARTBASE.part2.K3.npz" \
    --partition "$PARTBASE.graph.info.part.2" --steps 1,2 ${SEAM_MAP_FIELDS:+--fields "$SEAM_MAP_FIELDS"} > "$out/map.log" 2>&1
"$PY" -B - "$prefix" "$WORK/input/objective.npz" "$GRID" "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import netCDF4
import numpy as np

prefix, mask, grid, out = map(Path, sys.argv[1:])
edges = np.load(mask)["edge"]
with netCDF4.Dataset(grid) as ds:
    cells = np.asarray(ds["cellsOnEdge"][:], np.int32) - 1
    owner = np.full(len(ds.dimensions["nCells"]), -1, np.int8)
hold = np.full(cells.shape[0], -1, np.int8)
rows = []
for rank in range(2):
    d = Path(f"{prefix}-r{rank}")
    doc = json.loads((d/"rank-gather.json").read_text())
    for name, dest in (("edge", hold), ("cell", owner)):
        e = doc["entities"][name]
        ids = np.fromfile(d/e["l2g"], "<i4")[:e["owned"]]
        assert len(np.unique(ids)) == len(ids) and np.all(dest[ids] == -1)
        dest[ids] = rank
    v = [x for x in doc["fields"]["normal_velocity"]["local"] if x["step"] == 2]
    assert len(v) == 1, v
    rows.append({"rank":rank,"wind_at_step_2":v[0],
                 "map_sha256":hashlib.sha256((d/"rank-gather.json").read_bytes()).hexdigest()})
assert np.all(owner >= 0) and np.all(hold >= 0)
assert np.all(cells[edges] >= 0) and np.all(owner[cells[edges,0]] != owner[cells[edges,1]])
proof=dict(seam_edges=len(edges), scored_edge_ownership=np.bincount(hold[edges], minlength=2).tolist(),
           map=rows, covered_global_cells=len(owner), covered_global_edges=len(hold))
(out/"fresh-map-check.json").write_text(json.dumps(proof,indent=2)+"\n")
print(json.dumps(proof))
PY
