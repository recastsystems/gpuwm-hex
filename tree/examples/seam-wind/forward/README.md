# Forecast inputs and recording options

The 30 km regional case needs `analysis.nc`, the grid, static fields, orography and lateral boundary data under `mesh/`, the mesh-row manifest, and `contract/`. Set `SEAM_CASE` to the 14Z case. The neighboring 15Z analysis supplies the other endpoint for the verifying wind field. Install the hrrrv5 physics tables and set `GPUWM_HEX_WPS_GEOG` to the WPS geography data.

The same native two-rank partition and layout govern the forward and recording. `prepare.py` loads the pair from `SEAM_PARTITION_DIR` or creates it when absent. It records the scored edge IDs, cell and edge owners, two-component tendency basis and model levels in `input/`. Set `SEAM_CACHE` to choose a private cache. Use `SEAM_PYTHONPATH` for an engine source overlay.

Each recorder retains the two captures and strictly replays the sealed plan. The optional paths `SEAM_RETENTION_R1`, `SEAM_RETENTION_R2`, `SEAM_PAIRS_R1`, and `SEAM_PAIRS_R2` can supply previously resolved retention and CuPy indexer inputs from this case. The recorder resolves additional entries as needed. The evaluation set `SEAM_FIXED_FREE_MIB=40000` to hold memory-dependent batching constant.

For a one-hour map, run `continue_hour.sh WEIGHT NAME` under a two-GPU allocation after the fit. The first two time steps receive the wind correction, followed by 55 minutes of free forecast. It writes native history and diagnostic files under `arms/NAME/native`.
