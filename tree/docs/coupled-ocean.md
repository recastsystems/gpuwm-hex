# Hex coupled to the dynamic ocean (`--ocean-mode coupled`, experimental)

`gpuwm-hex forecast ... --ocean-mode coupled` couples hex, on its MPAS mesh, to gpuwm-global's dynamic ocean:
the 1440 x 1080 x 75 Murray tripolar ocean at its GFSv17-class 900 s step (KPP, frazil, a split-explicit free
surface), or the 1 degree ocean. Off by default: without the flag nothing of this mode is imported and a forecast is
byte for byte what it was.

```sh
pip install "gpuwm-hex[ocean]"            # brings gpuwm-global 0.5.x and its dynamic ocean

# the ocean's grid and its start on the atmosphere's day (public data: ETOPO 2022, WOA23, RTOFS or GODAS)
gpuwm-global ocean build-grid --kind tripolar_025 --etopo-bed BED.nc --etopo-surface SURF.nc --out grid.npz
gpuwm-global ocean build-init --grid grid.npz --valid 2026112000 --start rtofs --rtofs-dir RTOFS --woa-dir WOA --out init.npz

gpuwm-hex forecast ... --physics-suite tempo_edmf --dt 150 \
    --ocean-mode coupled --coupled-ocean-grid grid.npz --coupled-ocean-init init.npz \
    [--coupled-ocean-device 1] [--out RUN]
# through the global door: --forecast-arg=--ocean-mode=coupled --forecast-arg=--coupled-ocean-grid=grid.npz ...
```

In Python:

```python
from hexcore.ocean_coupled import forecast
forecast(["--mesh", ..., "--init", ..., "--physics-suite", "tempo_edmf", "--out", "RUN"],
         ocean_grid="grid.npz", ocean_init="init.npz", ocean_device=1)
```

## What crosses

Every physics step hex adds up, on the card in float64, the fluxes its own surface step took over each owned cell's
open water; every 900 s (the coupling window, the ocean's step; the physics step must divide it) their means go to
the ocean, and the ocean's top level comes back as the SST and skin of the owned cells. The atmosphere runs each
window on the SST from the end of the last one.

| To the ocean (window means, per unit cell area, open water only) | From hex |
|---|---|
| net shortwave | `swdown (1 - albedo)`; leads under ice: albedo 0.08 |
| net non-solar heat | `emiss (glw - sigma tsk^4) - hfx - lh`; leads: the water tile's own fluxes at the SST |
| wind stress | `rho u*^2` along the 10 m wind, rotated onto the tripolar grid |
| fresh water | the step's precipitation minus evaporation (no runoff yet) |
| ice cover | hex's sea-ice fraction |

The exchange is gpuwm-global's `arwen_global.ocean_dyn.exchange` (hex is its `mpas_voronoi` row): conservative
weights made by our own code (each wet ocean cell cut into 6 x 6 sub-cells of exact spherical area, each given to the
hex cell holding its centre, cached beside the grid), one matrix and its transpose on the card. **One coastline:**
sea is the ocean's wet mask; a hex cell exchanges when hex calls it open sea (not a lake) and it overlaps ocean water;
land fluxes never enter the ocean and the ocean is written to those cells only. A wet ocean cell that hex calls all
land takes its nearest exchanging cell's fluxes; the count is in the receipt.

**Books, every window, printed and asserted:** the heat (J) and water (kg) the exchanging hex cells handed over
against what the ocean took, relative difference below 1e-12 or the run stops; beside them the ocean's own surface
heat for the window, its frazil, the over-ice heat and water hex's ice kept, and the SST range. A top level outside
-5..45 C stops the run before the atmosphere sees it.

**The coastline spread.** A hex cell that is all sea to hex but partly over land in the ocean's mask takes its
fluxes over its whole area, while the exchange's weights carry only its overlap with ocean water, so where the two
coastlines differ the overlap alone hands the ocean more or less than hex lost. Heat and fresh water are therefore
remapped with the global difference spread evenly over the wet ocean per unit area (ArWen Global's remap rule), and
the books are kept on hex's own cell areas: the ocean takes all that hex handed over. The size of the spread is
printed every window (`coastline_heat_rel`, `coastline_water_rel`). Stress and ice cover are not spread. Measured on
60 km hex and the 1 degree tripolar grid (2026-11-20, first 6 h): hex's exchanging cells cover 1.0044 times the
overlap area, and without the spread hex lost 7.0e18 J more than the ocean received (22 % of the net 3.2e19 J; the
coasts carry the strongest fluxes, the net is a small residual), about 0.9 W m-2 over the wet ocean.

A mesh that does not cover the ocean is refused by name (more than 5 % of the ocean's wet area under no open-sea hex
cell, as on a regional mesh): every ocean cell outside it would take an edge cell's fluxes. `--coupled-ocean-books F` (or `--out`: `RUN/coupled-ocean/
books.jsonl`) keeps them; with `--out` the run also writes the window forcing on the ocean grid every 6 h and the
ocean's state (theta, top-level currents, sea level, KPP depth) daily under `RUN/coupled-ocean/`.

## Scope (experimental)

- **Sea ice** stays hex's: the MPAS Noah sea-ice energy balance on the analysis's ice cover, held. The ocean takes the
  leads' fluxes under ice; the over-ice terms are booked, not passed. Coupled multi-category ice on the tripolar grid
  is refused (as it is for ArWen Global).
- **Restoring**, the sponge and the SSS piston are off in the coupled ocean.
- **Fresh water** enters the ocean as a virtual salt flux with its global mean removed (the ocean's volume and salt
  content do not change); the water books close at the interface. Snow falling on open water is handed over as water
  without the heat that would melt it.
- **Frazil:** where leads under hex's held ice freeze, the ocean keeps its top level at freezing and books the heat
  (on day 1 of the 60 km run below, 1.8e19 J against 2.3e20 J of net cooling handed over); the ice it implies is not
  passed to hex's ice.
- **One rank for the atmosphere** (refused by name otherwise); the ocean on the same card or on card K of the same
  machine (`--coupled-ocean-device K`: one copy of the forcing and of the SST each window, no host copy per step).
- **ArWen-physics route only** (`tempo_edmf`, or another suite with Noah-MP and the revised MM5 surface layer); the
  MPAS-physics route refuses the mode by name until its hook lands.
- **Restart:** hex's window sums ride the surface service's words; the ocean state rides the restart payload. A step
  rolled back after it ran a coupling stops the run by name (the ocean is not in the per-step snapshot).
- The start: the ocean and the atmosphere's open sea start from the ocean start's own SST (RTOFS or GODAS).
  `--coupled-ocean-sst-match` instead matches the ocean's mixed layer to the atmosphere's analysis SST (measured on 30
  Nov: the GFS SST was 0.6 K colder than OISST and the match cost 0.29 K at day 0, 0.17 K at day 5). No skill is claimed.
- **Seas the ocean grids do not hold** keep hex's analysed SST (they are never exchanged): the Black Sea, the Caspian,
  the Great Lakes and other inland water on both tripolar grids, and the Baltic on the 1 degree grid.
- **The ocean's calm columns:** under weak wind and strong sunshine the dynamic ocean's KPP layer stays within a few
  metres of its 2 m top level, so the southern subtropical highs warm by 1 to 2 K in five days in a coupled run
  (measured on 60 km hex with the 1 degree tripolar ocean, 2026-11-20). The ocean-only door answers that with SST
  restoring, which a coupled run does not use.

## Measured (30 Nov 2026)

- **60 km hex (x1.163842, 55 levels, `tempo_edmf`, dt 150 s) + the 1 degree tripolar 75-level ocean on one 32 GB
  card:** 5 days in 42 min 48 s wall, card peak 24,172 MiB, 480 windows; heat and water handed over against taken at
  most 3.9e-14 and 1.2e-14 relative. The same atmosphere with fixed SST: 37 min 16 s, 23,181 MiB.
- **Repeatable and restartable:** a rerun is byte for byte the first (history, ocean files, books); a run resumed from a
  checkpoint is byte for byte the straight run from there (120 km, 1 degree tripolar ocean).
- **Off by default:** with the mode off, a forecast is byte for byte the 0.7.0 candidate's (120 km, 6 h, 434 variables).
- **The 1/4 degree tripolar ocean** needs more than 28 GiB of its own on a card (measured on a 32 GB card: out of
  memory under a 28 GiB pool limit), so it does not fit beside 60 km hex (24.2 GiB) on a 32 GB card; give it its own
  card with `--coupled-ocean-device` (not yet run on two cards).
- **Checked independently (30 Nov):** every exchanged flux recomputed by hand from hex's own fields on all 116,100
  exchanging cells at three steps agrees with the coupler to float32 rounding (signs: heat and water positive into the
  ocean, stress along the 10 m wind); over one day the ocean's own heat content changed by the heat handed over plus
  its frazil to 1.3e-9 of a window's heat; the remap conserves at rounding and stays within its input's range on four
  more mesh and grid pairs (120 km and 30 km hex, 1 degree regular and both tripolar grids).
