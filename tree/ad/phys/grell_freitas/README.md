# Grell-Freitas Cumulus (`cu_grell_freitas`) Tangent-Linear and Adjoint Kernels

**Wired, experimental (0.7.4).** `build.sh` builds `gf_ad.fatbin` (sha256 `eeab843b6673bf39...` with NVCC 13.4.92),
`gen/add_rows_gf.py` adds the five rows to the 3 km storm kernel set `storm-bs5-lean2-astra2-dyn6`, and the result,
`storm-bs5-lean2-astra2-dyn6-gf` (204 rows), is the pinned download `ad-kset-storm-bs5-lean2-astra2-dyn6-gf-v1.tar.gz`.
`gpuwm-hex adjoint-test --row hrrrv5-q12.96.2890.n40.60w91.30 --init START --cumulus cu_grell_freitas` (or the 3 km
row) records with the scheme on and differentiates it live; its verdict is the whole-window check. `tangent`,
`sensitivity` and `param-grad` with it print one line on a row with no passing `adjoint-test` (`ad_doors.CUMULUS_UNCHECKED`).

Build-time generator, carriers, and `ad.entry/v1` kernel-set rows for the five CUDA kernels
of `tree/src/hexcore/mpasphys/gf_mpas_v842.py`:

- `gf_mpas_columns`
- `gf_mpas_add_radiation`
- `gf_mpas_pack_surface`
- `gf_mpas_pack_inputs`
- `gf_mpas_scatter_outputs`

## Architecture

- `gen/gen_gf.py`: reads `gf_mpas_v842.cuda_source()`, verifies its pinned SHA-256
  (`3a216a4836c44480...`), and re-types `_SCHEME_SOURCE` over four scalar carrier types
  (`GF_AF` TL, `GF_AR` taped reverse, `GF_AF64` DP TL, `GF_AR64` DP taped reverse).
- `cuda/gf_ad.cuh`: carrier types using exact binary32 primal operations and binary64
  local partials/accumulations, with per-thread stack-local `GfTape*` descriptors (zero
  module-wide global tape state).
- `gen/mkspec_gf.py`: emits valid `ad.entry/v1` `launch_abi` specs in `kset/specs/*.json`
  and `kset/rows.json` matching every forward kernel's exact argument list.
- `gen/add_rows_gf.py`: merges the built `gf_ad.fatbin` and `kset/` rows into a kernel set
  (mirroring `tree/ad/phys/cumulus/gen/add_rows_nt.py`).

## Build

```bash
ENGINE_PY=python3 NVCC=nvcc bash tree/ad/phys/grell_freitas/build.sh /tmp/build-gf
python3 tree/ad/phys/grell_freitas/gen/add_rows_gf.py <base_kset> <out_kset> /tmp/build-gf tree/ad/phys/grell_freitas/kset
```

## Provenance and Licence

Derivative generator and carrier wrappers are Apache-2.0. The linearised forward source is
`tree/src/hexcore/mpasphys/gf_mpas_v842.py`, derived from MPAS-Model v8.4.2
`physics_wrf/module_cu_gf.mpas.F` (distributed under the WRF public-domain notice; hex
transcription carries the MPAS-Model LANS/UCAR notice; see `tree/NOTICE` sections 1 and 3).
