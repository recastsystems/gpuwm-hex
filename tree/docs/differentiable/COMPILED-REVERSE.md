# The compiled reverse (EXPERIMENTAL, opt-in, off by default)

> **Experimental, opt-in, off by default: one card, or one rank per card with `--cards`; any architecture and any
> mesh size.** Scope: the dry dynamical-core step. Measured: sm_120 and sm_89 (`ARCHS_CHECKED`) and meshes up to
> the 210,178-cell variable 60-15 km mesh (`SIZES_CHECKED`; 60 km runs in the card tape at about 55 GiB free at 55
> levels, its measured peak plus 10 %). Since 0.7.4 another architecture or a larger mesh runs with one line saying
> it is outside what was measured, and `adjoint-test --reverse compiled`'s dot check is its proof; memory is priced
> against the card in hand (15 km on one card is refused on its measured memory, 100.26 GB before the backward ran
> out). Until 0.7.4 both were refused. Two more doors, also experimental: `--cards A,B,...` on `adjoint-test` and
> `sensitivity` runs the step as one rank on each card (the multi-rank halo adjoint), and `param-grad --reverse
> compiled` gives the gradients of one call of four physics schemes to ten of their constants (below).

`--reverse compiled` runs the tangent and the adjoint of hex's **dry v8.4.1 dynamical core step** through compiled
derivative rules, one per CUDA kernel of the step, on one card. The default, `--reverse window`, is the route the
doors ran before this option existed, unchanged: a recorded window of the whole forecast.

Not every rule is generated: the five analytical rules of `kernels/mpas_special_ad.cu` (`prep_mass`,
`couple_cells`, `recover_wsm6`, `enforce_rw_endpoints`, `acoustic_prepare`), the Python rules of the clamp
(`clamp_wsm6_v841_f32`) and the lagged heating (`add_lagged_diabatic_theta_v842_f32`), the binary64 Python paths of
`enforce_rw_endpoints` and `acoustic_prepare` (`--reverse-precision f64`) and the window route's
`external_tendency_rule` (Rust, `wrules.rs`) are written by hand and checked by their own tests where they have
one (the clamp, the heating and `couple_cells` by unit tests of tangent and reverse, the binary64 paths by the
true-double whole-step transpose of `tests/test_ad_compiled_reverse_gpu.py`, the Rust rule by its unit test),
and otherwise only through the transpose of the step or window they run in.

## What was checked (sm_120, 26 to 27 Nov 2026)

- **The door, run as a user would on the built wheel at 120 km** (`x1.40962`, a 32 GB sm_120 card, at the door's own
  defaults: 45 levels and dt 60 s):

  | `--reverse-precision` | dot 1 | dot 2 | repeat | zero | backward |
  | --- | --- | --- | --- | --- | --- |
  | f64 (the default) | rel 5.8e-16 | rel 0 | 0 B | 0.0 | 2.98 s |
  | f32 | rel 9.2e-8 | rel 4.8e-7 | 0 B | 0.0 | 1.00 s |

  Both runs: no kernel without a rule, no NaN, card peak 17.1 GB. A 55-level door run needs `--dycore-levels 55`.
- **The whole step with the verifiers' own driver, on the real start at 55 levels** (the init's levels and the mesh
  row's step):
  - in true double at 120 km (dt 600 s), the transpose reads 1.83e-14;
  - the forward is untouched (0 bytes differ).
- **The gather reverses against the taped rules, kernel by kernel, on real 60 km launch arguments** (55 levels,
  dt 360 s): 57 CORRECT, 0 WRONG, 2 NOT TESTED of 59. The two not tested are `add_pair_inplace_f32`, which the step
  never launches, and `acoustic_prepare_v841`, whose tangent and reverse are both exactly 0 on the captured launch.
  The forward's branches are taken in every limiter: 0 branch differences in all 18 limiter launches.
- **60 km (27 Nov 2026).** The whole one-card reverse in the card tape (the door's own engine call), 55 levels,
  dt 360 s, held 65.27 GiB of card memory for one step on an earlier build. Through the door on a 96 GB card
  (30 Nov 2026) its whole-card peak was 51,532 MiB and its dot, repeat and zero tests passed (worst dot 8.980e-16 in
  double precision, 0 bytes differ between two adjoint runs, the adjoint of zero 0.0, no kernel without a rule). On a 32 GB card the host offload ran out of card memory at
  32.42 GB in its recorded forward (the snapshots on disk), so the door refuses the host offload above 60,000 cells
  and runs the card tape where it fits. The vertical limiter's taped rule takes its branch from the forward: its
  real 60 km launch reads 6.3e-16 in double (2.95e-5 without the forward's branch).
- **Owed, before the scope widens:**
  - a 60 km run on a 32 GB card (the host offload's card memory bounded);
  - the 30 km whole step (only its multi-rank halo transpose has run);
  - the compiled-against-taped whole-step gradient, per field. The taped route does not fit a 32 GB card: it needs
    about 40 GiB at 120 km.
- **Measured on sm_89 (RTX 4090, 3 Dec 2026):** the door at 120 km x1.40962, 55 levels, in host offload: f64 worst
  dot 1.604e-14, f32 1.104e-05, repeat 0 B, zero 0.
- **Fixed (27 Nov 2026):** the taped double rule of `fct_vertical_low_order_v841` decided its branch on a
  recomputed residual; it now takes it from the forward's `vres` (a hand edit in
  `generated/mpas_transport_v841_ad.cu`, not yet in its generator).

## What it covers

- **Covered:** one or more steps of `hexcore.cuda_driver.CudaDryDycoreDriver` (`step_device`): the split-explicit
  dynamics, the acoustic substeps, divergence damping, the upper damping layer and the monotonic third-order
  transport of six moisture species. The step's forward kernels are the forecast's own, launched unchanged, with
  one difference in form: where the default forecast fuses kernels (the divergence damping into the momentum
  update, the column solve into one kernel), the observed step runs them separately, through the forward's own
  switches (`GPUWM_HEX_FUSED_DAMP_RU=0`, `GPUWM_HEX_FUSED_COL_SOLVE=0`), which give the same output words; they are
  set only while a step is observed and put back afterwards. Two kernels that re-tile a ruled kernel (the same
  arguments and operations: `transport_vertical_flux_hoist`, `acoustic_ru_chunk_v841`) take its rules
  (`hexcore/ad/compiled/forward_forms.py`).
- **Built from a real start:** `--grid` (an MPAS grid file) and `--init` (an MPAS init file, such as
  `gpuwm-hex global --stage init` writes). The init's columns are interpolated to a 45-level hybrid
  terrain-following grid with a 30 km top (`--dycore-levels N` for another count); moisture species the init carries
  are used, the others start at zero. The time step is `--dt` (default 60 s).
- **Where the recording goes (chosen before anything is built, and printed as the run's `mode` line):** on a mesh
  of up to 60,000 cells, the card tape when it fits in the card's free memory beside the forward; otherwise the
  recorded snapshots go to host memory (host offload), and with `--spill-dir DIR` those of 4 MiB and up go to a
  private folder under DIR (a fast local disk), removed when the adjoint ends. Above 60,000 cells, the card tape
  where its need fits, else a refusal by name: the host offload is not offered there, because at 60 km, 55 levels,
  dt 360 its recorded forward ran out of a 32 GB card at 32.42 GB. Where nothing fits, the door refuses before
  anything is built and says the need. The needs are scaled from measured runs: the forward alone held 86 GiB at
  15 km with 55 levels, so a whole-globe 15 km start does not fit one 96 GB card; the card tape's whole-card peak
  was 51,532 MiB for 1 step at 60 km with 55 levels through the door, priced with the one 10 % margin, and each
  further step adds the growth an earlier build held between 1 and 2 steps (65.27 and 72.9 GiB).
  The per-kernel taped rules do not run with host offload, and asking for both is refused by name.
- **What it costs (measured, 60 km x1.163842, 45 levels, 1 step, host offload, on a shared 96 GB card):**
  recording 22.5 s, backward 179.2 s, host peak 41.5 GB; the door's whole run (build, three adjoints, two tangents)
  8 min 19 s. That build ran four kernels on their per-kernel taped rules. This build runs two of them on gather
  reverses again (below), and its cost has not been measured yet. With every kernel on its gather reverse the
  backward was 15.8 s.
- **Precision (`--reverse-precision`).** f64 (the default) is the true-double step: the tangent, the taped rules and
  their tapes in double, with a dot bar of 1e-10. f32 runs the tangent and the taped rules in single precision, with
  a dot bar of 1e-4. In both modes the gather reverses accumulate in double. The tangent and adjoint kernels compile
  without flush-to-zero.
- **Gradient type (`--ad-grad-prec`, experimental).** The type the reverse accumulates its gradients in: f64 (the
  default; also when the word is absent and `HEX_AD_GRAD_PREC` is unset), f32, or auto: f32 when
  `--reverse-precision f32` runs on a card whose double rate is 1/16 of its single rate or less (compute capability
  12.0), else f64. The dot bar is the one of `--reverse-precision`. Without `--reverse compiled` the
  word is refused by name. With f32 (or auto picking f32) the gradient is not bit-repeatable (cause not yet
  traced): the door's repeat test reads FAIL while its dot stays inside the bar. Measured at 60 km
  x1.163842, 45 levels, one step, on a 96 GB card of compute capability 12.0 shared with another run: no
  word (f64) PASS, dot 8.0e-08, repeat 0 bytes, backward 2.1 s; `--ad-grad-prec auto` FAIL on repeat only,
  dot 1.8e-07 and 4.5e-07, about 105 MB differing, backward 2.4 s (no faster there).
- **Sizes on one card** (the door runs one rank on one card):

  | mesh | levels | what happens |
  | --- | --- | --- |
  | 120 km `x1.40962` | 45 or 55 | fits (whole-step runs on 32 GB and 96 GB cards) |
  | 60 km `x1.163842` | 55 | the card tape, a 51,532 MiB card peak for 1 step: a card with about 55 GiB free. Refused by name on a 32 GB card |
  | variable 60-15 km `x1.210178` | 55 | checked: a whole-step door run in card tape on a 96 GB sm_120 card (55 levels, dt 90: f64 worst dot 2.54e-15, card peak 61.4 GiB) |
  | 30 km `x1.655362` | any | runs with one line: no whole-step run at that size yet |
  | 15 km `x1.2621442` | 45 | **refused**: the compiled reverse ran out of card memory at 94.35 GiB (a separate run) |
  | 15 km `x1.2621442` | 55, dt 90 | **refused**: on a whole 97 GB card the forward alone peaked at 85.97 GiB, and the 1-step reverse (host offload) ran out in the backward with 100.26 GB allocated (the 2-step checkpointed one the same way); host memory held 759.8 GB (785.2 GB checkpointed) |
- **Not covered, refused by name before any card is taken:**
  - any physics: a row or a plan (`--row`, `--plan`, `--mesh`, `--init` without `--dycore-only`), `--cumulus`,
    `--hrrrv5-rules`, `--tempo-image`, `--boundary-layer`, `--radiation-seed`, `--physics-mode`;
  - the window route's rank words (`--record-ranks`, `--rank-plans`): the compiled door's ranks are `--cards A,B,...`
    (below); `--ad-grad-prec` with more than one card (the multi-rank reverse takes no gradient type);
  - a limited-area mesh (a `--grid` or `--init` with cells whose neighbour is outside the mesh, or a lateral-boundary
    zone): the compiled reverse is the global dry dynamical core step and has no lateral-boundary, specified-zone,
    relaxation-zone or regional-solve rule. A limited-area gradient runs on the default `--reverse window` with a
    limited-area row;
  - the window route's own words (`--inner-model`, `--plant-error`, `--directions`, `--taylor`, `--session`,
    `--objectives`, `--gradient-mesh`, and the rest): each is named in the refusal.

## Running it

    gpuwm-hex adjoint-test --reverse compiled --dycore-only \
        --grid x1.163842.grid.nc --init init.nc --out at60 [--steps 2] [--dot-directions 2] [--seed 1] [--card 0]

prints, for each test direction, the whole-step dot test `<TL dx, w>` against `<dx, AD w>` and its relative
error; the repeat test (bytes that differ between two adjoint runs of the same seed, expected 0); the zero test (the
adjoint of a zero seed, expected exactly 0); the count of launched kernels without a compiled rule (expected 0) and
of NaN in the adjoint. PASS needs every dot within 1e-4 relative (the tangent runs in single precision), repeat 0,
zero 0, no kernel without a rule, no NaN. `receipt.json` in `--out` holds every number.

    gpuwm-hex sensitivity --reverse compiled --dycore-only --grid G --init I --out s60 \
        --metric theta_m --circle 40,-100,800 --levels 1-10 [--steps N]

writes `sensitivity.npz` (`dJ_drho`, `dJ_drho_theta`, `dJ_drho_u`, `dJ_drho_w`, `dJ_dscalars` on the dynamical
core's own arrays, with `latCell` and `lonCell`) and `receipt.json`, for J the mean of `theta_m` (or `rho_theta`)
over the region and levels after the steps. This route draws no map.

From Python:

    from hexcore.ad_session import SensitivitySession
    s = SensitivitySession("runs/c", reverse="compiled", steps=2,
                           words=["--dycore-only", "--grid", G, "--init", I])
    g = s.gradient("theta_m", circle="40,-100,800", levels="1-10")
    g["fields"]["dJ_drho_theta"]        # numpy, [levels, cells]

Each `gradient` is the command's answer in its own folder (`runs/c/g0001`, ...); no program stays loaded.

## EXPERIMENTAL: the multi-rank halo adjoint and the physics-parameter gradients

Each is a door and a Python call, off unless asked for; the doors call the Python functions below. On a 120 km start
(RTX 4090, 3 Dec 2026) each door gave the same numbers as the direct Python calls, to the float: `param-grad`
for the MYNN, non-orographic and (strict numerics) orographic constants, and `adjoint-test --cards 0,0` for its
tangent and adjoint dots.

    gpuwm-hex adjoint-test --reverse compiled --dycore-only --grid G --init I --cards 0,1 --out mr [--steps N]
    gpuwm-hex sensitivity --reverse compiled --dycore-only --grid G --init I --cards 0,1 --out smr         --metric theta_m --circle 40,-100,800 --levels 1-10

run the dry step as one rank on each named card, in order, through `halo_ad` (a card named twice holds two ranks).
`adjoint-test` prints the one-card door's dot, repeat and zero tests and adds the halo transpose test; `sensitivity`
writes the one-card door's `sensitivity.npz`, gathered onto the whole mesh. Every card's architecture is named
against `ARCHS_CHECKED` (one line off it),
each rank's memory share is priced as the one-card door prices a run (a rank's cells plus 15 % for its halo; a card
with two ranks gives each half its free memory), and the size record's line is printed at every rank count. The receipt states
that a split run's scalar-transport gradient is not the one-card gradient (below). `--spill-dir` is offered;
`--ad-grad-prec` with more than one card is refused by name.

    gpuwm-hex param-grad --reverse compiled --grid G --init I --out pg         [--knobs mynn,oro,sas,ngw | NAME,...] [--columns N] [--circle LAT,LON,KM | --box ...]         [--reverse-precision f64|f32] [--check]

gives the gradients of two stated scalars of ONE call of each scheme asked for (the MYNN surface layer, the GSL
orographic drag, the GFS SAS convection, the UGWP non-orographic drag) on the start's columns, to its constants
in `param_ad.PARAM_SPECS`: ten of them, every one but `sas_pgcon` (asked for, one line: no output of the released
SAS depends on it, so its gradient is 0 and is not reported). With gpuwm 3.0.9 the SAS constants were checked after the evaluator's workspace was given the
installed SAS's slot count (it was two short, and its reverse failed its checks): `--knobs mynn,sas --check` on all
40,962 columns of a 120 km start (sm_120, 4 Dec 2026) read primal 0 of 36,374,256 B differ, joint dot rel 5.7e-14,
tangent against reverse 1.8e-13, repeat 0, zero 0. It is not the gradient of a forecast: no model step runs. The scalars, and the inputs a start does
not hold (boundary-layer height 800 m and the rest), are written in `receipt.json`. `--check` adds each scheme's
primal against the released kernel, the joint state and parameter dot test, each constant's tangent against the
reverse, and the repeat and zero tests. The orographic constants run on any architecture; off sm_120 one line names
it (on sm_89 in the default numerics the evaluator's primal differs from the released scheme by 52,614 of
145,491,696 B in the last bits, both being compiled with contraction, which differs by architecture; under
`GPUWM_HEX_NUMERICS=strict` it is equal to the bit on all 60 km columns); MYNN and SAS are refused under strict
numerics. Without `--reverse compiled`, `param-grad` runs as before.

- **`hexcore.ad.compiled.halo_ad`:** the exact transpose of the v8.4.1 halo exchange, and the multi-rank tangent
  and reverse of the dry step over it (`build_partitioned_dry_dycores`, `run_multi_rank_dycore_tl`,
  `run_multi_rank_dycore_adjoint`, `run_multi_rank_halo_transpose_test`). Checked: the transpose alone at 1e-15 to
  1e-14 at 60 km and 30 km (2 and 4 ranks, one 32 GB card); the whole step at 120 km, 2 ranks, dot 1.8e-14, forward
  equal to the one-card forward to the bit. Limits: the scalar-transport gradient differs from the one-card gradient
  by a relative L2 of 6.4e-3 at 120 km (the dynamics fields by 1e-6 or less); there is no memory plan, and 60 km at
  2 or 4 ranks does not fit one 32 GB card (60 km at 2 and 4 ranks was measured on a 96 GB
  card: 1.47e-15 and 2.51e-14); the process and NCCL links have the reverse only.
- **`hexcore.ad.compiled.param_ad`:** tangent and reverse with respect to scheme literals, over one scheme call's
  argument arrays given by the caller: `MynnSurfaceParamAD` (three surface-layer constants), `UgwpOroParamAD` (four
  orographic drag constants), `GfsSasParamAD` (`sas_c0_autoconv`, `sas_c1_downdraft`), `UgwpNgwParamAD`
  (`ngw_amp`), with `ParamTLContext` holding the values, tangents and gradients. Checked on all 163,842 columns of a
  real 60 km start (27 Nov 2026, the gpuwm of that day): dots in double and single; the tangent against finite
  differences within 0.03 % on smooth columns for the MYNN, orographic and SAS knobs (columns where the scheme
  switches branch are counted apart), and within 0.3 % on the column totals for `ngw_amp`. A tangent on
  `sas_pgcon` runs with one line (no output of the released SAS depends on it: it is 0); the orographic evaluator
  runs off sm_120 with one line (sm_89: equal under strict numerics, last-bit differences in the default). Refused
  by name: MYNN and SAS under strict numerics. `run_rrtmgp_chunked` is a forward only (no radiation gradient), chunked
  under the RRTMGP index overflow at 60 km.

## How it is built

- **Every FCT limiter takes its branches from the forward.** In both the tangent and the gather reverse of
  `fct_horizontal_low_order_scale_elem_v841`, `fct_finish_elem_v841` and `fct_vertical_low_order_v841`, each clamp,
  positivity and flux-sign branch is taken from the forward's own float output, never from a recomputation. So the
  derivative follows the float forward's branches, and no kernel is held off the gather dispatch (`GATHER_OFF` is
  empty).
- **`recover_terrain_w_f32` is on the gather dispatch**, with its interior-level terrain-flux terms.
- `tests/test_ad_compiled_reverse_gpu.py` compares each of these four gather reverses with its taped rule on a real
  start, and runs the true-double whole-step transpose against 1e-10. It runs on a card, with
  `GPUWM_HEX_COMPILED_GRID` and `GPUWM_HEX_COMPILED_INIT` set.
- `hexcore/ad/compiled/`: the engine, the compiled rules (`kernels/`, NVRTC only, through CuPy; no compiler other
  than NVRTC runs), a step tape in CuPy, the dycore builder and the door. Nothing in it is imported by the forecast.
- The dycore this route builds is given an `ObservingKernelCache` (a subclass of the forecast's kernel cache): each
  launch is passed to the engine only while an adjoint or tangent is being recorded. A proxy for that dycore's `cp`
  records explicit buffer copies only inside the recorded block; leaving it, normally or by an exception, gives the
  dycore its own `cp` back. No module of cupy, gpuwm or hexcore is patched.
- Nothing outlives the adjoint object: closing the engine (or leaving its `with` block) releases its tape, its
  buffers, its mesh tables and every compiled module and kernel the rules loaded. One engine is open at a time.
- No pointer of a shipped rule carries a restrict qualifier (a test reads every shipped `.cu`, `.cuh` and the CUDA
  held in Python strings).

## Checked

- `tests/test_ad_compiled_reverse.py` (no card): the refusals above, the default route, the shipped kernels and
  their includes, package-relative imports, the help text.
- `tests/test_ad_compiled_reverse_gpu.py` (a card): the dycore's `cp` and the cache after an exception, nothing of
  the engine left after it closes, the tape's restore order; with `GPUWM_HEX_COMPILED_GRID` and
  `GPUWM_HEX_COMPILED_INIT` set, the door's PASS and the forward check below.
- `tools/ad/compiled_reverse_forward_bytes.py --grid G --init I --out DIR`: in one process a forward, then the
  compiled adjoint and tangent, then the forward again on a new dycore and on the first one restored to its start;
  each compared byte for byte with the same forward in a fresh `python -I` process. It prints `ALL 0 BYTES` and exits
  0 only when every comparison is 0 bytes and nothing of the engine is left.
