# Sensitivity of a GFS v17 forecast

A tangent estimates how a small change to the initial state changes the forecast. An adjoint works backwards from a chosen quantity at the end of the forecast. For example, it can map which initial temperatures affect the mean temperature over a region. Each command compares its derivative to new forward forecasts started with small perturbations.

**What was read.** All at 120 km (x1.40962, 55 levels, two 720 s steps from GFS 2024-05-21 00Z). On the 0.7.1 code before its adjoint patch (hex fe3900efb, gpuwm engine afc6c47fea), one 32 GB card, 1 h 05 min, card peak 24,812 MiB: `tangent`'s rows give AGREES TO FIRST ORDER (centred ratio 0.995536 to 1.006285 at 8 sizes, h 1 to 0.000316), offering `theta_m_tl` (0.999066 to 1.001155 at 8 sizes, h 1 to 0.000316) and `rho_tl` (0.995240 to 1.004158 at 9 sizes, h 1 to 0.0001); `qv_tl`, `rho_u_tl` and `rho_w_tl` are NOT JUDGEABLE and go to `tangent.UNCHECKED.nc`. That run itself printed FAIL and exited 3, because the rule then in force called `rho_w_tl` FAIL. This release corrects that rule (see the changelog); the verdicts above are the same run's rows judged by the corrected rule. On the 0.7.0 code, one 96 GB card each: `tangent` printed AGREES TO FIRST ORDER (centred ratio 0.995308 to 1.001971 at 7 sizes, h 1 to 0.001), offering `theta_m_tl` and `rho_tl`; `qv_tl`, `rho_u_tl` and `rho_w_tl` printed NOT JUDGEABLE and were written to `tangent.UNCHECKED.nc`. `sensitivity` printed AGREES TO FIRST ORDER (0.995475 to 0.999564 at 4 sizes, h 0.00316 to 0.0001), offering `dJ_dtheta_m`. `adjoint-test` and `param-grad` did not complete their check on this release's code before it was cut; on earlier builds of the same window `adjoint-test` read AGREES TO FIRST ORDER (gpuwm engine af58fd3b2e) and `param-grad` AGREES, with the vapour and turbulence-energy multipliers NOT JUDGEABLE and not offered (gpuwm engine 9628f11f60).

## Start from a forecast

Install the AD extra in a separate Python 3.14 environment as described in the [installation guide](../README.md#install). Prepare a global analysis using the forecast command. Keep the run folder, including its mesh, initial state and GFS physics start. The example uses a 120 km mesh, 55 levels and two 720-second steps. Step counts on the derivative commands refer to this short forecast window.

```sh
gpuwm-hex global --row global-120km --cycle 2024-05-21T00 --hours 1 --work-dir start120 \
    --forecast-arg=--physics-suite=gfs_v17 --skip products --skip score --skip export
```

## Choose a command

```sh
gpuwm-hex tangent --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 --out tangent120
gpuwm-hex adjoint-test --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 --out check120
gpuwm-hex sensitivity --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 \
    --metric theta_m --box 30,45,-100,-80 --levels 1-10 --map-level 5 --out gradient120
gpuwm-hex param-grad --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 \
    --circle 20.4,-26.2,1500 --out params120
```

| Command | What to read |
|---|---|
| `tangent` | Prints the predicted change and the corresponding changes from perturbed forecasts. Each available end-field projection gets its own check on the same ladder of perturbation sizes. The field list names `theta_m_tl`, `qv_tl`, `rho_tl`, `rho_u_tl` and `rho_w_tl` for temperature, vapour, density, horizontal edge momentum and vertical momentum. Read each verdict before opening `tangent.nc`. |
| `adjoint-test` | Prints the tangent–adjoint dot products, the result for a zero perturbation, and the change in the chosen metric against perturbed forecasts. Read each check in `receipt.json`. Each moisture species is checked on its own transpose pair, at the window end and on the returned start gradient, so an error in one tracer such as vapour is not hidden by the others. |
| `sensitivity` | Prints the final metric, a check on its initial-temperature gradient and the status of each output field. Writes a map of `dJ_dtheta_m` in the output folder for inspection. Vapour, density and the two momenta are also checked by default, each along its own direction; the gradient file holds every field whose check passed, and a field whose check did not pass goes in `sensitivity.UNCHECKED.nc` with its reason in the receipt. `--check-all` runs each field's full ladder of sizes. |
| `param-grad` | Prints the metric change per unit multiplier on the physics tendencies for theta, horizontal winds, moisture species, number concentrations, turbulence energy and ozone. It checks up to four individually, choosing the largest magnitudes at least 2% of the largest, then checks the offered group together. Use `--check-all` to check every nonzero multiplier individually. Inspect the offered and withheld names in the receipt. |

Each output folder contains a machine-readable `receipt.json`. Read its `check` section before using a NetCDF field or quoting a parameter gradient. A result for one field or multiplier applies only to that quantity and window.

## Read the verdict

| Printed verdict | Meaning | Exit |
|---|---|---|
| PASS | Across a resolved range of perturbations, the remaining error shrinks at second order and the centred differences agree. The applicable dot-product and zero checks also pass. | 0 |
| AGREES TO FIRST ORDER | Forward changes track the prediction within the reported tolerance over a range of sizes. The test cannot establish second-order convergence. The result is offered at this stated accuracy. | 0 |
| FAIL | A resolved check contradicts the derivative, or a required transpose or zero check failed. Affected outputs carry `.FAILED-CHECK`. | 3 |
| NOT JUDGEABLE | Rounding or changes in forecast behaviour prevented the test from resolving the derivative over enough sizes. Affected outputs carry `.NOT-JUDGEABLE`. | 4 |

Use `--proof` to require PASS. In ordinary mode a first-order result has `offered: true` and `pass: false`. A refusal before the run is a separate outcome.

`adjoint-test` checks one transpose pair for each end field of the window state, and one more for each of the ten scalars (vapour, the condensates, their number concentrations, turbulence energy and ozone) at the window end and on the returned start gradient. A pair whose end weight is the tangent's own output (each end field, each end species) is held to 4 single-precision roundings. The random whole-state pair and the start-species pairs share one random end weight, so each is a sum whose terms cancel, and the binary32 rules the window's tangent keeps (the scalar transport and its limiter, which take the forward's branches) can put it over 4 roundings with no fault in the reverse: such a reading passes only while its gap is within three times the tangent's own linearity residual on that pair (the tangent of three times the direction, over three, against the tangent of the direction, weighed as the pair weighs it). The printed line names each pair read that way with its share of the residual, and `receipt.json` keeps the residual. `--proof` holds every pair to 4 roundings. One limit is known: the adjoint of the step that hands the microphysics' precipitation to the land surface of the next step fails an independent transpose check over the forecast window (read at one and at two steps; its matched pair passes), so a sensitivity that passes through that hand-over is not verified to the transpose bar in this release.

## Worked example: temperature over the eastern United States

The sensitivity command above averages modified potential temperature (`theta_m`) over 30–45° N, 100–80° W and model levels 1–10 at the end of the window. Its map shows how that average responds to a change in initial modified potential temperature at level 5. The positive patch lies inside the box. The image comes from an earlier build's run of this command, which printed NOT JUDGEABLE and withheld the file; on this release's code the same window prints AGREES TO FIRST ORDER. The colour shows the calculated gradient even when its check is inconclusive. [Example receipt](img/0.7/theta-sensitivity.receipt.json)

![Withheld initial-temperature gradient at model level 5 for the two-step regional mean](img/0.7/theta-sensitivity.NOT-JUDGEABLE.png)

## Running the multipliers forward (experimental)

`param-grad`'s parameters are multipliers on the tendencies the GFS v17 physics hands the dynamics each step
(theta, u, v, qv, qc, qr, qi, qs, qg, ni, nr, sgs_tke, o3mr; 1 is the forecast). `GPUWM_HEX_TENDENCY_MULTIPLIERS`
runs an ordinary forecast at chosen values, for example `GPUWM_HEX_TENDENCY_MULTIPLIERS=theta=0.98,qv=1.01`: the
phase-one tendencies (radiation, surface, boundary layer, drag, convection) are scaled before the dynamics couples
them, and the step receipt records the values (`tendency_multipliers`). Off by default: unset, or every value 1, the
forecast is the same bytes. A name outside the list, a value that is not a positive finite number, or a name the run's
physics hands no tendency for refuses the run by name. `param-grad` itself always differentiates at 1 and ignores the
word. `gpuwm-hex hillclimb` ([guide](hillclimb-agents.md)) uses it to run a gradient step.

## Record-and-replay adjoint (experimental)

`GPUWM_GFS_V17_ANALYTICAL_AD=1` switches `tangent` to a faster tangent that records the forward window once. It is off by default. With the switch on, `tangent` runs and ends with its own check; the fast tangent passed that check at 120 km and at 60 km over 2 steps. The fast reverse pass is not yet the exact transpose of that tangent: at 120 km over 2 steps its whole-state transpose check failed (relative gap 1.00). So with the switch on, `adjoint-test`, `sensitivity` and `param-grad` refuse before any work and name the reason; unset the switch for the default adjoint. With the switch on, the door also counts the fast path's copy of the window start kept on the card, so 60 km over 2 steps is refused by name on a 96 GB card. `GPUWM_AD_STABILIZE=1` adds damping meant for long windows; it is also off by default.

This release also changes some of the reverse kernels the commands use without the switch, so a run without it is not byte-for-byte the 0.7.0 calculation; each command still checks its own result.

## Six-hour preset (experimental)

`--ad-preset 6h` on `tangent`, `adjoint-test`, `sensitivity` and `param-grad` (off by default; it needs a gpuwm that carries the six-hour preset, `GPUWM_AD_STAB_PRESET`, and is refused by name on one without it, gpuwm 3.0.14 to 3.0.17 among them) runs the window's derivative under the engine's six-hour stabilisation preset: the SAMF and SA-TKE-EDMF mass flux, TEMPO's precipitation, Noah-MP's frozen-soil phase change and the orographic drag held along the forecast; the moist increments damped by weights taken from the forecast alone, every activity scale divided by four; the ice and rain number concentrations' microphysics derivative held; rain, snow and graupel damped four times harder; the lagged microphysics heating's derivative times 0.25; gradients accumulated in binary64. The tangent and the adjoint stay an exact transpose pair of that held and damped model, which is not the exact derivative, so a result answers for the held model. The forecast is not changed. The door writes `GPUWM_AD_STAB_PRESET=6h` before it restarts in strict numerics, prints the preset, records it and the policy the twins built in `receipt.json` (`ad_preset`), and refuses before any card a run whose environment sets another preset or `GPUWM_AD_STABILIZE=0`. Measured scope (9 Dec 2026, 60 km x1.163842, 55 levels, GFS 2024-05-21 00Z, 360 s steps, one 96 GB card, 2 steps, one tangent and one adjoint through the derivative door's own window): with the preset the forward ran, the tangent was finite at both steps, and the reverse of the second step was finite; the reverse of the first step ran out of card memory with the step's tape on the card (94.66 GB held against a price of 87,562 MiB), so the derivative commands now price the stabilisation 15 per cent higher, which keeps that tape on the host on a 96 GB card. A window dot test with the preset was read at 120 km over 2 steps (24 minutes) before its two holds were added: within 5.2e-6 (86.66 binary32 roundings). No window longer than 2 steps has been run with it, so it is not shown to hold over 6 h.

## Limits and cost

Use one card and strict numerics. The coupled window uses binary32 dynamics and binary64 physics. Where available, `--check-precision f64` runs higher-precision comparison forecasts and checks their unperturbed metric against the original. The derivative still belongs to the original window. Its checkpoints, reverse pass and repeated forward comparisons require more memory and time than a forward forecast. Extra field and multiplier checks add comparison runs. Host memory and temporary disk can also limit the run. Before it starts, each command prints the card and host memory it needs. The host figure is the window's peak as the kernel counts it, pinned memory included: the dynamics' reverse keeps the part of its tape that does not fit its share of the card in pinned host memory, so a card with less free memory needs more host memory. The reverse gives that memory back before the check's comparison forecasts run. A host with less memory available, or a container limit below the window's peak, is refused in one sentence before anything runs. Measured on this release's code at 60 km, one step, on a 96 GB card: 57,603 MiB of host memory at the peak of the reverse. Plan the example on one 96 GB card. Measured on this release's code at 120 km, two steps: `tangent` 82 min, 25,206 MiB on the card and 20,364 MiB of host memory; `sensitivity` 86 min, 68,766 MiB on the card and 23,420 MiB of host memory.

Known issue (0.7.6): on cards of compute capability 8.6 and 8.9 (the Ampere and Ada families, the 48 GB class among them) the `gfs_v17` derivative commands (`tangent`, `adjoint-test`, `sensitivity`, `param-grad`) stop at the TEMPO twin's first record with cudaErrorIllegalAddress and write no numbers (gpuwm 3.0.13, a real 120 km start, a 24 GB card of compute capability 8.9: 40 of 41 blocks of columns stop); a card of compute capability 12.0 runs every cell of the same start. The forecast itself is not affected.

Choose `theta_m`, `theta`, `qv` or `ps` where the command takes a metric. Column-mass surface pressure (`ps`) integrates the whole column and refuses `--levels`. A reflectivity metric has no derivative on this route. Use `--mesh` and `--init` here. The `--row`, `--plan` and `--case` forms select other forecast or derivative routes. Multi-card windows, a derivative through the coupled ocean, user parameter files and the correction physics mode are outside this interface. For forecast setup and restart, see [GFS v17 forecasts](gfs-v17.md).
