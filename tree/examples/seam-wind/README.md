# Fit a wind correction across a mesh partition

A PyTorch scalar multiplies fixed zonal and meridional wind tendencies in the lower eight model levels on cells touching the partition boundary. The forecast scores edge-normal winds at the lowest six levels against a verifying analysis. This example runs two 150-second steps over the 5,548-cell central-US mesh initialized 14Z on 21 May 2024. The target interpolates two consecutive same-mesh hourly HRRR/GFS blended analyses to 14:05Z.

The named entry is `wind_fit.py --ranks 2`. It uses `hexcore.torch_bridge.autograd.run_window(form="v0")`, which gives the parameter gradient for this state-independent correction. PyTorch supplies the actual tendency table to the physical forecast and computes the loss on the returned winds. Each reverse worker injects the PyTorch loss gradient into its owned edge winds and reads both wind-slot derivatives at each native reverse addition. PyTorch contracts those derivatives with the two spatial tendencies. The two-rank reverse uses loopback TCP between devices on one host. The adapter uses files to pass tables and endpoint data between the physical processes.

## Prepare the case

Use a Linux CUDA system with the hex engine, full-physics adjoint library, binder and matching operator assets installed. The case tree needs neighboring directories `a-2024-05-21T14` and `a-2024-05-21T15` containing the verifying analyses. The first also needs the native grid, orography, static and lateral boundary files, mesh row and regional contract. Run from the directory containing this README. Use fresh experiment output names.

```bash
export SEAM_PYTHON=/path/to/venv/bin/python
export SEAM_RUN_ROOT=/path/to/run
export SEAM_WORK_ROOT=$SEAM_RUN_ROOT/forward-work
export SEAM_CASE=/path/to/cases/a-2024-05-21T14
export SEAM_BINDER=/path/to/bin/ad-binder
export SEAM_FIXED_FREE_MIB=40000
export GPUWM_HEX_WPS_GEOG=/path/to/WPS_GEOG
source forward/environment.sh
"$SEAM_PYTHON" forward/prepare.py
"$SEAM_PYTHON" target.py "$(dirname "$SEAM_CASE")" "$SEAM_WORK_ROOT"
"$SEAM_PYTHON" configure.py --run "$SEAM_RUN_ROOT" --binder "$SEAM_BINDER" \
  --library /path/to/libhexad_phys.so --kernel-set /path/to/kernel-set \
  --bundle /path/to/physics-bundle --aux /path/to/aux --images /path/to/img
```

Set `SEAM_PARTITION_DIR` before preparation to use a specific existing two-way layout. The recorder and physical forward use the same partition. Optional warm retention lists and CuPy indexer pairs are documented in [the forward example](forward/README.md). The binder needs the hashed operator assets from the configured manifest. The replay uses the device ordinal assigned to its process inside the allocation.

## Run and verify

Each command runs on the cards named in `CUDA_VISIBLE_DEVICES`; on a cluster, run it inside a scheduler allocation of the same size. Both recording jobs use one GPU. The second captures two rank threads, then splits them for the two-GPU reverse. The map step runs on the CPU: `python -m hexcore.ad.rank_map` writes each rank plan's map back to the global mesh (rank-gather.json) from the one-rank plan, every field at the start and at the end of steps 1 and 2. On one card, set `SEAM_SHARE_CARD=1`: the two-rank forecast runs both rank threads on it and both reverse ranks open it, and `configure.py --tape-gib 2 --scratch-gib 4 --tempo-arena-gib 2` with `SEAM_P3_BUDGET_GIB=3` sizes each rank for a 32 GB card. Scope the CPU affinity of jobs with the site's scheduler and retain the sealed recordings until the checks finish.

```bash
CUDA_VISIBLE_DEVICES=0 bash forward/record.sh 1
CUDA_VISIBLE_DEVICES=0 bash forward/record.sh 2
bash make-record-maps.sh
cfg=$SEAM_RUN_ROOT/reverse-work/wind-fit-config.json
for n in 1 2; do
    cards=0; [[ $n == 2 ]] && cards=0,1
    CUDA_VISIBLE_DEVICES=$cards "$SEAM_PYTHON" wind_fit.py --config "$cfg" --ranks "$n" --name "fit$n"
    CUDA_VISIBLE_DEVICES=$cards bash finite_differences.sh "$n"
done
"$SEAM_PYTHON" assess.py "$SEAM_RUN_ROOT" --fit1 fit1 --fit2 fit2 --out "$SEAM_RUN_ROOT/decision.json"
```

Each fit records the primal comparison against the scored forecast, the gradient at each wind addition, and the independent float64 contraction. The two-rank fit applies the predeclared update and forecasts again. The decision requires a nonzero centered difference stable within 1% at half-widths 0.10 and 0.05 m/s, both PyTorch gradients within 1% of the finest difference, layout agreement within 0.0001 relative to the one-rank gradient, and a lower updated two-rank loss.

## The start-state gradient on one rank and on two

With `SEAM_DUMP_START=1` each reverse rank also writes the cotangent of every start allocation (`runs/<name>/rank<r>/start/grad-<alloc>.f32`). Read them as one gradient per start field, one rank against two:

```bash
records=$SEAM_WORK_ROOT/records runs=$SEAM_RUN_ROOT/reverse-work/runs
"$SEAM_PYTHON" -m hexcore.ad.start_gradient compare --one-plan $records/r1/plan --one $runs/fit1/rank0/start   --rank-prefix $records/r2/plan --two $runs/fit2/rank0/start,$runs/fit2/rank1/start --out start-compare.json
```

The one-rank plan begins after the forecast has copied the start state into the physics' own arrays and rebuilt the physics' cell winds from the edge wind; the two-rank plans do both inside their first step. So a start field's gradient is the sum over all of its copies, plus, on one rank, the cell winds' gradient carried back to the edge wind. One allocation read alone is not the gradient: on one rank it leaves out the physics' share. Read by this rule, the two-rank start gradient of this case equals the one-rank one within 3e-7 on every field.
