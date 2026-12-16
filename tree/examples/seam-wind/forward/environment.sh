#!/usr/bin/env bash
# Source from Bash. Job scheduling and GPU visibility belong to the caller.
set -euo pipefail
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN_ROOT=${SEAM_RUN_ROOT:-$(dirname "$SCRIPTS")}
WORK=${SEAM_WORK_ROOT:-$RUN_ROOT/forward-work}
export SEAM_WORK_ROOT=$WORK
PY=${SEAM_PYTHON:-python3}
CASE=${SEAM_CASE:-$WORK/case}
export SEAM_CASE=$CASE
stem=point-n38.50w96.00-30000m-r1050km-cull
GRID=$CASE/mesh/$stem.grid.nc
STATIC=$CASE/mesh/$stem.static.nc
LBC=$CASE/mesh/$stem.lbc
ORO=$CASE/mesh/q30.120.5548.n38.50w96.00.ugwp_oro_data.nc
export SEAM_PARTITION_DIR=${SEAM_PARTITION_DIR:-$WORK/layout}
PARTBASE=$SEAM_PARTITION_DIR/$stem
if [[ -n ${SEAM_PYTHONPATH:-} ]]; then export PYTHONPATH=$SEAM_PYTHONPATH; fi
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=${SEAM_CACHE:-$WORK/cache} TMPDIR=$WORK/tmp
export CUPY_CACHE_DIR=$XDG_CACHE_HOME/cupy CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda
export MPLCONFIGDIR=$XDG_CACHE_HOME/matplotlib
export GPUWM_HEX_AOT=off CUDA_MODULE_LOADING=EAGER
export GPUWM_HEX_MESH_ROWS=$CASE/mesh/mesh-rows.json GPUWM_HEX_REGIONAL_CONTRACT_DIR=$CASE/contract
export GPUWM_HEX_EDGE_HOIST=0 GPUWM_HEX_MYNNEDMF_LANES=16 GPUWM_HEX_PAIR_ADD=plain
export GPUWM_HEX_OZONE_MONTHS=all GPUWM_HEX_REGIONAL_ACOUSTIC_SPLIT=0 GPUWM_HEX_MEMBER_MEMORY=single GPUWM_HEX_MEM_ACOUSTIC=0
export GPUWM_HEX_POOL_RELEASE=0 GPUWM_HEX_LMEM_RELEASE=0 GPUWM_HEX_HOIST_LPT=15 PYTHONHASHSEED=0
export GPUWM_HEX_HOSTPREP_PROCESSES=4 GPUWM_HEX_ASSEMBLE_THREADS=4
export GPUWM_KERNEL_PLAN_WORKERS=8 GPUWM_KERNEL_PLAN_CATALOG=off GPUWM_KERNEL_PLAN=on
export RAYON_NUM_THREADS=8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$WORK"/{input,arms,records,tmp} "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
run_cpus() {
    "$PY" -c 'import os,sys; a=sorted(os.sched_getaffinity(0)); lo=16 if int(sys.argv[1])==2 and len(a)>=32 else 0; print(",".join(str(i) for i in a[lo:lo+16]))' "$1"
}
