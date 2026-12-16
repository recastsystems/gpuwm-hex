#!/usr/bin/env bash
# The candidate and control receive the tested two 150-s corrections, then coast freely for 55 minutes.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
weight=${1:?weight} name=${2:?arm name}
[[ $name =~ ^[A-Za-z0-9_-]+$ && ${CUDA_VISIBLE_DEVICES:-} == *,* ]] || exit 64
arm=$WORK/arms/$name
mkdir "$arm"
cd "$arm"
"$PY" - "$WORK/input/features.npz" "$weight" "$arm/table.npz" <<'PY'
import sys,numpy as np
from pathlib import Path
with np.load(sys.argv[1]) as fs:
    table={name:np.zeros((24,59,5548),np.float32) for name in ("theta","qv","u","v")}
    for name in ("u","v"):
        table[name][:2]=np.float32(float(sys.argv[2]))*fs[name]
np.savez_compressed(sys.argv[3],**table)
PY
export GPUWM_HEX_EXTERNAL_TENDENCY=$arm/table.npz GPUWM_HEX_EXTERNAL_TENDENCY_RECEIPT=$arm/slots.jsonl
cmd=("$PY" -m hexcore forecast --mesh q30.120.5548.n38.50w96.00 --physics-suite hrrrv5
     --init "$CASE/analysis.nc" --grid "$GRID" --hours 1 --dt 150 --no-products --numerics strict --physics-mode exact
     --orographic-statistics "$ORO" --static "$STATIC" --lbc-dir "$LBC" --start-time 2024-05-21_14:00:00
     --history-every-minutes 60 --physics config_radt_mcica_seed=cell --out "$arm/native"
     --samehost-devices 0,1 --samehost-ranks threads --samehost-layouts "$PARTBASE.part2.K3.npz"
     --samehost-part "$PARTBASE.graph.info.part.2")
printf '%q ' "${cmd[@]}" > command.txt; printf '\n' >> command.txt
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > devices.txt
"$PY" "$SCRIPTS/measure.py" resource.json taskset -c "$(run_cpus 2)" "${cmd[@]}" > forecast.log 2>&1
