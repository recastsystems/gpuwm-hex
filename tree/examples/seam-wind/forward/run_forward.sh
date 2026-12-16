#!/usr/bin/env bash
# The cards are those of CUDA_VISIBLE_DEVICES.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
weight=${1:?weight} name=${2:?name} ranks=${3:?rank count}
RUN_CPUS=$(run_cpus "$ranks")
[[ $name =~ ^[A-Za-z0-9_-]+$ ]] || exit 64
[[ $ranks == 1 || $ranks == 2 ]] || exit 64
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || exit 64
devices=0,1
if [[ $ranks == 2 && $CUDA_VISIBLE_DEVICES != *,* ]]; then
    # SEAM_SHARE_CARD=1: both rank threads on the one card (a 32 GB card holds this mesh twice)
    if [[ ${SEAM_SHARE_CARD:-0} == 1 ]]; then devices=0,0
    else echo "Two-card forecast requires two GPUs (or SEAM_SHARE_CARD=1 for both ranks on one)" >&2; exit 64; fi
fi
arm=$WORK/arms/$name
mkdir "$arm"
cd "$arm"
if [[ -n ${PHYSICAL_SLOT_TABLE:-} ]]; then
    cp -- "$PHYSICAL_SLOT_TABLE" "$arm/table.npz"
else
    "$PY" "$SCRIPTS/make_table.py" "$weight" 4 "$arm/table.npz"
fi
export GPUWM_HEX_EXTERNAL_TENDENCY=$arm/table.npz GPUWM_HEX_EXTERNAL_TENDENCY_RECEIPT=$arm/slots.jsonl
extra=()
if [[ $ranks == 2 ]]; then
    extra+=(--samehost-devices "$devices" --samehost-ranks threads --samehost-layouts "$PARTBASE.part2.K3.npz"
            --samehost-part "$PARTBASE.graph.info.part.2")
fi
cmd=("$PY" -m hexcore forecast --mesh q30.120.5548.n38.50w96.00 --physics-suite hrrrv5
     --init "$CASE/analysis.nc" --grid "$GRID" --hours 0.08333333333333333 --dt 150 --no-products --numerics strict --physics-mode exact
     --orographic-statistics "$ORO" --static "$STATIC" --lbc-dir "$LBC" --start-time 2024-05-21_14:00:00
     --history-every-minutes 5 --physics config_radt_mcica_seed=cell --out "$arm/native" "${extra[@]}")
printf '%q ' "${cmd[@]}" > command.txt
printf '\n' >> command.txt
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > devices.txt
"$PY" "$SCRIPTS/measure.py" resource.json taskset -c "$RUN_CPUS" "${cmd[@]}" > forecast.log 2>&1
for file in "$arm"/native/history.*.nc "$arm"/native/diag.*.nc; do
    [[ -f $file ]] && ln "$file" "$arm/"
done
"$PY" "$SCRIPTS/score.py" "$arm" "$weight"
