#!/usr/bin/env bash
# The recorder represents rank threads on its one card before the plan is split.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
ranks=${1:?rank count}
RUN_CPUS=$(run_cpus "$ranks")
[[ $ranks == 1 || $ranks == 2 ]] || exit 64
[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]] || exit 64
out=$WORK/records/r$ranks
mkdir "$out"
cd "$out"
"$PY" "$SCRIPTS/make_table.py" 0.2 4 "$out/table.npz"
export GPUWM_HEX_EXTERNAL_TENDENCY=$out/table.npz GPUWM_HEX_EXTERNAL_TENDENCY_RECEIPT=$out/slots.jsonl
cat > "$out/lam.env" <<EOF
LAM_MESH_ROW=q30.120.5548.n38.50w96.00
LAM_GRID=$GRID
LAM_STATIC=$STATIC
LAM_INIT=$CASE/analysis.nc
LAM_LBC_DIR=$LBC
LAM_START=2024-05-21_14:00:00
LAM_DT=150
LAM_ORO=$ORO
LAM_ROWS=$GPUWM_HEX_MESH_ROWS
LAM_CONTRACT=$GPUWM_HEX_REGIONAL_CONTRACT_DIR
LAM_HISTORY_MINUTES=60
EOF
extra=()
forecast_extra=()
if [[ $ranks == 2 ]]; then
    extra+=(--ranks 2)
    forecast_extra+=(--samehost-layouts "$PARTBASE.part2.K3.npz" --samehost-part "$PARTBASE.graph.info.part.2")
fi
runner=${SEAM_BINDER:-$RUN_ROOT/bin/ad-binder}
ret_name=SEAM_RETENTION_R$ranks
pairs_name=SEAM_PAIRS_R$ranks
[[ -n ${!ret_name:-} ]] && extra+=(--retention "${!ret_name}")
[[ -n ${!pairs_name:-} ]] && extra+=(--pairs "${!pairs_name}")
[[ -n ${SEAM_FIXED_FREE_MIB:-} ]] && extra+=(--fixed-free-mib "$SEAM_FIXED_FREE_MIB")
cmd=("$PY" -m hexcore.ad.record record --lam "$out/lam.env" --init "$CASE/analysis.nc" --suite hrrrv5 --dt 150
     --hours 0.16666666666666666 --numerics strict --card "$CUDA_VISIBLE_DEVICES" --serial --keep-work --compile-workers 8
     --cpus "$RUN_CPUS:$RUN_CPUS" --xdg "$XDG_CACHE_HOME" --runner "$runner"
     "${extra[@]}" --out "$out/plan" -- --physics config_radt_mcica_seed=cell "${forecast_extra[@]}")
printf '%q ' "${cmd[@]}" > command.txt; printf '\n' >> command.txt
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > devices.txt
"$PY" "$SCRIPTS/measure.py" resource.json taskset -c "$RUN_CPUS" "${cmd[@]}" > record.log 2>&1
