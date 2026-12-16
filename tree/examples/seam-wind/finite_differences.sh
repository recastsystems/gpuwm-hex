#!/usr/bin/env bash
# Run the prespecified centered perturbations under this layout's allocation.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
rank=${1:?one or two ranks}
for pair in base:0.20 p020:0.40 m020:0.00 p010:0.30 m010:0.10 p005:0.25 m005:0.15; do
    bash "$example/forward/run_forward.sh" "${pair#*:}" "fd_r${rank}_${pair%:*}" "$rank"
done
