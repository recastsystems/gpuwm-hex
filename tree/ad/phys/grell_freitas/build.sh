#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build exact Grell-Freitas tangent-linear and taped-reverse derivative fatbin + ad.entry/v1 specs.
#   usage: build.sh [OUT_DIR] [GF_MPAS_V842_PY]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/build}"
GF_PY="${2:-$HERE/../../../src/hexcore/mpasphys/gf_mpas_v842.py}"
NVCC="${NVCC:-nvcc}"
PY="${ENGINE_PY:-python3}"

mkdir -p "$OUT"
"$PY" "$HERE/gen/gen_gf.py" "$GF_PY" "$OUT"
"$PY" "$HERE/gen/mkspec_gf.py" "$OUT/gf_gen_meta.json" "$HERE/kset"
"$NVCC" -fatbin -O3 -std=c++17 --threads 3 \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_80,code=compute_80 \
  -I"$HERE/cuda" \
  "$OUT/gf_ad_gen.cu" \
  -o "$OUT/gf_ad.fatbin"
sha256sum "$OUT/gf_ad_gen.cu" "$OUT/gf_gen_meta.json" "$OUT/gf_ad.fatbin" | tee "$OUT/build.txt"
