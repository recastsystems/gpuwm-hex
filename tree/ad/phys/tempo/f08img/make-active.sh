#!/bin/sh
# Build just the optional F08 image with live PBL-input tangent and cotangent.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lib=$1
dest=$2
mkdir -p "$dest"
echo "a15591d1e43c422dd41388b204791276e849a27df78c53ba9ce7cd4ddc2aa548  $here/split2.main.cu" | sha256sum -c -
cp "$here/split2.main.cu" "$dest/split2-f08.reference.cu"
python3 "$here/../coltest/f08_subgrid.py" "$dest/split2-f08.reference.cu"
python3 "$here/../coltest/f08_bl_inputs.py" "$dest/split2-f08.reference.cu" "$dest/split2-f08-leaves.cu"
python3 "$here/../coltest/f08_live_cloud.py" "$dest/split2-f08-leaves.cu" "$dest/split2-f08-active.cu"
python3 "$here/nvbuild.py" "$lib" "$dest/split2-f08-active.cu" "$dest/split2-f08-active.cubin" split2.main.cu
sha256sum "$dest/split2-f08-active.cubin"
