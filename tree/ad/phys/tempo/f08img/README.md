# The taped TEMPO image and its F08 form (tempo-image, 18 Nov 2026)

`latest/aux/split2.cubin` (sha256 `ce8d3a67170843fd835cca96956d208b958dfe5b8a3c93d916770d74d41a65d5`, 6,378,272 bytes),
the taped whole-launch TEMPO derivative every hrrrv5 row names as `tempo_cubin`, is `split2.main.cu` here (sha256
`883a26ebbe56a1b506df5f6757a71612c7ea07cd3fdb5db6d2ea931f295330b7`: the output form of the published set 284234ec's
`tree/ad/phys/tempo/split/compose.py TI2 OUT --scalar-events`) compiled by NVRTC 13.4.92 with that recipe's `build.py`
options: `--std=c++17 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -arch=sm_120
--device-as-default-execution-space --maxrregcount=128 --ptxas-options=-v`. Read in the shipped image itself: "Cuda
compilation tools, release 13.4, V13.4.92" and "-maxrregcount 128 -arch sm_120 -fmad false". Rebuilt on the RTX 5090 host with
`nvbuild.py` and pip `nvidia-cuda-nvrtc==13.4.92`: byte for byte (twice, with two program names; the name does not
change the bytes). The earlier rebuilds with nvcc 13.5.37 and no register cap gave 6,489,628 / 6,489,500 bytes.

`split2-f08.cubin` is the same source with `../coltest/f08_subgrid.py` applied (F08, commit 58ba9edfb: the PBL subgrid
radii of `tempo_warp_steps` in the record entry; bl = qc_bl, cldfrac_bl enter as constants), same compiler and options:
source sha256 `aed6faa9d81c00bffb31b015608dd60f3ce3a8e7deb6c2975f1de6d95f07db2c`, image sha256
`358fcde2f05c0079be3191afbb4847987dc114297f114e6551ef20753aed6a41`, 6,761,120 bytes, 263.6 s to build.

    make.sh LIBNVRTC_13.4.92 OUTDIR     # both images; checks the shipped one's sha256

The two source sums above are of the files as this tree holds them. One comment line of `split2.main.cu` was
reworded after the images were made (before: `a15591d1e43c422dd41388b204791276e849a27df78c53ba9ce7cd4ddc2aa548`,
F08 form `16958e3c3f9a8c5c48e1a606d0fca4d2feefa19b2ad5aba81ec43ffe510e27b7`); both forms build the same two images,
byte for byte (rebuilt from this tree's file on 2 Dec 2026, 211 s). `make.sh` checks the source against its sum
before it builds, and `tests/test_ad_door_tempo_image_plan.py` holds that sum to the file.

A window runs it with the door word `--tempo-image f08` (file from `GPUWM_HEX_AD_TEMPO_F08` or
`<asset root>/latest/aux/split2-f08.cubin`, pinned by sha256 in `ad_doors.TEMPO_IMAGES`). The shipped image stays the
default, so the sealed release's numbers do not move.

Holding bl: the radii read qc_bl and cldfrac_bl from the boundary layer; their response to the state through MYNN-EDMF
is dropped, on radii launches only. The rows these windows run (bundle B9) already hold MYNN-EDMF's closure and plume.
