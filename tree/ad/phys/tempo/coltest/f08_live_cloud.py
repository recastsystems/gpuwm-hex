#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Restore cloud number and size slopes in the optional, diagnostic-only TEMPO subgrid calculation."""
from pathlib import Path
import argparse


def live_source(source):
    def edit_body(src,name,changed):
        start=src.rindex("TEMPO_HDN inline void "+name+"(")
        end=src.index("\n}",start)+2
        before=src[start:end]
        after=changed(before)
        if after==before:
            raise ValueError(f"{name} had no expected active-type source anchors")
        return src[:start]+after+src[end:]

    def cloud(code):
        head="AR<double>* ilamc, AR<float>* mvd_c) {"
        if code.count(head)!=1: raise ValueError("cloud_check_and_update argument list changed")
        code=code.replace(head,"AR<double>* ilamc, AR<float>* mvd_c, bool live_subgrid=false) {")
        # Bits 0, 1 and 2 freeze the microphysics size slope and cloud-number updates.
        # In the radii-only pass, Nc and the two size slopes are part of the observed
        # cloud-radius response. All ordinary cloud-check callers retain the mask.
        for bit,count in ((0,2),(1,1),(2,1)):
            anchor=f"if (AD_FRZ_ON({bit}))"
            if code.count(anchor)!=count: raise ValueError(f"unexpected number of cloud freeze sites for bit {bit}")
            code=code.replace(anchor,f"if (!live_subgrid && AD_FRZ_ON({bit}))")
        return code

    def radii(code):
        head="const AR<float>* fraction_bl, int nt, int c0) {"
        call="W.ncten, W.ilamc, W.mvd_c);"
        if code.count(head)!=1 or code.count(call)!=1: raise ValueError("subgrid cloud call signature changed")
        return code.replace(head,"const AR<float>* fraction_bl, int nt, int c0, bool live_subgrid=false) {").replace(call,"W.ncten, W.ilamc, W.mvd_c, live_subgrid);")

    source=edit_body(source,"cloud_check_and_update",cloud)
    source=edit_body(source,"tempo_subgrid_cloud_radii",radii)
    call="st.f[2], qb, fb, 1, 0);"
    if source.count(call)!=1: raise ValueError("taped F08 call signature changed")
    return source.replace(call,"st.f[2], qb, fb, 1, 0, g_tempo_bl_derivative[0] != 0);")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(live_source(args.source.read_text()))
