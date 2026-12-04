#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Add the optional qc_bl and cldfrac_bl leaves to the pinned taped TEMPO image.

The column state checkpoint and public slot ABI stay unchanged. Only the last
microphysics substep reads these independent, read-only external profiles.
The five machine words supplied by the runner hold leaf IDs, column IDs,
the dense tangent or cotangent, the vertical extent and the number of columns.
"""
from pathlib import Path
import argparse


def active_source(src):
    def replace(a,b):
        nonlocal src
        if src.count(a)!=1:
            raise ValueError(f"expected exactly one F08 source anchor: {a[:70]!r}")
        src=src.replace(a,b)
    global_line="__device__ const float* g_tempo_bl = nullptr;"
    replace(global_line,global_line+"""
extern "C" { __device__ unsigned long long g_tempo_bl_derivative[5] = {}; }
""")
    select="  const int c = cols[w];"
    replace(select,"""  const int c = cols[w];
  if (g_tempo_bl_derivative[0] && lane == 0) {
    int* active_columns = reinterpret_cast<int*>(g_tempo_bl_derivative[1]);
    active_columns[w] = (g_tempo_bl && radii && s1 == steps) ? c : -1;
  }""")
    held="""        qb[k - 1] = ad_mk((ad_prim)g_tempo_bl[x], 0);
        fb[k - 1] = ad_mk((ad_prim)g_tempo_bl[(long long)nz * columns + x], 0);"""
    replace(held,"""        int qi = 0, fi = 0;
        if (g_tempo_bl_derivative[0]) {
          qi = ad_leaf(); fi = ad_leaf();
          int* ids = reinterpret_cast<int*>(g_tempo_bl_derivative[0]);
          ids[(long long)(k-1) * ntile + w] = qi;
          ids[(long long)(nz+k-1) * ntile + w] = fi;
        }
        qb[k - 1] = ad_mk((ad_prim)g_tempo_bl[x], qi);
        fb[k - 1] = ad_mk((ad_prim)g_tempo_bl[(long long)nz * columns + x], fi);""")
    # In the release image AD_LOFF maps a lane-local node to packed tape
    # storage. The composer's original flat tape indexes node IDs directly.
    address='AD_LOFF(id)' if 't[AD_LOFF(id)] = xdot' in src else 'id'
    seed_line=next(line for line in src.splitlines() if ' = xdot[' in line and 'iidx[' in line)
    bar_line=next(line for line in src.splitlines() if '= id ? g[' in line and 'iidx[' in line)
    def extra(adjoint):
        assign=(f'values[(long long)q * columns + col] = id ? g[{address}] : 0.0;' if adjoint else
                f'if (id) t[{address}] = values[(long long)q * columns + col];')
        return """
  if (g_tempo_bl_derivative[0]) {
    const int col = reinterpret_cast<int*>(g_tempo_bl_derivative[1])[w];
    if (col >= 0) {
      const int nz = (int)g_tempo_bl_derivative[3], columns = (int)g_tempo_bl_derivative[4];
      const int* ids = reinterpret_cast<int*>(g_tempo_bl_derivative[0]);
      double* values = reinterpret_cast<double*>(g_tempo_bl_derivative[2]);
      for (int field=0; field<2; ++field) {
        for (int k=lane; k<nz; k+=32) {
          const int q=field*nz+k;
          const int id=ids[(long long)q * ntile + w];
          """+assign+"""
        }
      }
    }
  }"""
    replace(seed_line,seed_line+extra(False))
    replace(bar_line,bar_line+extra(True))
    return src


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(active_source(args.source.read_text()))
