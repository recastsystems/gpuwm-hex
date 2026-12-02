#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate exact tangent-linear (GF_AF / GF_AF64) and taped-reverse (GF_AR / GF_AR64)
derivative kernels for MPAS Grell-Freitas convection (cu_grell_freitas,
tree/src/hexcore/mpasphys/gf_mpas_v842.py; upstream MPAS-Model v8.4.2
physics_wrf/module_cu_gf.mpas.F under the WRF public-domain notice and MPAS-Model
LANS/UCAR notice; see tree/NOTICE sections 1 and 3).

Build-time generator only. Pins the forward CUDA source (`gf_mpas_v842.cuda_source()`)
by SHA-256 and generates ad.entry/v1-loadable entries whose leading arguments match each
forward kernel's exact launch ABI.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

# Pinned SHA-256 of gf_mpas_v842.cuda_source() (gpuwm 3.0.6 + hex tree/src/hexcore/mpasphys/gf_mpas_v842.py).
PINNED_FORWARD_CUDA_SHA256 = "3a216a4836c44480135e37c30c18929817a142891dbf31e9f510555da9553b52"

PACK_2D = (
    "u", "v", "w", "t", "q", "p", "pi", "rho", "dz8w", "p8w",
    "rthdynten", "rqvdynten", "lw", "sw", "rthblten", "rqvblten",
)
PACK_1D_ACTIVE = ("ht", "hfx", "qfx", "xland", "gsw")
PACK_1D_INACTIVE = ("density", "area")
PACK_1D = PACK_1D_ACTIVE + PACK_1D_INACTIVE

SCATTER_2D = ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "qc_cu", "qi_cu")
SCATTER_1D_F = ("cutop", "cubot", "xmb_total", "xmb_shallow", "raincv", "cuprec")
SCATTER_1D_I = ("k22_shallow", "kbcon_shallow", "ktop_shallow")


def extract_parts(gf_py_path: Path) -> tuple[str, str, str]:
    text = gf_py_path.read_text(encoding="utf-8")
    m_sha = re.search(r'SOURCE_SHA256\s*=\s*"([0-9a-f]{64})"', text)
    if not m_sha:
        raise SystemExit("SOURCE_SHA256 not found in gf_mpas_v842.py")
    m_scheme = re.search(r"_SCHEME_SOURCE\s*=\s*r'''(.*?)'''", text, re.S)
    if not m_scheme:
        raise SystemExit("_SCHEME_SOURCE not found in gf_mpas_v842.py")
    return m_sha.group(1), m_scheme.group(1), text


def build_namespace_body(ns: str, real_type: str, scheme_src: str, init_ar: bool = False) -> str:
    # GFReal is 16 bytes (GF_AF, GF_AF64, GF_AR) or 24 bytes (GF_AR64); scale workspace bytes safely.
    scale_expr = "(((unsigned long long)sizeof(GFReal) + 3ULL) / 4ULL)"
    if init_ar:
        init_loop = f"""
    {{
      unsigned long long cnt = bytes / sizeof({real_type});
      {real_type}* p = ({real_type}*)result;
      for (unsigned long long i = 0; i < cnt; ++i) {{ p[i].value = 0; p[i].id = -1; p[i].ctx = nullptr; }}
    }}"""
    else:
        init_loop = """
    {
      unsigned long long cnt = bytes / sizeof(GFReal);
      GFReal* p = (GFReal*)result;
      for (unsigned long long i = 0; i < cnt; ++i) { p[i] = GFReal(0.0); }
    }"""

    return f"""
namespace {ns} {{
using GFReal = {real_type};
typedef char GFText[50];

template<class A, class B>
__device__ __forceinline__ auto gf_max(A a, B b) -> decltype(a + b) {{
  return a > b ? decltype(a + b)(a) : decltype(a + b)(b);
}}
template<class A, class B>
__device__ __forceinline__ auto gf_min(A a, B b) -> decltype(a + b) {{
  return a < b ? decltype(a + b)(a) : decltype(a + b)(b);
}}
using ::gf_abs;
using ::gf_log;
using ::gf_pow;
using ::gf_sqrt;
using ::gf_powi;
using ::gf_add_rhs;
template<class T, typename = typename gf_traits::enable_if<gf_traits::is_arith<T>::value>::type>
__device__ __forceinline__ T gf_abs(T a) {{ return a < T(0) ? -a : a; }}
__device__ __forceinline__ GFReal gf_infinity() {{ return GFReal(gf_p_inf()); }}
__device__ __forceinline__ GFReal gf_nan() {{ return GFReal(gf_p_nan()); }}

__device__ __forceinline__ void gf_memmove(void* dst, const void* src, unsigned long long count) {{
  char* d = (char*)dst; const char* s = (const char*)src;
  if (d < s) {{ for (unsigned long long i = 0; i < count; i++) d[i] = s[i]; }}
  else {{ for (unsigned long long i = count; i > 0; i--) d[i - 1] = s[i - 1]; }}
}}
__device__ __forceinline__ void gf_memset(void* dst, int val, unsigned long long n) {{
  for (unsigned long long i = 0; i < n; i++) ((char*)dst)[i] = (char)val;
}}
__device__ __forceinline__ void gf_memset(GFReal* dst, int val, unsigned long long n) {{
  unsigned long long cnt = n / sizeof(GFReal);
  for (unsigned long long i = 0; i < cnt; i++) dst[i] = GFReal(0.0);
}}
__device__ __forceinline__ int gf_compare_string(long long na, const char* a, long long nb, const char* b) {{
  for (long long i = 0; i < gf_max(na, nb); i++) {{
    int x = i < na ? (unsigned char)a[i] : 32;
    int y = i < nb ? (unsigned char)b[i] : 32;
    if (x != y) return x - y;
  }}
  return 0;
}}
__device__ __forceinline__ void gf_trap() {{
#ifdef GF_AD_HOST
  throw std::runtime_error("GF AD scratch overflow or unreachable random");
#else
  asm("trap;");
#endif
}}
__device__ __forceinline__ void gf_unreachable_random(GFReal*) {{ gf_trap(); }}

struct GFWorkspace {{
  char* data;
  unsigned long long capacity, position, highwater;
  unsigned int diagnostics;
  __device__ void* allocate(unsigned long long n) {{
    unsigned long long bytes = ((n * {scale_expr}) + 15ULL) & ~15ULL;
    if (position + bytes > capacity) {{ gf_trap(); return nullptr; }}
    void* result = data + position;
    position += bytes;
    highwater = gf_max(highwater, position);{init_loop}
    return result;
  }}
}};
struct GFFrame {{
  GFWorkspace &ws; unsigned long long saved;
  __device__ GFFrame(GFWorkspace &w) : ws(w), saved(w.position) {{}}
  __device__ ~GFFrame() {{ ws.position = saved; }}
}};

{scheme_src}

__device__ void gf_column(int nz, GFReal* lev, GFReal* surface, int* isurface,
  GFReal* outlev, GFReal* outsurface, int* outint, int* control,
  GFReal* constants, GFWorkspace &workspace) {{
  int one = 1, two = 2, nplus = nz + 1;
  cu_grell_freitas(workspace, control, &surface[7], &surface[5], &surface[6],
    lev + 0*nz, lev + 1*nz, lev + 3*nz, lev + 2*nz, lev + 4*nz, lev + 5*nz, lev + 6*nz, lev + 7*nz,
    lev + 8*nz, lev + 9*nz, surface + 3, surface + 0, surface + 1, surface + 2, surface + 4,
    lev + 11*nz, lev + 10*nz, lev + 13*nz, lev + 14*nz, lev + 12*nz, isurface,
    constants + 0, constants + 1, constants + 2, constants + 3,
    control + 1, control + 2, control + 3,
    outsurface + 0, outsurface + 1, outint + 0, outint + 1, outint + 2, outsurface + 2, outsurface + 3,
    outsurface + 4, outsurface + 5, outlev + 4*nz, outlev + 5*nz,
    outlev + 0*nz, outlev + 1*nz, outlev + 2*nz, outlev + 3*nz,
    &one, &one, &one, &one, &one, &nplus, &one, &two, &one, &two, &one, &nplus,
    &one, &one, &one, &one, &one, &nz);
}}
}} // namespace {ns}
"""


def _build_pack_inputs_entries() -> str:
    fwd_params = (
        ["int n", "int nz"]
        + [f"const float* {a}, long long {a}_k, long long {a}_c" for a in PACK_2D]
        + [f"const float* {a}, long long {a}_c" for a in PACK_1D]
        + ["float len_disp", "float dt", "const float* levels", "const float* surface", "int lanes", "const int* position"]
    )
    tl_extra = (
        [f"const float* d_{a}" for a in PACK_2D]
        + [f"const float* d_{a}" for a in PACK_1D_ACTIVE]
        + ["float* d_levels", "float* d_surface", "int* failure"]
    )
    ad_extra = (
        [f"float* b_{a}" for a in PACK_2D]
        + [f"float* b_{a}" for a in PACK_1D_ACTIVE]
        + ["float* b_levels", "float* b_surface", "int* failure"]
    )
    tl_sig = ",\n    ".join(fwd_params + tl_extra)
    ad_sig = ",\n    ".join(fwd_params + ad_extra)

    tl_lev_lines = []
    ad_lev_lines = []
    idx_map = [
        (0, "u"), (1, "v"), (2, "w"), (3, "t"), (4, "q"),
        (5, "p"), (6, "pi"), (7, "rho"), (8, "dz8w"), (9, "p8w"),
        (10, "rthdynten"), (11, "rqvdynten"), (13, "rthblten"), (14, "rqvblten"),
    ]
    for slot, name in idx_map:
        tl_lev_lines.append(
            f"  {{ const float _v = d_{name} ? d_{name}[(long long)k * {name}_k + (long long)c * {name}_c] : 0.0f; "
            f"d_levels[base + {slot}*f] = _v + 0.0f; }}"
        )
        ad_lev_lines.append(
            f"  {{ const double _g = (double)b_levels[base + {slot}*f]; b_levels[base + {slot}*f] = 0.0f; "
            f"if (b_{name} && _g != 0.0) {{ long long _ix = (long long)k * {name}_k + (long long)c * {name}_c; "
            f"b_{name}[_ix] = (float)((double)b_{name}[_ix] + _g) + 0.0f; }} }}"
        )
    tl_lev_lines.append(
        "  { const double _rl = d_lw ? (double)d_lw[(long long)k * lw_k + (long long)c * lw_c] : 0.0; "
        "const double _rs = d_sw ? (double)d_sw[(long long)k * sw_k + (long long)c * sw_c] : 0.0; "
        "d_levels[base + 12*f] = (float)(_rl + _rs) + 0.0f; }"
    )
    ad_lev_lines.append(
        "  { const double _g = (double)b_levels[base + 12*f]; b_levels[base + 12*f] = 0.0f; "
        "if (_g != 0.0) { "
        "if (b_lw) { long long _ix = (long long)k * lw_k + (long long)c * lw_c; b_lw[_ix] = (float)((double)b_lw[_ix] + _g) + 0.0f; } "
        "if (b_sw) { long long _ix = (long long)k * sw_k + (long long)c * sw_c; b_sw[_ix] = (float)((double)b_sw[_ix] + _g) + 0.0f; } } }"
    )

    tl_sfc_lines = []
    ad_sfc_lines = []
    for j, name in enumerate(PACK_1D_ACTIVE):
        tl_sfc_lines.append(f"    s[{j}] = (d_{name} ? d_{name}[(long long)c * {name}_c] : 0.0f) + 0.0f;")
        ad_sfc_lines.append(
            f"    {{ const double _g = (double)s[{j}]; s[{j}] = 0.0f; "
            f"if (b_{name} && _g != 0.0) {{ long long _ix = (long long)c * {name}_c; "
            f"b_{name}[_ix] = (float)((double)b_{name}[_ix] + _g) + 0.0f; }} }}"
        )
    tl_sfc_lines.append("    s[5] = 0.0f; s[6] = 0.0f; s[7] = 0.0f;")
    ad_sfc_lines.append("    s[5] = 0.0f; s[6] = 0.0f; s[7] = 0.0f;")

    return f"""
// =========================================================================
// 4. gf_mpas_pack_inputs__tl / __ad (exact 70-arg forward ABI)
// =========================================================================
extern "C" __global__ void gf_mpas_pack_inputs__tl(
    {tl_sig})
{{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * nz) return;
  const int c = i % n, k = i / n;
  const long long at = position ? (long long)position[c] : (long long)c;
  const long long base = lanes ? ((at / 128LL) * 15LL * nz + k) * 128LL + (at % 128LL) : (long long)c * 15LL * nz + k;
  const long long f = lanes ? (long long)nz * 128LL : (long long)nz;
{chr(10).join(tl_lev_lines)}
  if (k == 0) {{
    float* s = d_surface + 8LL * c;
{chr(10).join(tl_sfc_lines)}
  }}
  (void)failure;
}}

extern "C" __global__ void gf_mpas_pack_inputs__ad(
    {ad_sig})
{{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * nz) return;
  const int c = i % n, k = i / n;
  const long long at = position ? (long long)position[c] : (long long)c;
  const long long base = lanes ? ((at / 128LL) * 15LL * nz + k) * 128LL + (at % 128LL) : (long long)c * 15LL * nz + k;
  const long long f = lanes ? (long long)nz * 128LL : (long long)nz;
{chr(10).join(ad_lev_lines)}
  if (k == 0) {{
    float* s = b_surface + 8LL * c;
{chr(10).join(ad_sfc_lines)}
  }}
  (void)failure;
}}
"""


def _build_scatter_outputs_entries() -> str:
    fwd_params = (
        ["int n", "int nz"]
        + [f"const float* {a}_s, long long {a}_sk, long long {a}_sc, const float* {a}_d, long long {a}_dk, long long {a}_dc" for a in SCATTER_2D]
        + [f"const float* {a}_s, long long {a}_sc, const float* {a}_d, long long {a}_dc" for a in SCATTER_1D_F]
        + [f"const int* {a}_s, long long {a}_sc, const int* {a}_d, long long {a}_dc" for a in SCATTER_1D_I]
    )
    tl_extra = (
        [f"const float* d_{a}_s, float* d_{a}_d" for a in SCATTER_2D]
        + [f"const float* d_{a}_s, float* d_{a}_d" for a in SCATTER_1D_F]
        + ["int* failure"]
    )
    ad_extra = (
        [f"float* b_{a}_s, float* b_{a}_d" for a in SCATTER_2D]
        + [f"float* b_{a}_s, float* b_{a}_d" for a in SCATTER_1D_F]
        + ["int* failure"]
    )
    tl_sig = ",\n    ".join(fwd_params + tl_extra)
    ad_sig = ",\n    ".join(fwd_params + ad_extra)

    tl_2d = [
        f"  d_{a}_d[(long long)k * {a}_dk + (long long)c * {a}_dc] = d_{a}_s[(long long)k * {a}_sk + (long long)c * {a}_sc] + 0.0f;"
        for a in SCATTER_2D
    ]
    tl_1d = [
        f"    d_{a}_d[(long long)c * {a}_dc] = d_{a}_s[(long long)c * {a}_sc] + 0.0f;"
        for a in SCATTER_1D_F
    ]
    ad_2d = [
        f"  {{ const long long _di = (long long)k * {a}_dk + (long long)c * {a}_dc; "
        f"const long long _si = (long long)k * {a}_sk + (long long)c * {a}_sc; "
        f"const double _g = (double)b_{a}_d[_di]; b_{a}_d[_di] = 0.0f; "
        f"if (_g != 0.0) b_{a}_s[_si] = (float)((double)b_{a}_s[_si] + _g) + 0.0f; }}"
        for a in SCATTER_2D
    ]
    ad_1d = [
        f"    {{ const long long _di = (long long)c * {a}_dc; const long long _si = (long long)c * {a}_sc; "
        f"const double _g = (double)b_{a}_d[_di]; b_{a}_d[_di] = 0.0f; "
        f"if (_g != 0.0) b_{a}_s[_si] = (float)((double)b_{a}_s[_si] + _g) + 0.0f; }}"
        for a in SCATTER_1D_F
    ]

    return f"""
// =========================================================================
// 5. gf_mpas_scatter_outputs__tl / __ad (exact 74-arg forward ABI)
// =========================================================================
extern "C" __global__ void gf_mpas_scatter_outputs__tl(
    {tl_sig})
{{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * nz) return;
  const int c = i % n, k = i / n;
{chr(10).join(tl_2d)}
  if (k == 0) {{
{chr(10).join(tl_1d)}
  }}
  (void)failure;
}}

extern "C" __global__ void gf_mpas_scatter_outputs__ad(
    {ad_sig})
{{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * nz) return;
  const int c = i % n, k = i / n;
{chr(10).join(ad_2d)}
  if (k == 0) {{
{chr(10).join(ad_1d)}
  }}
  (void)failure;
}}
"""


CORE_AND_SIMPLE_ENTRIES = r'''
#ifndef GF_AD_HOST
// =========================================================================
// 1. gf_mpas_columns__tl / __ad (exact 21-arg lowered forward ABI, ad.entry/v1)
//    + gf_mpas_columns__dp_tl / __dp_ad (binary64 primal & derivative)
// =========================================================================
// Forward kernel `gf_mpas_columns` (emitted by gf_mpas_v842.cuda_source() via
// gf_lanes.lower) takes 21 args with lane-interleaved [slab][field][level][128]
// level payloads (GF_LANES = 128) and optional column permutation `order[pos]`.
static constexpr long long GF_AD_LANES = 128LL;

extern "C" __global__ void gf_mpas_columns__tl(
    int ncols, int nz,
    const float* lev, const float* surface, const int* isurface,
    const float* outlev, const float* outsurface, const int* outint,
    const int* order,
    int c0, int c1, int c2, int c3,
    float k0, float k1, float k2, float k3,
    const unsigned char* scratch, unsigned long long scratch_bytes,
    const unsigned int* diagnostics, const unsigned long long* highwater,
    const float* d_lev, const float* d_surface,
    float* d_outlev, float* d_outsurface,
    unsigned char* ws_buf, int* failure)
{
  const long long slot = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long slots = (long long)gridDim.x * blockDim.x;
  if (slot >= ncols) return;
  const unsigned long long per_slot = (unsigned long long)(16384ULL * (unsigned long long)(nz + 1) + 262144ULL);
  int ctrl[4] = {c0, c1, c2, c3};
  GF_AF cnst[4] = {GF_AF(k0), GF_AF(k1), GF_AF(k2), GF_AF(k3)};
  for (long long pos = slot; pos < ncols; pos += slots) {
    const long long colslab = pos / GF_AD_LANES;
    const long long lane = pos % GF_AD_LANES;
    const long long c = order ? (long long)order[pos] : pos;
    gf_tl::GFWorkspace ws = {(char*)ws_buf + slot * per_slot, per_slot, 0, 0, 0};
    GF_AF* l_in = (GF_AF*)ws.allocate((unsigned long long)(15 * nz) * 4ULL);
    GF_AF* s_in = (GF_AF*)ws.allocate(8ULL * 4ULL);
    GF_AF* l_out = (GF_AF*)ws.allocate((unsigned long long)(6 * nz) * 4ULL);
    GF_AF* s_out = (GF_AF*)ws.allocate(6ULL * 4ULL);
    int outi[3] = {0, 0, 0};
    int isfc = isurface[c];
    for (int j = 0; j < 15 * nz; ++j) {
      const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
      l_in[j] = GF_AF(lev[idx], d_lev ? (double)d_lev[idx] : 0.0);
    }
    for (int j = 0; j < 8; ++j) {
      const long long idx = c * 8LL + j;
      s_in[j] = GF_AF(surface[idx], d_surface ? (double)d_surface[idx] : 0.0);
    }
    gf_tl::gf_column(nz, l_in, s_in, &isfc, l_out, s_out, outi, ctrl, cnst, ws);
    for (int j = 0; j < 6 * nz; ++j) {
      const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
      const float o = (float)l_out[j].d + 0.0f;
      d_outlev[idx] = o;
      if (isfinite(l_out[j].value) && !isfinite(o)) failure[0] = 1;
    }
    for (int j = 0; j < 6; ++j) {
      const long long idx = c * 6LL + j;
      const float o = (float)s_out[j].d + 0.0f;
      d_outsurface[idx] = o;
      if (isfinite(s_out[j].value) && !isfinite(o)) failure[0] = 1;
    }
  }
  (void)outlev; (void)outsurface; (void)outint; (void)scratch; (void)scratch_bytes; (void)diagnostics; (void)highwater;
}

extern "C" __global__ void gf_mpas_columns__ad(
    int ncols, int nz,
    const float* lev, const float* surface, const int* isurface,
    const float* outlev, const float* outsurface, const int* outint,
    const int* order,
    int c0, int c1, int c2, int c3,
    float k0, float k1, float k2, float k3,
    const unsigned char* scratch, unsigned long long scratch_bytes,
    const unsigned int* diagnostics, const unsigned long long* highwater,
    float* b_outlev, float* b_outsurface,
    float* b_lev, float* b_surface,
    int gf_cap, unsigned char* ws_buf, int* failure)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int raw_W = gridDim.x * blockDim.x;
  const int W = (ncols < raw_W) ? ncols : raw_W;
  if (t >= W) return;
  const int nslot = 15 * nz + 8;
  const unsigned long long per_slot = (unsigned long long)(16384ULL * (unsigned long long)(nz + 1) + 262144ULL);
  unsigned char* q = ws_buf;
  unsigned char* sc_base = q; q += (size_t)per_slot * (size_t)W;
  GfTapeE* tape_buf = (GfTapeE*)q; q += (size_t)sizeof(GfTapeE) * (size_t)gf_cap * (size_t)W;
  double* adj_buf = (double*)q; q += (size_t)sizeof(double) * (size_t)gf_cap * (size_t)W;
  double* adjin_buf = (double*)q;

  int ctrl[4] = {c0, c1, c2, c3};
  GF_AR cnst[4] = {GF_AR(k0), GF_AR(k1), GF_AR(k2), GF_AR(k3)};

  GfTape local_tape;
  local_tape.tape = tape_buf;
  local_tape.adj = adj_buf;
  local_tape.adjin = adjin_buf;
  local_tape.cap = gf_cap;
  local_tape.W = W;
  local_tape.slot = t;
  local_tape.nslot = nslot;

  for (long long pos = t; pos < ncols; pos += W) {
    const long long colslab = pos / GF_AD_LANES;
    const long long lane = pos % GF_AD_LANES;
    const long long c = order ? (long long)order[pos] : pos;
    local_tape.cnt = 0;
    local_tape.ovf = 0;
    gf_ad::GFWorkspace ws = {(char*)sc_base + (unsigned long long)t * per_slot, per_slot, 0, 0, 0};
    GF_AR* l_in = (GF_AR*)ws.allocate((unsigned long long)(15 * nz) * 4ULL);
    GF_AR* s_in = (GF_AR*)ws.allocate(8ULL * 4ULL);
    GF_AR* l_out = (GF_AR*)ws.allocate((unsigned long long)(6 * nz) * 4ULL);
    GF_AR* s_out = (GF_AR*)ws.allocate(6ULL * 4ULL);
    int outi[3] = {0, 0, 0};
    int isfc = isurface[c];
    for (int j = 0; j < 15 * nz; ++j) {
      const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
      l_in[j] = GF_AR(lev[idx], -(j + 2), &local_tape);
    }
    for (int j = 0; j < 8; ++j) {
      int s = 15 * nz + j;
      s_in[j] = GF_AR(surface[c * 8LL + j], -(s + 2), &local_tape);
    }
    gf_ad::gf_column(nz, l_in, s_in, &isfc, l_out, s_out, outi, ctrl, cnst, ws);
    if (local_tape.ovf) {
      failure[1] = 1;
      for (int j = 0; j < 6 * nz; ++j) {
        const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
        b_outlev[idx] = 0.0f;
      }
      for (int j = 0; j < 6; ++j) b_outsurface[c * 6LL + j] = 0.0f;
      continue;
    }
    const int n = local_tape.cnt;
    for (int i = 0; i < n; ++i) adj_buf[(size_t)i * W + t] = 0.0;
    for (int s = 0; s < nslot; ++s) adjin_buf[(size_t)s * W + t] = 0.0;

    for (int j = 0; j < 6 * nz; ++j) {
      const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
      double g = (double)b_outlev[idx];
      b_outlev[idx] = 0.0f;
      int id = l_out[j].id;
      if (g != 0.0) {
        if (id >= 0) adj_buf[(size_t)id * W + t] += g;
        else if (id <= -2) adjin_buf[(size_t)(-(id + 2)) * W + t] += g;
      }
    }
    for (int j = 0; j < 6; ++j) {
      const long long idx = c * 6LL + j;
      double g = (double)b_outsurface[idx];
      b_outsurface[idx] = 0.0f;
      int id = s_out[j].id;
      if (g != 0.0) {
        if (id >= 0) adj_buf[(size_t)id * W + t] += g;
        else if (id <= -2) adjin_buf[(size_t)(-(id + 2)) * W + t] += g;
      }
    }

    gf_tape_backprop(&local_tape);

    for (int j = 0; j < 15 * nz; ++j) {
      double g = adjin_buf[(size_t)j * W + t];
      if (b_lev && g != 0.0) {
        const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
        float o = (float)((double)b_lev[idx] + g) + 0.0f;
        b_lev[idx] = o;
        if (!isfinite(o)) failure[0] = 1;
      }
    }
    for (int j = 0; j < 8; ++j) {
      double g = adjin_buf[(size_t)(15 * nz + j) * W + t];
      if (b_surface && g != 0.0) {
        const long long idx = c * 8LL + j;
        float o = (float)((double)b_surface[idx] + g) + 0.0f;
        b_surface[idx] = o;
        if (!isfinite(o)) failure[0] = 1;
      }
    }
  }
  (void)outlev; (void)outsurface; (void)outint; (void)scratch; (void)scratch_bytes; (void)diagnostics; (void)highwater;
}

// Binary64 proof entries for gf_mpas_columns (same re-typed _SCHEME_SOURCE -> slope-2 DP Taylor & <1e-12 DP dot)
extern "C" __global__ void gf_mpas_columns__dp_tl(
    int ncols, int nz,
    const double* lev, const double* surface, const int* isurface,
    const int* order,
    int c0, int c1, int c2, int c3,
    double k0, double k1, double k2, double k3,
    const double* d_lev, const double* d_surface,
    double* outlev_p, double* outsurface_p,
    double* d_outlev, double* d_outsurface,
    unsigned char* ws_buf, unsigned long long per_slot)
{
  const long long slot = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long slots = (long long)gridDim.x * blockDim.x;
  if (slot >= ncols) return;
  int ctrl[4] = {c0, c1, c2, c3};
  GF_AF64 cnst[4] = {GF_AF64(k0), GF_AF64(k1), GF_AF64(k2), GF_AF64(k3)};
  for (long long pos = slot; pos < ncols; pos += slots) {
    const long long colslab = pos / GF_AD_LANES;
    const long long lane = pos % GF_AD_LANES;
    const long long c = order ? (long long)order[pos] : pos;
    gf_dp::GFWorkspace ws = {(char*)ws_buf + slot * per_slot, per_slot, 0, 0, 0};
    GF_AF64* l_in = (GF_AF64*)ws.allocate((unsigned long long)(15 * nz) * 4ULL);
    GF_AF64* s_in = (GF_AF64*)ws.allocate(8ULL * 4ULL);
    GF_AF64* l_out = (GF_AF64*)ws.allocate((unsigned long long)(6 * nz) * 4ULL);
    GF_AF64* s_out = (GF_AF64*)ws.allocate(6ULL * 4ULL);
    int outi[3] = {0, 0, 0};
    int isfc = isurface[c];
    for (int j = 0; j < 15 * nz; ++j) {
      const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
      l_in[j] = GF_AF64(lev[idx], d_lev ? d_lev[idx] : 0.0);
    }
    for (int j = 0; j < 8; ++j) s_in[j] = GF_AF64(surface[c * 8LL + j], d_surface ? d_surface[c * 8LL + j] : 0.0);
    gf_dp::gf_column(nz, l_in, s_in, &isfc, l_out, s_out, outi, ctrl, cnst, ws);
    for (int j = 0; j < 6 * nz; ++j) {
      const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
      if (outlev_p) outlev_p[idx] = l_out[j].value;
      if (d_outlev) d_outlev[idx] = l_out[j].d;
    }
    for (int j = 0; j < 6; ++j) {
      const long long idx = c * 6LL + j;
      if (outsurface_p) outsurface_p[idx] = s_out[j].value;
      if (d_outsurface) d_outsurface[idx] = s_out[j].d;
    }
  }
}

extern "C" __global__ void gf_mpas_columns__dp_ad(
    int ncols, int nz,
    const double* lev, const double* surface, const int* isurface,
    const int* order,
    int c0, int c1, int c2, int c3,
    double k0, double k1, double k2, double k3,
    double* b_outlev, double* b_outsurface,
    double* b_lev, double* b_surface,
    int gf_cap, unsigned char* ws_buf, unsigned long long per_slot,
    int* failure, int* col_counts)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int raw_W = gridDim.x * blockDim.x;
  const int W = (ncols < raw_W) ? ncols : raw_W;
  if (t >= W) return;
  const int nslot = 15 * nz + 8;
  unsigned char* q = ws_buf;
  unsigned char* sc_base = q; q += (size_t)per_slot * (size_t)W;
  GfTapeE* tape_buf = (GfTapeE*)q; q += (size_t)sizeof(GfTapeE) * (size_t)gf_cap * (size_t)W;
  double* adj_buf = (double*)q; q += (size_t)sizeof(double) * (size_t)gf_cap * (size_t)W;
  double* adjin_buf = (double*)q;

  int ctrl[4] = {c0, c1, c2, c3};
  GF_AR64 cnst[4] = {GF_AR64(k0), GF_AR64(k1), GF_AR64(k2), GF_AR64(k3)};

  GfTape local_tape;
  local_tape.tape = tape_buf; local_tape.adj = adj_buf; local_tape.adjin = adjin_buf;
  local_tape.cap = gf_cap; local_tape.W = W; local_tape.slot = t; local_tape.nslot = nslot;

  for (long long pos = t; pos < ncols; pos += W) {
    const long long colslab = pos / GF_AD_LANES;
    const long long lane = pos % GF_AD_LANES;
    const long long c = order ? (long long)order[pos] : pos;
    local_tape.cnt = 0; local_tape.ovf = 0;
    gf_dp_ad::GFWorkspace ws = {(char*)sc_base + (unsigned long long)t * per_slot, per_slot, 0, 0, 0};
    GF_AR64* l_in = (GF_AR64*)ws.allocate((unsigned long long)(15 * nz) * 4ULL);
    GF_AR64* s_in = (GF_AR64*)ws.allocate(8ULL * 4ULL);
    GF_AR64* l_out = (GF_AR64*)ws.allocate((unsigned long long)(6 * nz) * 4ULL);
    GF_AR64* s_out = (GF_AR64*)ws.allocate(6ULL * 4ULL);
    int outi[3] = {0, 0, 0};
    int isfc = isurface[c];
    for (int j = 0; j < 15 * nz; ++j) {
      const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
      l_in[j] = GF_AR64(lev[idx], -(j + 2), &local_tape);
    }
    for (int j = 0; j < 8; ++j) s_in[j] = GF_AR64(surface[c * 8LL + j], -(15 * nz + j + 2), &local_tape);
    gf_dp_ad::gf_column(nz, l_in, s_in, &isfc, l_out, s_out, outi, ctrl, cnst, ws);
    if (col_counts) col_counts[c] = local_tape.cnt;
    if (local_tape.ovf) {
      failure[1] = 1;
      for (int j = 0; j < 6 * nz; ++j) {
        const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
        b_outlev[idx] = 0.0;
      }
      for (int j = 0; j < 6; ++j) b_outsurface[c * 6LL + j] = 0.0;
      continue;
    }
    const int n = local_tape.cnt;
    for (int i = 0; i < n; ++i) adj_buf[(size_t)i * W + t] = 0.0;
    for (int s = 0; s < nslot; ++s) adjin_buf[(size_t)s * W + t] = 0.0;
    for (int j = 0; j < 6 * nz; ++j) {
      const long long idx = (colslab * 6LL * nz + (long long)j) * GF_AD_LANES + lane;
      double g = b_outlev[idx]; b_outlev[idx] = 0.0;
      int id = l_out[j].id;
      if (g != 0.0) { if (id >= 0) adj_buf[(size_t)id * W + t] += g; else if (id <= -2) adjin_buf[(size_t)(-(id + 2)) * W + t] += g; }
    }
    for (int j = 0; j < 6; ++j) {
      const long long idx = c * 6LL + j;
      double g = b_outsurface[idx]; b_outsurface[idx] = 0.0;
      int id = s_out[j].id;
      if (g != 0.0) { if (id >= 0) adj_buf[(size_t)id * W + t] += g; else if (id <= -2) adjin_buf[(size_t)(-(id + 2)) * W + t] += g; }
    }
    gf_tape_backprop(&local_tape);
    for (int j = 0; j < 15 * nz; ++j) {
      const long long idx = (colslab * 15LL * nz + (long long)j) * GF_AD_LANES + lane;
      b_lev[idx] += adjin_buf[(size_t)j * W + t];
    }
    for (int j = 0; j < 8; ++j) b_surface[c * 8LL + j] += adjin_buf[(size_t)(15 * nz + j) * W + t];
  }
}

// =========================================================================
// 2. gf_mpas_add_radiation__tl / __ad (exact 4-arg forward ABI)
// =========================================================================
extern "C" __global__ void gf_mpas_add_radiation__tl(
    int n, const float* lw, const float* sw, const float* combined,
    const float* d_lw, const float* d_sw, float* d_combined, int* failure)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  d_combined[i] = (float)((double)d_lw[i] + (double)d_sw[i]) + 0.0f;
  (void)lw; (void)sw; (void)combined; (void)failure;
}
extern "C" __global__ void gf_mpas_add_radiation__ad(
    int n, const float* lw, const float* sw, const float* combined,
    float* b_lw, float* b_sw, float* b_combined, int* failure)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double g = (double)b_combined[i];
  b_combined[i] = 0.0f;
  b_lw[i] = (float)((double)b_lw[i] + g) + 0.0f;
  b_sw[i] = (float)((double)b_sw[i] + g) + 0.0f;
  (void)lw; (void)sw; (void)combined; (void)failure;
}

// =========================================================================
// 3. gf_mpas_pack_surface__tl / __ad (exact 11-arg forward ABI)
// =========================================================================
extern "C" __global__ void gf_mpas_pack_surface__tl(
    int n, const float* ht, const float* hfx, const float* qfx, const float* xland,
    const float* gsw, const float* density, const float* area, float len_disp, float dt,
    const float* packed,
    const float* d_ht, const float* d_hfx, const float* d_qfx,
    const float* d_xland, const float* d_gsw, float* d_packed, int* failure)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float* p = d_packed + 8LL * i;
  p[0] = (d_ht ? d_ht[i] : 0.0f) + 0.0f;
  p[1] = d_hfx[i] + 0.0f;
  p[2] = d_qfx[i] + 0.0f;
  p[3] = (d_xland ? d_xland[i] : 0.0f) + 0.0f;
  p[4] = d_gsw[i] + 0.0f;
  p[5] = 0.0f;
  p[6] = 0.0f;
  p[7] = 0.0f;
  (void)ht; (void)hfx; (void)qfx; (void)xland; (void)gsw; (void)density; (void)area; (void)len_disp; (void)dt; (void)packed; (void)failure;
}
extern "C" __global__ void gf_mpas_pack_surface__ad(
    int n, const float* ht, const float* hfx, const float* qfx, const float* xland,
    const float* gsw, const float* density, const float* area, float len_disp, float dt,
    const float* packed,
    float* b_ht, float* b_hfx, float* b_qfx,
    float* b_xland, float* b_gsw, float* b_packed, int* failure)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float* p = b_packed + 8LL * i;
  const double g0 = (double)p[0], g1 = (double)p[1], g2 = (double)p[2], g3 = (double)p[3], g4 = (double)p[4];
  for (int j = 0; j < 8; ++j) p[j] = 0.0f;
  if (b_ht && g0 != 0.0) b_ht[i] = (float)((double)b_ht[i] + g0) + 0.0f;
  if (g1 != 0.0) b_hfx[i] = (float)((double)b_hfx[i] + g1) + 0.0f;
  if (g2 != 0.0) b_qfx[i] = (float)((double)b_qfx[i] + g2) + 0.0f;
  if (b_xland && g3 != 0.0) b_xland[i] = (float)((double)b_xland[i] + g3) + 0.0f;
  if (g4 != 0.0) b_gsw[i] = (float)((double)b_gsw[i] + g4) + 0.0f;
  (void)ht; (void)hfx; (void)qfx; (void)xland; (void)gsw; (void)density; (void)area; (void)len_disp; (void)dt; (void)packed; (void)failure;
}
'''


def main() -> int:
    argv = list(sys.argv[1:])
    allow_unpinned = "--allow-unpinned" in argv
    if allow_unpinned:
        argv.remove("--allow-unpinned")
    if len(argv) != 2:
        raise SystemExit("usage: gen_gf.py [--allow-unpinned] <path/to/gf_mpas_v842.py> <out_dir>")
    gf_py = Path(argv[0])
    out_dir = Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(gf_py.parents[2]))
    from hexcore.mpasphys import gf_mpas_v842
    full_fwd = gf_mpas_v842.cuda_source()
    fwd_sha = hashlib.sha256(full_fwd.encode("utf-8")).hexdigest()
    py_sha = hashlib.sha256(gf_py.read_bytes()).hexdigest()
    if not allow_unpinned and fwd_sha != PINNED_FORWARD_CUDA_SHA256:
        raise SystemExit(
            f"gf_mpas_v842.cuda_source() sha256 {fwd_sha} != pinned {PINNED_FORWARD_CUDA_SHA256} "
            "(pass --allow-unpinned to override)"
        )

    marker = "#define GF_CHARACTER_BYTES"
    if marker not in full_fwd:
        raise SystemExit(f"marker {marker!r} not found in gf_mpas_v842.cuda_source()")
    math_prefix = full_fwd[:full_fwd.index(marker)]

    src_sha, scheme_src, _ = extract_parts(gf_py)
    scheme_sha = hashlib.sha256(scheme_src.encode("utf-8")).hexdigest()

    header = f"""// SPDX-License-Identifier: Apache-2.0
// Generated from tree/src/hexcore/mpasphys/gf_mpas_v842.py (MPAS-Model v8.4.2
// physics_wrf/module_cu_gf.mpas.F under the WRF public-domain notice and MPAS-Model
// LANS/UCAR notice; see tree/NOTICE sections 1 and 3).
// forward_source_sha256: {fwd_sha}
// forward_py_sha256:     {py_sha}
// scheme_source_sha256:  {scheme_sha}
// upstream_pin_sha256:   {src_sha}
// Do not edit by hand; regenerate via tree/ad/phys/grell_freitas/gen/gen_gf.py.

{math_prefix}
#include "gf_ad.cuh"
"""

    tl_ns = build_namespace_body("gf_tl", "GF_AF", scheme_src, init_ar=False)
    ad_ns = build_namespace_body("gf_ad", "GF_AR", scheme_src, init_ar=True)
    dp_ns = build_namespace_body("gf_dp", "GF_AF64", scheme_src, init_ar=False)
    dp_ad_ns = build_namespace_body("gf_dp_ad", "GF_AR64", scheme_src, init_ar=True)

    entries = (
        CORE_AND_SIMPLE_ENTRIES
        + _build_pack_inputs_entries()
        + _build_scatter_outputs_entries()
        + "\n#endif\n"
    )
    cu_text = header + "\n" + tl_ns + "\n" + ad_ns + "\n" + dp_ns + "\n" + dp_ad_ns + "\n" + entries
    (out_dir / "gf_ad_gen.cu").write_text(cu_text, encoding="utf-8", newline="\n")

    meta = {
        "schema": "hexad.gf-gen/v1",
        "forward_source_rel": "tree/src/hexcore/mpasphys/gf_mpas_v842.py",
        "forward_source_sha256": fwd_sha,
        "forward_py_sha256": py_sha,
        "scheme_source_sha256": scheme_sha,
        "upstream_pin_sha256": src_sha,
        "pack_2d": list(PACK_2D),
        "pack_1d_active": list(PACK_1D_ACTIVE),
        "pack_1d_inactive": list(PACK_1D_INACTIVE),
        "scatter_2d": list(SCATTER_2D),
        "scatter_1d_f": list(SCATTER_1D_F),
        "scatter_1d_i": list(SCATTER_1D_I),
        "kernels": [
            "gf_mpas_columns",
            "gf_mpas_add_radiation",
            "gf_mpas_pack_surface",
            "gf_mpas_pack_inputs",
            "gf_mpas_scatter_outputs",
        ],
    }
    (out_dir / "gf_gen_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Generated gf_ad_gen.cu ({len(cu_text)} bytes), fwd_sha={fwd_sha[:16]}, pin={src_sha[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
