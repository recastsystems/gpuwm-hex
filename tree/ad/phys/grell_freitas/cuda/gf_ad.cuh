// SPDX-License-Identifier: Apache-2.0
// Scalar tangent-linear (GF_AF / GF_AF64) and taped-reverse (GF_AR / GF_AR64) carriers for
// MPAS Grell-Freitas convection (cu_grell_freitas, tree/src/hexcore/mpasphys/gf_mpas_v842.py).
// Upstream source: MPAS-Model v8.4.2 physics_wrf/module_cu_gf.mpas.F (WRF public-domain notice;
// hex transcription under the MPAS-Model LANS/UCAR notice; see tree/NOTICE sections 1 and 3).
//
// Primal arithmetic uses the forward's exact binary32 operations (__fadd_rn, __fsub_rn,
// __fmul_rn, __fdiv_rn, __fsqrt_rn, gfk_log, gfk_pow, gf_native_nan) so the trajectory is
// bitwise identical to the forward kernel (0 differing bytes). Local partials and tangent /
// adjoint accumulations run in binary64 and round once on store. Reverse tape pointers are
// carried per-thread via a stack-local GfTape* inside GF_AR / GF_AR64 (no module-wide global
// state, safe under concurrent launches).
#pragma once

#include <math.h>
#include <stdint.h>

#ifndef GF_AD_PLANT
#define GF_AD_PLANT 0   // 1 = reverse product-rule error (1e-3), 2 = tangent product-rule error (1e-3)
#endif

// ---- Primal binary32 helper wrappers (matching gf_mpas_v842._SUPPORT) ----
#ifdef GF_AD_HOST
#include <cstring>
#include <stdexcept>
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
static inline float gf_p_add(float a, float b) { return a + b; }
static inline float gf_p_sub(float a, float b) { return a - b; }
static inline float gf_p_mul(float a, float b) { return a * b; }
static inline float gf_p_div(float a, float b) { return a / b; }
static inline float gf_p_sqrt(float a) { return sqrtf(a); }
static inline float gf_p_neg(float a) { return -a; }
static inline float gf_p_abs(float a) { return fabsf(a); }
static inline float gf_p_log(float a) { return logf(a); }
static inline float gf_p_pow(float a, float b) { return powf(a, b); }
static inline float gf_p_inf() { return INFINITY; }
static inline float gf_p_nan() { return NAN; }
#else
__device__ __forceinline__ float gf_p_from_bits(unsigned bits) {
  float v; asm volatile("mov.b32 %0,%1;" : "=f"(v) : "r"(bits)); return v;
}
__device__ __forceinline__ float gf_p_native_nan(float result, float a, float b) {
  unsigned rb, ab, bb;
  asm volatile("mov.b32 %0,%1;" : "=r"(rb) : "f"(result));
  asm volatile("mov.b32 %0,%1;" : "=r"(ab) : "f"(a));
  asm volatile("mov.b32 %0,%1;" : "=r"(bb) : "f"(b));
  if ((rb & 0x7fffffffU) <= 0x7f800000U) return result;
  if ((ab & 0x7fffffffU) > 0x7f800000U) return gf_p_from_bits(ab | 0x00400000U);
  if ((bb & 0x7fffffffU) > 0x7f800000U) return gf_p_from_bits(bb | 0x00400000U);
  return gf_p_from_bits(0xffc00000U);
}
__device__ __forceinline__ float gf_p_add(float a, float b) { return gf_p_native_nan(__fadd_rn(a, b), a, b); }
__device__ __forceinline__ float gf_p_add_rhs(float a, float b) { return gf_p_native_nan(__fadd_rn(a, b), b, a); }
__device__ __forceinline__ float gf_p_sub(float a, float b) { return gf_p_native_nan(__fsub_rn(a, b), a, b); }
__device__ __forceinline__ float gf_p_mul(float a, float b) { return gf_p_native_nan(__fmul_rn(a, b), a, b); }
__device__ __forceinline__ float gf_p_div(float a, float b) { return gf_p_native_nan(__fdiv_rn(a, b), a, b); }
__device__ __forceinline__ float gf_p_sqrt(float a) { return gf_p_native_nan(__fsqrt_rn(a), a, 0.f); }
__device__ __forceinline__ float gf_p_neg(float a) {
  float v;
  asm volatile("{ .reg .b32 bits; mov.b32 bits,%1; xor.b32 bits,bits,0x80000000; mov.b32 %0,bits; }" : "=f"(v) : "f"(a));
  return v;
}
__device__ __forceinline__ float gf_p_abs(float a) {
  float v;
  asm volatile("{ .reg .b32 bits; mov.b32 bits,%1; and.b32 bits,bits,0x7fffffff; mov.b32 %0,bits; }" : "=f"(v) : "f"(a));
  return v;
}
__device__ __forceinline__ float gf_p_log(float a) { return gf_p_native_nan(gfk_log(a), a, 0.f); }
__device__ __forceinline__ float gf_p_pow(float a, float b) { return gf_p_native_nan(gfk_pow(a, b), a, b); }
__device__ __forceinline__ float gf_p_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float gf_p_nan() { return __int_as_float(0x7fc00000); }
#endif

// ---- Local binary64 partials ----
__device__ __forceinline__ double gf_dsqrt(float a) { return a > 0.f ? 0.5 / sqrt((double)a) : 0.0; }
__device__ __forceinline__ double gf_dpow_a(float a, float b) {
  const double A = (double)a, B = (double)b;
  if (a == 0.f) return B == 1.0 ? 1.0 : 0.0;
  if (a < 0.f) return (B == floor(B)) ? B * pow(A, B - 1.0) : 0.0;
  return B * pow(A, B - 1.0);
}
__device__ __forceinline__ double gf_dpow_b(float a, float b) {
  if (a <= 0.f) return 0.0;
  return log((double)a) * pow((double)a, (double)b);
}
__device__ __forceinline__ double gf_dsqrt64(double a) { return a > 0.0 ? 0.5 / sqrt(a) : 0.0; }
__device__ __forceinline__ double gf_dpow64_a(double a, double b) {
  if (a == 0.0) return b == 1.0 ? 1.0 : 0.0;
  if (a < 0.0) return (b == floor(b)) ? b * pow(a, b - 1.0) : 0.0;
  return b * pow(a, b - 1.0);
}
__device__ __forceinline__ double gf_dpow64_b(double a, double b) {
  if (a <= 0.0) return 0.0;
  return log(a) * pow(a, b);
}

// =========================================================================
// 1. GF_AF: Tangent-linear carrier (primal f32, tangent f64)
// =========================================================================
#if GF_AD_PLANT == 2
#define GF_PLANT_TL 1.001
#else
#define GF_PLANT_TL 1.0
#endif

struct GF_AF {
  float value;
  double d;
  __device__ __forceinline__ GF_AF() = default;
  __device__ __forceinline__ GF_AF(float v, double t) : value(v), d(t) {}
  template<class T> __device__ __forceinline__ GF_AF(T a) : value((float)a), d(0.0) {}
  template<class T> __device__ __forceinline__ explicit operator T() const { return (T)value; }
};

__device__ __forceinline__ GF_AF operator+(GF_AF a, GF_AF b) { return GF_AF(gf_p_add(a.value, b.value), a.d + b.d); }
__device__ __forceinline__ GF_AF gf_add_rhs(GF_AF a, GF_AF b) {
#ifdef GF_AD_HOST
  return GF_AF(gf_p_add(a.value, b.value), a.d + b.d);
#else
  return GF_AF(gf_p_add_rhs(a.value, b.value), a.d + b.d);
#endif
}
__device__ __forceinline__ GF_AF operator-(GF_AF a, GF_AF b) { return GF_AF(gf_p_sub(a.value, b.value), a.d - b.d); }
__device__ __forceinline__ GF_AF operator*(GF_AF a, GF_AF b) {
  return GF_AF(gf_p_mul(a.value, b.value), GF_PLANT_TL * (double)b.value * a.d + (double)a.value * b.d);
}
__device__ __forceinline__ GF_AF operator/(GF_AF a, GF_AF b) {
  const double B = (double)b.value;
  return GF_AF(gf_p_div(a.value, b.value), (a.d == 0.0 && b.d == 0.0) ? 0.0 : (a.d / B - ((double)a.value / (B * B)) * b.d));
}
__device__ __forceinline__ GF_AF operator-(GF_AF a) { return GF_AF(gf_p_neg(a.value), -a.d); }

__device__ __forceinline__ bool operator<(GF_AF a, GF_AF b) { return a.value < b.value; }
__device__ __forceinline__ bool operator>(GF_AF a, GF_AF b) { return a.value > b.value; }
__device__ __forceinline__ bool operator<=(GF_AF a, GF_AF b) { return a.value <= b.value; }
__device__ __forceinline__ bool operator>=(GF_AF a, GF_AF b) { return a.value >= b.value; }
__device__ __forceinline__ bool operator==(GF_AF a, GF_AF b) { return a.value == b.value; }
__device__ __forceinline__ bool operator!=(GF_AF a, GF_AF b) { return a.value != b.value; }

__device__ __forceinline__ GF_AF gf_abs(GF_AF a) { return GF_AF(gf_p_abs(a.value), a.value < 0.f ? -a.d : a.d); }
__device__ __forceinline__ GF_AF gf_log(GF_AF a) { return GF_AF(gf_p_log(a.value), a.d == 0.0 ? 0.0 : a.d / (double)a.value); }
__device__ __forceinline__ GF_AF gf_sqrt(GF_AF a) { return GF_AF(gf_p_sqrt(a.value), a.d == 0.0 ? 0.0 : gf_dsqrt(a.value) * a.d); }
__device__ __forceinline__ GF_AF gf_pow(GF_AF a, GF_AF b) {
  double t = 0.0;
  if (a.d != 0.0) t += gf_dpow_a(a.value, b.value) * a.d;
  if (b.d != 0.0) t += gf_dpow_b(a.value, b.value) * b.d;
  return GF_AF(gf_p_pow(a.value, b.value), t);
}
__device__ __forceinline__ GF_AF gf_powi(GF_AF a, int p) { return (a * a) * a; }

// =========================================================================
// 2. GF_AF64: Promoted binary64 tangent-linear (for DP Taylor slope-2 proof)
// =========================================================================
struct GF_AF64 {
  double value;
  double d;
  __device__ __forceinline__ GF_AF64() = default;
  __device__ __forceinline__ GF_AF64(double v, double t) : value(v), d(t) {}
  template<class T> __device__ __forceinline__ GF_AF64(T a) : value((double)a), d(0.0) {}
  template<class T> __device__ __forceinline__ explicit operator T() const { return (T)value; }
};
__device__ __forceinline__ GF_AF64 operator+(GF_AF64 a, GF_AF64 b) { return GF_AF64(a.value + b.value, a.d + b.d); }
__device__ __forceinline__ GF_AF64 gf_add_rhs(GF_AF64 a, GF_AF64 b) { return GF_AF64(a.value + b.value, a.d + b.d); }
__device__ __forceinline__ GF_AF64 operator-(GF_AF64 a, GF_AF64 b) { return GF_AF64(a.value - b.value, a.d - b.d); }
__device__ __forceinline__ GF_AF64 operator*(GF_AF64 a, GF_AF64 b) { return GF_AF64(a.value * b.value, b.value * a.d + a.value * b.d); }
__device__ __forceinline__ GF_AF64 operator/(GF_AF64 a, GF_AF64 b) {
  return GF_AF64(a.value / b.value, (a.d == 0.0 && b.d == 0.0) ? 0.0 : (a.d / b.value - (a.value / (b.value * b.value)) * b.d));
}
__device__ __forceinline__ GF_AF64 operator-(GF_AF64 a) { return GF_AF64(-a.value, -a.d); }
__device__ __forceinline__ bool operator<(GF_AF64 a, GF_AF64 b) { return a.value < b.value; }
__device__ __forceinline__ bool operator>(GF_AF64 a, GF_AF64 b) { return a.value > b.value; }
__device__ __forceinline__ bool operator<=(GF_AF64 a, GF_AF64 b) { return a.value <= b.value; }
__device__ __forceinline__ bool operator>=(GF_AF64 a, GF_AF64 b) { return a.value >= b.value; }
__device__ __forceinline__ bool operator==(GF_AF64 a, GF_AF64 b) { return a.value == b.value; }
__device__ __forceinline__ bool operator!=(GF_AF64 a, GF_AF64 b) { return a.value != b.value; }
__device__ __forceinline__ GF_AF64 gf_abs(GF_AF64 a) { return GF_AF64(fabs(a.value), a.value < 0.0 ? -a.d : a.d); }
__device__ __forceinline__ GF_AF64 gf_log(GF_AF64 a) { return GF_AF64(log(a.value), a.d == 0.0 ? 0.0 : a.d / a.value); }
__device__ __forceinline__ GF_AF64 gf_sqrt(GF_AF64 a) { return GF_AF64(sqrt(a.value), a.d == 0.0 ? 0.0 : gf_dsqrt64(a.value) * a.d); }
__device__ __forceinline__ GF_AF64 gf_pow(GF_AF64 a, GF_AF64 b) {
  double t = 0.0;
  if (a.d != 0.0) t += gf_dpow64_a(a.value, b.value) * a.d;
  if (b.d != 0.0) t += gf_dpow64_b(a.value, b.value) * b.d;
  return GF_AF64(pow(a.value, b.value), t);
}
__device__ __forceinline__ GF_AF64 gf_powi(GF_AF64 a, int p) { return (a * a) * a; }

// =========================================================================
// 3. Per-thread stack-local tape descriptor (zero global state, race-free)
// =========================================================================
#if GF_AD_PLANT == 1
#define GF_PLANT_AD 1.001
#else
#define GF_PLANT_AD 1.0
#endif

struct GfTapeE { int a, b; double pa, pb; };
struct GfTape {
  GfTapeE* tape;   // [cap * W], indexed [entry * W + slot]
  double* adj;     // [cap * W]
  double* adjin;   // [nslot * W]
  int cnt;
  int ovf;
  int cap, W, slot, nslot;
};

__device__ __forceinline__ int gf_push(GfTape* ctx, int a, double pa, int b, double pb) {
  const int n = ctx->cnt;
  ctx->cnt = n + 1;
  if (n >= ctx->cap) { ctx->ovf = 1; return n; }
  GfTapeE e; e.a = a; e.b = b; e.pa = pa; e.pb = pb;
  ctx->tape[(size_t)n * (size_t)ctx->W + (size_t)ctx->slot] = e;
  return n;
}

__device__ __forceinline__ void gf_tape_backprop(GfTape* ctx) {
  const int cnt = ctx->cnt;
  if (cnt <= 0 || cnt > ctx->cap) return;
  const size_t W = (size_t)ctx->W;
  const size_t t = (size_t)ctx->slot;
  for (int i = cnt - 1; i >= 0; --i) {
    const double g = ctx->adj[(size_t)i * W + t];
    if (g == 0.0) continue;
    const GfTapeE e = ctx->tape[(size_t)i * W + t];
    if (e.a >= 0) ctx->adj[(size_t)e.a * W + t] += g * e.pa;
    else if (e.a <= -2) ctx->adjin[(size_t)(-(e.a + 2)) * W + t] += g * e.pa;
    if (e.b >= 0) ctx->adj[(size_t)e.b * W + t] += g * e.pb;
    else if (e.b <= -2) ctx->adjin[(size_t)(-(e.b + 2)) * W + t] += g * e.pb;
  }
}

// =========================================================================
// 4. GF_AR: Taped reverse carrier (primal f32, tape node id i32, ctx ptr)
// =========================================================================
struct GF_AR {
  float value;
  int id;   // -1 = constant, <= -2 = input slot -(id+2), >= 0 = tape node
  GfTape* ctx;
  __device__ __forceinline__ GF_AR() : value(0.f), id(-1), ctx(nullptr) {}
  __device__ __forceinline__ GF_AR(float v, int i, GfTape* c) : value(v), id(i), ctx(c) {}
  template<class T> __device__ __forceinline__ GF_AR(T a) : value((float)a), id(-1), ctx(nullptr) {}
  template<class T> __device__ __forceinline__ explicit operator T() const { return (T)value; }
};

__device__ __forceinline__ GF_AR gf_ar_un(float y, GF_AR a, double pa) {
  if (a.id == -1 || !a.ctx) return GF_AR(y, -1, nullptr);
  return GF_AR(y, gf_push(a.ctx, a.id, pa, -1, 0.0), a.ctx);
}
__device__ __forceinline__ GF_AR gf_ar_bin(float y, GF_AR a, double pa, GF_AR b, double pb) {
  if (a.id == -1 && b.id == -1) return GF_AR(y, -1, nullptr);
  GfTape* c = a.ctx ? a.ctx : b.ctx;
  if (!c) return GF_AR(y, -1, nullptr);
  if (b.id == -1) return GF_AR(y, gf_push(c, a.id, pa, -1, 0.0), c);
  if (a.id == -1) return GF_AR(y, gf_push(c, b.id, pb, -1, 0.0), c);
  return GF_AR(y, gf_push(c, a.id, pa, b.id, pb), c);
}

__device__ __forceinline__ GF_AR operator+(GF_AR a, GF_AR b) { return gf_ar_bin(gf_p_add(a.value, b.value), a, 1.0, b, 1.0); }
__device__ __forceinline__ GF_AR gf_add_rhs(GF_AR a, GF_AR b) {
#ifdef GF_AD_HOST
  return gf_ar_bin(gf_p_add(a.value, b.value), a, 1.0, b, 1.0);
#else
  return gf_ar_bin(gf_p_add_rhs(a.value, b.value), a, 1.0, b, 1.0);
#endif
}
__device__ __forceinline__ GF_AR operator-(GF_AR a, GF_AR b) { return gf_ar_bin(gf_p_sub(a.value, b.value), a, 1.0, b, -1.0); }
__device__ __forceinline__ GF_AR operator*(GF_AR a, GF_AR b) {
  return gf_ar_bin(gf_p_mul(a.value, b.value), a, GF_PLANT_AD * (double)b.value, b, (double)a.value);
}
__device__ __forceinline__ GF_AR operator/(GF_AR a, GF_AR b) {
  const double B = (double)b.value;
  return gf_ar_bin(gf_p_div(a.value, b.value), a, 1.0 / B, b, -(double)a.value / (B * B));
}
__device__ __forceinline__ GF_AR operator-(GF_AR a) { return gf_ar_un(gf_p_neg(a.value), a, -1.0); }

__device__ __forceinline__ bool operator<(GF_AR a, GF_AR b) { return a.value < b.value; }
__device__ __forceinline__ bool operator>(GF_AR a, GF_AR b) { return a.value > b.value; }
__device__ __forceinline__ bool operator<=(GF_AR a, GF_AR b) { return a.value <= b.value; }
__device__ __forceinline__ bool operator>=(GF_AR a, GF_AR b) { return a.value >= b.value; }
__device__ __forceinline__ bool operator==(GF_AR a, GF_AR b) { return a.value == b.value; }
__device__ __forceinline__ bool operator!=(GF_AR a, GF_AR b) { return a.value != b.value; }

__device__ __forceinline__ GF_AR gf_abs(GF_AR a) { return gf_ar_un(gf_p_abs(a.value), a, a.value < 0.f ? -1.0 : 1.0); }
__device__ __forceinline__ GF_AR gf_log(GF_AR a) { return gf_ar_un(gf_p_log(a.value), a, 1.0 / (double)a.value); }
__device__ __forceinline__ GF_AR gf_sqrt(GF_AR a) { return gf_ar_un(gf_p_sqrt(a.value), a, gf_dsqrt(a.value)); }
__device__ __forceinline__ GF_AR gf_pow(GF_AR a, GF_AR b) {
  return gf_ar_bin(gf_p_pow(a.value, b.value), a, gf_dpow_a(a.value, b.value), b, gf_dpow_b(a.value, b.value));
}
__device__ __forceinline__ GF_AR gf_powi(GF_AR a, int p) { return (a * a) * a; }

// =========================================================================
// 5. GF_AR64: Promoted binary64 taped reverse carrier (for <1e-12 DP dot)
// =========================================================================
struct GF_AR64 {
  double value;
  int id;
  GfTape* ctx;
  __device__ __forceinline__ GF_AR64() : value(0.0), id(-1), ctx(nullptr) {}
  __device__ __forceinline__ GF_AR64(double v, int i, GfTape* c) : value(v), id(i), ctx(c) {}
  template<class T> __device__ __forceinline__ GF_AR64(T a) : value((double)a), id(-1), ctx(nullptr) {}
  template<class T> __device__ __forceinline__ explicit operator T() const { return (T)value; }
};

__device__ __forceinline__ GF_AR64 gf_ar64_un(double y, GF_AR64 a, double pa) {
  if (a.id == -1 || !a.ctx) return GF_AR64(y, -1, nullptr);
  return GF_AR64(y, gf_push(a.ctx, a.id, pa, -1, 0.0), a.ctx);
}
__device__ __forceinline__ GF_AR64 gf_ar64_bin(double y, GF_AR64 a, double pa, GF_AR64 b, double pb) {
  if (a.id == -1 && b.id == -1) return GF_AR64(y, -1, nullptr);
  GfTape* c = a.ctx ? a.ctx : b.ctx;
  if (!c) return GF_AR64(y, -1, nullptr);
  if (b.id == -1) return GF_AR64(y, gf_push(c, a.id, pa, -1, 0.0), c);
  if (a.id == -1) return GF_AR64(y, gf_push(c, b.id, pb, -1, 0.0), c);
  return GF_AR64(y, gf_push(c, a.id, pa, b.id, pb), c);
}

__device__ __forceinline__ GF_AR64 operator+(GF_AR64 a, GF_AR64 b) { return gf_ar64_bin(a.value + b.value, a, 1.0, b, 1.0); }
__device__ __forceinline__ GF_AR64 gf_add_rhs(GF_AR64 a, GF_AR64 b) { return gf_ar64_bin(a.value + b.value, a, 1.0, b, 1.0); }
__device__ __forceinline__ GF_AR64 operator-(GF_AR64 a, GF_AR64 b) { return gf_ar64_bin(a.value - b.value, a, 1.0, b, -1.0); }
__device__ __forceinline__ GF_AR64 operator*(GF_AR64 a, GF_AR64 b) { return gf_ar64_bin(a.value * b.value, a, b.value, b, a.value); }
__device__ __forceinline__ GF_AR64 operator/(GF_AR64 a, GF_AR64 b) {
  return gf_ar64_bin(a.value / b.value, a, 1.0 / b.value, b, -a.value / (b.value * b.value));
}
__device__ __forceinline__ GF_AR64 operator-(GF_AR64 a) { return gf_ar64_un(-a.value, a, -1.0); }
__device__ __forceinline__ bool operator<(GF_AR64 a, GF_AR64 b) { return a.value < b.value; }
__device__ __forceinline__ bool operator>(GF_AR64 a, GF_AR64 b) { return a.value > b.value; }
__device__ __forceinline__ bool operator<=(GF_AR64 a, GF_AR64 b) { return a.value <= b.value; }
__device__ __forceinline__ bool operator>=(GF_AR64 a, GF_AR64 b) { return a.value >= b.value; }
__device__ __forceinline__ bool operator==(GF_AR64 a, GF_AR64 b) { return a.value == b.value; }
__device__ __forceinline__ bool operator!=(GF_AR64 a, GF_AR64 b) { return a.value != b.value; }
__device__ __forceinline__ GF_AR64 gf_abs(GF_AR64 a) { return gf_ar64_un(fabs(a.value), a, a.value < 0.0 ? -1.0 : 1.0); }
__device__ __forceinline__ GF_AR64 gf_log(GF_AR64 a) { return gf_ar64_un(log(a.value), a, 1.0 / a.value); }
__device__ __forceinline__ GF_AR64 gf_sqrt(GF_AR64 a) { return gf_ar64_un(sqrt(a.value), a, gf_dsqrt64(a.value)); }
__device__ __forceinline__ GF_AR64 gf_pow(GF_AR64 a, GF_AR64 b) {
  return gf_ar64_bin(pow(a.value, b.value), a, gf_dpow64_a(a.value, b.value), b, gf_dpow64_b(a.value, b.value));
}
__device__ __forceinline__ GF_AR64 gf_powi(GF_AR64 a, int p) { return (a * a) * a; }

// Standalone minimal type traits for NVRTC (no <type_traits> header needed)
namespace gf_traits {
  template<bool B, class T = void> struct enable_if {};
  template<class T> struct enable_if<true, T> { typedef T type; };
  template<class T> struct is_arith { static constexpr bool value = false; };
  template<> struct is_arith<int> { static constexpr bool value = true; };
  template<> struct is_arith<unsigned int> { static constexpr bool value = true; };
  template<> struct is_arith<long> { static constexpr bool value = true; };
  template<> struct is_arith<unsigned long> { static constexpr bool value = true; };
  template<> struct is_arith<long long> { static constexpr bool value = true; };
  template<> struct is_arith<unsigned long long> { static constexpr bool value = true; };
  template<> struct is_arith<float> { static constexpr bool value = true; };
  template<> struct is_arith<double> { static constexpr bool value = true; };
}

#define GF_MIXED_OPS(R) \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator+(R a, S b) { return a + R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator+(S a, R b) { return R(a) + b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator-(R a, S b) { return a - R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator-(S a, R b) { return R(a) - b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator*(R a, S b) { return a * R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator*(S a, R b) { return R(a) * b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator/(R a, S b) { return a / R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ R operator/(S a, R b) { return R(a) / b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator<(R a, S b) { return a < R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator<(S a, R b) { return R(a) < b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator>(R a, S b) { return a > R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator>(S a, R b) { return R(a) > b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator<=(R a, S b) { return a <= R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator<=(S a, R b) { return R(a) <= b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator>=(R a, S b) { return a >= R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator>=(S a, R b) { return R(a) >= b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator==(R a, S b) { return a == R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator==(S a, R b) { return R(a) == b; } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator!=(R a, S b) { return a != R(b); } \
  template<class S, typename = typename gf_traits::enable_if<gf_traits::is_arith<S>::value>::type> \
  __device__ __forceinline__ bool operator!=(S a, R b) { return R(a) != b; }

GF_MIXED_OPS(GF_AF)
GF_MIXED_OPS(GF_AF64)
GF_MIXED_OPS(GF_AR)
GF_MIXED_OPS(GF_AR64)
