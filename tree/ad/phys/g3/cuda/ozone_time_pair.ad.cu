// SPDX-License-Identifier: Apache-2.0
// Derived from tree/src/hexcore/mpasphys/radshared_v842.py (ozone_time_pair).
// Linear two-month cyclic ozone interpolation:
//   out[idx] = w1 * monthly[(idx % m) * nc + idx / m] + w2 * monthly[n + (idx % m) * nc + idx / m]
// where m = n / nc, w1/w2 are host-constant calendar weights of julian.
#include "radshared.cu"
#include "g3_common.cuh"
__device__ __forceinline__ void g3_ozp_weights(float julian, float& w1, float& w2) {
    const int dates[12] = {16, 45, 75, 105, 136, 166, 197, 228, 258, 289, 319, 350};
    double day = (double)FADD(julian, 1.f);
    int iday = (int)day;
    day = DSUB(day, (double)iday); iday = iday % 365; if (iday == 0) iday = 365;
    day = DADD(day, (double)iday);
    int next = 0;
    for (int m = 0; m < 12; ++m) if ((double)dates[m] > day) { next = m; break; }
    int prev = next > 0 ? next - 1 : 11;
    double plus = dates[next], minus = dates[prev], f1, f2;
    if (next == 0) {
        double delta = DSUB(DADD(plus, 365.), minus);
        if (day > plus) { f1 = DDIV(DSUB(DADD(plus, 365.), day), delta); f2 = DDIV(DSUB(day, minus), delta); }
        else { f1 = DDIV(DSUB(plus, day), delta); f2 = DDIV(DSUB(DADD(day, 365.), minus), delta); }
    } else {
        double delta = DSUB(plus, minus);
        f1 = DDIV(DSUB(plus, day), delta); f2 = DDIV(DSUB(day, minus), delta);
    }
    w1 = (float)f1; w2 = (float)f2;
}
extern "C" __global__ void ozone_time_pair__tl(
    int n, int nc, float julian, const float* d_m, float* d_out, int* failure) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= n) return;
    if (d_m == d_out || nc <= 0) { g3_fail(failure, 0); return; }
    float w1, w2; g3_ozp_weights(julian, w1, w2);
    int m = n / nc;
    size_t j = (size_t)(idx % m) * (size_t)nc + (size_t)(idx / m);
    d_out[idx] = g3_st(G3D(w1) * G3D(d_m[j]) + G3D(w2) * G3D(d_m[(size_t)n + j]));
}
extern "C" __global__ void ozone_time_pair__ad(
    int n, int nc, float julian, float* b_m, float* b_out, int* failure) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= n) return;
    if (b_m == b_out || nc <= 0) { g3_fail(failure, 0); return; }
    float w1, w2; g3_ozp_weights(julian, w1, w2);
    int m = n / nc;
    size_t j = (size_t)(idx % m) * (size_t)nc + (size_t)(idx / m);
    double g = b_out[idx];
    g3_acc(b_m + j, G3D(w1) * g);
    g3_acc(b_m + (size_t)n + j, G3D(w2) * g);
    b_out[idx] = 0.0f;
}
