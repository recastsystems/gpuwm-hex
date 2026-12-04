// SPDX-License-Identifier: Apache-2.0
// Exact tangent-linear (__tl) and reverse-mode adjoint (__ad) CUDA kernels for
// hexcore.cuda_upper_damping_v841.upper_cam_f32.
//
// Forward:
//   values[idx] = mpas_max(values[idx], floor_k)
//   for k >= nl - levels && c < solved, where:
//     base    = (((4.0f * 2.0833f) * length) * coefficient)
//     floor_k = base * (1.0f - float(nl - 1 - k) / float(levels))
//
// Tie semantics: mpas_max(a, b) returns a when a == b (executed-arm policy:
// keep tangent/cotangent iff pre_val >= floor_k, else zero).
// The map is diagonal, so TL and AD share the exact same 0/1 mask in place.

#if !defined(AD_ONLY_AD)
extern "C" __global__ void upper_cam_f32__tl(
    const int nl, const int nc, const int solved, const int levels,
    const float length, const float coefficient,
    const float *values, float *d_values)
{
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= (long long)nl * nc) return;
    const int k = (int)(index / nc);
    const int c = (int)(index % nc);
    if (c >= solved || k < nl - levels) return;
    const float base = __fmul_rn(__fmul_rn(__fmul_rn(4.0f, 2.0833f), length), coefficient);
    const float floor_k = __fmul_rn(base, __fsub_rn(1.0f, __fdiv_rn((float)(nl - 1 - k), (float)levels)));
    if (!(values[index] >= floor_k)) {
        d_values[index] = 0.0f;
    }
}
#endif

#if !defined(AD_ONLY_TL)
extern "C" __global__ void upper_cam_f32__ad(
    const int nl, const int nc, const int solved, const int levels,
    const float length, const float coefficient,
    const float *values, float *b_values)
{
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= (long long)nl * nc) return;
    const int k = (int)(index / nc);
    const int c = (int)(index % nc);
    if (c >= solved || k < nl - levels) return;
    const float base = __fmul_rn(__fmul_rn(__fmul_rn(4.0f, 2.0833f), length), coefficient);
    const float floor_k = __fmul_rn(base, __fsub_rn(1.0f, __fdiv_rn((float)(nl - 1 - k), (float)levels)));
    if (!(values[index] >= floor_k)) {
        b_values[index] = 0.0f;
    }
}
#endif
