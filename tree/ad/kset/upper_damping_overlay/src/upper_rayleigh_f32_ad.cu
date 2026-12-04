// SPDX-License-Identifier: Apache-2.0
// Exact tangent-linear (__tl) and reverse-mode adjoint (__ad) CUDA kernels for
// hexcore.cuda_upper_damping_v841.upper_rayleigh_f32.
//
// Forward:
//   tendency[idx] -= (rho[idx] * velocity[idx]) * coeff_k
//   for k >= nl - levels && e < solved, where:
//     inverse = 1.0f / (float(levels) * (days * 86400.0f))
//     coeff_k = float(k - (nl - levels) + 1) * inverse
//
// Tangent (d_tendency inout):
//   d_tendency[idx] -= coeff_k * (rho[idx] * d_velocity[idx] + velocity[idx] * d_rho[idx])
//
// Adjoint (b_tendency inout, b_rho accumulate, b_velocity accumulate):
//   b_rho[idx]      -= coeff_k * velocity[idx] * b_tendency[idx]
//   b_velocity[idx] -= coeff_k * rho[idx]      * b_tendency[idx]
//   (b_tendency[idx] remains live unchanged as pre-launch tendency cotangent.)

#if !defined(AD_ONLY_AD)
extern "C" __global__ void upper_rayleigh_f32__tl(
    const int nl, const int ne, const int solved, const int levels,
    const float days,
    const float *tendency, const float *rho, const float *velocity,
    float *d_tendency, const float *d_rho, const float *d_velocity)
{
    (void)tendency;
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= (long long)nl * ne) return;
    const int k = (int)(index / ne);
    const int e = (int)(index % ne);
    if (e >= solved || k < nl - levels) return;
    const float inverse = __fdiv_rn(1.0f, __fmul_rn((float)levels, __fmul_rn(days, 86400.0f)));
    const double c = (double)__fmul_rn((float)(k - (nl - levels) + 1), inverse);
    const double r = (double)rho[index];
    const double v = (double)velocity[index];
    d_tendency[index] = (float)((double)d_tendency[index] - c * (r * (double)d_velocity[index] + v * (double)d_rho[index]));
}
#endif

#if !defined(AD_ONLY_TL)
extern "C" __global__ void upper_rayleigh_f32__ad(
    const int nl, const int ne, const int solved, const int levels,
    const float days,
    const float *tendency, const float *rho, const float *velocity,
    float *b_tendency, float *b_rho, float *b_velocity)
{
    (void)tendency;
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= (long long)nl * ne) return;
    const int k = (int)(index / ne);
    const int e = (int)(index % ne);
    if (e >= solved || k < nl - levels) return;
    const float inverse = __fdiv_rn(1.0f, __fmul_rn((float)levels, __fmul_rn(days, 86400.0f)));
    const double c = (double)__fmul_rn((float)(k - (nl - levels) + 1), inverse);
    const double tb = (double)b_tendency[index];
    b_rho[index] = (float)((double)b_rho[index] - c * (double)velocity[index] * tb);
    b_velocity[index] = (float)((double)b_velocity[index] - c * (double)rho[index] * tb);
}
#endif
