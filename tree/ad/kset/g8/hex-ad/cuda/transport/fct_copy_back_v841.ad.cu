// SPDX-License-Identifier: Apache-2.0
// Hand rule for cuda_transport_v841.py:39 (fct_copy_back_v841): in the relaxation and specified rings of a region the new
// value is the stage's, elsewhere it is max(0, output).
#include "helpers.cuh"
__device__ __forceinline__ bool fin(float x){return (__float_as_uint(x)&0x7f800000u)!=0x7f800000u;}
// The limiter just before (fct_finish_v841) never hands on a value below zero, so at zero this floor changes nothing and its
// derivative is the limiter's own: the limiter has already dropped what it cut off, and kept what can rise in clear air.
// THE BREAKAGE THIS PREVENTS: with the constant taken on the tie, every change of cloud or rain in clear air was dropped one
// launch after the limiter had let it through (15 one-minute steps, 0.3 g/kg of cloud water: 1/18 of the forecast's cooling).
__device__ __forceinline__ bool floor_live(float x){const unsigned int b=__float_as_uint(x);return (b&0x80000000u)==0u||(b&0x7fffffffu)==0u;}
// record: past the launch or not, ring or not, and (as before) whether the value is a positive normal number
__device__ __forceinline__ void rec(unsigned int *r,int slot,bool arm){if(r)atomicAdd(r+2*slot+(arm?1:0),1u);}
__device__ __forceinline__ bool above_zero(float x){const unsigned int b=__float_as_uint(x);return (b&0x80000000u)==0u&&(b&0x7f800000u)!=0u;}

extern "C" __global__ void fct_copy_back_v841__tl(
 int ntracers,int nlev,int ncells,int regional,const int *bdy_mask_cell,const float *stage,const float *output,
 const float *d_stage,float *d_output,unsigned int *branch_record,Failure *failure)
{
 const int i=blockIdx.x*blockDim.x+threadIdx.x,total=ntracers*nlev*ncells;
 rec(branch_record,0,i>=total);if(i>=total)return;
 if(!fin(stage[i])||!fin(d_stage[i])){ad_fail(failure,0);return;}
 if(!fin(output[i])||!fin(d_output[i])){ad_fail(failure,1);return;}
 const bool ring=regional&&bdy_mask_cell[i%ncells]>2;rec(branch_record,1,ring);
 if(ring){d_output[i]=d_stage[i];return;}
 rec(branch_record,2,above_zero(output[i]));
 if(!floor_live(output[i]))d_output[i]=0.0f;
}

extern "C" __global__ void fct_copy_back_v841__ad(
 int ntracers,int nlev,int ncells,int regional,const int *bdy_mask_cell,const float *stage,const float *output,
 float *b_stage,float *b_output,float *b_output_pre,unsigned int *branch_record,Failure *failure)
{
 const int i=blockIdx.x*blockDim.x+threadIdx.x,total=ntracers*nlev*ncells;
 rec(branch_record,0,i>=total);if(i>=total)return;
 const float seed=b_output[i];
 if(!fin(stage[i])||!fin(b_stage[i])){ad_fail(failure,0);return;}
 if(!fin(output[i])||!fin(seed)){ad_fail(failure,1);return;}
 const bool ring=regional&&bdy_mask_cell[i%ncells]>2;rec(branch_record,1,ring);
 if(ring){
  b_stage[i]=mpas_add(seed,b_stage[i]);if(!fin(b_stage[i])){ad_fail(failure,0);return;}
  b_output_pre[i]=0.0f;
 }else{
  rec(branch_record,2,above_zero(output[i]));
  b_output_pre[i]=floor_live(output[i])?seed:0.0f;
 }
 b_output[i]=0.0f;
 // words a short launch did not write keep their value, so their cotangent goes on unchanged
 const size_t covered=(size_t)gridDim.x*blockDim.x,words=(size_t)((long long)nlev*ntracers)*(size_t)ncells;
 for(size_t j=(size_t)i+covered;j<words;j+=covered)b_output_pre[j]=b_output[j];
}
