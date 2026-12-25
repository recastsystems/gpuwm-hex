// SPDX-License-Identifier: Apache-2.0
// The two-launch reverse of the limiter's last step (fct_finish_v841), for the kernel sets whose row carries the entries
// `ad` and `ad_gather` (specs/fct_finish_v841.json 4c99cf48: the 3 km storm row's default route). `ad` finds the new value
// and its gate once a word and leaves the scaled cotangent in a workspace; `ad_gather` hands each edge word and each face
// word its terms and clears the consumed cotangent. The tangent, the value and the clear-air rule are the one-launch file's.
// Build: nvcc -arch=sm_120 -O3 --fmad=false --ftz=false -I../../g8/hex-ad/cuda/transport -fatbin
#define AD_TL_ONLY 1
#include "fct_finish_v841.ad.cu"

extern "C" __global__ void fct_finish_v841__ad(
 int ntracers,int nlev,int ncells,int nedges,int max_edges,const int *n_edges_on_cell,const int *edges_on_cell,
 const float *acoustic_sign,const float *inv_area_cell,const float *rdzw,const float *horizontal_residual,
 const float *vertical_residual,const float *target_density,const float *mass,const float *b_output,
 float *b_target_density,float *b_mass,float *w,unsigned char *gate,Failure *failure)
{
 const long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)nlev*ncells)return;
 const int k=(int)(t/ncells),c=(int)(t-(long long)k*ncells),r=C2(k,c,ncells),count=n_edges_on_cell[c];
 for(int q=0;q<ntracers;++q){const int i=Q3(q,k,c,nlev,ncells);w[i]=0.0f;gate[i]=0;}
 if(count<0){ad_fail(failure,19);return;}if(count>max_edges){ad_fail(failure,35);return;}
 for(int s=0;s<count;++s){const int e=edges_on_cell[CES(c,s,max_edges)];if(e<0){ad_fail(failure,20);return;}if(e>=nedges){ad_fail(failure,36);return;}}
 const float den=target_density[r];if(!fin(den)){ad_fail(failure,21);return;}if(!ad_nonzero(den)){ad_fail(failure,37);return;}
 double brho=(double)b_target_density[r];
 for(int q=0;q<ntracers;++q){const int i=Q3(q,k,c,nlev,ncells);
  const float v=fvalue(q,k,c,nlev,ncells,nedges,max_edges,n_edges_on_cell,edges_on_cell,acoustic_sign,inv_area_cell,rdzw,horizontal_residual,vertical_residual,mass);
  const float ratio=mpas_div(v,den),bo=b_output[i];
  if(!fin(v)){ad_fail(failure,22);continue;}if(!fin(ratio)){ad_fail(failure,38);continue;}if(!fin(bo)){ad_fail(failure,39);continue;}
  if(!ad_pos(ratio)&&!clear_air(q,k,c,nlev,ncells,nedges,max_edges,n_edges_on_cell,edges_on_cell,horizontal_residual,vertical_residual,mass))continue;
  const float bv=mpas_div(bo,den);
  brho-=(double)mpas_mul(bo,mpas_div(ratio,den));b_mass[i]=mpas_add(b_mass[i],bv);if(!fin(b_mass[i]))ad_fail(failure,24);
  w[i]=bv;gate[i]=1;
 }
 b_target_density[r]=(float)brho;if(!fin(b_target_density[r]))ad_fail(failure,27);
}

extern "C" __global__ void fct_finish_v841__ad_gather(
 int ntracers,int nlev,int ncells,int nedges,int max_edges,
 const float *acoustic_sign,const float *inv_area_cell,const float *rdzw,float *b_output,
 float *b_horizontal_residual,float *b_vertical_residual,const int *edge_offsets,const int *edge_cell_slots,
 const float *w,const unsigned char *gate,Failure *failure)
{
 const long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(t<(long long)ntracers*nlev*nedges){
  const int e=(int)(t%nedges);const long long qk=t/nedges;const int k=(int)(qk%nlev),q=(int)(qk/nlev);
  double bh=(double)b_horizontal_residual[t];
  for(int p=edge_offsets[e];p<edge_offsets[e+1];++p){const int j=edge_cell_slots[p],c=j/max_edges,i=Q3(q,k,c,nlev,ncells);
   if(gate[i])bh+=(double)mpas_mul(mpas_mul(w[i],-acoustic_sign[j]),inv_area_cell[c]);
  }
  b_horizontal_residual[t]=(float)bh;if(!fin(b_horizontal_residual[t]))ad_fail(failure,29);
 }
 if(t<(long long)ntracers*(nlev+1)*ncells){
  const int c=(int)(t%ncells);const long long qf=t/ncells;const int face=(int)(qf%(nlev+1)),q=(int)(qf/(nlev+1)),p=QI3(q,face,c,nlev,ncells);
  double bv=(double)b_vertical_residual[p];
  for(int z=0;z<2;++z){const int k=face-z;if(k<0||k>=nlev)continue;const int i=Q3(q,k,c,nlev,ncells);if(!gate[i])continue;
   const float term=mpas_mul(w[i],rdzw[k]);bv+=(z==0?(double)term:-(double)term);
  }
  b_vertical_residual[p]=(float)bv;if(!fin(b_vertical_residual[p])){ad_fail(failure,25);ad_fail(failure,26);}
 }
 if(t<(long long)ntracers*nlev*ncells)b_output[t]=0.0f;
}
