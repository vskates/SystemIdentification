#include <cuda_runtime.h>
#include <math.h>
#include <cstdio>
#define FUNC static __device__ __forceinline__ void
static __device__ __forceinline__ double sq(double x){return x*x;}
#include "rv_steps.h"
typedef double T;
__global__ void rolls(const double*data,const double*ref,const int*sample,const int*start,
                     const int*ids,const double*P,int n,double*hist,double*out,int val){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(tid>=n)return;
 int w=tid%64, fit=tid/64, j=(ids[fit]/25+val)%52;
 int i0=start[w], k0=sample[i0], kf=sample[i0+12];
 const double *Y=data+(j*1401+i0)*12,*p=P+fit*12;
 double z[18],nxt[18],loss=0;
 for(int l=0;l<18;l++)z[l]=Y[l<12?l:l-6];
 int i=1;
 for(int k=k0;k<kf;k++){
   if(!val)for(int l=0;l<18;l++)hist[((k-k0)*18+l)*n+tid]=z[l];
   advance(z,p,ref+(k+1)*12,nxt);
   for(int l=0;l<18;l++)z[l]=nxt[l];
   if(k+1==sample[i0+i]){
     for(int l=0;l<6;l++)loss+=sq(z[l]-Y[12*i+l]);
     i++;
   }
 }
 out[tid]=loss/72.;
}
__global__ void backward(const double*data,const double*ref,const int*sample,const int*start,
                         const int*ids,const double*P,int n,const double*hist,double*out){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(tid>=n)return;
 int w=tid%64,fit=tid/64,j=ids[fit]/25;
 int i0=start[w], k0=sample[i0], kf=sample[i0+12];
 const double*Y=data+(j*1401+i0)*12,*p=P+fit*12;
 double z[18],b[18]={},grad[30],gp[12]={};
 int i=12;
 for(int k=kf-1;k>=k0;k--){
   for(int l=0;l<18;l++)z[l]=hist[((k-k0)*18+l)*n+tid];
   if(k+1==sample[i0+i]){
     for(int l=0;l<6;l++){
       double q=(k+1==kf)?z[l]+.0002*z[l+6]:hist[((k+1-k0)*18+l)*n+tid];
       b[l]+=(q-Y[12*i+l])/36.;
     }
     i--;
   }
   adjoint(z,p,ref+(k+1)*12,b,grad);
   for(int l=0;l<18;l++)b[l]=grad[l];
   for(int l=0;l<12;l++)gp[l]+=grad[l+18];
 }
 for(int l=0;l<12;l++)out[(1+l)*n+tid]=gp[l]*p[l];
}
static double *data,*ref,*ps,*hist,*out;
static int *grid,*starts,*ids,cap;
#define CHECK(call) do {cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"L%d %s\n",__LINE__,cudaGetErrorString(e));return (int)e;}}while(0)
extern "C" int init(int n,double*d,double*u,int*g){
 cap=n*64;
 CHECK(cudaMalloc(&data,52*1401*12*8));CHECK(cudaMemcpy(data,d,52*1401*12*8,cudaMemcpyHostToDevice));
 CHECK(cudaMalloc(&ref,50001*12*8));CHECK(cudaMemcpy(ref,u,50001*12*8,cudaMemcpyHostToDevice));
 CHECK(cudaMalloc(&grid,1401*4));CHECK(cudaMemcpy(grid,g,1401*4,cudaMemcpyHostToDevice));
 CHECK(cudaMalloc(&ps,n*12*8));CHECK(cudaMalloc(&starts,64*4));CHECK(cudaMalloc(&ids,n*4));
 CHECK(cudaMalloc(&hist,(size_t)cap*432*18*8));CHECK(cudaMalloc(&out,cap*13*8));
 return 0;
}
extern "C" int compute(int n,double*p,int*id,int*s,int v,double*res){
 CHECK(cudaMemcpy(ps,p,n*12*8,cudaMemcpyHostToDevice));
 CHECK(cudaMemcpy(starts,s,64*4,cudaMemcpyHostToDevice));
 CHECK(cudaMemcpy(ids,id,n*4,cudaMemcpyHostToDevice));
 n*=64;
 rolls<<<n/64,64>>>(data,ref,grid,starts,ids,ps,n,hist,out,v);
 if(!v)backward<<<n/64,64>>>(data,ref,grid,starts,ids,ps,n,hist,out);
 CHECK(cudaMemcpy(res,out,(v?1:13)*n*8,cudaMemcpyDeviceToHost));
 return 0;
}
