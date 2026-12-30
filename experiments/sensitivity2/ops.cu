#include <cuda_runtime.h>
#include <math.h>
#define FUNC static __device__ __forceinline__ void
static __device__ __forceinline__ double sq(double x){return x*x;}
#include "rv.h"
template<int mode>
__global__ void run(int n,int width,const double*x,const double*u,const double*p,const double*adj,double*y){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 if(mode==0)fwd(x+12*i,u+6*i,p+52*(i/width),y+6*i);
 if(mode==1)bwd(x+12*i,u+6*i,p+52*(i/width),adj+6*i,y+70*i);
 if(mode==2)mass(x+12*i,u+6*i,p+52*(i/width),y+6*i);
}
extern "C" int batch(cudaStream_t s,int mode,int n,int w,const double*x,const double*u,const double*p,const double*adj,double*y){
 const int t=64;
 if(mode==0)run<0><<<(n+t-1)/t,t,0,s>>>(n,w,x,u,p,adj,y);
 if(mode==1)run<1><<<(n+t-1)/t,t,0,s>>>(n,w,x,u,p,adj,y);
 if(mode==2)run<2><<<(n+t-1)/t,t,0,s>>>(n,w,x,u,p,adj,y);
 return (int)cudaGetLastError();
}
