#include <cuda_runtime.h>
#include <math.h>
// One warp per scalar input. ReLU velocity correction and its input derivative.
__global__ void head(int count,int n,const double*x,const double*w,const double*b,const double*v,const double*offset,double*y,double*dx){
 int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(i>=count)return;
 int c=i/(6*n)*6+i%6;
 double a=0,d=0,t=x[i];
 #pragma unroll
 for(int l=lane;l<292;l+=32){
   int k=c*292+l;double u=w[k],h=fma(u,t,b[k]),o=v[k];
   a+=o*fmax(0.,h);d+=h>0?o*u:0.;
 }
 for(int s=16;s;s/=2){
   a+=__shfl_down_sync(0xffffffff,a,s);
   d+=__shfl_down_sync(0xffffffff,d,s);
 }
 if(lane==0){y[i]=offset[c]+a;dx[i]=d;}
}
__global__ void deriv(int n,const double*x,const double*g,const double*w,const double*b,const double*v,double*gw,double*gb,double*gv){
 int c=blockIdx.x,l=threadIdx.x,k=c*292+l;
 __shared__ double xs[64],gs[64];
 if(l<n){
   int i=(c/6*n+l)*6+c%6;
   xs[l]=x[i];gs[l]=g[i];
 }
 __syncthreads();
 if(l>=292)return;
 double a=0,d=0,f=0,wi=w[k],bi=b[k],vi=v[k];
 #pragma unroll 4
 for(int i=0;i<n;++i){
   double t=xs[i],h=fma(wi,t,bi),r=h>0?gs[i]:0.;
   a+=r*t;d+=r;f+=r*h;
 }
 gw[k]=vi*a;gb[k]=vi*d;gv[k]=f;
}
extern "C" int nn(cudaStream_t s,int mode,int B,int n,double*x,double*w,double*b,double*v,double*offset,double*y,double*dx,double*gv){
 if(!mode)head<<<(B*n*6+3)/4,128,0,s>>>(B*n*6,n,x,w,b,v,offset,y,dx);
 else deriv<<<B*6,320,0,s>>>(n,x,offset,w,b,v,y,dx,gv);
 return (int)cudaGetLastError();
}
