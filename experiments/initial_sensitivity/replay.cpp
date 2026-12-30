#include <cmath>
#include <algorithm>
#include <cstdint>
using Vec = double __attribute__((vector_size(32)));
extern "C" Vec _ZGVdN4v_sin(Vec);
extern "C" Vec _ZGVdN4v_cos(Vec);
extern "C" Vec _ZGVdN4v_tanh(Vec);
static inline Vec broadcast(double k){return Vec{k,k,k,k};}
static inline Vec sq(Vec x){return x*x;}
static inline Vec clip(Vec x,const double *b){
  Vec low=broadcast(b[0]),high=broadcast(b[1]);return x<low?low:(x>high?high:x);
}
#include "simd_acc.h"
extern "C" void rollout(int n,const double *param,const double *qr,const double *vr,const int*grid,double *out){
  const double dt=.0002;
  #pragma omp parallel for schedule(dynamic)
  for(int m=0;m<n;m+=4){
    Vec P[12],q[6],v[6],vm[6],f[6],a[6],b[6],c[6],d[6],x[6],y[6],bv[6],cv[6],dv[6];
    for(int l=0;l<12;l++)for(int j=0;j<4;j++)P[l][j]=param[12*std::min(n-1,m+j)+l];
    for(int l=0;l<6;l++){
      q[l]=broadcast(qr[l]); vm[l]=v[l]=broadcast(vr[l]);
      for(int j=0;j<4 && m+j<n;j++)out[(m+j)*1401*6+l]=qr[l];
    }
    int s=1;
    for(int k=1;k<=50000;k++){
      for(int l=0;l<6;l++){
        Vec tau=kt[l]*(P[l]*(clip(broadcast(qr[k*6+l]),ql+2*l)-q[l])+P[6+l]*(clip(broadcast(vr[k*6+l]),vl+2*l)-vm[l]));
        f[l]=clip(tau,tl+2*l)-(fv[l]*v[l]+fc[l]*_ZGVdN4v_tanh(100.*v[l]));
      }
      accel(q,v,f,a);
      for(int l=0;l<6;l++){x[l]=q[l]+(.5*dt)*v[l];bv[l]=v[l]+(.5*dt)*a[l];}
      accel(x,bv,f,b);
      for(int l=0;l<6;l++){x[l]=q[l]+(.5*dt)*bv[l];cv[l]=v[l]+(.5*dt)*b[l];}
      accel(x,cv,f,c);
      for(int l=0;l<6;l++){x[l]=q[l]+dt*cv[l];dv[l]=v[l]+dt*c[l];}
      accel(x,dv,f,d);
      for(int l=0;l<6;l++){
        Vec q1=clip(q[l]+dt*(v[l]/6.+bv[l]/3.+cv[l]/3.+dv[l]/6.),ql+2*l);
        v[l]=clip(v[l]+dt*(a[l]/6.+b[l]/3.+c[l]/3.+d[l]/6.),vl+2*l);
        vm[l]=(q1-q[l])/dt;q[l]=q1;
      }
      if(k==grid[s]){
        for(int j=0;j<4 && m+j<n;j++)for(int l=0;l<6;l++)out[((m+j)*1401+s)*6+l]=q[l][j];
        s++;
      }
    }
  }
}
extern "C" void pose_errors(int n,const int *which,const double*rp,const double*Rp,const double*rm,const double*Rm,double *loss){
 #pragma omp parallel for schedule(static)
 for(int row=0;row<n;row++){
  double e=0.; int p=which[row]*1401,t=(row%52)*1401;
  for(int j=0;j<1401;j++){
   double a=0,b=0;
   for(int l=0;l<3;l++){double d=rp[(p+j)*3+l]-rm[(t+j)*3+l];a+=d*d;}
   for(int l=0;l<9;l++){double d=Rp[(p+j)*9+l]-Rm[(t+j)*9+l];b+=d*d;}
   e+=sqrt(a)+asin(std::min(1.,sqrt(b/8.)));
  }
  loss[row]=e/1401.;
 }
}
