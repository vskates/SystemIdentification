static inline double clip(double x, const double *lim){return x<lim[0]?lim[0]:x>lim[1]?lim[1]:x;}
static void solve(double A[36],double b[6]){
 // Partial pivoting. The matrix is symmetric, stored by MATLAB in column order.
 for(int i=0;i<6;i++) {
   int pivot=i;
   for(int j=i+1;j<6;j++)if(fabs(A[6*j+i])>fabs(A[6*pivot+i]))pivot=j;
   if(pivot!=i){
    for(int k=i;k<6;k++){double t=A[6*i+k];A[6*i+k]=A[6*pivot+k];A[6*pivot+k]=t;}
    double t=b[i]; b[i]=b[pivot];b[pivot]=t;
   }
   for(int j=i+1;j<6;j++){
     double f=A[6*j+i]/A[6*i+i];
     for(int k=i+1;k<6;k++)A[6*j+k]-=f*A[6*i+k];
     b[j]-=f*b[i];
   }
 }
 for(int i=5;i>=0;i--){
  for(int j=i+1;j<6;j++)b[i]-=A[6*i+j]*b[j];
  b[i]/=A[6*i+i];
 }
}
void replay(const double *p,const double *qr,const double *vr,const double *grid,const double *gains,const double *lim,double *pred,double *regout,int want_reg){
 double q[6],v[6],vm[6],a[6],v0[6],M[36],h[6];
 memcpy(q,qr,48);memcpy(v,vr,48);memcpy(vm,vr,48);memcpy(pred,qr,48);
 double dt=10./50001;
 int s=1;
 for(int k=1;k<=50000;k++){
  mass(q,p,M);bias(q,v,p,h);
  for(int i=0;i<6;i++){
   double tau=gains[12+i]*(gains[i]*(clip(qr[6*k+i],lim+2*i)-q[i])+gains[6+i]*(clip(vr[6*k+i],lim+12+2*i)-vm[i]));
   a[i]=clip(tau,lim+24+2*i)-h[i];
  }
  solve(M,a);
  for(int i=0;i<6;i++){
   a[i]=fmin(500.,fmax(-500.,a[i]));
   double x=clip(q[i]+dt*v[i],lim+2*i);
   v0[i]=v[i];v[i]=clip(v[i]+dt*a[i],lim+12+2*i);
   vm[i]=(x-q[i])/dt;q[i]=x;
  }
  if(k==grid[s]){
    memcpy(pred+6*s,q,48);
    if(want_reg && s>=50 && s<=1350)reg(q,v0,a,regout+(s-50)*312);
    s++;
  }
 }
}
