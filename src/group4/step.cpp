// Compiled after the original loaded.cpp with two additive RHS ports. Coordinates
// [eta2, eta3, q2, q3, eta2dot, eta3dot, v2, v3], in units set by sx.
extern "C" int batch_step(int n, int grad, const double* params, double load,
    const double* sx, const double* sr, const double* states, const double* inputs,
    const double* res, double* out, double* jac){
    Params p(params);
    Drive d[2];
    for(int j=0;j<2;j++){
        auto a=params+6+5*j;
        d[j]={a[0],a[1],a[2],a[3],a[4]};
    }
    int errors=0;
    #pragma omp parallel for schedule(static) if(n>=192) reduction(+:errors)
    for(int i=0;i<n;i++){
        const double* s=states+12*i;
        const double* r=res+6*i;
        const double* u=inputs+2*i;
        double* y=out+12*i;
        auto move=[&](int k,double h,double* target){
            Vec x{},v{},force{};
            for(int j=0;j<6;j++){
                x[j]=(s[j]+(k==j?h:0))*sx[j];
                v[j]=(s[j+6]+(k==j+6?h:0))*sx[j+6];
                force[j]=(r[j]+(k==j+12?h:0))*sr[j];
            }
            for(int a=0;a<2;a++) if(!advance(x,v,u,.005,load,p,d,force))return false;
            for(int j=0;j<6;j++){
                target[j]=x[j]/sx[j];target[j+6]=v[j]/sx[j+6];
            }
            return true;
        };
        if(!move(-1,0,y)){errors++;continue;}
        if(!grad)continue;
        for(int k=grad==2?12:0;k<18;k++){
            double yp[12],ym[12];constexpr double h=2e-6;
            if(!move(k,h,yp)){errors++;continue;}
            if(grad==3 && !move(k,-h,ym)){errors++;continue;}
            for(int j=0;j<12;j++)
                jac[i*12*18+18*j+k]=(grad==3?(yp[j]-ym[j])/(2*h):(yp[j]-y[j])/h);
        }
    }
    return errors;
}
extern "C" int initialize(int n,const double* params,double load,const double* sx,
                           const double* y,double* out){
    Params p(params);
    for(int j=0;j<n;j++){
        Vec x{0,0,0,0,y[8*j],y[8*j+1]};
        if(!equilibrium(x,load,p))return 1;
        for(int k=0;k<6;k++){
            out[j*12+k]=x[k]/sx[k];
            out[j*12+k+6]=(k<4?0:y[8*j+k-2])/sx[k+6];
        }
    }
    return 0;
}
