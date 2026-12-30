// Extra experiment only. Feedback computed from simulated states, NOT measured currents.
// Targets are linearly interpolated from the supplied reference profile.
#include "loaded.cpp"
extern "C" int command(int count,int n,int substeps,double period,double payload,const double* pars,
                     const double* initial,const double* ref,const double* gains,double* out){
    Params p(pars);double dt=period/substeps;
    Drive d[2];
    for(int j=0;j<2;j++){
        auto a=pars+6+5*j;
        d[j]={a[0],a[1],a[2],a[3],a[4]};
    }
    for(int j=0;j<count;j++){
        const double* init=initial+4*j;
        Vec x{0,0,0,0,init[0],init[1]},v{0,0,0,0,init[2],init[3]};
        double integral[2]={},lim[2]={45./gains[6],7.5/gains[7]};
        if(!equilibrium(x,payload,p))return 1;
        for(int i=0;i<n;i++){
            size_t t=size_t(j)*n+i;
            observe(x,v,out+8*t);
            if(i+1<n)for(int k=0;k<substeps;k++){
                double u[2];
                for(int l=0;l<2;l++){
                    double a=ref[2*t+l],b=ref[2*t+l+2],vel=(b-a)/period;
                    const double *g=gains+3*l;
                    double error=(1-g[0]*gains[8+l])*vel-v[4+l]+g[0]*(a+vel*k*dt-x[4+l]);
                    double request=g[1]*error+integral[l];
                    u[l]=std::clamp(request,-lim[l],lim[l]);
                    if(request==u[l]||request*error<0)integral[l]+=dt*g[2]*error;
                }
                if(!advance(x,v,u,dt,payload,p,d))return 2;
            }
        }
    }
    return 0;
}
