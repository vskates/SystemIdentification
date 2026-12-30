/* Batched CPU interface to the two RV-2SQ equations exported by BIRDy. */
#include "../models/rv2sq/rv2_eval.c"
void batch(int op, int n, const double *x,const double *u,const double *p,
           const double *adj,double *out) {
    for (int i=0;i<n;++i) {
        const double *args[]={x+12*i,u+6*i,p,adj ? adj+6*i : 0};
        double *res[]={out+(op==1?70:6)*i};
        if(op==1) backward_vjp(args,res,0,0,0);
        else if(op==2) mass_mul(args,res,0,0,0);
        else accel(args,res,0,0,0);
    }
}
