#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
static inline double clip(double x,const double *b){return x<b[0]?b[0]:(x>b[1]?b[1]:x);}
void run(mjModel *m, mjData *d, int n, const double *q, const double *v, const double *p,const double *kt, const double *fv, const double *fc, double k, double *out){
    double vm[6]; double h=m->opt.timestep;
    mj_resetData(m,d);
    memcpy(d->qpos,q,48); memcpy(out,q,48); memcpy(d->qvel,v,48); memcpy(vm,v,48);
    for(int j=6;j<6*n;j+=6){
        for(int i=0;i<6;i++){
            double tq=clip(q[j+i],m->jnt_range+2*i);
            double tv=clip(v[j+i],m->actuator_ctrlrange+12+2*i);
            double tau=kt[i]*(p[i]*(tq-out[j+i-6])+p[i+6]*(tv-vm[i]));
            double fr=fv[i]*d->qvel[i]+fc[i]*tanh(k*d->qvel[i]);
            d->qfrc_applied[i]=clip(tau,m->jnt_actfrcrange+2*i)-fr;
        }
        mj_step(m,d);
        for(int i=0;i<6;i++){
            out[j+i]=d->qpos[i]=clip(d->qpos[i],m->jnt_range+2*i);
            d->qvel[i]=clip(d->qvel[i],m->actuator_ctrlrange+12+2*i);
            vm[i]=(out[j+i]-out[j+i-6])/h;
        }
    }
}
