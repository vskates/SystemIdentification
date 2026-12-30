// Same elements/constants as the nonlinear rollout. Frozen at eta=0, joints clamped.
#include "beam.cpp"

extern "C" void elastic_matrices(int count, double payload, const double* pars,
                                 const double* q, double* mass, double* stiffness){
    Params p(pars);
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)stiffness[4*i+j]=p.K[i][j];
    for(int a=0;a<count;a++){
        Vec x{0,0,0,0,q[2*a],q[2*a+1]}, v{}, rhs{};
        Mat M{};
        physics(x,v,payload,M,rhs);
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)mass[a*16+i*4+j]=M[i][j];
    }
}
