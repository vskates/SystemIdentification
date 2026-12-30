// Forward Euler for Zheng, Xie, Ren & Na (2017), thesis (4.66)-(4.72).
// Coupled forces share one parameter ellipsoid. One row of the acceleration
// innovation at a time avoids inverting a singular observation at sticking.
#include <cmath>
#include <vector>
extern "C" int update_observations(int n, int d, double dt, double gain, double threshold,
        const double* features,const double* G,const double* targets,
        double* w,double* P,double* counts){
    const int m=6*d;
    const double bound=threshold*threshold;
    if(gain<=0 || gain*bound>=1 || dt*gain>=1)return 1;
    std::vector<double> h(m),v(m);
    for(int i=0;i<n;++i){
        for(int r=0;r<6;r++){
            const double* row=G+6*(6*i+r);
            for(int j=0;j<6;++j)
                for(int l=0;l<d;l++)h[d*j+l]=row[j]*features[i*d+l];
            double error=targets[i*6+r];
            for(int k=0;k<m;k++)error-=h[k]*w[k];
            if(!std::isfinite(error))return 2;
            if(error*error<=bound)continue;
            double a=0;
            for(int k=0;k<m;k++){
                const double* pk=P+m*k;
                double sum=0;
                #pragma omp simd reduction(+:sum)
                for(int l=0;l<m;l++)sum+=pk[l]*h[l];
                v[k]=sum;
                a+=sum*h[k];
            }
            if(a<=bound)continue;
            const double mu=gain*bound/(1.+a);
            const double sw=dt*mu/bound*error;
            const double sp=dt*mu/((1.-mu)*bound+mu*a);
            for(int k=0;k<m;k++){
                w[k]+=sw*v[k];
                double* pk=P+m*k;
                const double mult=sp*v[k];
                #pragma omp simd
                for(int l=0;l<m;l++)pk[l]-=mult*v[l];
            }
            counts[r]+=1.;
        }
    }
    return 0;
}
