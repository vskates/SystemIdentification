// Companion to the unmodified benchmark. Joint torque from current is the only
// forcing. Parameters: EI, kd, four dry torques, then (J,b,alpha,delta,v_s) per drive.
// alpha multiplies the absolute link reaction, not the total motor torque.
#include "beam.cpp"
namespace {
struct Drive {double inertia, viscous, alpha, extra, width;};
struct Row { double a,b,c; };
inline bool advance(Vec& x,Vec& v,const double* u,double dt,double payload,
                    const Params& p,const Drive *d){
    Mat A{};Vec b{},mid{},y{};
    for(int i=0;i<N;i++)mid[i]=x[i]+.5*dt*v[i];
    physics(mid,v,payload,A,b);
    for(int i=0;i<2;i++){
        A[4+i][4+i]+=d[i].inertia-Jr[i];
        b[4+i]+=u[i];
    }
    for(int i=0;i<N;i++){
        b[i]*=dt;
        for(int j=0;j<N;j++)b[i]+=A[i][j]*v[j];
        if(i<4)for(int j=i/2*2;j<i/2*2+2;j++){
            const double a=dt*(.5*p.D[i][j]+.25*dt*p.K[i][j]);
            b[i]-=dt*p.K[i][j]*x[j]+a*v[j]; A[i][j]+=a;
        }
    }
    for(int j=0;j<4;j++){
        const double inv=1/A[j][j];
        for(int i=j+1;i<N;i++){
            double z=A[i][j]*inv;
            b[i]-=z*b[j];for(int k=j+1;k<N;k++)A[i][k]-=z*A[j][k];
        }
    }
    // For fixed signs of v_next and link impulse L, solve
    // J v_next + L + dt*b v_next + sign(v_next)*(dt*Fc + alpha*|L|) = J v + dt*u.
    // L is affine after elimination of the four bending coordinates.
    double base[2],r[2],in[2],cp[2],cm[2],c=A[4][5];
    Row rows[2][5];int which[2][5];
    for(int j=0;j<2;j++){
        const auto &m=d[j];
        base[j]=A[4+j][4+j]-m.inertia; in[j]=m.inertia*v[4+j]+dt*u[j];
        r[j]=in[j]-b[4+j];
        double w=v[4+j]/m.width,extra=m.extra*std::exp(-w*w);
        cp[j]=dt*(p.cp[j]+extra);cm[j]=dt*(p.cm[j]+extra);
        const int direction=(v[4+j]>=0?1:-1),side=(r[j]>=0?1:-1);
        rows[j][0]={1,0,0};which[j][0]=0;
        for(int k=1;k<=4;k++){
            const int s=k<=2?direction:-direction, h=k%2?side:-side;
            double mult=1+s*h*m.alpha;
            rows[j][k]={m.inertia+dt*m.viscous+mult*base[j],mult*c,
                          in[j]-mult*r[j]-(s>0?cp[j]:-cm[j])};
            which[j][k]=s;
        }
    }
    int order[2][5];
    for(int j=0;j<2;j++){
        const int stop=std::abs(v[4+j])<1e-8?0:2;
        for(int k=0;k<5;k++)order[j][k]=k==stop?0:(k<stop?k+1:k);
    }
    bool ok=false;
    for(int t:order[0]){
        const Row &a=rows[0][t];
        for(int k:order[1]){
            const Row &z=rows[1][k];
            const double det=a.a*z.a-a.b*z.b;
            y[4]=(a.c*z.a-a.b*z.c)/det; y[5]=(a.a*z.c-a.c*z.b)/det;
            const int index[]={t,k};ok=true;
            for(int j=0;j<2;j++){
                double v1=y[4+j],link=r[j]+base[j]*v1+c*y[5-j];
                double f=in[j]-(d[j].inertia+dt*d[j].viscous)*v1-link;
                const int dir=which[j][index[j]];
                const double margin=d[j].alpha*abs(link);
                if(dir ? (dir*v1<0 || abs(f-(dir>0?cp[j]+margin:-cm[j]-margin))>1.e-10)
                       : (f < -cm[j]-margin-1e-12 || f > cp[j]+margin+1e-12)){ok=false;break;}
            }
            if(ok)break;
        }
        if(ok)break;
    }
    if(!ok)return false;
    for(int i=3;i>=0;i--){
        double z=b[i];for(int k=i+1;k<N;k++)z-=A[i][k]*y[k];
        y[i]=z/A[i][i];
    }
    for(int i=0;i<N;i++){
        x[i]+=.5*dt*(v[i]+y[i]);v[i]=y[i];
        if(!std::isfinite(x[i])||abs(x[i])>100||abs(y[i])>2000)return false;
    }
    return true;
}
}
extern "C" int loaded(int count,int n,int substeps,double period,double payload,const double* pars,
                     const double* initial,const double* torque,double* out){
    Params p(pars);double dt=period/substeps;
    Drive d[2];
    for(int j=0;j<2;j++){
        auto a=pars+6+5*j;
        d[j]={a[0],a[1],a[2],a[3],a[4]};
        if(!(a[0]>0 && a[1]>=0 && a[2]>=0 && a[2]<1 && a[3]>=0 && a[4]>0))return 3;
    }
    for(int j=0;j<count;j++){
        const double* init=initial+12*j;
        Vec x{0,0,0,0,init[0],init[1]}, v{0,0,0,0,init[2],init[3]};
        if(!equilibrium(x,payload,p))return 1;
        for(int k=0;k<4;k++){x[k]+=init[4+k];v[k]=init[8+k];}
        for(int i=0;i<n;i++){
            size_t t=size_t(j)*n+i;
            observe(x,v,out+8*t);
            if(i+1<n)for(int k=0;k<substeps;k++)
                if(!advance(x,v,torque+2*t,dt,payload,p,d))return 2;
        }
    }
    return 0;
}
extern "C" int static_link(int count,double load,const double* q,const double* pars,
                            double* gravity,double* strain){
    Params p(pars);
    for(int k=0;k<count;k++){
        Vec x{0,0,0,0,q[2*k],q[2*k+1]},v{},r{};Mat M{};double z[8];
        if(!equilibrium(x,load,p))return 1;
        physics(x,v,load,M,r);observe(x,v,z);
        for(int i=0;i<2;i++)gravity[2*k+i]=-r[i+4];
        for(int i=0;i<4;i++)strain[4*k+i]=z[i+4];
    }
    return 0;
}
extern "C" int elast(double load,const double* q,const double* pars,double* mass,double* stiff,double* damp){
    Params p(pars);Vec x{0,0,0,0,q[0],q[1]},v{},r{};Mat M{};
    if(!equilibrium(x,load,p))return 1;
    physics(x,v,load,M,r);
    constexpr double h=1e-6;
    for(int j=0;j<4;j++){
        Vec a{},b{};Mat A{},B{};
        x[j]+=h;physics(x,v,load,A,a);
        x[j]-=2*h;physics(x,v,load,B,b);x[j]+=h;
        for(int i=0;i<4;i++){
            mass[i*4+j]=M[i][j];stiff[i*4+j]=p.K[i][j]-(a[i]-b[i])/(2*h);
            damp[i*4+j]=p.D[i][j];
        }
    }
    return 0;
}
