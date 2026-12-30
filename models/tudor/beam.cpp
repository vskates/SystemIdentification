// Planar flexible-link model for MERIt. All coordinates in SI; strains exported in microstrain.
// In the linear solve use elastic coordinates first, then q2,q3 to eliminate friction last.
#include <cmath>
#include <algorithm>
#include <cstddef>
using std::abs;
namespace {
constexpr int N=6;
using Vec=double[N];
using Mat=double[N][N];
constexpr double L[2]={.430,.410}, mu=7800*.015*.004, g=9.81;
constexpr double sensor[2][2]={{.046,.260},{.045,.235}};
constexpr double Jr[2]={9.41e-6*230*230,.82e-6*246*246};
constexpr double Bp[2]={1.86e-5*230*230,.26e-5*246*246};
constexpr double Bm[2]={1.86e-5*230*230,.23e-5*246*246};
struct Point {
    double x,y;
    Point operator+(Point b)const{return {x+b.x,y+b.y};}
    Point operator*(double k)const{return {x*k,y*k};}
    double dot(Point b)const{return x*b.x+y*b.y;}
    Point perp()const{return {-y,x};}
};
struct Frame {Point j[N],bias;};
// A point on a clamped-root cubic Hermite element: R(angle) [x, w(x)].
template<int link> inline Frame point(double r,const Vec& x,const Vec& v,Point e,const Frame& base){
    constexpr int k=2*link;
    const double a=r*r*(3-2*r), b=L[link]*r*r*(r-1), dx=r*L[link];
    const double w=a*x[k]+b*x[k+1], dw=a*v[k]+b*v[k+1];
    const double omega=link==0?v[4]:v[4]+v[5]+v[1];
    Point n=e.perp(), pos=e*dx+n*w;
    Frame f=base;
    f.j[4]=f.j[4]+pos.perp();
    if(link==1){ f.j[5]=pos.perp(); f.j[1]=pos.perp(); }
    f.j[k]=n*a; f.j[k+1]=n*b;
    f.bias=f.bias+pos*(-omega*omega)+e*(-2*omega*dw);
    return f;
}
inline void lump(double mass,const Frame& f,Mat& M,Vec& rhs){
    const Point a={-f.bias.x,-g-f.bias.y};
    for(int i=0;i<N;i++){
        const Point j=f.j[i]*mass;
        rhs[i]+=j.dot(a);
        for(int k=0;k<=i;k++) M[i][k]+=j.dot(f.j[k]);
    }
}
template<int link> inline Frame beam(const Vec& x,const Vec& v,const Frame& root,
                                    Mat& M,Vec& rhs,double tip){
    const double ang=link==0?x[4]:x[4]+x[5]+x[1];
    const Point e={std::cos(ang),std::sin(ang)};
    // Four Gauss points integrate products of cubic shape functions exactly.
    constexpr double r[]={.0694318442029737,.330009478207572,.669990521792428,.930568155797026};
    constexpr double wt[]={.173927422568727,.326072577431273,.326072577431273,.173927422568727};
    for(int a=0;a<4;a++) lump(mu*L[link]*wt[a],point<link>(r[a],x,v,e,root),M,rhs);
    Frame end=point<link>(1,x,v,e,root);
    lump(tip,end,M,rhs);
    return end;
}
inline void physics(const Vec& x,const Vec& v,double payload,Mat& M,Vec& rhs){
    Frame end=beam<0>(x,v,Frame{},M,rhs,.5885);
    beam<1>(x,v,end,M,rhs,payload);
    M[4][4]+=Jr[0]; M[5][5]+=Jr[1];
    for(int i=0;i<N;i++)for(int k=0;k<i;k++)M[k][i]=M[i][k];
}
struct Params {
    Mat K{},D{}; double cp[2],cm[2];
    explicit Params(const double *p){
        for(int l=0;l<2;l++){
            double h=L[l];int i=2*l;
            K[i][i]=12*p[0]/(h*h*h);
            K[i][i+1]=K[i+1][i]=-6*p[0]/(h*h);
            K[i+1][i+1]=4*p[0]/h;
            // D = kd integral N' N dx (outer product of Hermite shape functions).
            D[i][i]=p[1]*h*156/420;
            D[i][i+1]=D[i+1][i]=-p[1]*h*h*22/420;
            D[i+1][i+1]=p[1]*h*h*h*4/420;
            cp[l]=p[2+i];cm[l]=p[3+i];
        }
    }
};
inline bool equilibrium(Vec& x,double payload,const Params& p){
    Vec rest{};
    for(int iter=0;iter<30;iter++){
        Vec f{};Mat M{};physics(x,rest,payload,M,f);
        double err=0;
        for(int l=0;l<2;l++){
            int i=2*l;double a=p.K[i][i],b=p.K[i][i+1],c=p.K[i+1][i+1],det=a*c-b*b;
            double w=(c*f[i]-b*f[i+1])/det, ang=(a*f[i+1]-b*f[i])/det;
            err+=abs(w-x[i])+abs(ang-x[i+1]); x[i]=w;x[i+1]=ang;
        }
        if(err<1e-11)return true;
    }
    return false;
}
// Implicit endpoint Coulomb friction. At rest its reaction belongs to [-cm,cp].
// Enumerate sliding +/-, or sticking, for the two Schur complement coordinates.
inline bool friction(Mat& A,Vec& b,double dt,const Params& p,Vec& y){
    const double r=b[4],s=b[5],c=A[4][5];
    for(int first : {1,-1,0})for(int second : {1,-1,0}){
        const double a=A[4][4]+dt*(first>0?Bp[0]:Bm[0]);
        const double d=A[5][5]+dt*(second>0?Bp[1]:Bm[1]);
        const double u=r-dt*(first>0?p.cp[0]:-p.cm[0]);
        const double w=s-dt*(second>0?p.cp[1]:-p.cm[1]);
        const double v0=first?(second?(u*d-w*c)/(a*d-c*c):u/a):0;
        const double v1=second?(first?(w*a-u*c)/(a*d-c*c):w/d):0;
        if(first?v0*first<0:(r-c*v1 < -dt*p.cm[0]-1e-13 || r-c*v1 > dt*p.cp[0]+1e-13))continue;
        if(second?v1*second<0:(s-c*v0 < -dt*p.cm[1]-1e-13 || s-c*v0 > dt*p.cp[1]+1e-13))continue;
        y[4]=v0;y[5]=v1;return true;
    }
    return false;
}
// Midpoint for the stiff elastic terms. Evaluate geometry and velocity bias
// at a predicted midpoint. Implicit friction avoids sign chatter at zero speed.
inline bool step(Vec& x,Vec& v,const double* u,double dt,double payload,const Params& p){
    Mat A{};Vec b{},mid{},y{};
    for(int i=0;i<N;i++)mid[i]=x[i]+.5*dt*v[i];
    physics(mid,v,payload,A,b); b[4]+=u[0]; b[5]+=u[1];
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
    if(!friction(A,b,dt,p,y))return false;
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
inline void observe(const Vec& x,const Vec& v,double* out){
    for(int l=0;l<2;l++){
        out[l]=x[4+l];out[l+2]=v[4+l];
        for(int j=0;j<2;j++){
            double h=L[l],r=sensor[l][j]/h;
            // Gauge is on tensile face for a horizontal link under gravity.
            out[4+l*2+j]=-2000*((6-12*r)/(h*h)*x[2*l]+(6*r-2)/h*x[2*l+1]);
        }
    }
}
}
extern "C" int rollout(int count,int n,int substeps,double period,double payload,const double* pars,
                       const double* initial,const double* torque,double* out){
    Params p(pars);double dt=period/substeps;
    for(int j=0;j<count;j++){
        const double* init=initial+4*j;
        Vec x{0,0,0,0,init[0],init[1]}, v{0,0,0,0,init[2],init[3]};
        if(!equilibrium(x,payload,p))return 1;
        for(int i=0;i<n;i++){
            size_t t=size_t(j)*n+i;
            observe(x,v,out+8*t);
            if(i+1<n)for(int k=0;k<substeps;k++)
                if(!step(x,v,torque+2*t,dt,payload,p))return 2;
        }
    }
    return 0;
}
