"""Initial estimates from training holds, elastic equilibrium and sliding motion."""
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from adapters.merit import Problem
from adapters.merit_load import poles, static

def ring(z,dt):
    t=np.arange(len(z))*dt
    def residual(x):
        d,f=x
        B=np.c_[np.ones(len(t)),np.exp(-d*t)[:,None]*np.column_stack(
            [np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)])]
        return B@np.linalg.lstsq(B,z,rcond=None)[0]-z
    fits=[least_squares(residual,[.3,f],bounds=([0,1.2],[8,3.8]))
          for f in [1.65,2.1,2.45,2.9,3.45]]
    best=min(fits,key=lambda x:x.cost)
    return 1-np.var(best.fun)/np.var(z),*best.x

def holds(data,P):
    # q_ref is used solely to select steady commands for the decay diagnostic.
    with np.load(data,allow_pickle=False) as d:
        qref=d['q_ref'][np.isin(d['rep_id'],P.ids),:,1:]
    y=P.y.reshape(-1,P.n,8)
    still=(np.max(abs(np.gradient(qref,P.dt,axis=1)),axis=2)<.0001)&(np.max(abs(y[:,:,2:4]),axis=2)<.03)
    obs=[]
    for j,w in enumerate(still):
        for a,b in np.flatnonzero(np.diff(np.r_[False,w,False])).reshape(-1,2):
            if b-a<100:continue
            n=min(b,a+250); z=y[j,a:n,4]
            if np.std(z)<8:continue
            r,d,f=ring(z,P.dt)
            if r>=.85 and d>0:
                obs.append(dict(id=P.ids[j],first=int(a),length=int(n-a),r2=r,
                                decay=d,freq=f,q=y[j,a:n,:2].mean(0).tolist()))
    return obs

def fit_modes(rows,load):
    obs=np.array([[r['decay'],r['freq']] for r in rows])
    def residual(p):
        pred=np.stack([poles(r['q'],p,load) for r in rows])
        return np.log(pred/obs).T.ravel()
    fit=least_squares(residual,[15.,10.],bounds=([5.,.01],[50.,256.]),loss='soft_l1',f_scale=.1)
    if not fit.success:raise RuntimeError('Ring-down fit failed')
    return fit.x

def moving(P,slope,j,width):
    # Fit the current balance with the proximal strain as a proxy for the load.
    # Filtering is done within each training record. No smoothing at prediction time.
    smooth=lambda a:gaussian_filter1d(a,3.,axis=1)
    y=P.y.reshape(-1,P.n,8)
    v=smooth(y[:,:,2+j]); a=np.gradient(v,P.dt,axis=1)
    u=smooth(P.torque.reshape(-1,P.n,2)[:,:,j])
    L=smooth(y[:,:,4+2*j])*slope
    m=minimum_filter1d(abs(v),11,axis=1)>.08
    V=v[m]; T=u[m]; sign=np.sign(V)
    X=np.c_[L[m],a[m],V,V>0,-1.*(V<0),abs(L[m])*sign,sign*np.exp(-(V/width)**2)]
    fit=lsq_linear(X,T,bounds=(np.zeros(7),[4,1,2,4,4,2,2]))
    if not fit.success:raise RuntimeError('Drive calibration failed')
    c,J,b,pos,neg,alpha,extra=fit.x
    if not (0<=alpha<c and J>0): raise ValueError('Unphysical transmission')
    return dict(n=int(m.sum()),width=width,c=c,J=J,b=b,pos=pos,neg=neg,alpha=alpha,
                extra=extra,rmse=float(np.mean(fit.fun**2)**.5))

def calibrate(data,widths):
    P=Problem(data,'train')
    if P.dt!=.01 or P.payload!=.2 or P.n!=8000:raise ValueError('Expected TUD01 200g, 100 Hz')
    obs=holds(data,P)
    if len(obs)<5:raise ValueError('Too few decay segments')
    e=fit_modes(obs,P.payload)
    g,s=static(P.y[:,:,:2],e,P.payload)
    # Use one-second means to attenuate oscillations. Least squares through zero.
    x=s.mean(1);y=P.y[:,:,4:].mean(1);l=y[:,::2]
    gain=(x*y).sum(0)/(x*x).sum(0)
    slope=(g.mean(1)*l).sum(0)/(l*l).sum(0)
    cal=dict(EI_kd=e.tolist(),gain_per_EI=(gain/e[0]).tolist(),slope_Nm_per_microstrain=slope.tolist(),
             holds=obs,profiles=[])
    d3=moving(P,slope[1],1,.1)
    for width in widths:
        d2=moving(P,slope[0],0,width)
        x=[*e,d2['pos'],d2['neg'],d3['pos'],d3['neg']]
        for z in [d2,d3]:x.extend([z[k] for k in ('J','b','alpha','extra','width')])
        cal['profiles'].append(dict(width=width,p=x+[d2['c'],d3['c']],drives=[d2,d3]))
    return cal
