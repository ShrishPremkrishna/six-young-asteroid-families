"""Shared code: paths, catalogues, the metric, the Wisdom-Holman integrator and the secular fit."""
import os,sys,platform,ctypes,subprocess,multiprocessing,numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); DATA=ROOT+'/data/'; DL=os.environ.get('FAM_DL',ROOT+'/dl')+'/'; FIG=ROOT+'/figures/'
os.makedirs(DL,exist_ok=True); multiprocessing.set_start_method('fork',force=True)   # workers inherit the loaded catalogue, on macOS too
CORES=int(os.environ.get('FAM_CORES') or os.cpu_count())   # FAM_CORES=4 leaves the rest of the machine free
GS=2.9591220828559115e-4; YR=365.25; AS=np.pi/180/3600; G5,G6,S6=4.257,28.245,-26.345   # arcsec/yr
wrap=lambda z:(z+180)%360-180
# ---- integrator -------------------------------------------------------------------------------------------------
_D=ctypes.c_double; _pD=ctypes.POINTER(_D); _p=lambda a: a.ctypes.data_as(_pD) if a is not None else None
def build(so,c,omp=False):
    """compile code/c for this machine. Apple's compiler needs Homebrew's libomp for the threads (brew install libomp)"""
    m=sys.platform=='darwin'; b='/opt/homebrew/opt/libomp' if os.path.exists('/opt/homebrew/opt/libomp') else '/usr/local/opt/libomp'
    o=[] if not omp else ['-Xpreprocessor','-fopenmp',f'-I{b}/include',f'-L{b}/lib','-lomp'] if m else ['-fopenmp','-mprefer-vector-width=512'] if platform.machine()=='x86_64' else ['-fopenmp']
    t=f'{so}.{os.getpid()}'; subprocess.run([os.environ.get('CC','gcc'),'-O3','-march=native','-ffast-math','-shared','-fPIC','-o',t,HERE+'/'+c,*o,'-lm'],check=True); os.replace(t,so)
def _lib():
    so=DL+'wh_v2.so'
    if not os.path.exists(so): build(so,'wh.c',True)
    L=ctypes.CDLL(so); i=ctypes.c_int; L.run.argtypes=[i,_pD,_pD,i,_pD,_pD,_D,_D,ctypes.c_long,i,i,i,_pD,_pD,_pD]; return L
_L=None
def planets(): z=np.load(DATA+'planets.npz'); return z['mu'],z['state']
def integrate(x,dt_yr,nbin,nsub,nskip,inner=False,dadt=None,hann=True,pstate=None,states=False):
    """Heliocentric ecliptic states x (n,6) in au, au/d. dadt in au/yr (true sense of time whatever the sign of dt). Returns (n,nbin,5): bin means of a, e cos varpi, e sin varpi, sin i cos node, sin i sin node; with states=True also asteroid (n,nbin,6) and planet (nbin,npl,6) states at the bin ends. pstate = planet states to start from."""
    global _L; _L=_L or _lib(); mu,st=planets(); s=slice(0 if inner else 4,8); m=np.ascontiguousarray(mu[s]); X=np.ascontiguousarray(st[s] if pstate is None else pstate,float); ms=1. if inner else 1+mu[:4].sum()
    x=np.ascontiguousarray(x,float); n=len(x); out=np.empty((n,nbin,5)); ya=None if dadt is None else np.ascontiguousarray(np.broadcast_to(np.asarray(dadt,float),n)/YR); so,po=(np.empty((n,nbin,6)),np.empty((nbin,len(m),6))) if states else (None,None)
    _L.run(n,_p(x),_p(ya),len(m),_p(m),_p(X),ms,dt_yr*YR,nbin,nsub,nskip,int(hann),_p(out),_p(po),_p(so)); return (out,so,po) if states else out
def el2x(a,e,i,node,peri,M,mu=GS):
    a,e,i,node,peri,M=[np.asarray(v,float) for v in(a,e,i,node,peri,M)]; i,node,peri,M=map(np.radians,(i,node,peri,M)); E=M+e*np.sin(M)
    for _ in range(12): E=E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    b=np.sqrt(1-e*e); X=a*(np.cos(E)-e); Y=a*b*np.sin(E); n=np.sqrt(mu/a**3); r=1-e*np.cos(E); U=-a*n*np.sin(E)/r; V=a*b*n*np.cos(E)/r
    co,so,cw,sw,ci,si=np.cos(node),np.sin(node),np.cos(peri),np.sin(peri),np.cos(i),np.sin(i)
    Px,Py,Pz=co*cw-so*sw*ci,so*cw+co*sw*ci,sw*si; Qx,Qy,Qz=-co*sw-so*cw*ci,-so*sw+co*cw*ci,cw*si
    return np.stack([Px*X+Qx*Y,Py*X+Qy*Y,Pz*X+Qz*Y,Px*U+Qx*V,Py*U+Qy*V,Pz*U+Qz*V],-1)
# ---- secular fit ------------------------------------------------------------------------------------------------
def fit(z,t,forced,g0):
    """proper amp*exp(i(g t+phase)) + forced lines, Hann weighted, Gauss-Newton on g. returns amp, phase(deg), g("/yr), rms, last step"""
    n=len(z); g=g0.copy(); w=np.hanning(len(t)+2)[1:-1]; F=np.exp(1j*np.outer(t,forced*AS)); s=np.array([1,1e-5]+[1]*F.shape[1])
    for it in range(12):
        E=np.exp(1j*g[:,None]*AS*t); B0=np.concatenate([E[...,None],(1j*t*E)[...,None],np.repeat(F[None],n,0)],-1); B=B0*np.sqrt(w)[None,:,None]*s
        H=np.einsum('nti,ntj->nij',B.conj(),B)+np.eye(B.shape[2])*1e-9*len(t); y=np.einsum('nti,nt->ni',B.conj(),z*np.sqrt(w)); c=np.linalg.solve(H,y[...,None])[...,0]*s
        dg=np.real(c[:,1]/c[:,0])/AS; g+=np.clip(dg,-3,3)
        if np.quantile(np.abs(dg),.99)<1e-6: break
    r=z-np.einsum('nti,ni->nt',B0,c); return np.abs(c[:,0]),np.degrees(np.angle(c[:,0]))%360,g,np.sqrt((np.abs(r)**2*w).sum(1)/w.sum()),np.abs(dg)
def peak(z,t,lo,hi,forced=()):
    """strongest line between lo and hi "/yr, as a first guess. Records longer than 2 Myr have sharper lines: finer steps, forced lines skipped"""
    span=abs(t[-1]-t[0]); w=np.hanning(len(t)+2)[1:-1]; long=span>2e6; f=np.arange(lo,hi,1. if not long else .25*1.296e6/span); A=np.abs((z*w)@np.exp(-1j*np.outer(t,f*AS)))
    if long:
        for x in forced: A[:,abs(f-x)<2.2*1.296e6/span]=0
    return f[A.argmax(1)]
COL=['a','e','peri','g','s_i','node','s','step']
def drift_max(H,a,pv=.25): """largest plausible |da/dt|, au/yr: Bennu scaled by size and flux"""; return 1.9e-9*(.5/(1329/np.sqrt(pv)*10**(-np.asarray(H)/5)))*(1.126/np.asarray(a))**2
def secular(q,t):
    """bin means (n,nt,5) at times t (yr) -> own proper elements, columns COL"""
    ok=np.isfinite(q).all((1,2)); q=np.where(ok[:,None,None],q,0); z=q[...,1]+1j*q[...,2]; y=q[...,3]+1j*q[...,4]; E=fit(z,t,np.array([G5,G6]),peak(z-z.mean(1,keepdims=True),t,8,200,(G5,G6))); I=fit(y,t,np.array([0.,S6]),peak(y-y.mean(1,keepdims=True),t,-200,-6,(S6,))); Q=np.c_[q[...,0].mean(1),E[0],E[1],E[2],I[0],I[1],I[2],np.maximum(E[4],I[4])]; Q[~ok]=np.nan; return Q
def proper(x,nb=300,sign=-1,pstate=None):
    """own proper elements from nb x 4,000 yr back (1.2 Myr), 4 giant planets: columns COL (angles deg at the starting epoch, rates "/yr)"""
    r=integrate(x,sign*.2,nb,20,1000,pstate=pstate); t=sign*(np.arange(nb)+.5)*4000.; ok=np.isfinite(r).all((1,2)); r[~ok]=0; Q=[]
    for b in range(0,len(r),256):
        q=r[b:b+256]; z=q[...,1]+1j*q[...,2]; y=q[...,3]+1j*q[...,4]; E=fit(z,t,np.array([G5,G6]),peak(z-z.mean(1,keepdims=True),t,8,200,(G5,G6))); I=fit(y,t,np.array([0.,S6]),peak(y-y.mean(1,keepdims=True),t,-200,-6,(S6,))); Q.append(np.c_[q[...,0].mean(1),E[0],E[1],E[2],I[0],I[1],I[2],np.maximum(E[4],I[4])])
    Q=np.concatenate(Q); Q[~ok]=np.nan; return Q
# ---- catalogue --------------------------------------------------------------------------------------------------
B62='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
def unpack(p):
    """Minor Planet Center packed designation -> '1270', '2012PM61', '9094P-L'"""
    if len(p)<=5:
        if p[0]=='~': n=0; 
        else: return str(B62.index(p[0])*10000+int(p[1:]))
        for c in p[1:]: n=n*62+B62.index(c)
        return str(n+620000)
    if p[:3] in('PLS','T1S','T2S','T3S'): return p[3:]+{'PLS':'P-L','T1S':'T-1','T2S':'T-2','T3S':'T-3'}[p[:3]]
    n=B62.index(p[4])*10+int(p[5]); return f"{B62.index(p[0])}{p[1:3]}{p[3]}{p[6]}{n if n else ''}"
def catalogue():
    """Nesvorny et al. (2024) proper elements with angles: nm, a, e, s_i, errors, g, s ("/yr), peri, node (deg), H, nopp; 2.0-3.6 au"""
    f=DL+'catalogue.parquet'
    if not os.path.exists(f):
        P=pd.read_csv(DL+'proper_catalog24.dat_wangles',sep=r'\s+',header=None,names='row a sa e se s_i ss g s peri node H nopp pk'.split(),dtype={'pk':str}); P['nm']=P.pk.map(unpack); P=P[(P.a>2.)&(P.a<3.6)].reset_index(drop=True); P.to_parquet(f+f'.{os.getpid()}'); os.replace(f+f'.{os.getpid()}',f)
    return pd.read_parquet(f)
def families():
    """the 335-family census (Nesvorny 2026): main body -> (name, age, error) in Myr where an age is given"""
    A={}
    for L in open(DL+'list_of_families.txt',encoding='latin1'):
        t=L.split()
        try: a,e=float(t[10]),float(t[11])
        except Exception: continue
        if a>0: A[t[1] if t[1] not in('-1','0') else t[2]]=(t[2],a,e)
    return A
# ---- metric -----------------------------------------------------------------------------------------------------
def coords(a,e,s_i):
    """m/s metric of Zappala et al. (1990)"""
    a=np.asarray(a); v=3e4/np.sqrt(a); return np.c_[-2*3e4*1.25**.5/np.sqrt(a),v*2**.5*np.asarray(e),v*2**.5*np.asarray(s_i)]
