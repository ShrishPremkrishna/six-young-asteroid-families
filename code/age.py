"""Age by exact marginalisation over drift . usage: age.py toy | census | synth | ours8 | ours4 [drift scale]  -> data/age_SET.csv, dl/age_SET.pkl"""
import sys,os,math,pickle,time,numba as nb,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from lib import *
SIG=(.5,1.,2.,4.,8.); FS=(.05,.1,.2,.3); GAM=np.linspace(-1,1,81); VI=np.linalg.pinv(np.vander([-1.,0,1],3,increasing=True)); STEP=.004
def tracks(o,sg):
    """bin means (n,3,nb,5) -> t (Myr ago), A (2,3,n,nt): angle = A0+A1 gam+A2 gam^2, in a frame turning with the family"""
    nb=o.shape[2]; t=(np.arange(nb)+.5)*STEP; K=np.hanning(103)[1:-1]; K/=K.sum(); keep=(t>.2)&(t<nb*STEP-.2)&(np.arange(nb)%10==0); E=[]
    for z in(o[...,1]+1j*o[...,2],o[...,3]+1j*o[...,4]):
        fr=np.arange(-150,150,.1); P=np.abs((z[0,1]*np.hanning(nb))@np.exp(-1j*sg*np.outer(t*1e6,fr*AS)))
        for x in(4.26,28.25,0,-26.35): P[abs(fr-x)<1.5]=0
        f0=fr[P.argmax()]; y=z*np.exp(-1j*sg*f0*AS*t*1e6); y=np.stack([np.apply_along_axis(lambda v:np.convolve(v,K,'same'),-1,y[i]) for i in range(len(y))]); q=np.degrees(np.unwrap(np.angle(y),axis=-1))[...,keep]; q=q-360*np.round((q[...,:1]-q[:,[1],:1])/360); E.append(np.einsum('kf,bft->kbt',VI,q))
    return t[keep],np.array(E)
@nb.njit(cache=True,fastmath=True)
def _ev(P,sig,fs):
    """P (n,3,d): angles at drift -1,0,+1. Mean over the unknown common angles of prod[(1-f) p_i + f], p_i relative to uniform = two straight drift segments blurred by sig."""
    n,_,d=P.shape; m=int(np.ceil(360/(sig/1.5))); h=360/m; m1=m if d==2 else 1; nf=len(fs); W=np.zeros((nf,m,m1)); q2=1/(np.sqrt(2.)*sig); R=4.5*sig
    for i in range(n):
        lo0=np.floor((P[i,:,0].min()-R)/h); n0=min(int((P[i,:,0].max()+R)/h-lo0)+1,20*m); lo1=0.; n1=1
        if d==2: lo1=np.floor((P[i,:,1].min()-R)/h); n1=min(int((P[i,:,1].max()+R)/h-lo1)+1,20*m)
        B=np.zeros((min(n0,m),min(n1,m1)))   # density on the box, wrapped if longer than the circle
        for a in range(n0):
            x=(lo0+a+.5)*h
            for b in range(n1):
                y=(lo1+b+.5)*h; p=0.
                for g in range(2):
                    dx=P[i,g+1,0]-P[i,g,0]; dy=P[i,g+1,1]-P[i,g,1] if d==2 else 0.; ln=max(np.sqrt(dx*dx+dy*dy),1e-3); ux=dx/ln if ln>1e-3 else 1.; uy=dy/ln if ln>1e-3 else 0.; ex=x-P[i,g,0]; ey=y-P[i,g,1] if d==2 else 0.; u=ex*ux+ey*uy; v=ex*uy-ey*ux
                    if v*v>R*R or u<-R or u>ln+R: continue
                    z=.5*(math.erf(u*q2)-math.erf((u-ln)*q2))/ln*360
                    if d==2: z*=math.exp(-v*v*q2*q2)*360/(sig*np.sqrt(2*np.pi))
                    p+=.5*z
                if p>0: B[a%m,b%m1]+=p
        for a in range(B.shape[0]):
            A=int(lo0+a)%m
            for b in range(B.shape[1]):
                if B[a,b]>0:
                    C=int(lo1+b)%m1
                    for k in range(nf): W[k,A,C]+=np.log(((1-fs[k])*B[a,b]+fs[k])/fs[k])
    out=np.empty(nf)
    for k in range(nf):
        x=W[k].max(); s=0.
        for a in range(m):
            for b in range(m1): s+=np.exp(W[k,a,b]-x)
        out[k]=n*np.log(fs[k])+x+np.log(s/(m*m1))
    return out
def logpost(A,mode='both',scale=1.,sig=SIG):
    """log evidence relative to random angles, per epoch (nt, nsig, nf)"""
    k=[0,1] if mode=='both' else [0] if mode=='peri' else [1]; fs=np.array(FS); P=np.stack([A[k,0]-A[k,1]*scale+A[k,2]*scale**2,A[k,0],A[k,0]+A[k,1]*scale+A[k,2]*scale**2],2).transpose(1,2,0,3)   # (n,3,d,nt)
    return np.array([[_ev(np.ascontiguousarray(P[...,t]),s,fs) for s in sig] for t in range(P.shape[-1])])
def post(L): z=L.reshape(len(L),-1); x=z.max(); p=np.exp(z-x).sum(1); return p/p.sum(),x+np.log(np.exp(z-x).mean(1))
def quant(t,p): c=np.cumsum(p)-p/2; return [float(np.interp(q,c,t)) for q in(.05,.5,.95)]
def fitat(A,i,scale=1.):
    """at epoch index i: centre (a member) giving the smallest median misfit, each body free to use its drift: residuals (peri,node) and size"""
    g=GAM*scale; Y=A[:,0,:,i][...,None]+A[:,1,:,i][...,None]*g+A[:,2,:,i][...,None]*g**2; c0=A[:,0,:,i]; b=None
    for c in range(A.shape[2]):
        d=wrap(Y-c0[:,c][:,None,None]); r=np.hypot(d[0],d[1]); k=r.argmin(1); e=r.min(1); s=np.median(np.delete(e,c))
        if b is None or s<b[0]: b=(s,d[:,np.arange(len(k)),k].T,wrap(c0-c0[:,c][:,None]).T,g[k],c)
    return b
def analyse(job):
    f,o,sg,scale,name=job; t0=time.time(); t,A=tracks(o,sg); A=A[...,np.isfinite(A).all((0,1,2))] if 0 else A; ok=np.isfinite(A).all((0,1,3)); A=A[:,:,ok]; L=logpost(A,scale=scale); p,lb=post(L); lo,md,hi=quant(t,p); i=int(p.argmax()); r=dict(fam=f,n=A.shape[2],lo=lo,med=md,hi=hi,peak=t[i],lnB=float(lb.max()),given=bool((hi-lo<=md)&(hi<t[-1]-.2)))
    x={'t':t,'p':p,'lnB':lb}
    for m in('peri','node'): q,l=post(logpost(A,m,scale)); r.update({m+k:v for k,v in zip(('_lo','_med','_hi'),quant(t,q))}); x[m]=q
    s,d,d0,g,c=fitat(A,i,scale); r['misfit']=s; j=L[i].max(1).argmax(); r['sigma']=SIG[j]; x.update(res=d,res0=d0,gam=g,centre=c,names=[n for n,k in zip(name,ok) if k]); return r,x
def toy():
    rng=np.random.default_rng(1); J=[]; tt=(np.arange(1500)+.5)*STEP
    for f in range(8):
        n=12; T=rng.uniform(.5,4); q=np.zeros((n,3,1500,5),np.float32); u=rng.uniform(-1,1,n); st=rng.random(n)<.15
        rate=[45*3600/3600+rng.normal(0,25,n)*3.6e-3,-50+rng.normal(0,30,n)*3.6e-3]; c=rng.uniform(0,360,2); dr=rng.uniform(1,4,n)
        for j,(R,s) in enumerate(zip(rate,(1,-2.4))):
            at=lambda g,tm:-R/3.6e-3*tm+s*dr*g*tm**2   # deg, t Myr ago
            ph=c[j]+rng.normal(0,1,n)-at(u,T); ph[st]=rng.uniform(0,360,st.sum())
            for k,g in enumerate((-1,0,1)): w=np.radians(ph[:,None]+at(np.full((n,1),g),tt[None]) if 0 else ph[:,None]-R[:,None]/3.6e-3*tt+s*dr[:,None]*g*tt**2); q[:,k,:,1+2*j]=.1*np.cos(w)+.03*np.cos(28.245*AS*tt*1e6); q[:,k,:,2+2*j]=.1*np.sin(w)+.03*np.sin(28.245*AS*tt*1e6)
        J.append((f'toy T={T:.2f} strangers {st.sum()}',q,-1,1.,[str(i) for i in range(n)]))
    return J
if __name__=='__main__':
    S=sys.argv[1]; scale=float(sys.argv[2]) if len(sys.argv)>2 else 1.; tag=S+('' if scale==1 else f'_x{scale:g}'); t0=time.time()
    if S=='toy': J=toy()
    else: Z=np.load(DL+f'tracks/{S}.npz'); q=pd.read_csv(DL+f'tracks/{S}.csv',dtype={'fam':str}); J=[(f,Z['o'][(q.fam==f).values],1 if S=='synth' else -1,scale,list(q.name[q.fam==f])) for f in q.fam.unique()]
    with ProcessPoolExecutor(min(CORES,len(J))) as ex: R=list(ex.map(analyse,J))
    D=pd.DataFrame([r[0] for r in R]); print(D.round(2).to_string(index=False)); print(round(time.time()-t0),'s')
    if S=='synth':
        D['true']=D.fam.map(q.assign(age=q.age.astype(float)).groupby('fam').age.first()); D['in']=(D.lo<=D.true)&(D.hi>=D.true); D['r']=D.med/D.true
    if S!='toy': D.to_csv(DATA+f'age_{tag}.csv',index=False,float_format='%.4g'); pickle.dump({r[0]['fam']:r[1] for r in R},open(DL+f'age_{tag}.pkl','wb'))
