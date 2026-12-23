"""Synthetic families, integrated (section 3.2 of the paper). The parents and first states are in data/synthetic_start.npz.
Mirror trick: the parent breaks up at today's planet positions, the pieces are integrated BACKWARD for the age T with their drift, and that moment is the family's "present"; 1.2 Myr more give its elements. Angles are then reflected, so the family's past lies on the same side as in the real catalogue.
-> data/synthetic_elements.npz. About 2 hours on 8 cores; resumable in dl/synth/."""
import os,glob,time,numpy as np
from lib import *
STEP=.004; F=DL+'synth/'
def make(d,P,nf=1400,seed=77):
    """how the starting states were drawn (d: MPC orbits with nm, P: catalogue); kept for the record"""
    rng=np.random.default_rng(seed); q=P[~P.nm.duplicated()].set_index('nm').loc[d.nm]; z=((q.a>2.5)&(q.a<2.7)&(q.s_i<np.sin(np.radians(10)))).values; out=[]
    for f in range(nf):
        zone=f%2==0; r=d.iloc[rng.choice(np.where(z==zone)[0])]; age=round(10**rng.uniform(-1,1)/STEP)*STEP; n=int(round(10**rng.uniform(np.log10(4.5),np.log10(40.5)))); n=min(max(n,5),40); sv=10**rng.uniform(0,np.log10(15)); x=el2x([r.a],r.e,r.i,r.node,r.peri,r.M)[0]
        v=rng.normal(0,sv,(n,3))/1731456.84; H=16+np.log10(1+rng.random(n)*(10**.9-1))/.3; y=drift_max(H,r.a)*rng.uniform(-1,1,n); X=np.repeat(x[None],n,0); X[:,3:]+=v; out.append((f,zone,age,n,sv,H,y,X))
    return out
def main(C=1024):
    os.makedirs(F,exist_ok=True); Z=np.load(DATA+'synthetic_start.npz'); N=len(Z['fam'])
    for b in range(0,N,C):
        b1=min(b+C,N)
        f=F+f'r_{b:06d}.npz'
        if os.path.exists(f): continue
        t0=time.time(); na=np.round(Z['age'][b:b1]/STEP).astype(int); nb=na.max()+300; r,s,p=integrate(Z['X'][b:b1],-.2,nb,20,1000,dadt=Z['dadt'][b:b1],states=True); W=np.array([r[i,na[i]:na[i]+300] for i in range(len(na))]); Q=secular(W,-(np.arange(300)+.5)*4000.); Q[:,[2,5]]*=-1; np.savez(f+'.tmp.npz',Q=Q,S=s[np.arange(len(na)),na-1],PS=p[na-1]); os.replace(f+'.tmp.npz',f); print(b,'of',N,round(time.time()-t0),'s',flush=True)
    R=[np.load(f) for f in sorted(glob.glob(F+'r_??????.npz'))]; np.savez_compressed(DATA+'synthetic_elements.npz',Q=np.concatenate([r['Q'] for r in R]),**{k:Z[k] for k in('fam','zone','age','n','sv','H')})
if __name__=='__main__': main()
