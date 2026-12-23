"""Are the synthetic families found? This paper's search (crowding, then angles) and the 5D recipe of Nesvorny et al. (2026). usage: detect.py [_5Myr|_nodrift]. Reads data/synthetic_elements*.npz. -> data/detection*.csv"""
import sys,os,glob,pickle,time,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from lib import *
import search as Se
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def load(variant=''):
    """synthetic bodies with their elements measured at the family's present; B columns fam, zone, age, n, sv, H + COL"""
    Z=np.load(DATA+f'synthetic_elements{variant}.npz'); B=pd.DataFrame({k:Z[k] for k in('fam','zone','age','n','sv','H')}); B[COL]=Z['Q']; B['good']=np.isfinite(Z['Q']).all(1)&(np.nan_to_num(Z['Q'][:,7],nan=9)<.01)&B.a.between(1.5,5)&(B.e<1); return B   # bodies thrown out of the belt are lost to both methods
def five(xs,ang_s,xr,ang_r,cut):
    """first epoch (Myr) at which the 5D recipe links >=3 synthetic bodies in a group at least half synthetic, else nan"""
    n=len(xs); x=np.r_[xs,xr]; A=np.r_[ang_s,ang_r]; pr=cKDTree(x).query_pairs(cut,output_type='ndarray')
    if len(pr)<2: return np.nan
    d2=((x[pr[:,0]]-x[pr[:,1]])**2).sum(1); dA=A[pr[:,0]]-A[pr[:,1]]; K=G_['K2']
    for t in np.arange(0,10.001,.1):
        m=d2+K(x)*(wrap(dA[:,0]-dA[:,2]*t)**2+wrap(dA[:,1]-dA[:,3]*t)**2)<cut**2
        if m.sum()<2: continue
        l=connected_components(coo_matrix((np.ones(m.sum()),pr[m].T),shape=(len(x),)*2),directed=False)[1]; c=np.bincount(l); s=np.bincount(l[:n],minlength=len(c))
        if ((s>=3)&(2*s>=c)).any(): return t
    return np.nan
def one(f):
    x,tr,ang,B=G_['x'],G_['tr'],G_['ang'],G_['B']; b=B[(B.fam==f)&B.good]; r=dict(fam=f,**{k:B[B.fam==f][k].iloc[0] for k in('zone','age','n','sv')},usable=len(b),knot=0,own=0,field=0,p=np.nan,S2=np.nan,T=np.nan,d5=np.nan,d5_20=np.nan); keep=None
    if len(b)<3: return r,keep
    xs=coords(b.a,b.e,b.s_i); as_=b[['peri','node']].values; as_=np.c_[as_,b.g.values/3.6e-3,b.s.values/3.6e-3]; near=np.unique(np.concatenate(tr.query_ball_point(xs,60.))).astype(int); y=np.r_[xs,x[near]]; ts=cKDTree(xs)
    cnt=lambda q:tr.query_ball_point(y,q,return_length=True)+ts.query_ball_point(y,q,return_length=True)-1.
    bg=np.maximum(cnt(160.)-cnt(100.),1)/(160**3-100**3); L=np.zeros(len(y)); R=np.zeros(len(y))
    for q in Se.RS: k=cnt(q); mu=np.maximum(bg*q**3,1e-4); p=-Se.poisson.logsf(k-1,mu)/np.log(10); p[(k<3)|~np.isfinite(p)]=0; m=p>L; L[m]=p[m]; R[m]=q
    N=len(xs); c=np.where(L>8)[0]; ty=cKDTree(y); best=None
    if len(c):
        for g in Se.knots(y,ty,c,R[c]):
            s=(g<N).sum()
            if s>=3 and 2*s>=len(g) and (best is None or s>best[0]): best=(s,g)
    if best is not None:
        g=best[1]; r.update(knot=1,own=best[0],field=len(g)-best[0]); w=np.sort(tr.query_ball_point(xs.mean(0),2600.)); X=np.r_[xs,x[w]]; Ar=np.r_[as_,ang[w]]; tX=cKDTree(X); d,j=tX.query(y[g],k=1); j=np.where(g<N,g,j); z=Se.angle_test(j,X,Ar[:,0],Ar[:,1],Ar[:,2],Ar[:,3],np.random.default_rng([33,f]),tX)
        if z: r.update(p=z['p'],S2=z['S2'],T=z['T']); keep=(b.index.values[g[g<N]],int((g>=N).sum()))
    far=np.unique(np.concatenate(tr.query_ball_point(xs,120.))).astype(int); r['d5']=five(xs,as_,x[far],ang[far],10.); r['d5_20']=five(xs,as_,x[far],ang[far],20.); return r,keep
G_={}
def setup(variant=''):
    C=catalogue(); x=coords(C.a,C.e,C.s_i); B=load(variant); G_.update(x=x,tr=cKDTree(x),ang=np.c_[C.peri,C.node,C.g/3.6e-3,C.s/3.6e-3],B=B,K2=lambda q:1e-7*(q[:,0].mean()/(2*1.25**.5))**2); Se._null(); return B
def main(variant=''):
    t=time.time(); B=setup(variant)
    fs=list(B.fam.unique()); print(len(fs),'families',round(time.time()-t),'s',flush=True)
    with ProcessPoolExecutor(CORES) as ex: Z=list(ex.map(one,fs,chunksize=5))
    D=pd.DataFrame([z[0] for z in Z]); D['ours']=(D.p<1e-4); D['five']=D.d5.notna(); D['five20']=D.d5_20.notna(); D.to_csv(DATA+f'detection{variant}.csv',index=False,float_format='%.5g'); variant or pickle.dump({z[0]['fam']:z[1] for z in Z},open(DL+'found.pkl','wb')); print(round(time.time()-t),'s'); summary(D)
def summary(D):
    D=D.copy(); D['either']=D.ours|D.five; D['Age']=pd.cut(D.age,[.1,.3,1,2,3,5,10]); D['N']=pd.cut(D.n,[4,7,12,20,40]); D['speed']=pd.cut(D.sv,[1,3,6,15])
    for k in('Age','N','speed'): print(D.groupby([k,'zone'],observed=True)[['knot','ours','five','five20','either']].mean().round(2).assign(families=D.groupby([k,'zone'],observed=True).size()).unstack().to_string())
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else '')
