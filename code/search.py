"""Crowding knots in proper a, e, sin i, then the test on the two angles the search never used. -> data/knots.csv"""
import sys,os,glob,re,ctypes,subprocess,time,numpy as np,pandas as pd
from lib import *
from scipy.spatial import cKDTree
from scipy.stats import poisson
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
RS=(5.,8.,12.,18.,25.); T=np.arange(0,5.001,.02)
def density(x,q=None,tree=None):
    """best -log10 Poisson P over radii for bodies q (all if None): L,R"""
    tr=tree or cKDTree(x); y=x if q is None else x[q]; n=lambda r:tr.query_ball_point(y,r,workers=CORES,return_length=True)-1.; bg=np.maximum(n(160.)-n(100.),1)/(160**3-100**3); L=np.zeros(len(y)); R=np.zeros(len(y))
    for r in RS: k=n(r); mu=np.maximum(bg*r**3,1e-4); p=-poisson.logsf(k-1,mu)/np.log(10); p[(k<3)|~np.isfinite(p)]=0; m=p>L; L[m]=p[m]; R[m]=r
    return tr,L,R
def knots(x,tr,c,R):
    """c = indices above the cut, R their radii -> list of member index arrays"""
    if not len(c): return []
    e=np.array([(i,j) for i,nb in zip(c,tr.query_ball_point(x[c],R)) for j in nb]); u,v=np.unique(e,return_inverse=True); v=v.reshape(e.shape); l=connected_components(coo_matrix((np.ones(len(v)),(v[:,0],v[:,1])),shape=(len(u),)*2),directed=False)[1]; return [g.values for _,g in pd.Series(u).groupby(l)]
def _null():
    so=DL+'null.so'
    if not os.path.exists(so): build(so,'null.c')
    return ctypes.CDLL(so)
_N=None; _dp=ctypes.POINTER(ctypes.c_double)
def hits(v,o,g,s,k,s0):
    global _N; _N=_N or _null(); A=[np.ascontiguousarray(q,float) for q in(v,o,g,s,T,s0)]; h=np.empty((len(v),3),np.int32); _N.cnt(*[ctypes.c_int(int(q)) for q in(len(v),v.shape[1],len(T),k)],*[q.ctypes.data_as(_dp) for q in A],h.ctypes.data_as(ctypes.POINTER(ctypes.c_int))); return h.sum(0)
def angle_test(full,x,pe,no,G,S,rng,tree,nmax=20000,nmin=3000):
    """full = member indices. angles deg, rates deg/Myr. Returns dict with n,S2,Sp,Sn,T,p or None if fewer than 5"""
    c0=np.median(x[full],0); i=full[np.argsort(np.linalg.norm(x[full]-c0,axis=1))]; i=i[np.isfinite(pe[i])][:30]; n=len(i)
    if n<5: return None
    k=int(np.ceil(.6*n)); g=G[i]-G[i].mean(); s=S[i]-S[i].mean(); a=pe[i][:,None]-g[:,None]*T; b=no[i][:,None]-s[:,None]*T; da=wrap(a[:,None]-a[None]); db=wrap(b[:,None]-b[None]); M=[np.partition(z,k-1,1)[:,k-1] for z in(np.hypot(da,db),abs(da),abs(db))]; s0=np.array([z.min() for z in M]); T0=T[M[0].min(0).argmin()]
    r=2000.; pool=np.sort(tree.query_ball_point(c0,r)); pool=pool[(np.linalg.norm(x[pool]-c0,axis=1)>200)&np.isfinite(pe[pool])]; c=np.zeros(3); N=0
    while N<nmax and not(N>=nmin and (c>=3).all()): z=rng.choice(pool,(500,n)); c+=hits(pe[z],no[z],g,s,k,s0); N+=500
    return dict(n=n,S2=s0[0],Sp=s0[1],Sn=s0[2],T=T0,p=((c+1)/(N+1)).min(),pool=len(pool))
def published():
    """published family -> set of member names"""
    F={}
    for f in glob.glob(DL+'census/*')+glob.glob(DL+'young/*'):
        w=[L.split() for L in open(f,errors='replace')]; F[('census:' if '/census/' in f else 'young:')+re.sub(r'\.fam\d$','',f.split('/')[-1])]={v[8] if len(v)>8 else unpack(v[7]) for v in w if len(v)>7}
    return {k:v for k,v in F.items() if v}
def label(names,F,own,AG):
    """known = at least 2 and 25% of the knot in one published list of under 25 times its size, or the knot holds the main body of a family published as younger than 10 Myr"""
    s=set(names); k=len(s); C={}
    for v in s:
        for n in own.get(v,()): C[n]=C.get(n,0)+1
    sm=sorted([(-c,n) for n,c in C.items() if c>=max(2,.25*k) and len(F[n])<25*k]); big=sorted([(len(F[n]),n) for n,c in C.items() if c>=.5*k and len(F[n])>=25*k]); a=sorted([AG[v] for v in s if v in AG],key=lambda q:q[1]); y=[q for q in a if q[1]<10]
    return dict(status='known' if sm or y else 'unlisted',list=sm[0][1] if sm else y[0][0] if y else '',inside=big[0][1] if big else '',age=a[0][1] if a else np.nan,age_err=a[0][2] if a else np.nan)
def _one(j): x,pe,no,G,S,tr,K=_G; return angle_test(K[j],x,pe,no,G,S,np.random.default_rng([2024,j]),tr)
def main(cut=8.):
    from concurrent.futures import ProcessPoolExecutor
    global _G; t=time.time(); C=catalogue(); x=coords(C.a,C.e,C.s_i); tr,L,R=density(x); c=np.where(L>cut)[0]; K=knots(x,tr,c,R[c]); print(len(C),'bodies',len(K),'knots',round(time.time()-t),'s',flush=True); F=published(); own={}
    for n,m in F.items():
        for v in m: own.setdefault(v,[]).append(n)
    AG=families(); _null(); _G=(x,C.peri.values,C.node.values,C.g.values/3.6e-3,C.s.values/3.6e-3,tr,K); nm=C.nm.values; O=[]
    with ProcessPoolExecutor(CORES) as ex: Z=list(ex.map(_one,range(len(K)),chunksize=4))
    for g,z in zip(K,Z):
        g=g[np.argsort(C.H.values[g],kind='stable')]; o=dict(main=nm[g[0]],H=C.H.values[g[0]],nall=len(g),logP=L[g].max(),R=R[g][L[g].argmax()],a=np.median(C.a.values[g]),e=np.median(C.e.values[g]),s_i=np.median(C.s_i.values[g])); o.update(z or dict(n=0)); o.update(label(nm[g],F,own,AG)); o['members']='|'.join(nm[g]); O.append(o)
    O=pd.DataFrame(O).sort_values('logP',ascending=False,kind='stable'); O['passes']=(O.n>=5)&(O.p<1e-4); O.to_csv(DATA+'knots.csv',index=False,float_format='%.5g'); q=O[O.n>=5]; print(q.groupby(['status',q.age<10]).passes.agg(['sum','size']).to_string()); print(round(time.time()-t),'s')
def _more(j): x,pe,no,G,S,tr,K=_G; return angle_test(K[j],x,pe,no,G,S,np.random.default_rng([2025,j]),tr,400000,400000)['p']
def more():
    """the unlisted knots near the limit again with 20 times the draws: how many passes depend on the random draws? -> data/knots_more_draws.csv"""
    from concurrent.futures import ProcessPoolExecutor
    global _G; C=catalogue(); x=coords(C.a,C.e,C.s_i); ix={v:i for i,v in enumerate(C.nm)}; O=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); O=O[(O.status=='unlisted')&(O.p<1.5e-3)]; _null(); _G=(x,C.peri.values,C.node.values,C.g.values/3.6e-3,C.s.values/3.6e-3,cKDTree(x),[np.array([ix[v] for v in m.split('|')]) for m in O.members])
    with ProcessPoolExecutor(CORES) as ex: p=list(ex.map(_more,range(len(O))))
    O=O[['main','n','p','passes']].assign(p_more=p); O['passes_more']=O.p_more<1e-4; O.to_csv(DATA+'knots_more_draws.csv',index=False,float_format='%.3g'); print(O.to_string(index=False)); print(O.passes.sum(),O.passes_more.sum())
if __name__=='__main__': more() if 'more' in sys.argv else main()
