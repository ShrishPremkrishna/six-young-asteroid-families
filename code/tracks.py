"""Orbits wound back 6 Myr with drift -1, 0, +1 times the largest plausible rate. usage: tracks.py census|synth|ours|ours8  (ours8: all eight planets, the rest: the four giants) -> dl/tracks/SET.npz, SET.csv"""
import sys,os,glob,pickle,time,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from lib import *
D=DL+'tracks/'; NB=1500; OUR='2431 21096 1925 159088 4284 17517 25952'.split()
def ours():
    """crowding members plus the bodies not in the catalogue that fell inside, whatever their angles; orbit code U<=5"""
    d=pd.read_csv(DATA+'orbits_new.csv',dtype={'fam':str,'nm':str}); n=pd.read_csv(DATA+'newbodies.csv',dtype={'family':str}); k=set(zip(n.family,n.body)); q=d[(d.kind=='member').values|np.array([z in k for z in zip(d.fam,d.name)])]; q=q[pd.to_numeric(q.U,errors='coerce').fillna(9)<=5]; return q.assign(first=q.fam!=q.nm).sort_values(['fam','first'],kind='stable').drop(columns='first')
def synthetic(nmax=60):
    """the first 60 detected synthetic families with ages 0.3-5 Myr and up to 20 members: knot members as found; field bodies of the knot are replaced by strangers on a member's a, e, i with random angles"""
    from detect import load
    T=pd.read_csv(DATA+'detection.csv'); B=load(); R=[np.load(f) for f in sorted(glob.glob(DL+'synth/r_??????.npz'))]; S=np.concatenate([r['S'] for r in R])[:len(B)]; PS=np.concatenate([r['PS'] for r in R])[:len(B)]; keep=pickle.load(open(DL+'found.pkl','rb')); rng=np.random.default_rng(5); out=[]
    for f in T[T.ours&T.age.between(.3,5)&(T.n<=20)].sort_values('fam').fam.values[:nmax]:
        i,nf=keep[f]; i=list(i)[:20]; r=[dict(fam=f,H=B.H[k],a=B.a[k],age=B.age[k],name=f'member {k}',X=S[k],PS=PS[k]) for k in i]
        for k in rng.choice(i,nf) if nf else []: w=rng.uniform(0,360,3); r.append(dict(fam=f,H=B.H[k],a=B.a[k],age=B.age[k],name='stranger',X=el2x([B.a[k]],B.e[k],np.degrees(np.arcsin(B.s_i[k])),*w)[0],PS=PS[k]))
        out+=r[:20]
    return pd.DataFrame(out)
def _wind(j):
    S,X,mx,sg,inner,G=_J; s,ps=G[j]; f=D+f'{S}_{j:04d}.npy'
    if not os.path.exists(f): x=np.repeat(X[s],3,0); y=(mx[s][:,None]*np.array([-1.,0,1])).ravel(); sk=1000 if not inner else int(round(200*YR/8)); np.save(f+'.tmp.npy',integrate(x,sg*200/sk,NB,20,sk,inner=inner,dadt=y,pstate=ps).reshape(-1,3,NB,5).astype(np.float32)); os.replace(f+'.tmp.npy',f)
    return f
def main(S):
    os.makedirs(D,exist_ok=True)
    if S=='synth': q=synthetic(); X=np.stack(q.X.values); PS=np.stack(q.PS.values); G=[(np.where(q.fam.values==f)[0],PS[np.where(q.fam.values==f)[0][0]]) for f in q.fam.unique()]; sg=1
    else: q=ours() if S.startswith('ours') else pd.read_csv(DATA+'orbits_census.csv',dtype={'fam':str}); X=el2x(q.a,q.e,q.i,q.node,q.peri,q.M); G=[(np.arange(b,min(b+256,len(q))),None) for b in range(0,len(q),256)]; sg=-1
    mx=drift_max(q.H.values,q.a.values); O=np.empty((len(q),3,NB,5),np.float32); inner=S=='ours8'; print(S,q.fam.nunique(),'families',len(q),'bodies',flush=True); t0=time.time()
    global _J; _J=(S,X,mx,sg,inner,G)
    if S=='synth':   # many small groups, each with its own planets: one process per group
        os.environ['OMP_NUM_THREADS']='1'
        with ProcessPoolExecutor(CORES) as ex: list(ex.map(_wind,range(len(G))))
    for j,(s,ps) in enumerate(G): O[s]=np.load(_wind(j)); print(j+1,'/',len(G),round(time.time()-t0),'s',flush=True)
    np.savez(D+S+'.npz',o=O); q[['fam','name','H']+(['age'] if S=='synth' else [])].to_csv(D+S+'.csv',index=False)
if __name__=='__main__': main(sys.argv[1])
