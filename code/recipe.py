"""Is our copy of the 5D recipe theirs? Run it on the real catalogue: on every published family younger than 10 Myr, and on the seven groups of this paper.
Settings, all from section 2.3 of Nesvorny et al. (2026, Icarus 443, 116768): their equation 1, k = 1e-7 for both angles (per square degree), epochs 0-10 Myr every 0.1, chains of links shorter than 10 m/s. -> data/recipe_real.csv"""
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from lib import *
from search import published
OUR='2431 21096 1925 159088 4284 17517 25952'.split(); TT=np.arange(0,10.001,.1)
def run(x,A,m,cut):
    """per epoch: most of the family's bodies in one linked group that is at least half family"""
    K=1e-7*(3e4**2/np.median(C.a.values[m])); c=np.median(x[m],0); j=np.array(TR.query_ball_point(c,max(400,np.linalg.norm(x[m]-c,axis=1).max()+60))); s=np.isin(j,m); p=cKDTree(x[j]).query_pairs(cut,output_type='ndarray'); N=np.zeros(len(TT),int); seen=set()
    if not len(p): return N,0
    d2=((x[j][p[:,0]]-x[j][p[:,1]])**2).sum(1); q=A[j][p[:,0]]-A[j][p[:,1]]
    for t,T in enumerate(TT):
        k=d2+K*(wrap(q[:,0]-q[:,2]*T)**2+wrap(q[:,1]-q[:,3]*T)**2)<cut**2
        if k.sum()<2: continue
        l=connected_components(coo_matrix((np.ones(k.sum()),p[k].T),shape=(len(j),)*2),directed=False)[1]; n=np.bincount(l); f=np.bincount(l[s],minlength=len(n)); f=np.where(2*f>=n,f,0); N[t]=f.max()
        for g in np.where(f>=3)[0]: seen|=set(np.where((l==g)&s)[0])
    return N,len(seen)
if __name__=='__main__':
    C=catalogue(); x=coords(C.a,C.e,C.s_i); TR=cKDTree(x); A=np.c_[C.peri,C.node,C.g/3.6e-3,C.s/3.6e-3]; ix={v:i for i,v in enumerate(C.nm)}; F=published(); AG=families(); K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); J=[]; out=[]; src={}; pas=[set(m.split('|')) for m in K[K.passes].members]
    for L in open(DL+'list_of_families.txt',encoding='latin1'):
        t=L.split()
        if len(t)>13: src[t[1] if t[1] not in('-1','0') else t[2]]=(t[12],float(t[3]))
    for m,(n,a,e) in AG.items():
        L=[v for k,v in F.items() if k.startswith('census') and m in v and len(v)<500]
        if a<10 and L: J.append(('published',m,n,a,e,min(L,key=len)))
    for f in OUR: J.append(('this work',f,f,np.nan,np.nan,set(K[K.members.str.split('|').apply(lambda q:f in q)].members.iloc[0].split('|'))))
    for k,m,n,a,e,v in J:
        i=np.array([ix[q] for q in v if q in ix]); r=dict(kind=k,main=m,name=n,age=a,age_err=e,source=src.get(m,('',np.nan))[0],listed_cut=src.get(m,('',np.nan))[1],members=len(i),ours=any(m in s for s in pas))
        if len(i)>=3:
            for c in(10.,20.): N,s=run(x,A,i,c); w=TT[N>=3]; r.update({f'linked{c:.0f}':N.max(),f'ever{c:.0f}':s,f'epochs{c:.0f}':' '.join(f'{t:.1f}' for t in w),f'at_age{c:.0f}':bool(len(w) and (abs(w-a)<=max(e,.1)+.051).any()) if a==a else None})
        out.append(r)
    o=pd.DataFrame(out); o.to_csv(DATA+'recipe_real.csv',index=False,float_format='%.3g'); q=o[(o.kind=='published')&(o.members>=3)]; print(q.source.value_counts().to_dict())
    for l,z in(('all',q),('their P3 list',q[q.source=='P3']),('P3, listed at 10 m/s',q[(q.source=='P3')&(q.listed_cut<=10)])): print(l,len(z),'linked',(z.linked10>=3).sum(),'at listed age',z.at_age10.sum(),'median share of members ever linked %.2f'%(z.ever10/z.members).median())
    print('not linked',q[q.linked10<3][['name','age','members','source','listed_cut','linked20']].to_string(index=False)); print('linked, not at age',q[(q.linked10>=3)&~q.at_age10.astype(bool)][['name','age','age_err','members','epochs10']].to_string(index=False)); print(o[o.kind=='this work'][['main','members','linked10','linked20','epochs10','epochs20']].to_string(index=False))
