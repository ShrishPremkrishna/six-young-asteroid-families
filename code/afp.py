"""A second, independent set of proper elements and families: the Asteroid Families Portal, Belgrade (Nov 2024 release). -> data/afp.csv"""
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from lib import *
from search import density
FAM='2431 21096 1925 159088 4284 17517 25952'.split()
if __name__=='__main__':
    A=pd.concat([pd.read_csv(DL+f'afp/{f}',sep=r'\s+',header=None,usecols=range(5),names=['nm','H','a','e','s'],dtype={'nm':str}) for f in('afp.num.pro','afp.mult.pro')]); A=A[A.a.between(2,3.6)&A.e.between(0,.6)].reset_index(drop=True); x=coords(A.a,A.e,A.s); tr=cKDTree(x); ix={v:i for i,v in enumerate(A.nm)}
    M=pd.read_csv(DL+'afp/afp.fam.members',sep=r'\s+',header=None,dtype=str); fam=dict(zip(M[0],M[5])); nmf={l.split()[0]:l.split()[1] for l in open(DL+'afp/afp.fam.summary') if len(l.split())>1}; K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); C=catalogue(); C=C[~C.nm.duplicated()].set_index('nm'); out=[]
    for f in FAM:
        m=K[K.members.str.split('|').apply(lambda q:f in q)].members.iloc[0].split('|'); i=np.array([ix[v] for v in m if v in ix]); _,L,R=density(x,i,tr); q=C.loc[A.nm.values[i]]; w=pd.Series([fam.get(v) for v in m]).value_counts(); out.append(dict(family=f,members=len(m),in_afp=len(i),best_logP=L.max(),above_8=int((L>8).sum()),median_shift=np.median(np.linalg.norm(coords(q.a,q.e,q.s_i)-x[i],axis=1)),afp_family=' '.join(f'{nmf.get(k,k)}:{v}' for k,v in w.items())))
    o=pd.DataFrame(out); o.to_csv(DATA+'afp.csv',index=False,float_format='%.3g'); print(len(A),'bodies'); print(o.round(1).to_string(index=False))
