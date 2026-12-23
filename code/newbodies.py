"""Second test, on bodies that were not in the catalogue: chosen by a, e, sin i alone, do their angles match what the old members predict? -> data/newbodies.csv, data/newbodies_summary.csv, data/neighbours.csv"""
import numpy as np,pandas as pd
from scipy.stats import chi2,binom
from lib import *
from search import T
FAM='21096 1925 159088 4284 2431 17517 25952'.split()
def main():
    d=pd.read_csv(DATA+'orbits_new.csv',dtype={'fam':str,'nm':str}); u=d.drop_duplicates('nm'); Q=np.concatenate([proper(el2x(q.a,q.e,q.i,q.node,q.peri,q.M)) for q in(u.iloc[b:b+2048] for b in range(0,len(u),2048))]); u=u[['nm']].assign(**{c:Q[:,k] for k,c in enumerate(COL)}).rename(columns=dict(a='pa',e='pe',peri='pv',node='pn',s_i='ps')); d=d.merge(u,on='nm'); d=d[np.isfinite(d.g)&(d.step<.01)]
    P=catalogue(); X=coords(P.a,P.e,P.s_i); ix={v:i for i,v in enumerate(P.nm)}; K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); det=[]; row=[]; nb=[]
    for f in FAM:
        r=K[K.members.str.split('|').apply(lambda q:f in q)].iloc[0]; o=d[(d.fam==f)&(d.kind=='member')]; n=d[(d.fam==f)&(d.kind=='new')]; q=P.iloc[[ix[v] for v in o.nm]]; off=[np.median(q[a].values-o[b].values) for a,b in(('a','pa'),('e','pe'),('s_i','ps'))]; XO=coords(q.a,q.e,q.s_i); c=np.median(XO,0); xn=coords(n.pa+off[0],n.pe+off[1],n.ps+off[2]); acc=n[(np.linalg.norm(xn[:,None]-XO[None],axis=2).min(1)<=r.R)&(np.linalg.norm(xn-c,axis=1)<=np.linalg.norm(XO-c,axis=1).max())]
        g,s=o.g.values/3.6e-3,o.s.values/3.6e-3; k=int(np.ceil(.6*len(o))); A=o.pv.values[:,None]-g[:,None]*T; B=o.pn.values[:,None]-s[:,None]*T; Z=np.partition(np.hypot(wrap(A[:,None]-A[None]),wrap(B[:,None]-B[None])),k-1,1)[:,k-1]; cb,ti=np.unravel_index(Z.argmin(),Z.shape); W=T[abs(T-T[ti])<=.2001]
        mis=lambda v,n_,gg,ss:np.hypot(wrap(v[:,None]-o.pv.values[cb]-(gg-g[cb])*W),wrap(n_[:,None]-o.pn.values[cb]-(ss-s[cb])*W)).min(1)
        XF=X[[ix[v] for v in r.members.split('|')]]; dc=np.linalg.norm(X-np.median(XF,0),axis=1); w=np.where(dc<1500)[0]; w=w[np.linalg.norm(X[w][:,None]-XF[None],axis=2).min(1)>25+r.R]; w=w[np.argsort(dc[w])][:min(400,max(150,int((dc[w]<250).sum())))]; pool=P.iloc[w]; pv=lambda x,gg,ss:((mis(pool.peri.values,pool.node.values,gg,ss)<=x).sum()+1)/(len(pool)+1)
        ps=[]
        for z in acc.itertuples(): x=mis(np.array([z.pv]),np.array([z.pn]),z.g/3.6e-3,z.s/3.6e-3)[0]; ps.append(pv(x,z.g/3.6e-3,z.s/3.6e-3)); det.append(dict(family=f,body=z.name,H=z.H,U=z.U,oppositions=z.nopp,misfit=x,p=ps[-1]))
        # control: catalogued neighbours outside the knot, scored against uniform random angles with their own rates, so the count is free to exceed chance. Centre, epoch and rates all come from the catalogue here: our four-planet rates differ from it by a constant that would add up to tens of degrees
        km=np.array([ix[v] for v in r.members.split('|')]); G,S=P.g.values/3.6e-3,P.s.values/3.6e-3; kk=int(np.ceil(.6*len(km))); A=P.peri.values[km][:,None]-G[km][:,None]*T; B=P.node.values[km][:,None]-S[km][:,None]*T; Z=np.partition(np.hypot(wrap(A[:,None]-A[None]),wrap(B[:,None]-B[None])),kk-1,1)[:,kk-1]; q0,tc=np.unravel_index(Z.argmin(),Z.shape); q0=km[q0]; Wc=T[abs(T-T[tc])<=.2001]
        cat=lambda v,n_,gg,ss:np.hypot(wrap(v[:,None]-P.peri.values[q0]-(gg-G[q0])*Wc),wrap(n_[:,None]-P.node.values[q0]-(ss-S[q0])*Wc)).min(1)
        rg=np.random.default_rng(int(f)); ua,ub=rg.uniform(0,360,(2,4000)); sc=lambda z:((cat(ua,ub,z.g/3.6e-3,z.s/3.6e-3)<=cat(np.array([z.peri]),np.array([z.node]),z.g/3.6e-3,z.s/3.6e-3)[0]).sum()+1)/4001
        pn=np.array([sc(z) for z in pool.itertuples()]); nb+=[dict(family=f,body=v,zone='control',p=p) for v,p in zip(pool.nm,pn)]
        far=np.linalg.norm(X-np.median(XF,0),axis=1); near=np.where(far<1500)[0]; dm=np.linalg.norm(X[near][:,None]-XF[None],axis=2).min(1); near=near[(dm>1e-6)&(dm<=40)&~np.isin(near,[ix[v] for v in r.members.split('|')])]; ph=np.array([sc(z) for z in P.iloc[near].itertuples()]); nb+=[dict(family=f,body=v,zone='within 40 m/s',p=p) for v,p in zip(P.nm.values[near],ph)]
        row.append(dict(family=f,old=len(o),epoch=T[ti],candidates=len(n),new=len(acc),match=int(sum(p<.05 for p in ps)),P=chi2.sf(-2*np.log(ps).sum(),2*len(ps)) if ps else np.nan,neighbours=len(pn),neighbours_match=int((pn<.05).sum()),limit99=int(binom.ppf(.99,len(pn),.05)),edge=len(ph),edge_match=int((ph<.05).sum())))
    R=pd.DataFrame(row); R.to_csv(DATA+'newbodies_summary.csv',index=False,float_format='%.3g'); pd.DataFrame(det).to_csv(DATA+'newbodies.csv',index=False,float_format='%.3g'); pd.DataFrame(nb).to_csv(DATA+'neighbours.csv',index=False,float_format='%.3g'); print(R.to_string(index=False)); print(pd.DataFrame(det).to_string(index=False))
if __name__=='__main__': main()
