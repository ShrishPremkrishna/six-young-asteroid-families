"""Are the synthetic families like real ones, or do they suit our search? Compare known members, spread and member brightness with real young families, then re-weight the synthetic families to match the real ones. -> data/realism.csv, data/realism_weighted.csv"""
import numpy as np,pandas as pd
from lib import *
from search import published
from detect import load
OUR='2431 21096 1925 159088 4284 17517'.split()
def spread(x):
    if len(x)<3: return np.nan
    return np.median(np.linalg.norm(x-np.median(x,0),axis=1))   # m/s
def main():
    C=catalogue(); C=C[~C.nm.duplicated()].set_index('nm'); F=published(); AG=families(); K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); R=[]
    def real(kind,m,age,v): v=[q for q in v if q in C.index]; q=C.loc[v]; R.append(dict(kind=kind,fam=m,age=age,n=len(v),spread=spread(coords(q.a,q.e,q.s_i)),H=q.H.median()))
    for m,(n,a,e) in AG.items():
        L=[v for k,v in F.items() if k.startswith('census') and m in v and len(v)<500]
        if a<10 and L and len(min(L,key=len))>=5: real('published',m,a,min(L,key=len))
    for f in OUR: real('this work',f,np.nan,K[K.members.str.split('|').apply(lambda q:f in q)].members.iloc[0].split('|'))
    B=load(); D=pd.read_csv(DATA+'detection.csv').set_index('fam'); B=B[B.good]; S=[]
    for f,b in B.groupby('fam'):
        if len(b)>=3: S.append(dict(kind='synthetic',fam=f,age=D.age[f],n=D.n[f],spread=spread(coords(b.a,b.e,b.s_i)),H=b.H.median(),ours=D.ours[f],five=D.five[f],five20=D.five20[f],zone=D.zone[f]))
    S=pd.DataFrame(S); R=pd.DataFrame(R); pd.concat([R,S]).to_csv(DATA+'realism.csv',index=False,float_format='%.4g'); q=lambda v:'%.3g (%.3g-%.3g)'%tuple(v.quantile([.5,.1,.9])); rows=[]
    for lab,z in(('published, <1 Myr',R[(R.kind=='published')&(R.age<1)]),('published, 1-5 Myr',R[(R.kind=='published')&R.age.between(1,5)]),('this work',R[R.kind=='this work']),('synthetic, all',S),('synthetic, 1-5 Myr, found by ours',S[S.age.between(1,5)&S.ours]),('synthetic, 1-5 Myr, found by 5D',S[S.age.between(1,5)&S.five])): rows.append((lab,len(z),q(z.n),q(z.spread),q(z.H)))
    print(pd.DataFrame(rows,columns=['set','families','members: median (10-90%)','spread m/s','median H']).to_string(index=False))
    # match: for each real family of a reference set, synthetic families in the age bin with similar members, spread and H (kernel); rates averaged over real families
    out=[]
    for lab,T in(('published 1-5 Myr',R[(R.kind=='published')&R.age.between(1,5)]),('published <10 Myr',R[R.kind=='published']),('this work',R[R.kind=='this work'])):
        for lo,hi in((.1,1),(1,2),(2,5)):
            s=S[(S.age>=lo)&(S.age<hi)]; W=np.zeros(len(s)); used=0
            for t in T.itertuples():
                w=np.exp(-.5*((np.log(s.n/t.n)/.35)**2+(np.log(s.spread/t.spread)/.35)**2+((s.H-t.H)/.7)**2)).values
                if w.sum()>1: W+=w/w.sum(); used+=1
            if used: W/=W.sum(); out.append(dict(like=lab,lo=lo,hi=hi,real=len(T),matched=used,n_eff=1/(W**2).sum(),ours=(W*s.ours).sum(),five=(W*s.five).sum(),five20=(W*s.five20).sum()))
    o=pd.DataFrame(out); o.to_csv(DATA+'realism_weighted.csv',index=False,float_format='%.4g'); print(o.round(2).to_string(index=False))
def variants():
    """the matched rates at 2-5 Myr on the same families (0-479) with three sets of elements: 1.2 Myr span, 5 Myr span (as the published catalogue), and no thermal drift; 68% ranges from resampling the families"""
    R=pd.read_csv(DATA+'realism.csv'); ref={'published 1-5 Myr':R[(R.kind=='published')&R.age.between(1,5)],'this work':R[R.kind=='this work']}; rng=np.random.default_rng(1); out=[]
    for v in('','_5Myr','_nodrift'):
        B=load(v); B=B[B.good]; D=pd.read_csv(DATA+f'detection{v}.csv').set_index('fam'); D=D[D.age.between(2,5)&(D.index<480)]; S=pd.DataFrame([dict(f=f,n=D.n[f],spread=spread(coords(b.a,b.e,b.s_i)),H=b.H.median(),ours=float(D.ours[f]),five=float(D.five[f]),five20=float(D.five20[f])) for f,b in B[B.fam.isin(D.index)].groupby('fam') if len(b)>=3])
        for k,t in ref.items():
            W=np.zeros(len(S)); u=0
            for q in t.itertuples():
                w=np.exp(-.5*((np.log(S.n/q.n)/.35)**2+(np.log(S.spread/q.spread)/.35)**2+((S.H-q.H)/.7)**2)).values
                if w.sum()>1: W+=w/w.sum(); u+=1
            W/=W.sum(); b=[]
            for _ in range(1000): i=rng.integers(len(S),size=len(S)); w=W[i]/W[i].sum(); b.append([(w*S[c].values[i]).sum() for c in('ours','five','five20')])
            q=np.quantile(b,[.16,.84],axis=0); out.append(dict(elements=v or 'base',like=k,matched=u,ours=(W*S.ours).sum(),ours_lo=q[0,0],ours_hi=q[1,0],five=(W*S.five).sum(),five_lo=q[0,1],five_hi=q[1,1],five20=(W*S.five20).sum(),five20_lo=q[0,2],five20_hi=q[1,2],n_eff=1/(W**2).sum()))
    o=pd.DataFrame(out); o.to_csv(DATA+'realism_variants.csv',index=False,float_format='%.4g'); print(o.round(2).to_string(index=False))
if __name__=='__main__': main(); variants()
