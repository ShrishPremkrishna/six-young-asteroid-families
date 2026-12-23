"""How the orbit files in data/ were cut from the Minor Planet Center file MPCORB.DAT of 21 Dec 2026 (epoch JD 2461200.5). MPCORB changes daily, so the cut files are shipped and this script is not part of rebuild.sh.
Needs dl/mpc.parquet (columns name,H,a,e,i,node,peri,M,U,nopp,arc; main-belt bodies seen at 2+ oppositions) and dl/mean.npy (own 2,000-yr mean a, e cos, e sin, s cos, s sin for the same rows).
-> data/orbits_new.csv   bodies absent from the 2024 catalogue near each of the seven groups (loose box in mean a and the lengths of the e and i vectors, so no angle enters) and the groups' catalogued members"""
import numpy as np,pandas as pd
from lib import *
FAM='21096 1925 159088 4284 2431 17517 25952'.split()
if __name__=='__main__':
    d=pd.read_parquet(DL+'mpc.parquet'); m=np.load(DL+'mean.npy'); num=d.name.str.extract(r'^\((\d+)\)')[0]; des=d.name.str.replace(r'^\(\d+\)\s*','',regex=True).str.replace(' ',''); P=catalogue(); pos=set(P.nm); d['nm']=np.where(num.isin(pos),num,des); new=~d.nm.isin(pos).values; P=P.set_index('nm'); e=np.hypot(m[:,1],m[:,2]); s=np.hypot(m[:,3],m[:,4]); K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); out=[]
    for f in FAM:
        mem=K[K.members.str.split('|').apply(lambda q:f in q)].members.iloc[0].split('|'); q=P.loc[mem]; box=new&(m[:,0]>q.a.min()-.002)&(m[:,0]<q.a.max()+.002)&(e>q.e.min()-.09)&(e<q.e.max()+.09)&(s>q.s_i.min()-.04)&(s<q.s_i.max()+.04)
        for k,w in(('member',d.nm.isin(mem).values),('new',box)): out.append(d[w].assign(fam=f,kind=k))
    o=pd.concat(out)[['fam','kind','nm','name','H','a','e','i','node','peri','M','U','nopp','arc']]; o.to_csv(DATA+'orbits_new.csv',index=False); print(o.groupby(['fam','kind']).size().unstack().to_string())
