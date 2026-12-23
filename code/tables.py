"""Every number and table in the paper, computed from data/. -> paper/numbers.tex, paper/tab_*.tex, data/members.csv"""
import os,numpy as np,pandas as pd
from scipy.stats import chi2
from lib import *
OUT=ROOT+'/paper/'; OUR='2431 21096 1925 159088 4284 17517 25952'.split(); NAME={'2431':'(2431) Skovoroda','21096':'(21096)','1925':'(1925) Franklin-Adams','159088':'(159088)','4284':'(4284) Kaho','17517':'(17517)','25952':'(25952)$^{c}$'}
M={}
def put(k,v): M[k]=v
def sci(p):
    e=int(f'{p:.0e}'.split('e')[1]); return f'${p/10**e:.0f}\\times10^{{{e}}}$' if e<-2 else f'{p:.2g}'
def write(n,head,rows): open(OUT+n,'w').write('\\begin{tabular}{'+head[0]+'}\n\\hline\n'+head[1]+' \\\\\n\\hline\n'+'\n'.join(' & '.join(map(str,r))+' \\\\' for r in rows)+'\n\\hline\n\\end{tabular}\n')
K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); S=pd.read_csv(DATA+'newbodies_summary.csv',dtype={'family':str}).set_index('family'); N=pd.read_csv(DATA+'newbodies.csv',dtype={'family':str}); A=pd.read_csv(DATA+'afp.csv',dtype={'family':str}).set_index('family'); row={f:K[K.members.str.split('|').apply(lambda q:f in q)].iloc[0] for f in OUR}; C=catalogue(); C=C[~C.nm.duplicated()].set_index('nm')
D=lambda H,p=.2:1329/np.sqrt(p)*10**(-H/5)
t=K[K.n>=5]; y=t[(t.status=='known')&(t.age<10)]; o=t[(t.status=='known')&~(t.age<10)]; u=t[t.status=='unlisted']; Y=t[(t.status=='known')&(t.age<5)]
put('Nbodies',f'{len(catalogue()):,}'.replace(',','{,}')); put('Nknots',len(K)); put('Ntested',len(t)); put('NyoungPass',int(y.passes.sum())); put('Nyoung',len(y)); put('NoldPass',int(o.passes.sum())); put('Nold',len(o)); put('NunPass',int(u.passes.sum())); put('Nun',len(u)); put('NfivePass',int(Y.passes.sum())); put('Nfive',len(Y))
lit=1; cand=int(u.passes.sum())-lit-7; put('Nleft',cand); put('Nchance',f'{3e-4*len(u):.2f}')
W=Y[Y.passes&(Y.age>=1)]; put('NoneToFive',len(W)); six=6; put('CensusShare',f'{100*Y.passes.sum()/(Y.passes.sum()+six):.0f}'); put('CensusShareLow',f'{100*Y.passes.sum()/(Y.passes.sum()+six+1+cand):.0f}')
put('NnewBodies',len(N)); put('NnewMatch',int((N.p<.05).sum())); put('Nneigh',int(S.neighbours.sum())); put('NneighMatch',int(S.neighbours_match.sum())); put('NneighExp',f'{.05*S.neighbours.sum():.0f}'); put('Nedge',int(S.edge.sum())); put('NedgeMatch',int(S.edge_match.sum())); z=S.loc[['2431','21096','1925']]; put('EdgeBig',int(z.edge_match.sum())); put('EdgeBigN',int(z.edge.sum())); q=N[(N.family=='17517')&~N.body.str.contains('BQ76|WJ86')].p; put('PseventeenNew',sci(S.P['17517'])); put('PseventeenThree',sci(chi2.sf(-2*np.log(q).sum(),2*len(q))))
rows=[]; 
for f in OUR:
    r=row[f]; m=r.members.split('|'); H=C.H[m]; dp=(D(H)**3).sum()**(1/3); inc=np.degrees(np.arcsin(r.s_i)); rows.append((NAME[f],f'{C.H[f]:.1f}',f'{D(C.H[f]):.0f}',f'{dp:.0f}',len(m),f'{r.a:.4f}',f'{r.e:.3f}',f'{inc:.1f}',f'{r.logP:.0f}',f'{A.best_logP[f]:.0f}',f'{r.S2:.0f}\\degr',f'{r["T"]:.1f}',f'{S.match[f]}/{S.new[f]}',sci(S.P[f])))
write('tab_groups.tex',('lrrrrrrrrrrrrr','Largest body & $H$ & $D$ & $D_{\\rm p}$ & $n$ & $a_{\\rm p}$ & $e_{\\rm p}$ & $i_{\\rm p}$ & $L$ & $L_{\\rm B}$ & $\\rho$ & $T$ & new & $P_{\\rm new}$'),rows)
write('tab_new.tex',('llrrrrr','Group & Body & $H$ & $U$ & opp. & misfit & $p$'),[(f'({r.family})',r.body.replace(') ',')~') if r.body[0]=='(' else r.body,f'{r.H:.1f}',r.U,r.oppositions,f'{r.misfit:.0f}\\degr',f'{r.p:.3f}') for r in sorted(N.itertuples(),key=lambda q:OUR.index(q.family))])
mem=pd.concat([pd.DataFrame(dict(group=f,body=(m:=[f]+[v for v in row[f].members.split('|') if v!=f]),H=C.H[m].values,a=C.a[m].values,e=C.e[m].values,sin_i=C.s_i[m].values,perihelion=C.peri[m].values,node=C.node[m].values,g=C.g[m].values,s=C.s[m].values,source='2024 catalogue')) for f in OUR]+[pd.DataFrame([dict(group=r.family,body=r.body.split(') ')[-1].replace(' ',''),H=r.H,source='not in the catalogue',angle_p=r.p) for r in N.itertuples()])]); mem.to_csv(DATA+'members.csv',index=False)
import re
des=lambda v:re.sub(r'^(\d{4})([A-Z]{2})(\d*)$',lambda q:q[1]+'~'+q[2]+(f'$_{{{q[3]}}}$' if q[3] else ''),v) if not v.isdigit() else f'({v})'
open(OUT+'members.tex','w').write('\n\n'.join('\\textbf{'+NAME[f].replace('$^{c}$',', candidate')+'}: '+', '.join(des(v) for v in mem[(mem.group==f)&(mem.source=='2024 catalogue')].body)+'. \\emph{Not in the catalogue:} '+', '.join(des(v)+('' if p<.05 else '$^{\\ast}$') for v,p in mem[(mem.group==f)&(mem.source!='2024 catalogue')][['body','angle_p']].values)+'.' for f in OUR))
L=u[u.passes&~u.main.isin([row[f].main for f in OUR]+['2002QG132'])]; write('tab_left.tex',('lrrrrrrl','Largest body & $H$ & $n$ & $a_{\\rm p}$ & $i_{\\rm p}$ & $\\rho$ & $T$ & inside'),[(des(r.main),f'{r.H:.1f}',r.nall,f'{r.a:.3f}',f'{np.degrees(np.arcsin(r.s_i)):.1f}',f'{r.S2:.0f}\\degr',f'{r.T:.1f}',str(r.inside).split('_')[-1].replace('nan','')) for r in L.itertuples()])
d=pd.read_csv(DATA+'detection_5Myr.csv'); base=pd.read_csv(DATA+'detection.csv').set_index('fam'); put('Nsyn',len(d)); rows=[]
for tag,lo,hi in(('A',.1,1),('B',1,2),('C',2,5),('D',5,10.1)):
    q=d[(d.age>=lo)&(d.age<hi)]; put('Nage'+tag,len(q)); rows.append((f'{lo:g}--{hi:.0f}',len(q),*(f'{int(q[k].sum())} ({100*q[k].mean():.0f}\\%)' for k in('five','five20','ours'))))
    for k,n in(('ours','Ours'),('five','Ten'),('five20','Twenty')): put(n+tag,int(q[k].sum()))
write('tab_detect.tex',('lrrrr','Age (Myr) & families & 5D, 10\\,m\\,s$^{-1}$ & 5D, 20\\,m\\,s$^{-1}$ & this search (steps 1 and 2)'),rows)
q=d[(d.age>=2)&(d.age<5)]; put('ShortTen',int(base.five.loc[q.fam].sum())); n=pd.read_csv(DATA+'detection_nodrift.csv'); put('Nstill',len(n)); put('StillTen',int(n.five.sum())); put('StillOurs',int(n.ours.sum()))
q=pd.read_csv(DATA+'recipe_real.csv',dtype={'main':str}); p=q[(q.kind=='published')&(q.members>=3)]; z=p[(p.source=='P3')&(p.listed_cut<=10)]; put('NTen',len(z)); put('TenLinked',int((z.linked10>=3).sum())); put('TenAge',int(z.at_age10.astype(str).eq('True').sum()))
g=q[q.kind=='this work'].set_index('main').drop('25952'); put('SixTen',int((g.linked10>=3).sum())); put('SixTwenty',int((g.linked20>=3).sum()))
v=pd.read_csv(DATA+'realism_variants.csv').set_index(['elements','like']).loc[('_5Myr','published 1-5 Myr')]; pc=lambda x:f'{100*x:.0f}'
for k,n in(('ours','Ours'),('five','Ten'),('five20','Twenty')): put('Pub'+n,pc(v[k])); put('Pub'+n+'R',pc(v[k+'_lo'])+'--'+pc(v[k+'_hi']))
put('Neff',f'{v.n_eff:.0f}')
R=pd.read_csv(DATA+'realism.csv',dtype={'fam':str}); a=R[(R.kind=='published')&R.age.between(1,5)]; b=R[(R.kind=='synthetic')]
put('PubReal',len(a)); put('SpReal',f'{a.spread.median():.0f}'); put('SpSyn',f'{b.spread.median():.0f}'); put('NmReal',f'{a.n.median():.0f}'); put('NmSyn',f'{b.n.median():.0f}'); put('HReal',f'{a.H.median():.1f}'); put('HSyn',f'{b.H.median():.1f}')
B=pd.read_csv(DATA+'blur.csv'); put('NblurA',int(B.knots[0])); put('NblurB',int(B.knots[1]))
a=pd.read_csv(DATA+'age_ours8.csv',dtype={'fam':str}).set_index('fam'); a5=pd.read_csv(DATA+'age_ours8_x1.5.csv',dtype={'fam':str}).set_index('fam'); ys=pd.read_csv(DATA+'age_synth.csv'); yc=pd.read_csv(DATA+'age_census.csv',dtype={'fam':str}); yc=yc.join(K.set_index('main')[['age','age_err']],on='fam'); rt=yc.med/yc.age; ok=(yc.lo<=yc.age+yc.age_err)&(yc.hi>=yc.age-yc.age_err)
put('NageSyn',len(ys)); put('AgeSynIn',int(ys['in'].sum())); put('NageCen',len(yc)); put('AgeCenIn',f'{100*ok.mean():.0f}'); put('AgeCenMed',f'{rt.median():.2f}'); put('AgeCenLo',f'{rt.quantile(.16):.1f}'); put('AgeCenHi',f'{rt.quantile(.84):.1f}'); put('AgeCenErr',int((abs(yc.med-yc.age)<=yc.age_err).sum())); put('AgeCenIns',int(((yc.lo<=yc.age)&(yc.hi>=yc.age)).sum())); put('AgeCenOut',int(((rt>1.7)|(rt<1/1.7)).sum())); put('AgeCenFar',int(((rt>3)|(rt<1/3)).sum())); put('AgeCenGap',int((np.maximum(yc.node_lo-yc.peri_hi,yc.peri_lo-yc.node_hi)>0).sum()))
z=ys[ys.true.between(1,4)&ys.n.between(10,20)]; w=yc[yc.med.between(1,4)&yc.n.between(10,20)]; put('AgeSevN',len(z)); put('AgeSevCen',f"{100*(w.misfit>=a.misfit['17517']).mean():.0f}")
rp=pd.read_csv(DATA+'age_ours8_repeat.csv',dtype={'fam':str}).set_index('fam').med; put('AgeRepeat',', '.join(f'{rp[f]:.1f}' for f in('2431','21096','159088','4284'))+f' and {rp["17517"]:.1f}\\,Myr in the order of the abstract')
rng=lambda r,q='':f"{r[q+'lo']:.1f}--{r[q+'hi']:.1f}"
write('tab_ages.tex',('lrrrrrr','Group & bodies & age & formal & perihelia only & nodes only & 1.5$\\times$'),[(NAME[f],int(r.n),'not dated' if (r.node_lo>r.peri_hi or r.peri_lo>r.node_hi or not r.given) else 'about '+(f'{r.med:.1f}' if r.med<1 else f'{r.med:.0f}')+('$^{\\dagger}$' if f=='17517' else ''),rng(r),rng(r,'peri_'),rng(r,'node_'),f'{a5.med[f]:.1f}') for f in OUR for r in[a.loc[f]]])
open(OUT+'numbers.tex','w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in M.items())+'\n'); print(M)
