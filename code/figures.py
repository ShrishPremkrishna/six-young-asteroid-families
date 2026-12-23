"""The three figures, from data/ only (plus the catalogue in dl/ for figures 1 and 2). -> figures/*.pdf, paper/numbers.tex, paper/tab_*.tex"""
import os,sys,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lib import *
from search import T
INK,SEC,GRID='#191919','#666666','#e4e4e4'; BLUE,ORANGE,AQUA='#257de0','#f47230','#00b894'
plt.rcParams.update({'font.size':8,'axes.edgecolor':SEC,'axes.labelcolor':SEC,'xtick.color':SEC,'ytick.color':SEC,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'svg.hashsalt':'x'})
OUR='2431 21096 1925 159088 4284 17517 25952'.split(); NAME={'2431':'(2431) Skovoroda','21096':'(21096)','1925':'(1925) Franklin-Adams','159088':'(159088)','4284':'(4284) Kaho','17517':'(17517)','25952':'(25952)$^c$'}
save=lambda f,n:(f.savefig(FIG+n+'.pdf',bbox_inches='tight',metadata={'CreationDate':None}),f.savefig('/tmp/'+n+'.png',dpi=170,bbox_inches='tight') if 'png' in sys.argv else None,plt.close(f))
K=pd.read_csv(DATA+'knots.csv',dtype={'main':str}); row={f:K[K.members.str.split('|').apply(lambda q:f in q)].iloc[0] for f in OUR}
def fig_map(P):
    A=families(); kn=[(float(P.a[i]),float(np.degrees(np.arcsin(P.s_i[i])))) for m,(n,a,e) in A.items() if a<10 for i in np.where(P.nm.values==m)[0]]; f,ax=plt.subplots(figsize=(6.6,3.3)); inc=np.degrees(np.arcsin(P.s_i)); s=P.sample(60000,random_state=0).index
    ax.plot(P.a[s],inc[s],',',color='#cfcfcf',alpha=.5,rasterized=True,zorder=1); w=3e4/np.sqrt(P.a)*2**.5*P.se.astype(float)>150; w=P[w].sample(12000,random_state=0).index; ax.plot(P.a[w],inc[w],',',color='#6f6f6f',alpha=.7,rasterized=True,zorder=1.5)
    ax.plot(*np.array(kn).T,'o',ms=3.6,mfc=ORANGE,mec='white',mew=.5,label=f'published families younger than 10 Myr ({len(kn)})',zorder=3); ax.plot([row[g].a for g in OUR],[np.degrees(np.arcsin(row[g].s_i)) for g in OUR],'D',ms=6.5,mfc=BLUE,mec='white',mew=1,label='this work (6 and a candidate)',zorder=4)
    off={'2431':(9,-6),'21096':(8,3),'1925':(-8,-3),'159088':(8,-3),'4284':(-8,-3),'17517':(-8,-6),'25952':(6,6)}
    for g in OUR: ax.annotate(f'({g})',(row[g].a,np.degrees(np.arcsin(row[g].s_i))),off[g],textcoords='offset points',ha='left' if off[g][0]>0 else 'right',fontsize=7.5,fontweight='bold',color=INK,bbox=dict(fc='white',ec='none',alpha=.75,pad=.6),zorder=5)
    ax.set(xlim=(2.1,3.3),ylim=(0,29),xlabel='proper semimajor axis (au)',ylabel='proper inclination (deg)'); ax.legend(loc='upper left',frameon=True,framealpha=.9,edgecolor='none',fontsize=7); save(f,'fig_map')
def fig_close(P):
    X=coords(P.a,P.e,P.s_i); ix={v:i for i,v in enumerate(P.nm)}; rng=np.random.default_rng(1); f,ax=plt.subplots(2,4,figsize=(6.9,3.5),sharex=True,sharey=True); Gd,Sd=P.g.values/3.6e-3,P.s.values/3.6e-3
    def curve(v,o,g,s,k): a=v[:,None]-g[:,None]*T; b=o[:,None]-s[:,None]*T; return np.partition(np.hypot(wrap(a[:,None]-a[None]),wrap(b[:,None]-b[None])),k-1,1)[:,k-1].min(0)
    for x,g in zip(ax.flat,OUR):
        m=np.array([ix[v] for v in row[g].members.split('|')]); n=len(m); k=int(np.ceil(.6*n)); G,S=Gd[m]-Gd[m].mean(),Sd[m]-Sd[m].mean(); d=np.linalg.norm(X-np.median(X[m],0),axis=1); pool=np.where((d>200)&(d<2000))[0]; N=np.array([curve(P.peri.values[q],P.node.values[q],G,S,k) for q in rng.choice(pool,(300,n))]); lo,hi=np.quantile(N,[.05,.95],axis=0)
        x.fill_between(T,lo,hi,color='#d9d9d9',lw=0,label='same rates, angles of unrelated neighbours (5–95%)'); y=curve(P.peri.values[m],P.node.values[m],G,S,k); x.plot(T,y,color=BLUE,lw=1.6,label='the group'); j=y.argmin(); x.plot(T[j],y[j],'o',ms=5,mfc=BLUE,mec='white',mew=1); x.set_title(NAME[g].replace(' Skovoroda','').replace(' Franklin-Adams','').replace(' Kaho','')+f': {y[j]:.0f}° at {T[j]:.1f} Myr',fontsize=7.5,loc='left',color=INK); x.set_ylim(0,125); x.set_yticks([0,50,100]); x.grid(axis='y',color=GRID,lw=.5); x.set_axisbelow(True)
    ax.flat[7].axis('off'); h,l=ax.flat[0].get_legend_handles_labels(); ax.flat[7].legend(h[::-1],[l[1],'same rates, angles of\nunrelated neighbours\n(5–95%)'],loc='center left',frameon=False,fontsize=7); ax.flat[3].tick_params(labelbottom=True); f.supxlabel('time before present (Myr)',fontsize=8,color=SEC); f.supylabel('radius holding 60% of the members (deg)',fontsize=8,color=SEC); f.tight_layout(pad=.5,rect=(.015,.01,1,1)); save(f,'fig_close')
def fig_detect():
    D=pd.read_csv(DATA+'detection_5Myr.csv'); b=np.array([.1,.3,1,2,5,10.1]); x=np.sqrt(b[1:]*b[:-1]); f,a=plt.subplots(figsize=(4.6,2.9)); c=np.digitize(D.age,b)-1
    for k,l,o,s,w in(('five','5D linking, 10 m/s',ORANGE,'s',.96),('five20','5D linking, 20 m/s',AQUA,'^',1.),('ours','crowding, then angles',BLUE,'o',1.04)):
        v=np.array([wilson(D[k][c==i].sum(),(c==i).sum()) for i in range(5)]); a.errorbar(x*w,v[:,0],yerr=np.abs(v[:,1:].T-v[:,0]),color=o,lw=1.8,marker=s,ms=5.5,mec='white',mew=.8,elinewidth=1,label=l)
    a.set_xscale('log'); a.set_xticks([.1,.3,1,3,10],['0.1','0.3','1','3','10']); a.minorticks_off(); a.set_ylim(0,.8); a.set_xlabel('age of the synthetic family (Myr)'); a.set_ylabel('fraction found'); a.grid(axis='y',color=GRID,lw=.5); a.set_axisbelow(True); a.legend(frameon=False,fontsize=7,loc='upper right'); f.tight_layout(); save(f,'fig_detect')
def wilson(k,n,z=1.):
    if n==0: return np.nan,np.nan,np.nan
    p=k/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return p,c-h,c+h
if __name__=='__main__':
    P=catalogue(); fig_map(P); fig_close(P)
    if os.path.exists(DATA+'detection.csv'): fig_detect()
