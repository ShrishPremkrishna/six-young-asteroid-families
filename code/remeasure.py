"""Elements of the synthetic families over 5 Myr, the span behind the published catalogue (Nesvorny et al. 2024), instead of the 1.2 Myr of synth.py. Starts from each family's stored "present" with that moment's planet positions, no drift.
Answers whether the short span handicaps a search that links at 10 m/s (detect.py _5Myr). Families 0-479 (a random part of the set). Resumable, one file per family in dl/synth5/."""
import os,glob,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from lib import *
F=DL+'synth5/'
def one(j):
    f,i=j; o=F+f'{f:04d}.npy'
    if not os.path.exists(o): Q=proper(_S[i],nb=1250,pstate=_P[i[0]]); Q[:,[2,5]]*=-1; np.save(o+'.tmp.npy',Q); os.replace(o+'.tmp.npy',o)
    return f
def main():
    global _S,_P; os.makedirs(F,exist_ok=True); os.environ['OMP_NUM_THREADS']='1'; Z=np.load(DATA+'synthetic_start.npz'); fam,age=Z['fam'],Z['age']; R=[np.load(f) for f in sorted(glob.glob(DL+'synth/r_??????.npz'))]; _S=np.concatenate([r['S'] for r in R]); _P=np.concatenate([r['PS'] for r in R]); J={f:np.where(fam==f)[0] for f in np.unique(fam)}; a={f:age[i[0]] for f,i in J.items()}
    order=sorted(f for f in J if f<480); print(len(order),'families',flush=True); t=time.time()
    with ProcessPoolExecutor(CORES) as ex:
        for k,f in enumerate(ex.map(one,[(f,J[f]) for f in order],chunksize=1)):
            if k%20==19: print(k+1,round(time.time()-t),'s',flush=True)
def collect():
    Z=np.load(DATA+'synthetic_start.npz'); B=[(int(f[-8:-4]),np.load(f)) for f in sorted(glob.glob(F+'????.npy'))]; i=np.concatenate([np.where(Z['fam']==f)[0] for f,_ in B]); np.savez_compressed(DATA+'synthetic_elements_5Myr.npz',Q=np.concatenate([q for _,q in B]),**{k:Z[k][i] for k in('fam','zone','age','n','sv','H')})
if __name__=='__main__': main(); collect()
