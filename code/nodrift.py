"""The same synthetic families (0-479, ages 2-5 Myr) with the thermal drift switched off. -> data/synthetic_elements_nodrift.npz"""
import os,numpy as np
from lib import *
def main():
    Z=np.load(DATA+'synthetic_start.npz'); w=np.where((Z['fam']<480)&(Z['age']>=2)&(Z['age']<=5))[0]; O=[]
    for b in range(0,len(w),512):
        i=w[b:b+512]; f=DL+f'nodrift_{b:05d}.npy'
        if not os.path.exists(f): na=np.round(Z['age'][i]/.004).astype(int); r=integrate(Z['X'][i],-.2,na.max()+300,20,1000); Q=secular(np.array([r[k,na[k]:na[k]+300] for k in range(len(i))]),-(np.arange(300)+.5)*4000.); Q[:,[2,5]]*=-1; np.save(f,Q)
        O.append(np.load(f)); print(b,flush=True)
    np.savez_compressed(DATA+'synthetic_elements_nodrift.npz',Q=np.concatenate(O),**{k:Z[k][w] for k in('fam','zone','age','n','sv','H')})
if __name__=='__main__': main()
