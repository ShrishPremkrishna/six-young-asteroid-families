"""How many knots appear without any small-scale structure? The catalogue with every body moved by a random 45 m/s per axis. -> data/blur.csv"""
import numpy as np,pandas as pd
from lib import *
from search import density,knots
if __name__=='__main__':
    C=catalogue(); x=coords(C.a,C.e,C.s_i); O=[]
    for s in(1,2): y=x+np.random.default_rng(s).normal(0,45,x.shape); tr,L,R=density(y); c=np.where(L>8)[0]; O.append(dict(seed=s,knots=len(knots(y,tr,c,R[c])))); print(O[-1],flush=True)
    pd.DataFrame(O).to_csv(DATA+'blur.csv',index=False)
