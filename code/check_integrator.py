"""Self-checks of the integrator: go back 40,000 yr and return from the stored states; and the drift put in is the drift that comes out (tested at 100 times a real drift, because a real one over 0.5 Myr is no larger than the natural wobble of the semimajor axis)."""
from lib import *
d=pd.read_csv(DATA+'orbits_new.csv',dtype={'nm':str}).drop_duplicates('nm').iloc[::60][:24]; x=el2x(d.a,d.e,d.i,d.node,d.peri,d.M); y=np.resize([2e-10,-2e-10],len(d))
r,s,p=integrate(x,-.2,10,20,1000,dadt=y,states=True); r2,s2,p2=integrate(s[:,-1],.2,10,20,1000,dadt=y,pstate=p[-1],states=True); e=np.median(np.abs(s2[:,-1,:3]-x[:,:3]).max(1)); print('return error, median: %.0e au'%e); assert e<1e-4
y=y*100; a=[integrate(x,-.2,20,40,3000,dadt=v)[...,0] for v in(y*0,y)]; t=-2.4e4*(np.arange(20)+.5); k=np.median([np.polyfit(t,(a[1]-a[0])[i],1)[0]/y[i] for i in range(len(d))]); print('drift out / in, median: %.2f'%k); assert abs(k-1)<.05
