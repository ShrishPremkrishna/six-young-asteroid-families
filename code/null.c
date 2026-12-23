/* For each null draw: is there a time and a centre with >=k members (centre included) within s0[q] in (joint, perihelion, node)? */
#include <math.h>
void cnt(int m,int n,int nt,int k,const double*vp,const double*om,const double*g,const double*s,const double*T,const double*s0,int*hit){
  for(int d=0;d<m;d++){ int h[3]={0,0,0};
    for(int t=0;t<nt&&!(h[0]&&h[1]&&h[2]);t++){ double a[64],b[64]; for(int i=0;i<n;i++){a[i]=(vp[d*n+i]-g[i]*T[t])/360; b[i]=(om[d*n+i]-s[i]*T[t])/360;}
      for(int c=0;c<n;c++){ int c0=0,c1=0,c2=0; double A=a[c],B=b[c];
        for(int j=0;j<n;j++){ double x=a[j]-A,y=b[j]-B; x=360*fabs(x-rint(x)); y=360*fabs(y-rint(y)); c0+=(x*x+y*y<=s0[0]*s0[0]*(1+1e-12)); c1+=(x<=s0[1]*(1+1e-12)); c2+=(y<=s0[2]*(1+1e-12)); }
        h[0]|=c0>=k; h[1]|=c1>=k; h[2]|=c2>=k; } }
    for(int q=0;q<3;q++) hit[3*d+q]=h[q]; } }
