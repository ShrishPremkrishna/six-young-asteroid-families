/* Wisdom-Holman integrator for massless asteroids + 8 (or 4 outer) planets. Heliocentric Kepler drift + planetary kicks;
   planets advanced alongside by a democratic-heliocentric map. Optional transverse Yarkovsky da/dt.
   run(): np particles, x[6*n] heliocentric ecliptic state (au, au/d); out[] = time-binned mean of (a,k,h,q,p) per bin. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifndef NIT
#define NIT 3
#endif
#define W 16
#define GS 2.9591220828559115e-4
typedef double D;
/* universal-variable Kepler step, series Stumpff; valid for small |dt/P| */
#define KEP(mu,X,Y,Z,U,V,WW,dt) { \
  D r0=sqrt(X*X+Y*Y+Z*Z), v2=U*U+V*V+WW*WW, eta=X*U+Y*V+Z*WW, al=2*mu/r0-v2, ze=mu-al*r0; \
  D s=dt/r0; s=s-0.5*eta*s*s/r0; D G0,G1,G2,G3,r; \
  for(int it=0;it<NIT;it++){ D q=al*s*s; \
    D c2=0.5*(1-q/12*(1-q/30*(1-q/56*(1-q/90*(1-q/132*(1-q/182)))))); \
    D c3=(1./6)*(1-q/20*(1-q/42*(1-q/72*(1-q/110*(1-q/156*(1-q/210)))))); \
    G2=c2*s*s; G3=c3*s*s*s; G1=s-al*G3; G0=1-al*G2; \
    r=r0*G0+eta*G1+mu*G2; D f=r0*G1+eta*G2+mu*G3-dt; s-=f/r; } \
  { D q=al*s*s; D c2=0.5*(1-q/12*(1-q/30*(1-q/56*(1-q/90*(1-q/132*(1-q/182)))))); \
    D c3=(1./6)*(1-q/20*(1-q/42*(1-q/72*(1-q/110*(1-q/156*(1-q/210)))))); \
    G2=c2*s*s; G3=c3*s*s*s; G1=s-al*G3; G0=1-al*G2; r=r0*G0+eta*G1+mu*G2; } \
  D ff=1-mu*G2/r0, gg=dt-mu*G3, fd=-mu*G1/(r*r0), gd=1-mu*G2/r; \
  D x_=ff*X+gg*U,y_=ff*Y+gg*V,z_=ff*Z+gg*WW,u_=fd*X+gd*U,v_=fd*Y+gd*V,w_=fd*Z+gd*WW; \
  X=x_;Y=y_;Z=z_;U=u_;V=v_;WW=w_; }

typedef struct {int n; D m[8],x[8][3],v[8][3];} PL; /* v barycentric */
static void pkick(PL*p,D dt,D ms){ for(int i=0;i<p->n;i++)for(int j=0;j<i;j++){ D d[3],r2=0; for(int k=0;k<3;k++){d[k]=p->x[i][k]-p->x[j][k]; r2+=d[k]*d[k];}
   D g=GS*dt/(r2*sqrt(r2)); for(int k=0;k<3;k++){p->v[i][k]-=g*p->m[j]*d[k]; p->v[j][k]+=g*p->m[i]*d[k];}}}
static void pjump(PL*p,D dt,D ms){ for(int k=0;k<3;k++){ D s=0; for(int i=0;i<p->n;i++) s+=p->m[i]*p->v[i][k]; s*=dt/ms; for(int i=0;i<p->n;i++) p->x[i][k]+=s; }}
static void pstep(PL*p,D dt,D ms){ pkick(p,dt/2,ms); pjump(p,dt/2,ms); D mu=GS*ms;
   for(int i=0;i<p->n;i++){ D X=p->x[i][0],Y=p->x[i][1],Z=p->x[i][2],U=p->v[i][0],V=p->v[i][1],Q=p->v[i][2]; KEP(mu,X,Y,Z,U,V,Q,dt);
     p->x[i][0]=X;p->x[i][1]=Y;p->x[i][2]=Z;p->v[i][0]=U;p->v[i][1]=V;p->v[i][2]=Q; }
   pjump(p,dt/2,ms); pkick(p,dt/2,ms); }
static void akick(PL*p,D dt,D ms,D*x,D*y,D*z,D*u,D*v,D*w,D*ya){
  D ind[3]={0,0,0}; for(int i=0;i<p->n;i++){ D r2=0; for(int k=0;k<3;k++) r2+=p->x[i][k]*p->x[i][k]; D g=GS*p->m[i]/(r2*sqrt(r2)); for(int k=0;k<3;k++) ind[k]+=g*p->x[i][k]; }
  D ax[W],ay[W],az[W];
  #pragma omp simd
  for(int l=0;l<W;l++){ ax[l]=-ind[0]; ay[l]=-ind[1]; az[l]=-ind[2]; }
  for(int i=0;i<p->n;i++){ D px=p->x[i][0],py=p->x[i][1],pz=p->x[i][2],gm=GS*p->m[i];
    #pragma omp simd
    for(int l=0;l<W;l++){ D dx=x[l]-px,dy=y[l]-py,dz=z[l]-pz,r2=dx*dx+dy*dy+dz*dz,g=gm/(r2*sqrt(r2)); ax[l]-=g*dx; ay[l]-=g*dy; az[l]-=g*dz; } }
  #pragma omp simd
  for(int l=0;l<W;l++){ /* Yarkovsky: along-velocity accel giving da/dt = ya (au/d) */
    D v2=u[l]*u[l]+v[l]*v[l]+w[l]*w[l]; D c=ya[l]*GS*ms/(2*(x[l]*x[l]+y[l]*y[l]+z[l]*z[l])*v2); /* ~ n^2 a^3/(2 r^2 v^2) */
    u[l]+=dt*(ax[l]+c*u[l]); v[l]+=dt*(ay[l]+c*v[l]); w[l]+=dt*(az[l]+c*w[l]); } }
/* nbin bins of nsub samples each, a sample every nskip steps. hann!=0: Hann weights in each bin */
void run(int n,D*X,D*ya,int npl,D*pm,D*pX,D ms,D dt,long nbin,int nsub,int nskip,int hann,D*out,D*pout,D*sout){
  D mt=ms; for(int i=0;i<npl;i++) mt+=pm[i];
  #pragma omp parallel for schedule(dynamic,1)
  for(int b=0;b<n;b+=W){
    D x[W],y[W],z[W],u[W],v[W],w[W],yy[W]; int nl=n-b<W?n-b:W;
    for(int l=0;l<W;l++){ int j=b+(l<nl?l:0); x[l]=X[6*j];y[l]=X[6*j+1];z[l]=X[6*j+2];u[l]=X[6*j+3];v[l]=X[6*j+4];w[l]=X[6*j+5]; yy[l]=ya?ya[j]:0; }
    PL p; p.n=npl; D vb[3]={0,0,0}; for(int i=0;i<npl;i++)for(int k=0;k<3;k++) vb[k]-=pm[i]*pX[6*i+3+k]/mt;
    for(int i=0;i<npl;i++){p.m[i]=pm[i]; for(int k=0;k<3;k++){p.x[i][k]=pX[6*i+k]; p.v[i][k]=pX[6*i+3+k]+vb[k];}}
    D mu=GS*ms; akick(&p,dt/2,ms,x,y,z,u,v,w,yy);
    for(long q=0;q<nbin;q++){ D S[5][W]; memset(S,0,sizeof S); D sw=0;
      for(int s=0;s<nsub;s++){
        for(int t=0;t<nskip;t++){
          pstep(&p,dt,ms);
          #pragma omp simd
          for(int l=0;l<W;l++){ KEP(mu,x[l],y[l],z[l],u[l],v[l],w[l],dt); }
          akick(&p,dt,ms,x,y,z,u,v,w,yy); }
        D wt=hann?1-cos(2*M_PI*(s+0.5)/nsub):1; sw+=wt;
        /* undo half kick (positions common) for synchronised elements */
        D uu[W],vv[W],ww[W]; memcpy(uu,u,sizeof u);memcpy(vv,v,sizeof v);memcpy(ww,w,sizeof w); akick(&p,-dt/2,ms,x,y,z,uu,vv,ww,yy);
        #pragma omp simd
        for(int l=0;l<W;l++){ D r=sqrt(x[l]*x[l]+y[l]*y[l]+z[l]*z[l]),v2=uu[l]*uu[l]+vv[l]*vv[l]+ww[l]*ww[l];
          D hx=y[l]*ww[l]-z[l]*vv[l],hy=z[l]*uu[l]-x[l]*ww[l],hz=x[l]*vv[l]-y[l]*uu[l],h=sqrt(hx*hx+hy*hy+hz*hz);
          D ex=(vv[l]*hz-ww[l]*hy)/mu-x[l]/r,ey=(ww[l]*hx-uu[l]*hz)/mu-y[l]/r,ez=(uu[l]*hy-vv[l]*hx)/mu-z[l]/r;
          /* rotate e-vector to orbital longitude frame: k=e cos(varpi), h=e sin(varpi) */
          D ux=hx/h,uy=hy/h,uz=hz/h,den=1+uz; D k=ex-ez*ux/den, hh=ey-ez*uy/den;
          S[0][l]+=wt/(2/r-v2/mu); S[1][l]+=wt*k; S[2][l]+=wt*hh; S[3][l]+=-wt*uy; S[4][l]+=wt*ux; } }
      for(int l=0;l<nl;l++)for(int c=0;c<5;c++) out[((long)(b+l)*nbin+q)*5+c]=S[c][l]/sw;
      if(sout){ D uu[W],vv[W],ww[W]; memcpy(uu,u,sizeof u);memcpy(vv,v,sizeof v);memcpy(ww,w,sizeof w); akick(&p,-dt/2,ms,x,y,z,uu,vv,ww,yy);
        for(int l=0;l<nl;l++){ D*o=sout+((long)(b+l)*nbin+q)*6; o[0]=x[l];o[1]=y[l];o[2]=z[l];o[3]=uu[l];o[4]=vv[l];o[5]=ww[l]; } }
      if(b==0&&pout) for(int k=0;k<3;k++){ D vs=0; for(int i=0;i<npl;i++) vs+=p.m[i]*p.v[i][k]/ms; for(int i=0;i<npl;i++){ pout[(q*npl+i)*6+k]=p.x[i][k]; pout[(q*npl+i)*6+3+k]=p.v[i][k]+vs; } } /* heliocentric planet states */ } } }
