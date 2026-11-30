#include "sparse_factor.hpp"
#include <cmath>
#include <limits>
#include <cstdio>

extern "C" {
int box_rows(int,int,const int *,const int *,const double *,const double *,const unsigned char *,
            double *,double *,int *,int *,double *,double *,int *);
void csc_mv(int,int,const int *,const int *,const double *,const double *,double *,int);
int fast_check(int,int,int,const int *,const int *,const int *,const double *,
               const int *,const int *,const double *,const double *,const double *,
               int,double *,double *,double *);
void scipy_dpotrf_(const char *,const int *,double *,const int *,int *);
void scipy_dpotrs_(const char *,const int *,const int *,const double *,const int *,
                   double *,const int *,int *);
}

namespace {
using D = std::vector<double>;
using I = std::vector<int>;
using conic::Clock;

double norm(const D &v) {
    double s=0.;
    for (double a:v) s=std::max(s,std::abs(a));
    return s;
}

int solve(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
          const int *pp,const int *pi,const double *pv,const double *q,const double *b,
          double seconds,int debug,double *x,double *s,double *z) {
    if (n<12 || !pp[n] || pp[n]>n) return 0;
    D d(n);
    for (int j=0;j<n;++j) for (int l=pp[j];l<pp[j+1];++l) {
        if (pi[l]!=j || !(pv[l]>0.)) return 0;
        d[j]=pv[l];
    }
    std::vector<unsigned char> eq(m);
    for (int k=0;k<nb;++k) {
        const int *p=blk+5*k;
        if (p[0]==0) std::fill_n(eq.begin()+p[1],p[2],1);
        else if (p[0]!=1 && !(p[0]==4 && p[2]==1)) return 0;
    }
    const auto until=conic::deadline(seconds);
    D lo(n),hi(n),lc(n),uc(n);
    I ls(n),us(n),keep(m),rmap(m,-1);
    const int r=box_rows(n,m,ap,ai,av,b,eq.data(),lo.data(),hi.data(),ls.data(),us.data(),
                         lc.data(),uc.data(),keep.data());
    if (r==0 || r>32 || (r>10 && n>180000)) return 0;
    D scale(r),bb(r),mult(r),gg(r),H(r*r),R(r*r),g1(r),step(r),trial(r),base(n);
    I ai1,ap1(n+1);
    D av1;
    ai1.reserve(std::min(ap[n],2*n));
    av1.reserve(ai1.capacity());
    std::vector<unsigned char> fixed(r);
    for (int k=0;k<r;++k) { rmap[keep[k]]=k; fixed[k]=eq[keep[k]]; }
    for (int j=0;j<n;++j) {
        ap1[j]=static_cast<int>(ai1.size());
        if (lo[j]>hi[j]) return 0;
        for (int l=ap[j];l<ap[j+1];++l) if (rmap[ai[l]]>=0) {
            int i=rmap[ai[l]];
            if (d[j]==0.) return 0;
            ai1.push_back(i); av1.push_back(av[l]);
            scale[i]=std::max(scale[i],std::abs(av[l]));
        }
        if (d[j]>0.) base[j]=std::clamp(-q[j]/d[j],lo[j],hi[j]);
        else base[j]=q[j]>0 ? lo[j] : q[j]<0 ? hi[j] : std::clamp(0.,lo[j],hi[j]);
        if (ap1[j]==static_cast<int>(ai1.size()) && !std::isfinite(base[j])) return 0;
    }
    ap1[n]=static_cast<int>(ai1.size());
    for (int k=0;k<r;++k) {
        if (!(scale[k]>0.)) return 0;
        scale[k]=1/std::clamp(scale[k],1e-10,1e10);
        bb[k]=scale[k]*b[keep[k]];
    }
    for (size_t i=0;i<ai1.size();++i) av1[i]*=scale[ai1[i]];
    D inv(n),maxh(r);
    for (int j=0;j<n;++j) {
        inv[j]=d[j]>0 ? 1./d[j] : 0.;
        for (int l=ap1[j];l<ap1[j+1];++l) maxh[ai1[l]]+=av1[l]*av1[l]*inv[j];
    }
    auto eval = [&](const D &u,D &g,double *h,bool solution) {
        g=bb;
        double val=0.;
        for (int k=0;k<r;++k) val+=u[k]*bb[k];
        if (h) std::fill_n(h,r*r,0.);
        for (int j=0;j<n;++j) {
            const int l=ap1[j],end=ap1[j+1];
            if (l==end) { if (solution) x[j]=base[j]; continue; }
            double gq=q[j];
            for (int k=l;k<end;++k) gq+=av1[k]*u[ai1[k]];
            const double xx=-gq*inv[j], v=std::clamp(xx,lo[j],hi[j]);
            if (solution) x[j]=v;
            val-=(.5*d[j]*v+gq)*v;
            for (int k=l;k<end;++k) {
                const int i=ai1[k];
                const double a=av1[k];
                g[i]-=a*v;
                if (h && xx>=lo[j] && xx<=hi[j] && lo[j]!=hi[j]) {
                    double c=a*inv[j];
                    for (int kk=l;kk<=k;++kk) h[i*r+ai1[kk]]+=c*av1[kk];
                }
            }
        }
        return val;
    };
    auto check = [&](int st) {
        std::fill_n(z,m,0.);
        if (st==1) {
            csc_mv(n,m,ap,ai,av,x,s,0);
            for (int j=0;j<m;++j) s[j]=b[j]-s[j];
        }
        for (int i=0;i<r;++i) z[keep[i]]=scale[i]*mult[i];
        for (int j=0;j<n;++j) {
            double d0=(st==1 ? d[j]*x[j]+q[j] : 0.);
            for (int l=ap1[j];l<ap1[j+1];++l) d0+=av1[l]*mult[ai1[l]];
            if (d0>0. && ls[j]>=0 && (st!=1 || x[j]<=lo[j])) z[ls[j]]=-d0/lc[j];
            if (d0<0. && us[j]>=0 && (st!=1 || x[j]>=hi[j])) z[us[j]]=-d0/uc[j];
        }
        return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,st,x,s,z);
    };
    if (debug>=2) std::fprintf(stderr,"diagonal QP: %d coupled rows\n",r);
    if (r==1) {
        // Piecewise linear monotone residual, using both bracketed Newton and bisection.
        eval(mult,gg,H.data(),true);
        if ((!fixed[0] && gg[0]>=0.) || std::abs(gg[0])<2e-13*(1+std::abs(bb[0]))) {
            int st=check(1);
            if (st) return st;
        }
        const double direction=gg[0]<0. ? 1. : -1.;
        if (direction<0 && !fixed[0]) return 0;
        double hi=std::max(1e-16,std::abs(gg[0])/std::max({H[0],.001*maxh[0],1e-100})),lo=0.;
        int iter=0;
        for (;iter<64 && Clock::now()<until;++iter) {
            mult[0]=direction*hi;
            eval(mult,gg,H.data(),true);
            if (direction*gg[0]>=0.) break;
            if (std::abs(gg[0])<1e-10*(1+std::abs(bb[0])) && check(1)) return 1;
            lo=hi;
            hi*=3.4;
        }
        if (direction*gg[0]<0.) { mult[0]=direction; return check(2); }
        for (int k=0;k<58 && Clock::now()<until;++k) {
            if (std::abs(gg[0])<1e-9*(1+std::abs(bb[0])) && check(1)) return 1;
            double t=std::abs(mult[0]), nxt=t-direction*gg[0]/std::max(H[0],1e-100);
            if (direction*gg[0]>=0.) hi=t;
            else lo=t;
            if (!(nxt>lo+.028*(hi-lo) && nxt<hi-.028*(hi-lo))) nxt=.5*(lo+hi);
            if (nxt==t) break;
            mult[0]=direction*nxt;
            eval(mult,gg,H.data(),true);
        }
        return check(1);
    }
    constexpr char upper='U';
    double last=INFINITY;
    const double bnorm=1+norm(bb);
    for (int k=0;k<85 && Clock::now()<until;++k) {
        const double old=eval(mult,gg,H.data(),true);
        double v=0.;
        double dmax=0.;
        std::vector<unsigned char> f(r);
        for (int i=0;i<r;++i) {
            f[i]=fixed[i] || (mult[i]>0.) || (gg[i]<0.);
            if (f[i]) v=std::max(v,std::abs(gg[i]));
            dmax=std::max(dmax,H[i*r+i]);
        }
        if (v<2e-7*bnorm && check(1)) return 1;
        if (!std::isfinite(old+v) || (k>12 && v<1e-14*bnorm && v>=last*.997)) break;
        last=v;
        for (int j=0;j<r;++j) {
            step[j]=f[j] ? -gg[j] : 0.;
            for (int i=0;i<=j;++i) R[j*r+i]=(f[i] && f[j]) ? H[j*r+i] : 0.;
            R[j*r+j]+=f[j] ? std::max({1e-14,1e-9*dmax,1e-5*maxh[j]-H[j*r+j]}) : 1.;
        }
        int info, one=1;
        scipy_dpotrf_(&upper,&r,R.data(),&r,&info);
        if (!info) scipy_dpotrs_(&upper,&r,&one,R.data(),&r,step.data(),&r,&info);
        bool done=false;
        for (int mode=0;mode<2 && !done;++mode) {
            if (mode || info)
                for (int j=0;j<r;++j) step[j]=f[j] ? -gg[j]/std::max(maxh[j],1.e-16) : 0.;
            for (double t=1.;t>1e-7 && Clock::now()<until;t*=.5) {
                double df=0;
                for (int j=0;j<r;++j) {
                    trial[j]=mult[j]+t*step[j];
                    if (!fixed[j]) trial[j]=std::max(trial[j],0.);
                    df+=gg[j]*(trial[j]-mult[j]);
                }
                const double fx=eval(trial,g1,nullptr,false);
                if (!std::isfinite(fx)) continue;
                double vv=0.;
                for (int j=0;j<r;++j)
                    if (fixed[j] || trial[j]>0. || g1[j]<0.) vv=std::max(vv,std::abs(g1[j]));
                const bool local=(v<1e-4*bnorm && vv<v*.86);
                if (local || fx<=old+1e-4*df+2e-16*std::abs(old)) {
                    mult.swap(trial); done=true; break;
                }
            }
        }
        if (!done) break;
    }
    eval(mult,gg,nullptr,true);
    return check(1);
}

double dot(const D &a,const D &b) {
    double s[4]={};
    const size_t n=a.size();
    size_t i=0;
    for (;i+3<n;i+=4) {
        for (int j=0;j<4;++j) s[j]+=a[i+j]*b[i+j];
    }
    double r=(s[0]+s[1])+(s[2]+s[3]);
    for (;i<n;++i) r+=a[i]*b[i];
    return r;
}

int solve_box(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
              const int *pp,const int *pi,const double *pv,const double *q,const double *b,
              double seconds,int dbg,double *x,double *s,double *z) {
    if (n<25 || pp[n]<=n || ap[n]>m) return 0;
    const auto until=conic::deadline(seconds);
    D lo(n),hi(n),al(n),au(n);
    I li(n),ui(n),keep(m);
    std::vector<unsigned char> eq(m);
    for (int k=0;k<nb;++k) {
        const int *p=blk+5*k;
        if (p[0]==0) std::fill_n(eq.begin()+p[1],p[2],1);
        else if (p[0]!=1 && !(p[0]==4 && p[2]==1)) return 0;
    }
    if (box_rows(n,m,ap,ai,av,b,eq.data(),lo.data(),hi.data(),li.data(),ui.data(),
                 al.data(),au.data(),keep.data())) return 0;
    D scl(n),X(n),Q(n),diag(n),avals(pp[n]),dir(n),pg(n),g(n),rd(n),hd(n),bar(n),xd(n),y(n);
    D res(n),pre(n),pcg(n);
    for (int j=0;j<n;++j) {
        if (lo[j]>hi[j]) return 0;
        double d=0;
        for (int i=pp[j];i<pp[j+1];++i) if (pi[i]==j) d=pv[i];
        if (d<0. || (d==0. && pp[j]<pp[j+1])) return 0;
        diag[j]=d>0. ? 1. : 0.;
        scl[j]=d>0. ? std::sqrt(d) : 1.;
        Q[j]=q[j]/scl[j];
        lo[j]*=scl[j]; hi[j]*=scl[j];
        X[j]=std::clamp(d>0. ? -Q[j] : Q[j]>0 ? lo[j] : Q[j]<0 ? hi[j] : 0.,lo[j],hi[j]);
        if (!std::isfinite(X[j])) return 0;
    }
    for (int j=0;j<n;++j)
        for (int i=pp[j];i<pp[j+1];++i)
            avals[i]=pv[i]/scl[j]/scl[pi[i]];
    auto mul=[&](const D &v,D &y) { csc_mv(n,n,pp,pi,avals.data(),v.data(),y.data(),0); };
    auto check = [&](int st) {
        if (st==1) {
            std::fill_n(z,m,0.);
            for (int j=0;j<n;++j) {
                x[j]=X[j]/scl[j];
                const double d=g[j]*scl[j];
                if (d>0 && X[j]<=lo[j] && li[j]>=0) z[li[j]]=-d/al[j];
                if (d<0 && X[j]>=hi[j] && ui[j]>=0) z[ui[j]]=-d/au[j];
            }
        } else {
            for (int j=0;j<n;++j) x[j]=dir[j]/scl[j];
        }
        csc_mv(n,m,ap,ai,av,x,s,0);
        for (int j=0;j<m;++j) s[j]=(st==1 ? b[j] : 0.)-s[j];
        return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,st,x,s,z);
    };
    auto gradient=[&]() {
        mul(X,g);
        for (int j=0;j<n;++j) g[j]+=Q[j];
    };
    auto coordinate=[&]() {
        for (int j=0;j<n;++j) {
            const double w=std::clamp(X[j]-g[j],lo[j],hi[j]);
            const double v=w-X[j];
            if (v==0. || !diag[j]) continue;
            X[j]=w;
            for (int t=pp[j];t<pp[j+1];++t) g[pi[t]]+=v*avals[t];
        }
    };
    gradient();
    if (pp[n]<4'000'000) for (int k=0;k<3 && Clock::now()<until;++k) coordinate();
    gradient();
    const double gs=1+norm(Q);
    double last=INFINITY;
    std::vector<unsigned char> active(n);
    for (int k=0;k<90 && Clock::now()<until;++k) {
        for (int j=0;j<n;++j) {
            active[j]=(lo[j]==hi[j] || (X[j]<=lo[j] && g[j]>=0) || (X[j]>=hi[j] && g[j]<=0));
            pg[j]=active[j] ? 0. : g[j];
        }
        const double zeta=norm(pg)/gs;
        if (dbg>=3 && k%8==0) std::fprintf(stderr,"box QP %d gradient %.3g\n",k,zeta);
        if (zeta<2e-7 && check(1)) return 1;
        if (!std::isfinite(zeta) || (k>22 && zeta>=last*.999999 && zeta<1e-12)) break;
        last=zeta;
        for (int j=0;j<n;++j) pcg[j]=res[j]=-pg[j];
        std::fill(dir.begin(),dir.end(),0.);
        const double target=norm(pg)*std::clamp(.32*std::sqrt(zeta),.00025,.18);
        double rr=dot(res,res);
        const int limit=pp[n]>2'000'000 ? 18 : pp[n]>250000 ? 32 : 58;
        for (int it=0;it<limit && norm(res)>target && Clock::now()<until;++it) {
            mul(pcg,hd);
            for (int j=0;j<n;++j) hd[j]=active[j] ? 0. : (hd[j]+1e-12*pcg[j]);
            const double dh=dot(pcg,hd);
            if (!(dh>1e-20*rr)) break;
            double a=rr/dh;
            for (int j=0;j<n;++j) { dir[j]+=a*pcg[j]; res[j]-=a*hd[j]; }
            const double r=dot(res,res);
            a=r/rr;
            for (int j=0;j<n;++j) pcg[j]=res[j]+a*pcg[j];
            rr=r;
        }
        if (norm(dir)>1e12*(1+norm(X)) && check(3)) return 3;
        bool ok=false;
        for (int mode=0;mode<2 && !ok;++mode) {
            double step=1.;
            if (mode) {
                for (int j=0;j<n;++j) dir[j]=-pg[j];
                mul(dir,hd);
                step=std::clamp(dot(pg,pg)/std::max(1e-120,dot(dir,hd)),1e-6,1e6);
            }
            for (int a=0;a<16 && Clock::now()<until;++a,step*=.5) {
                for (int j=0;j<n;++j) {
                    y[j]=std::clamp(X[j]+step*dir[j],lo[j],hi[j]);
                    xd[j]=y[j]-X[j];
                }
                const double f=dot(g,xd);
                if (!(f<0.)) continue;
                mul(xd,hd);
                const double qd=dot(xd,hd);
                if (f+.5*qd<=.052*f) {
                    X.swap(y);
                    for (int j=0;j<n;++j) g[j]+=hd[j];
                    ok=true;
                    break;
                }
            }
        }
        if (!ok) {
            if (pp[n]>7'000'000 || Clock::now()>=until) break;
            coordinate();
        }
        if (k%7==6 || !ok) gradient();
    }
    gradient();
    return check(1);
}

int solve_equality(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                   const int *pp,const int *pi,const double *pv,const double *q,const double *b,
                   double seconds,int dbg,double *x,double *s,double *z) {
    if (m<25 || n<75 || pp[n]!=n) return 0;
    for (int j=0;j<nb;++j) if (blk[j*5]!=0) return 0;
    const auto until=conic::deadline(seconds);
    D inv(n),rowdiag(m),tmp(n),gv(m),r(m),d(m),u(m),rhs(m),y(m);
    for (int j=0;j<n;++j) {
        if (pp[j]!=j || pp[j+1]!=j+1 || pi[j]!=j || !(pv[j]>0.)) return 0;
        inv[j]=1./pv[j];
        tmp[j]=-q[j]*inv[j];
        for (int i=ap[j];i<ap[j+1];++i) rowdiag[ai[i]]+=av[i]*av[i]*inv[j];
    }
    csc_mv(n,m,ap,ai,av,tmp.data(),rhs.data(),0);
    for (int j=0;j<m;++j) {
        double f=rowdiag[j];
        rowdiag[j]=f>0. ? 1/std::sqrt(f) : 1.;
        r[j]=rhs[j]=(rhs[j]-b[j])*rowdiag[j];
    }
    d=r;
    const double R=1+norm(r);
    auto mv=[&](const D &v,D &out) {
        for (int j=0;j<m;++j) gv[j]=v[j]*rowdiag[j];
        csc_mv(n,m,ap,ai,av,gv.data(),tmp.data(),1);
        for (int j=0;j<n;++j) tmp[j]*=inv[j];
        csc_mv(n,m,ap,ai,av,tmp.data(),out.data(),0);
        for (int j=0;j<m;++j) out[j]*=rowdiag[j];
    };
    auto check=[&](int st) {
        if (st==1) {
            for (int j=0;j<m;++j) z[j]=y[j]*rowdiag[j];
            csc_mv(n,m,ap,ai,av,z,x,1);
            for (int j=0;j<n;++j) x[j]=-(x[j]+q[j])*inv[j];
            std::fill_n(s,m,0.);
        } else {
            for (int j=0;j<m;++j) z[j]=r[j]*rowdiag[j];
        }
        return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,st,x,s,z);
    };
    if (dbg>=2) std::fprintf(stderr,"diagonal QP: matrix-free equality Schur (%d x %d)\n",m,n);
    double rr=dot(r,r);
    for (int it=0;it<1500 && (it%4 || Clock::now()<until);++it) {
        const double er=norm(r)/R;
        if ((it%9==0 && er<2e-7) || er<1e-13) {
            int st=check(1);
            if (st) return st;
        }
        if (!(rr>0) || !std::isfinite(rr)) break;
        mv(d,u);
        const double dq=dot(d,u);
        if (!(dq>1e-36*rr)) break;
        const double a=rr/dq;
        for (int j=0;j<m;++j) { y[j]+=a*d[j]; r[j]-=a*u[j]; }
        if (it%90==89 || norm(r)/R<3e-15) {
            mv(y,u);
            for (int j=0;j<m;++j) r[j]=rhs[j]-u[j];
            rr=dot(r,r);
            d=r;
        } else {
            const double nr=dot(r,r), f=nr/rr;
            for (int j=0;j<m;++j) d[j]=r[j]+f*d[j];
            rr=nr;
        }
    }
    int st=check(1);
    return st ? st : check(2);
}
} // namespace

extern "C" int fast_diagonal(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                             const int *pp,const int *pi,const double *pv,const double *q,const double *b,
                             double time,int debug,double *x,double *s,double *z) {
    try { return solve(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,time,debug,x,s,z); }
    catch (...) { return 0; }
}

extern "C" int fast_box_qp(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                           const int *pp,const int *pi,const double *pv,const double *q,const double *b,
                           double time,int debug,double *x,double *s,double *z) {
    try { return solve_box(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,time,debug,x,s,z); }
    catch (...) { return 0; }
}

extern "C" int fast_equality_qp(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                                const int *pp,const int *pi,const double *pv,const double *q,const double *b,
                                double time,int debug,double *x,double *s,double *z) {
    try { return solve_equality(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,time,debug,x,s,z); }
    catch (...) { return 0; }
}
