#include "sparse_factor.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>

extern "C" {
double cone_error(int, const int *, const double *, int);
int cone_scale(int, const int *, const double *, const double *, double, int, double *, double *);
void cone_correct(int, const int *, const double *, const double *, const double *, const double *,
                  const double *, const double *, double, double, double, double *);
void cone_hprod(int, const int *, const double *, const double *, double *);
void cone_steps(int, const int *, const double *, const double *, const double *, const double *, double *);
void cone_init(int, const int *, double *, double *);
int cone_restore(int,const int *,double *,double *,double);
void equilibrate(int, int, int, const int *, const int *, const int *, double *,
                 const int *, const int *, double *, double *, double *, double *, double *, double *, int);
void csc_mv(int, int, const int *, const int *, const double *, const double *, double *, int);
void csc_transpose(int, int, const int *, const int *, const double *, int *, int *, double *);
int box_rows(int,int,const int *,const int *,const double *,const double *,const unsigned char *,
            double *,double *,int *,int *,double *,double *,int *);
}

namespace {
using conic::Clock;
using conic::Time;
using conic::SymFactor;
using Vec = std::vector<double>;
using Int = std::vector<int>;
enum { ZERO, NONNEG, SOC, EXP, PSD };

double norm(const double *x, int n) {
    double u=0;
    for (int i=0;i<n;++i) u=std::max(u,std::abs(x[i]));
    return u;
}
double norm(const Vec &x) { return norm(x.data(),static_cast<int>(x.size())); }
double dot(const Vec &x, const Vec &y) {
    const size_t n=x.size();
    double d[4]={};
    size_t i=0;
    for (;i+3<n;i+=4) {
        d[0]+=x[i]*y[i]; d[1]+=x[i+1]*y[i+1]; d[2]+=x[i+2]*y[i+2]; d[3]+=x[i+3]*y[i+3];
    }
    double s=(d[0]+d[1])+(d[2]+d[3]);
    for (;i<n;++i) s+=x[i]*y[i];
    return s;
}
bool finite(const Vec &x) {
    for (double r:x) if (!std::isfinite(r)) return false;
    return true;
}

struct CSC {
    const int *p,*i;
    const double *v;
    const int m,n;
    int nz() const { return p[n]; }
    void mul(const Vec &x, Vec &y) const { csc_mv(n,m,p,i,v,x.data(),y.data(),0); }
    void trans(const Vec &x, Vec &y) const { csc_mv(n,m,p,i,v,x.data(),y.data(),1); }
    void mul_scaled(const Vec &x, Vec &y, double s) const {
        std::fill(y.begin(),y.end(),0.);
        for (int j=0;j<n;++j) for (int l=p[j];l<p[j+1];++l) y[i[l]] += (v[l]/s)*x[j];
    }
    void trans_scaled(const Vec &x, Vec &y, double s) const {
        for (int j=0;j<n;++j) {
            double u=0;
            for (int l=p[j];l<p[j+1];++l) u+=(v[l]/s)*x[i[l]];
            y[j]=u;
        }
    }
};

struct Original {
    CSC P,A;
    Vec q,b;
    double qa,ba,aa,pa;
    Int blocks;
    Vec Ax,Px,Atz;
    const int n,m,nb;
    Original(CSC P_, CSC A_, const double *q_, const double *b_, int nb_, const int *blk)
        : P(P_),A(A_),q(q_,q_+A.n),b(b_,b_+A.m),qa(norm(q)),ba(norm(b)),
          aa(norm(A.v,A.nz())),pa(norm(P.v,P.nz())),blocks(blk,blk+5*nb_),
          Ax(A.m),Px(A.n),Atz(A.n),n(A.n),m(A.m),nb(nb_) {
        if (aa==0) aa=1;
        if (pa==0) pa=1;
        for (int k=0;k<nb;++k) if (blocks[5*k]==PSD && blocks[5*k+2]==1) blocks[5*k]=NONNEG;
    }
    double cone(const Vec &x, bool dual=false) const {
        return cone_error(nb,blocks.data(),x.data(),int(dual));
    }
    double verify(const Vec &x, Vec &s, Vec &z, double tol) {
        P.mul(x,Px); A.trans(z,Atz); A.mul(x,Ax);
        double nP=norm(Px), nA=norm(Ax), nZ=norm(Atz), ns=norm(s);
        double rd=0, rp=0;
        for (int j=0;j<n;++j) rd=std::max(rd,std::abs(Px[j]+q[j]+Atz[j]));
        for (int j=0;j<m;++j) rp=std::max(rp,std::abs(Ax[j]+s[j]-b[j]));
        rd/=1+std::max({nP,qa,nZ});
        rp/=1+std::max({ns,ba,nA});
        double pp=.5*dot(x,Px)+dot(q,x), bz=dot(b,z), dd=-.5*dot(x,Px)-bz;
        double gap=std::abs(pp-dd)/std::max({1.,std::abs(pp),std::abs(dd)});
        if (!std::isfinite(gap+rd+rp)) return INFINITY;
        double cv=cone(s), cz=cone(z,true);
        double merit=std::max({rd,rp,gap,cv,cz});
        if (merit > 5e-5) return merit;
        if (!finite(x) || !finite(s) || !finite(z) ||
            !finite(Ax) || !finite(Px) || !finite(Atz) || !std::isfinite(dot(s,z))) return INFINITY;
        if (rd<=tol && cv<=tol && cz<=tol && gap>tol && bz!=0.) {
            const double r=(dd-pp)/bz, f=1+r;
            if (f>.5 && f<2 && std::abs(r)*nZ<4*tol*(1+std::max({nP,qa,nZ}))) {
                double de=0;
                for (int j=0;j<n;++j) de=std::max(de,std::abs(Px[j]+q[j]+f*Atz[j]));
                de/=1+std::max({nP,qa,f*nZ});
                if (de<=tol) {
                    for (double &v:z) v*=f;
                    rd=de; gap=0.;
                    cz=cone(z,true);
                }
            }
        }
        if (rd<=tol && gap<=tol && cz<=tol) {
            for (int j=0;j<m;++j) Ax[j]=b[j]-Ax[j];
            double ec=cone(Ax);
            if (ec<=tol && finite(Ax)) {
                cv=ec; rp=0.;
                s=Ax;
            }
        }
        return std::max({rd,rp,gap,cv,cz});
    }

    bool certp(Vec &z, double tol) {
        double nz=norm(z);
        if (!ba || !nz || !finite(z)) return false;
        for (double &v:z) v/=nz;
        double margin=0;
        for (int j=0;j<m;++j) margin-=b[j]/ba*z[j];
        if (!(margin>1e-8)) return false;
        A.trans_scaled(z,Atz,aa);
        return norm(Atz)<=tol*margin && finite(Atz) && cone(z,true)<=tol*margin;
    }
    bool certd(Vec &x, Vec &s, double tol) {
        double nx=norm(x);
        if (!qa || !nx || !finite(x)) return false;
        for (double &v:x) v/=nx;
        double margin=0;
        for (int j=0;j<n;++j) margin-=q[j]/qa*x[j];
        if (!(margin>1e-8)) return false;
        if (P.nz()) {
            P.mul_scaled(x,Px,pa);
            if (!finite(Px) || norm(Px)>tol*margin) return false;
        }
        A.mul_scaled(x,Ax,aa);
        for (double &v:Ax) v=-v;
        if (!finite(Ax)) return false;
        if (cone(Ax)<=tol*margin) {
            for (int j=0;j<m;++j) s[j]=Ax[j]*aa;
            return finite(s);
        }
        if (!finite(s)) return false;
        double er=0;
        for (int j=0;j<m;++j) {
            s[j]/=nx;
            const double v=s[j]/aa;
            er=std::max(er,std::abs(Ax[j]-v)); Ax[j]=v;
        }
        return er<=tol*margin && finite(Ax) && cone(Ax)<=tol*margin;
    }
};

struct Direction {
    Vec x,s,z;
    double tau=0.,kap=0.;
    Direction(int n,int m) : x(n),s(m),z(m) {}
};

int simple(Original &o,double *ox,double *os,double *oz) {
    const int n=o.n,m=o.m;
    Vec x(n),s=o.b,z(m);
    const bool poly = [&]() {
        for (int k=0;k<o.nb;++k) if (o.blocks[k*5]>NONNEG) return false;
        return true;
    }();
    auto cp = [&](int st) {
        if (st==1 || st==3) {
            std::copy(x.begin(),x.end(),ox); std::copy(s.begin(),s.end(),os);
        }
        if (st==1 || st==2) std::copy(z.begin(),z.end(),oz);
        return st;
    };
    constexpr double tol=8.7e-9;
    if ((o.qa==0. || n==0) && o.verify(x,s,z,tol)<=tol) return cp(1);
    if (o.qa && n) {
        int j=-1;
        double val=0.;
        for (int i=0;i<n;++i) if (o.A.p[i]==o.A.p[i+1] && o.P.p[i]==o.P.p[i+1]) {
            const double p=std::abs(o.q[i]);
            if (p>val) { val=p; j=i; }
        }
        if (j>=0) {
            x[j]=std::copysign(1.,-o.q[j]);
            std::fill(s.begin(),s.end(),0.);
            if (o.certd(x,s,tol)) return cp(3);
            x[j]=0.;
        }
    }
    if (!poly) return 0;
    std::vector<unsigned char> eq(m);
    for (int k=0;k<o.nb;++k) if (o.blocks[5*k]==ZERO)
        std::fill_n(eq.begin()+o.blocks[5*k+1],o.blocks[5*k+2],1);
    Vec lo(n),hi(n),lc(n),uc(n);
    Int li(n),ui(n),keep(m);
    int kept=box_rows(n,m,o.A.p,o.A.i,o.A.v,o.b.data(),eq.data(),lo.data(),hi.data(),
                      li.data(),ui.data(),lc.data(),uc.data(),keep.data());
    for (int i=0;i<kept;++i) {
        const int j=keep[i];
        if ((eq[j] && o.b[j]!=0.) || o.b[j]<0) {
            std::fill(z.begin(),z.end(),0.);
            z[j]=eq[j] ? std::copysign(1.,-o.b[j]) : 1.;
            if (o.certp(z,tol)) return cp(2);
        }
        if (i>=6) break;
    }
    int conflicts=0;
    for (int j=0;j<n;++j) if (lo[j]>hi[j]) {
        if (++conflicts>12) break;
        const double a=lc[j],b=uc[j],t=std::max(std::abs(a),std::abs(b));
        std::fill(z.begin(),z.end(),0.);
        z[li[j]]=std::copysign(std::abs(b)/t,-a);
        z[ui[j]]=std::copysign(std::abs(a)/t,b);
        if (o.certp(z,tol)) return cp(2);
    }
    if (kept || conflicts || o.P.nz()>n) return 0;
    for (int j=0;j<n;++j)
        for (int i=o.P.p[j];i<o.P.p[j+1];++i) if (o.P.i[i]!=j || o.P.v[i]<0) return 0;
    std::fill(z.begin(),z.end(),0.);
    for (int j=0;j<n;++j) {
        const double d=o.P.p[j]<o.P.p[j+1] ? o.P.v[o.P.p[j]] : 0.;
        const double q=o.q[j];
        double xj=d>0 ? -q/d : (q>0 ? lo[j] : q<0 ? hi[j] : 0.);
        xj=std::clamp(xj,lo[j],hi[j]);
        if (!std::isfinite(xj)) {
            if (d>0.) return 0;
            std::fill(x.begin(),x.end(),0.);
            std::fill(s.begin(),s.end(),0.);
            x[j]=std::copysign(1.,-q);
            if (o.certd(x,s,tol)) return cp(3);
            return 0;
        }
        x[j]=xj;
        const double rd=d*xj+q;
        if (rd>0 && li[j]>=0 && xj==lo[j]) z[li[j]]=-rd/lc[j];
        if (rd<0 && ui[j]>=0 && xj==hi[j]) z[ui[j]]=-rd/uc[j];
    }
    o.A.mul(x,s);
    for (int j=0;j<m;++j) s[j]=o.b[j]-s[j];
    return o.verify(x,s,z,tol)<=tol ? cp(1) : 0;
}

struct SparseKKT {
    struct Rotation {
        int off,d,hi;
        Int support,ptr,diag;
        Vec bare,Q,Hdiag;
    };
    const int n,m,nb;
    int N, degree=0;
    Int blocks, ptr, row;
    struct Part { int at, off; bool neg; double init; };
    std::vector<Part> dyn;
    Vec value, h, w, signs, rhs, all;
    std::unique_ptr<SymFactor> F;
    std::vector<Rotation> rotations;

    Int band_order(const CSC &P,const Int &ap,const Int &ai) const {
        if (N<85'000 || n<8000 || n>2'000'000 || !rotations.empty()) return {};
        const int bandwidth=std::clamp(static_cast<int>(std::sqrt(n)*.21),12,80);
        int64_t wide=0,score=0;
        for (int j=0;j<n;++j) {
            for (int l=P.p[j];l<P.p[j+1];++l) {
                int d=std::abs(P.i[l]-j);
                wide+=d>bandwidth;
                score+=std::min(d,5*bandwidth);
            }
        }
        if (wide>std::min(64,bandwidth) || score>static_cast<int64_t>(std::max(P.nz(),1))*bandwidth*.7) return {};
        Int anchor(N,n), count(n+2,0);
        for (int j=0;j<n;++j) anchor[j]=j;
        int borders=0, aux=n+m;
        for (int k=0;k<nb;++k) {
            const int *b=blocks.data()+5*k;
            const int type=b[0],j=b[1],d=b[2];
            if (type<=NONNEG) {
                for (int u=j;u<j+d;++u) {
                    const int l=ap[u],r=ap[u+1];
                    if (l==r) anchor[n+u]=0;
                    else if (ai[r-1]-ai[l]<=bandwidth) anchor[n+u]=ai[l];
                    else ++borders;
                }
            } else {
                int lo=n,hi=-1;
                for (int u=j;u<j+d;++u) if (ap[u]<ap[u+1]) {
                    lo=std::min(lo,ai[ap[u]]);
                    hi=std::max(hi,ai[ap[u+1]-1]);
                }
                if (type==SOC && hi-lo>bandwidth && d>=48) {
                    for (int u=j;u<j+d;++u) {
                        const int l=ap[u],r=ap[u+1];
                        if (l==r) anchor[n+u]=0;
                        else if (ai[r-1]-ai[l]<=bandwidth) anchor[n+u]=ai[l];
                        else ++borders;
                    }
                    borders+=2;
                } else {
                    int a=(hi<0 ? 0 : (hi-lo<=bandwidth ? lo : n));
                    std::fill_n(anchor.begin()+n+j,d,a);
                    if (type==SOC) anchor[aux]=anchor[aux+1]=a;
                    borders+=(a==n) ? d+(type==SOC ? 2 : 0) : 0;
                }
                if (type==SOC) aux+=2;
            }
        }
        if (borders>std::max(115,bandwidth*2)) return {};
        for (int j:anchor) ++count[j+1];
        for (int i=0;i<=n;++i) count[i+1]+=count[i];
        Int result(N);
        for (int i=n;i<N;++i) result[count[anchor[i]]++]=i;
        for (int i=0;i<n;++i) result[count[anchor[i]]++]=i;
        return result;
    }

    SparseKKT(const CSC &P, const CSC &A, int nb_, const Int &block0, Time end,bool rotate=false)
        : n(A.n),m(A.m),nb(nb_),N(n+m),blocks(block0),w(m) {
        Int ap(m+1), ai(A.nz());
        Vec av(A.nz());
        csc_transpose(n,m,A.p,A.i,A.v,ap.data(),ai.data(),av.data());
        int64_t nnz=n+m+A.nz()+P.nz();
        Int rotation_index(nb,-1);
        for (int k=0;k<nb;++k) {
            int *b=blocks.data()+5*k;
            if (b[0]==SOC) {
                b[4]=1;
                const int off=b[1], d=b[2];
                if (rotate && d<=8 && ap[off+d]-ap[off]<=64) {
                    Int u(ai.begin()+ap[off],ai.begin()+ap[off+d]);
                    std::sort(u.begin(),u.end()); u.erase(std::unique(u.begin(),u.end()),u.end());
                    if (u.size()*d<=1.25*(ap[off+d]-ap[off]+2*d+2)) {
                        rotation_index[k]=rotations.size();
                        rotations.push_back(Rotation{off,d,0,std::move(u),Int(d),Int(d),{},Vec(d*d),Vec(d)});
                        nnz+=rotations.back().support.size()*d-(ap[off+d]-ap[off]);
                        continue;
                    }
                }
                N+=2;
                nnz+=2LL*b[2]+2;
            } else if (b[0]==EXP) nnz+=3;
        }
        if (nnz>25'000'000 || N>2'500'000) throw std::runtime_error("Newton system too large");
        ptr.resize(N+1);
        row.reserve(nnz);
        value.reserve(nnz);
        signs.assign(N,1.);
        rhs.resize(N);
        all.resize(N);
        auto push = [&](int i,double a) {
            row.push_back(i);
            value.push_back(a);
        };
        auto dynpush = [&](int i,int source,bool neg,double init) {
            dyn.push_back(Part{static_cast<int>(row.size()),source,neg,init});
            push(i,init);
        };
        for (int k=0;k<n;++k) {
            ptr[k]=static_cast<int>(row.size());
            bool diag=false;
            for (int j=P.p[k];j<P.p[k+1];++j) {
                int i=P.i[j];
                if (i>k) break;
                if (i==k) diag=true;
                push(i,P.v[j]);
            }
            if (!diag) push(k,0.);
        }
        int off=0;
        for (int k=0;k<nb;++k) {
            int *b=blocks.data()+5*k;
            int c=b[0], u=b[1], ns=b[2];
            b[3]=off;
            Rotation *rot=rotation_index[k]>=0 ? &rotations[rotation_index[k]] : nullptr;
            if (rot) { rot->hi=off; rot->bare.assign(ns*rot->support.size(),0.); }
            switch (c) {
                case ZERO: break;
                case NONNEG: degree+=ns; break;
                case SOC: degree++; break;
                case EXP: degree+=3; break;
                default: throw std::runtime_error("unsupported native cone");
            }
            for (int j=0;j<ns;++j) {
                const int r=u+j, zj=n+r;
                signs[zj]=-1.;
                ptr[zj]=static_cast<int>(row.size());
                if (rot) {
                    rot->ptr[j]=static_cast<int>(row.size());
                    const int nc=rot->support.size();
                    for (int l=0;l<nc;++l) push(rot->support[l],0.);
                    for (int l=ap[r];l<ap[r+1];++l) {
                        const int loc=std::lower_bound(rot->support.begin(),rot->support.end(),ai[l])-rot->support.begin();
                        rot->bare[j*nc+loc]=av[l];
                    }
                    rot->diag[j]=static_cast<int>(row.size());
                    push(zj,-1.);
                    continue;
                }
                for (int t=ap[r];t<ap[r+1];++t) push(ai[t],av[t]);
                if (c==EXP) {
                    for (int i=0;i<=j;++i) dynpush(n+u+i,off+3*j+i,true,(i==j ? -1. : 0.));
                } else
                    dynpush(zj, c==ZERO ? -1 : off+j, true, -1.);
            }
            if (c==SOC) {
                off+=3*ns+1;
            } else if (c==EXP) off+=9;
            else if (c==NONNEG) off+=ns;
        }
        int aux=n+m;
        for (int k=0;k<nb;++k) {
            const int *b=blocks.data()+5*k;
            if (b[0]!=SOC || rotation_index[k]>=0) continue;
            const int u=b[1],ns=b[2],o=b[3];
            for (int v=0;v<2;++v) {
                ptr[aux]=static_cast<int>(row.size());
                for (int j=0;j<ns;++j) dynpush(n+u+j,o+(v+1)*ns+j,false,0.);
                signs[aux]=(v==0 ? 1. : -1.);
                push(aux,signs[aux]);
                ++aux;
            }
        }
        ptr[N]=static_cast<int>(row.size());
        h.resize(std::max(1,off));
        Int hint=band_order(P,ap,ai);
        if (!hint.empty()) {
            Time until=std::min(end,conic::deadline(.2+N*1e-6));
            F=std::make_unique<SymFactor>(N,ptr.data(),row.data(),signs.data(),until,0,&hint);
            if (F->ready && F->work>static_cast<int64_t>(N)*21'000) F.reset();
            if (F && !F->ready) F.reset();
        }
        if (!F) F=std::make_unique<SymFactor>(N,ptr.data(),row.data(),signs.data(),end);
    }
    void update_rotations(bool initial) {
        constexpr double is2=.70710678118654752440;
        for (auto &g:rotations) {
            const int d=g.d, nc=g.support.size();
            auto &Q=g.Q;
            std::fill(Q.begin(),Q.end(),0.);
            double eta2=1., p=1.;
            if (initial) {
                for (int i=0;i<d;++i) Q[i*d+i]=1.;
            } else {
                const double *v=w.data()+g.off;
                double u[8]={0.},v2=0.;
                for (int i=1;i<d;++i) v2+=v[i]*v[i];
                const double vn=std::sqrt(v2);
                if (vn>0.) for (int i=1;i<d;++i) u[i]=v[i]/vn;
                else u[1]=1.;
                Q[0]=Q[1]=is2;
                for (int i=1;i<d;++i) {
                    Q[i*d]=is2*u[i]; Q[i*d+1]=-is2*u[i];
                }
                const double divisor=1+std::abs(u[1]);
                u[1]+=std::copysign(1.,u[1]);
                for (int j=2;j<d;++j)
                    for (int i=1;i<d;++i) Q[i*d+j]=(i==j ? 1. : 0.)-u[i]*u[j]/divisor;
                eta2=h[g.hi+3*d];
                p=v[0]+vn;
            }
            g.Hdiag[0]=eta2*p*p; g.Hdiag[1]=eta2/p/p;
            for (int j=2;j<d;++j) g.Hdiag[j]=eta2;
            for (int j=0;j<d;++j) {
                double *x=value.data()+g.ptr[j];
                std::fill_n(x,nc,0.);
                for (int i=0;i<d;++i)
                    for (int l=0;l<nc;++l) x[l]+=Q[i*d+j]*g.bare[i*nc+l];
                value[g.diag[j]]=-g.Hdiag[j];
            }
        }
    }
    bool scale(const Vec &s, const Vec &z, double mu, int mode, double reg, Time end, bool init=false) {
        if (!init && !cone_scale(nb,blocks.data(),s.data(),z.data(),mu,mode,h.data(),w.data())) return false;
        for (const Part &r:dyn) value[r.at]=init ? r.init : r.off<0 ? 0. : (r.neg ? -h[r.off] : h[r.off]);
        update_rotations(init);
        return F->factor(value.data(),reg,end);
    }
    bool factor_admm(const Vec &irho,double sigma,double reg,Time end) {
        for (int i=0;i<m;++i) value[ptr[n+i+1]-1]=-irho[i];
        for (int j=0;j<n;++j) value[ptr[j+1]-1]+=sigma;
        bool ok=F->factor(value.data(),reg,end);
        for (int j=0;j<n;++j) value[ptr[j+1]-1]-=sigma;
        return ok;
    }
    void solve(const Vec &b, const Vec &c, Vec &x, Vec &z, int refine) {
        std::copy(b.begin(),b.end(),rhs.begin());
        std::copy(c.begin(),c.end(),rhs.begin()+n);
        for (const auto &g:rotations)
            for (int j=0;j<g.d;++j) {
                double u=0.;
                for (int i=0;i<g.d;++i) u+=g.Q[i*g.d+j]*c[g.off+i];
                rhs[n+g.off+j]=u;
            }
        F->solve(rhs.data(),all.data(),refine);
        std::copy_n(all.begin(),n,x.begin());
        std::copy_n(all.begin()+n,m,z.begin());
        for (const auto &g:rotations)
            for (int i=0;i<g.d;++i) {
                double u=0.;
                for (int j=0;j<g.d;++j) u+=g.Q[i*g.d+j]*all[n+g.off+j];
                z[g.off+i]=u;
            }
    }
    void correct(const Vec &s, const Vec &z, const Direction &a, double smu, double weight, double expwt, Vec &v) {
        std::fill(v.begin(),v.end(),0.);
        cone_correct(nb,blocks.data(),s.data(),z.data(),w.data(),h.data(),a.s.data(),a.z.data(),
                     smu,weight,expwt,v.data());
    }
    void apply(const Vec &z, Vec &out) const {
        cone_hprod(nb,blocks.data(),h.data(),z.data(),out.data());
        for (const auto &g:rotations) {
            double y[8]={};
            for (int j=0;j<g.d;++j) {
                for (int i=0;i<g.d;++i) y[j]+=g.Q[i*g.d+j]*z[g.off+i];
                y[j]*=g.Hdiag[j];
            }
            for (int i=0;i<g.d;++i) {
                double u=0.;
                for (int j=0;j<g.d;++j) u+=g.Q[i*g.d+j]*y[j];
                out[g.off+i]=u;
            }
        }
    }
    double step(const Vec &s, const Vec &z, const Direction &v, double tau, double kap) const {
        const double t=std::min({1.,v.tau<0 ? -tau/v.tau : 1.,v.kap<0 ? -kap/v.kap : 1.});
        double b[2]={t,t};
        cone_steps(nb,blocks.data(),s.data(),z.data(),v.s.data(),v.z.data(),b);
        return std::min(b[0],b[1]);
    }
};

struct Face {
    int type, off, width, dual;
};
struct Coeff {
    uint64_t key;
    double val;
};

bool polish_linear(Original &orig,const CSC &A,const CSC &P,const Vec &b,const Vec &q,
                   const Vec &D,const Vec &E,double cost,double estimate,double *ox,
                   double *os,double *oz,Time end,int debug) {
    const int n=A.n,m=A.m;
    Vec x(n),s(m),z(m),x0(n),s0(m),z0(m),px(n),atz(n);
    for (int j=0;j<n;++j) x[j]=ox[j]/D[j];
    for (int j=0;j<m;++j) z[j]=oz[j]*cost/E[j];
    A.mul(x,s);
    const double ss=1+std::max(norm(s),norm(b)), zs=std::max(1e-8,norm(z));
    Int tp(m+1),ti(A.nz());
    Vec tv(A.nz());
    csc_transpose(n,m,A.p,A.i,A.v,tp.data(),ti.data(),tv.data());
    std::vector<unsigned char> eq(m,0),active(m,0);
    for (int k=0;k<orig.nb;++k) if (orig.blocks[5*k]==ZERO)
        std::fill_n(eq.begin()+orig.blocks[5*k+1],orig.blocks[5*k+2],1);
    for (int j=0;j<m;++j) {
        s[j]=b[j]-s[j];
        const double w=os[j]*E[j];
        double slack=(w>=0 && std::abs(s[j]-w)<1e-3*ss) ? std::min(w,s[j]) : s[j];
        active[j]=eq[j] || (z[j]>1e-11*zs && z[j]>.18*zs/ss*slack) || slack < -8e-10*ss;
    }
    Int set,ptr,rows;
    Vec val,rhs,dx,sgn;
    double last=INFINITY;
    for (int k=0;k<9 && Clock::now()<end;++k) {
        set.clear();
        for (int j=0;j<m;++j) {
            if (active[j]) set.push_back(j);
            else z[j]=0.;
        }
        const int N=n+set.size();
        if (n==0 || N>350000) return false;
        ptr.resize(N+1);
        rows.clear(); val.clear();
        auto entry=[&](int i,double a) { rows.push_back(i); val.push_back(a); };
        for (int j=0;j<n;++j) {
            ptr[j]=rows.size();
            bool diag=false;
            for (int l=P.p[j];l<P.p[j+1] && P.i[l]<=j;++l) {
                entry(P.i[l],P.v[l]); diag|=P.i[l]==j;
            }
            if (!diag) entry(j,0.);
        }
        for (size_t j=0;j<set.size();++j) {
            int i=set[j];
            ptr[n+j]=rows.size();
            for (int l=tp[i];l<tp[i+1];++l) entry(ti[l],tv[l]);
            entry(n+j,0.);
        }
        ptr[N]=rows.size();
        rhs.resize(N); dx.resize(N); sgn.assign(N,-1.);
        std::fill_n(sgn.begin(),n,1.);
        P.mul(x,px); A.trans(z,atz);
        for (int j=0;j<n;++j) rhs[j]=-px[j]-q[j]-atz[j];
        for (size_t j=0;j<set.size();++j) rhs[n+j]=s[set[j]];
        SymFactor F(N,ptr.data(),rows.data(),sgn.data(),end);
        if (!F.ready || !F.factor(val.data(),k==0 ? 2e-9 : 3e-10,end)) break;
        F.solve(rhs.data(),dx.data(),5);
        if (!finite(dx)) break;
        for (int j=0;j<n;++j) x[j]+=dx[j];
        for (size_t j=0;j<set.size();++j) z[set[j]]+=dx[n+j];
        A.mul(x,s);
        for (int j=0;j<n;++j) x0[j]=x[j]*D[j];
        for (int j=0;j<m;++j) {
            s[j]=b[j]-s[j];
            s0[j]=(eq[j] ? 0. : s[j]/E[j]);
            z0[j]=z[j]*E[j]/cost;
        }
        double er=orig.verify(x0,s0,z0,8.65e-9);
        if (debug>=3) std::fprintf(stderr,"     active-set correction %d: %.3g, %zu rows\n",k,er,set.size());
        if (er<=8.65e-9) {
            std::copy(x0.begin(),x0.end(),ox);
            std::copy(s0.begin(),s0.end(),os);
            std::copy(z0.begin(),z0.end(),oz);
            return true;
        }
        if (!std::isfinite(er) || (k>4 && er>last*2.)) break;
        int changed=0;
        for (int j=0;j<m;++j) if (!eq[j]) {
            if (!active[j] && s[j]<-std::max(8e-12,1e-10*(1+std::abs(b[j])))) {
                active[j]=1; ++changed;
            } else if (active[j] && z[j]<-2e-11*zs) {
                active[j]=0; ++changed;
            }
        }
        if (!changed && er>=last*.93) break;
        last=er;
    }
    return false;
}

bool polish(Original &orig, const CSC &A, const CSC &P, const Vec &b, const Vec &q,
            const Vec &D, const Vec &E, double cost, double estimate, double *ox,
            double *os, double *oz, Time end, int dbg) {
    const int n=A.n,m=A.m;
    if (n+m>300000 || A.nz()+P.nz()>2'200'000 ||
        !std::isfinite(estimate) || estimate>.006 || Clock::now()>=end) return false;
    bool poly=true;
    for (int k=0;k<orig.nb;++k) poly &= orig.blocks[5*k]<=NONNEG;
    if (poly && polish_linear(orig,A,P,b,q,D,E,cost,estimate,ox,os,oz,end,dbg)) return true;
    if (Clock::now()>=end) return false;
    Vec xa(n),za(m),s(m),z(m),rd(n),rs,values,ast(m),rawx(n),raws(m),rawz(m);
    for (int j=0;j<n;++j) xa[j]=ox[j]/D[j];
    for (int j=0;j<m;++j) za[j]=oz[j]*cost/E[j];
    A.mul(xa,s);
    for (int j=0;j<m;++j) s[j]=b[j]-s[j];
    const Vec xin=xa;
    Vec sin=s;
    if (std::max(norm(s),norm(b))>0.) {
        for (int j=0;j<m;++j) {
            const double a=os[j]*E[j], t=1+std::max(std::abs(b[j]),std::abs(s[j]));
            if (std::isfinite(a) && std::abs(a-s[j])<.008*t) sin[j]=a;
        }
    }
    const double zs=std::max(1e-6,norm(za)), ss=std::max(1.,norm(b));
    Int tp(m+1), ti(A.nz());
    Vec tv(A.nz());
    csc_transpose(n,m,A.p,A.i,A.v,tp.data(),ti.data(),tv.data());
    std::vector<Face> face;
    std::vector<Coeff> co;
    const double base = std::clamp(.24*std::sqrt(estimate),1.5e-7,.008);
    auto lin = [&](int j) {
        face.push_back(Face{ZERO,j,1,static_cast<int>(rs.size())});
        rs.push_back(za[j]);
    };
    auto mag = [](const double *x, int n) { return norm(x,n); };
    for (double cutoff: {base,base*.14,base*4.}) {
        if (Clock::now()>=end) break;
        xa=xin; s=sin; face.clear(); rs.clear();
        for (int k=0;k<orig.nb;++k) {
            const int *blk=orig.blocks.data()+5*k;
            const int kind=blk[0], j=blk[1], d=blk[2];
            if (kind==ZERO) {
                for (int l=j;l<j+d;++l) lin(l);
            } else if (kind==NONNEG) {
                for (int l=j;l<j+d;++l) {
                    const double ls=std::max(1.,std::abs(b[l]));
                    if (s[l]< -2e-9*ls || (s[l]<cutoff*ls &&
                        (za[l]>zs*1e-8 || s[l]<3e-10*ls) && s[l]*1e-6*zs < za[l]*ls+1e-13))
                        lin(l);
                }
            } else if (kind==SOC || kind==EXP) {
                double ms=mag(s.data()+j,d), mz=mag(za.data()+j,d);
                if (mz < 1e-9*zs && ms>cutoff) continue;
                if (kind==SOC) {
                    double r=0., rz=0.;
                    for (int u=1;u<d;++u) { r+=s[j+u]*s[j+u]; rz+=za[j+u]*za[j+u]; }
                    r=std::sqrt(r); rz=std::sqrt(rz);
                    if (s[j]-r>cutoff*std::max(1.,ms) && mz<5e-4*zs) continue;
                    if (ms<cutoff*std::max(1.,std::sqrt(ss)) &&
                        (za[j]-rz>.01*mz || r<1e-10 || ms<cutoff*.07)) {
                        for (int l=j;l<j+d;++l) lin(l);
                    } else if (r>1e-13) {
                        face.push_back(Face{SOC,j,d,static_cast<int>(rs.size())});
                        rs.push_back(std::max(za[j],0.));
                    }
                } else if (s[j+1]<=std::max(2e-8,cutoff*.28)*std::max(ms,1.) &&
                           (s[j]<-.1*ms || -za[j]<.02*mz) &&
                           -za[j]<.09*mz) {
                    lin(j+1);
                    if (s[j+2]<=cutoff*std::max(1.,ms) && za[j+2]>mz*1e-5) lin(j+2);
                } else if (s[j+1]>1e-15 && s[j+2]>1e-15) {
                    const double err=s[j]+s[j+1]*(std::log(s[j+1])-std::log(s[j+2]));
                    if (err< -cutoff*std::max(1.,ms) && mz<5e-4*zs) continue;
                    face.push_back(Face{EXP,j,d,static_cast<int>(rs.size())});
                    rs.push_back(std::max(0.,-za[j]));
                } else if (ms<cutoff*std::max(1.,std::sqrt(ss))) {
                    for (int l=j;l<j+d;++l) lin(l);
                }
            }
        }
        const int nf=static_cast<int>(rs.size()), N=n+nf;
        if (N==0) return false;
        Int iptr(N+1), indices, touched;
        Vec sign(N,1),rhs(N),dx(N),g(n),h(n),fit(n);
        Int seen(n,-1);
        for (int j=n;j<N;++j) sign[j]=-1.;
        double last=INFINITY;
        for (int it=0;it<7 && Clock::now()<end;++it) {
            A.mul(xa,s);
            for (int j=0;j<m;++j) s[j]=b[j]-s[j];
            std::fill(z.begin(),z.end(),0.);
            for (const Face &f:face) {
                const int j=f.off;
                const double y=rs[f.dual];
                if (f.type==ZERO) z[j]=y;
                else if (f.type==SOC) {
                    double r=0.;
                    for (int l=1;l<f.width;++l) r+=s[j+l]*s[j+l];
                    r=std::sqrt(r);
                    if (!(r>1e-25)) continue;
                    z[j]=y;
                    for (int l=1;l<f.width;++l) z[j+l]=-y*s[j+l]/r;
                } else if (s[j+1]>0. && s[j+2]>0.) {
                    z[j]=-y;
                    z[j+1]=y*(std::log(s[j+2])-std::log(s[j+1])-1.);
                    z[j+2]=y*s[j+1]/s[j+2];
                }
            }
            for (int j=0;j<n;++j) rawx[j]=D[j]*xa[j];
            for (int j=0;j<m;++j) { raws[j]=s[j]/E[j]; rawz[j]=z[j]*E[j]/cost; }
            const double err=orig.verify(rawx,raws,rawz,8.9e-9);
            if (dbg>=3) std::fprintf(stderr,"     face polish %d: %.3g (active %d)\n",it,err,nf);
            if (err<=8.9e-9) {
                std::copy(rawx.begin(),rawx.end(),ox);
                std::copy(raws.begin(),raws.end(),os);
                std::copy(rawz.begin(),rawz.end(),oz);
                return true;
            }
            if (it==6 || (it>1 && err>last*.998) || !std::isfinite(err)) break;
            last=err;
            P.mul(xa,rd);
            A.trans(z,fit);
            for (int j=0;j<n;++j) rhs[j]=-rd[j]-q[j]-fit[j];
            co.clear();
            auto add = [&](int l,int j,double a) {
                if (l>j) std::swap(l,j);
                co.push_back(Coeff{static_cast<uint64_t>(j)*N+l,a});
            };
            for (int j=0;j<N;++j) add(j,j,0.);
            for (int j=0;j<n;++j)
                for (int l=P.p[j];l<P.p[j+1] && P.i[l]<=j;++l)
                    add(P.i[l],j,P.v[l]);
            std::fill(seen.begin(),seen.end(),-1);
            bool ok=true;
            for (const Face &f:face) {
                const int j=f.off, pos=f.dual, il=n+pos;
                if (f.type==ZERO) {
                    rhs[il]=s[j];
                    for (int t=tp[j];t<tp[j+1];++t) add(ti[t],il,tv[t]);
                    continue;
                }
                touched.clear();
                auto gather = [&](int row,double a,double c) {
                    for (int t=tp[row];t<tp[row+1];++t) {
                        const int i=ti[t];
                        if (seen[i]!=pos) {
                            seen[i]=pos;
                            g[i]=h[i]=0.;
                            touched.push_back(i);
                        }
                        g[i]+=a*tv[t]; h[i]+=c*tv[t];
                    }
                };
                const double v=std::max(0.,rs[pos]);
                double curv=0.;
                if (f.type==SOC) {
                    double r=0;
                    for (int a=1;a<f.width;++a) r+=s[j+a]*s[j+a];
                    r=std::sqrt(r);
                    if (!(r>1e-25)) { ok=false; break; }
                    rhs[il]=s[j]-r;
                    gather(j,1.,0.);
                    for (int a=1;a<f.width;++a) gather(j+a,-s[j+a]/r,s[j+a]/r);
                    curv=-v/r;
                    for (int a=j+1;a<j+f.width;++a) {
                        const int cnt=tp[a+1]-tp[a];
                        if (co.size()+static_cast<size_t>(cnt)*(cnt+1)/2>2'600'000) { ok=false; break; }
                        for (int t=tp[a];t<tp[a+1];++t)
                            for (int r=tp[a];r<=t;++r) add(ti[r],ti[t],-curv*tv[t]*tv[r]);
                    }
                    if (!ok) break;
                } else {
                    if (!(s[j+1]>0. && s[j+2]>0.)) { ok=false; break; }
                    double t=std::log(s[j+2])-std::log(s[j+1]), w=s[j+1]/s[j+2];
                    rhs[il]=t*s[j+1]-s[j];
                    gather(j,-1.,0.); gather(j+1,t-1.,1.); gather(j+2,w,-w);
                    curv=v/s[j+1];
                }
                const size_t nt=touched.size();
                if (co.size()+nt*(nt+3)/2>2'600'000) { ok=false; break; }
                for (size_t t=0;t<nt;++t) {
                    const int a=touched[t];
                    add(a,il,g[a]);
                    if (curv!=0. && h[a]!=0.)
                        for (size_t u=0;u<=t;++u) add(a,touched[u],curv*h[a]*h[touched[u]]);
                }
            }
            if (!ok || !finite(rhs)) break;
            std::sort(co.begin(),co.end(),[](const Coeff &a,const Coeff &b){return a.key<b.key;});
            indices.clear(); values.clear();
            for (size_t l=0,j=0;l<co.size();) {
                uint64_t key=co[l].key;
                double val=co[l++].val;
                while (l<co.size() && co[l].key==key) val+=co[l++].val;
                while (j<=key/N) iptr[j++]=static_cast<int>(indices.size());
                indices.push_back(key%N);
                values.push_back(val);
            }
            iptr[N]=static_cast<int>(indices.size());
            SymFactor F(N,iptr.data(),indices.data(),sign.data(),end);
            if (!F.ready || !F.factor(values.data(),1e-9,end)) break;
            F.solve(rhs.data(),dx.data(),5);
            if (!finite(dx)) break;
            double alpha=1.;
            std::copy_n(dx.begin(),n,rd.begin());
            A.mul(rd,ast);
            for (const Face &f:face) if (f.type==EXP) {
                for (int l=f.off+1;l<=f.off+2;++l)
                    if (ast[l]>0.) alpha=std::min(alpha,.85*s[l]/ast[l]);
            }
            if (!(alpha>.012)) break;
            for (int j=0;j<n;++j) xa[j]+=alpha*dx[j];
            for (int j=0;j<nf;++j) rs[j]+=alpha*dx[n+j];
        }
    }
    return false;
}

// Infeasible-start homogeneous QP embedding. Return 4 for a usable
// approximate iterate; the caller may apply a separate polishing method.
int solve(Original &orig, double seconds, int mode, double fraction, double expwt,
          int eqiters, int maxit, int dbg, bool homogeneous, double reg,
          double *out_x, double *out_s, double *out_z) {
    Time end=conic::deadline(seconds);
    const int n=orig.n,m=orig.m,nb=orig.nb;
    bool exp=false,poly=true;
    for (int k=0;k<nb;++k) {
        if (orig.blocks[5*k]==PSD) return 0;
        exp |= orig.blocks[5*k]==EXP;
        poly &= orig.blocks[5*k]<=NONNEG;
    }
    Vec q=orig.q,b=orig.b,D(n),E(m),pv(orig.P.v,orig.P.v+orig.P.nz()),av(orig.A.v,orig.A.v+orig.A.nz());
    double cost;
    CSC A{orig.A.p,orig.A.i,av.data(),m,n}, P{orig.P.p,orig.P.i,pv.data(),n,n};
    equilibrate(n,m,nb,orig.blocks.data(),A.i,A.p,av.data(),P.i,P.p,pv.data(),
                b.data(),q.data(),D.data(),E.data(),&cost,eqiters);
    if (eqiters>=11) {
        const double bn=norm(b);
        if (bn>12. || (bn>0. && bn<.08)) {
            const double alpha=std::clamp(bn,1e-5,1e5);
            const double cf=std::max({1e-10,norm(q)*alpha,norm(pv)*alpha*alpha});
            if (std::isfinite(cf)) {
                for (double &v:b) v/=alpha;
                for (double &v:D) v*=alpha;
                for (double &v:E) v/=alpha;
                for (double &v:q) v*=alpha/cf;
                for (double &v:pv) v*=alpha*alpha/cf;
                cost/=cf;
            }
        }
    }
    SparseKKT sys(P,A,nb,orig.blocks,end,eqiters>=12);
    if (!sys.F->ready) return 0;
    if (dbg>=2)
        std::fprintf(stderr,"native KKT n=%d nz=%zu fill=%lld work=%lld %s tail=%d, rotated=%zu\n",sys.N,sys.value.size(),
                     static_cast<long long>(sys.F->range),static_cast<long long>(sys.F->work),
                     sys.F->dense ? "dense" : "LDL",sys.F->tail,sys.rotations.size());
    Vec x(n),s(m),z(m), x0(n),s0(m),z0(m), Px(n),Ax(m),Atz(n),rd(n),rp(m);
    Vec wx(n),wz(m), g(n),xt(n),tmpn(n),tmpm(m),rhsx(n),rhsz(m),v(m);
    Direction aff(n,m), dir(n,m), alt(n,m);
    double tau=1., kap=1.;
    int refine=(sys.F->work>20'000'000 || sys.N>150000) ? 2 : 3;
    const double bn=norm(b), qn=norm(q);
    int degree=std::max(1,sys.degree+int(homogeneous));
    double best=INFINITY, best_o=INFINITY;
    int stale=0, ncert=-10, stat=0, repairs=0;
    double polished_at=INFINITY;
    constexpr double tol=8.9e-9;
    auto copy = [&](int what) {
        if (what==1 || what==3 || what==4) {
            std::copy(x0.begin(),x0.end(),out_x);
            std::copy(s0.begin(),s0.end(),out_s);
        }
        if (what==1 || what==2 || what==4) std::copy(z0.begin(),z0.end(),out_z);
        return what;
    };
    auto certificate = [&]() {
        if (!homogeneous) return 0;
        if (orig.ba) {
            for (int j=0;j<m;++j) z0[j]=z[j]*E[j];
            if (orig.certp(z0,tol)) return copy(2);
        }
        if (orig.qa) {
            for (int j=0;j<n;++j) x0[j]=x[j]*D[j];
            for (int j=0;j<m;++j) s0[j]=s[j]/E[j];
            if (orig.certd(x0,s0,tol)) return copy(3);
        }
        return 0;
    };
    auto rebase = [&]() {
        if (!homogeneous || stat!=4 || best_o>.002 || kap>.4*tau || Clock::now()>=end ||
            !sys.degree) return false;
        for (int j=0;j<n;++j) x[j]=out_x[j]/D[j];
        for (int j=0;j<m;++j) {
            s[j]=out_s[j]*E[j];
            z[j]=out_z[j]*cost/E[j];
        }
        cone_restore(nb,sys.blocks.data(),s.data(),z.data(),3e-13);
        tau=kap=1.;
        homogeneous=false;
        degree=sys.degree;
        stale=0;
        best=INFINITY;
        reg=exp ? 7e-13 : poly ? 3e-10 : 2e-9;
        if (exp) mode=1;
        fraction=std::min(fraction,.977);
        if (dbg>=2) std::fprintf(stderr,"native: continuing near solution without embedding\n");
        return true;
    };
    if (sys.degree==0 && Clock::now()<end) {
        // The equality-constrained optimum is itself a linear KKT solve.
        // Regularization also produces useful candidate rays on singular
        // systems; neither solution nor ray is accepted without a check.
        for (int j=0;j<n;++j) rhsx[j]=-q[j];
        if (sys.scale(s,z,1.,mode,std::min(reg,3e-10),end)) {
            sys.solve(rhsx,b,x,z,6);
            for (int j=0;j<n;++j) x0[j]=D[j]*x[j];
            for (int j=0;j<m;++j) { z0[j]=E[j]*z[j]/cost; s0[j]=0.; }
            if (orig.verify(x0,s0,z0,tol)<=tol) return copy(1);
            const int c=certificate();
            if (c) return c;
        }
        std::fill(x.begin(),x.end(),0.);
        std::fill(s.begin(),s.end(),0.);
        std::fill(z.begin(),z.end(),0.);
        std::fill(x0.begin(),x0.end(),0.);
        std::fill(s0.begin(),s0.end(),0.);
    }
    if (sys.scale(s,z,1.,mode,reg,end,true)) {
        for (int j=0;j<n;++j) rhsx[j]=-q[j];
        if (P.nz()) sys.solve(rhsx,b,x,z,refine);
        else {
            sys.solve(x0,b,x,z,refine);
            sys.solve(rhsx,s0,x0,z,refine);
        }
        A.mul(x,s);
        for (int j=0;j<m;++j) s[j]=b[j]-s[j];
    } else return 0;
    cone_init(nb,sys.blocks.data(),s.data(),z.data());
    for (int k=0;k<=maxit;++k) {
        P.mul(x,Px); A.mul(x,Ax); A.trans(z,Atz);
        for (int j=0;j<n;++j) rd[j]=Px[j]+Atz[j]+q[j]*tau;
        for (int j=0;j<m;++j) rp[j]=Ax[j]+s[j]-b[j]*tau;
        const double qp=dot(q,x), bz=dot(b,z), xx=dot(x,Px);
        const double rg=qp+bz+xx/tau+kap;
        const double mu=(dot(s,z)+(homogeneous ? tau*kap : 0.))/degree;
        const double prn=norm(rp)/std::max({tau,norm(s),norm(Ax),tau*bn});
        const double drn=norm(rd)/std::max({tau,norm(Atz),norm(Px),tau*qn});
        const double gap=std::abs(xx+(qp+bz)*tau)/std::max({tau*tau,std::abs(.5*xx+qp*tau),std::abs(.5*xx+bz*tau)});
        if (dbg>=3)
            std::fprintf(stderr,"%3d native  mu=%.2g r=%.2g,%.2g gap=%.2g tau=%.2g k/t=%.2g\n",
                         k,mu,prn,drn,gap,tau,kap/tau);
        const double merit=std::max({prn,drn,gap});
        if (merit<5e-3 || (k>=3 && std::max(prn,drn)<4e-4)) {
            for (int j=0;j<n;++j) x0[j]=x[j]*(D[j]/tau);
            for (int j=0;j<m;++j) {
                s0[j]=(s[j]/tau)/E[j];
                z0[j]=z[j]*(E[j]/(cost*tau));
            }
            const double er=orig.verify(x0,s0,z0,tol);
            if (dbg>=3) std::fprintf(stderr,"     original merit %.2g\n",er);
            if (er<=tol) return copy(1);
            if (er<best_o) { stat=copy(4); best_o=er; }
            if (k>=7 && er<(exp ? 2e-6 : poly ? 9e-5 : 1e-7) && er<.02*polished_at &&
                (exp || sys.F->work>4'000'000) && Clock::now()<end) {
                polished_at=er;
                Time pe=std::min(end,conic::deadline(.065+1.5e-6*(A.nz()+P.nz())));
                if (polish(orig,A,P,b,q,D,E,cost,best_o,out_x,out_s,out_z,pe,dbg)) return 1;
            }
        }
        if (homogeneous && k>=2 && (kap>12*tau || (tau<1e-5 && kap>tau)) && k>=ncert+2) {
            const int c=certificate();
            if (c) return c;
            ncert=k;
        }
        if (!std::isfinite(merit+mu) || mu<=0. || tau<1e-100 || kap<0.) break;
        if (merit<.8*best) { best=merit; stale=0; }
        else if (kap/tau<.2 || !homogeneous) ++stale;
        if (k==maxit || Clock::now()>=end) break;
        if (stale>=16 || mu<1e-23) {
            if (rebase()) continue;
            break;
        }
        if (sys.N>150000 || sys.F->work>30'000'000)
            refine=(k<7 && merit>.005 ? 1 : merit<2e-5 ? 3 : 2);
        if (!sys.scale(s,z,mu,mode,reg,end)) {
            if (k>=5 && repairs<2 && Clock::now()<end && merit<.025 &&
                cone_restore(nb,sys.blocks.data(),s.data(),z.data(),repairs ? 2.5e-12 : 8e-14)) {
                ++repairs;
                continue;
            }
            if (rebase()) continue;
            break;
        }

        double den=1.;
        if (homogeneous) {
            for (int j=0;j<n;++j) rhsx[j]=-q[j];
            sys.solve(rhsx,b,wx,wz,refine);
            for (int j=0;j<n;++j) {
                xt[j]=x[j]/tau;
                tmpn[j]=wx[j]-xt[j];
                g[j]=q[j]+2*Px[j]/tau;
            }
            P.mul(tmpn,rhsx);
            sys.apply(wz,tmpm);
            den=kap/tau+dot(tmpn,rhsx)+dot(wz,tmpm);
            if (!(den>0.) || !std::isfinite(den)) {
                den=xx/(tau*tau)+kap/tau-dot(g,wx)-dot(b,wz);
                if (!(den>0.)) break;
            }
        }
        auto direction = [&](const Vec &v, double smu, double sc, double rho, double curve, Direction &d) {
            for (int j=0;j<n;++j) rhsx[j]=-rho*rd[j];
            for (int j=0;j<m;++j) rhsz[j]=v[j]-rho*rp[j];
            sys.solve(rhsx,rhsz,d.x,d.z,refine);
            if (homogeneous) {
                const double rr=(smu-sc)/tau;
                d.tau=(dot(g,d.x)+dot(b,d.z)+rho*rg-kap+rr+curve)/den;
                d.kap=-kap+rr-(kap/tau)*d.tau;
                for (int j=0;j<n;++j) d.x[j]+=d.tau*wx[j];
                for (int j=0;j<m;++j) d.z[j]+=d.tau*wz[j];
            }
            A.mul(d.x,d.s);
            for (int j=0;j<m;++j) d.s[j]=-rho*rp[j]-d.s[j]+b[j]*d.tau;
        };
        direction(s,0.,0.,1.,0.,aff);
        const double ap=sys.step(s,z,aff,tau,kap);
        double sig=std::min(.95,(1-ap)*(1-ap)*(1-ap));
        if (!homogeneous) sig=std::max(sig,.0001);
        if (exp) sig=std::max(sig,mode<2 ? .001 : .025);
        const double weight=std::min(1.,2.5*ap);
        double curv=0.;
        if (homogeneous && P.nz()) {
            for (int j=0;j<n;++j) tmpn[j]=aff.x[j]-xt[j]*aff.tau;
            P.mul(tmpn,rhsx);
            curv=weight*dot(tmpn,rhsx)/tau;
        }
        sys.correct(s,z,aff,sig*mu,weight,expwt,v);
        direction(v,sig*mu,weight*aff.tau*aff.kap,1-sig,curv,dir);
        const Direction *d=&dir;
        double alpha=sys.step(s,z,dir,tau,kap)*fraction;
        if (alpha<.12 || !std::isfinite(alpha)) {
            const double sig1=std::max(.13,std::min(.7,sig));
            sys.correct(s,z,aff,sig1*mu,0.,0.,v);
            direction(v,sig1*mu,0.,1-sig1,0.,alt);
            const double aa=sys.step(s,z,alt,tau,kap)*fraction;
            if (aa*(1-sig1)>1.15*alpha*(1-sig) || !std::isfinite(alpha)) {
                alpha=aa; d=&alt;
            }
            if (ap*(1-sig)*.72>alpha) {
                alpha=.84*ap; d=&aff;
            }
        }
        if (dbg>=3) std::fprintf(stderr,"     step %.3g (aff %.3g), adjusted pivots %d\n",
                                  alpha,ap,sys.F->modified);
        if (!(alpha>2e-8)) {
            if (rebase()) continue;
            break;
        }
        for (int j=0;j<n;++j) x[j]+=alpha*d->x[j];
        for (int j=0;j<m;++j) { s[j]+=alpha*d->s[j]; z[j]+=alpha*d->z[j]; }
        tau+=alpha*d->tau;
        kap+=alpha*d->kap;
    }
    int c=certificate();
    if (c) return c;
    if (stat==4 && best_o<.3*polished_at && Clock::now()<end)
        if (polish(orig,A,P,b,q,D,E,cost,best_o,out_x,out_s,out_z,end,dbg)) return 1;
    if (dbg>=2) std::fprintf(stderr,"native best original %.3g\n",best_o);
    return stat;
}

int admm(Original &o,double seconds,int dbg,int engine,int maxit,bool warm,
         double *ox,double *os,double *oz) {
    const Time end=conic::deadline(seconds);
    const int n=o.n,m=o.m,nb=o.nb;
    for (int k=0;k<nb;++k) if (o.blocks[5*k]>NONNEG) return 0;
    if (!n) return 0;
    Vec q=o.q,b=o.b,D(n),E(m),pv(o.P.v,o.P.v+o.P.nz()),av(o.A.v,o.A.v+o.A.nz());
    double cost;
    CSC A{o.A.p,o.A.i,av.data(),m,n}, P{o.P.p,o.P.i,pv.data(),n,n};
    equilibrate(n,m,nb,o.blocks.data(),A.i,A.p,av.data(),P.i,P.p,pv.data(),
                b.data(),q.data(),D.data(),E.data(),&cost,8);
    std::vector<unsigned char> equality(m,0);
    for (int k=0;k<nb;++k) if (o.blocks[5*k]==ZERO)
        std::fill_n(equality.begin()+o.blocks[5*k+1],o.blocks[5*k+2],1);
    Vec x(n),y(m),t(m),xx(n),xt(m),Ax(m),Px(n),At(n),rh(n),rz(m),zs(m),iry(m);
    Vec rr(n),dd(n),cg(n),pre(n),pv1(n),origx(n),origs(m),origz(m),diag(n);
    Vec yprev(m),xprev(n),ats(m);
    double rho=.18;
    constexpr double sigma=1e-6, eql=45., relax=1.65;
    std::unique_ptr<SparseKKT> sys;
    if (engine!=1 && n+m<620000) {
        Time until=std::min(end,conic::deadline(.08+.27*seconds));
        sys=std::make_unique<SparseKKT>(P,A,nb,o.blocks,until);
        if (!sys->F->ready || sys->F->work>120'000'000) sys.reset();
    }
    auto penalty = [&]() {
        for (int j=0;j<m;++j) {
            zs[j]=rho*(equality[j] ? eql : 1.);
            iry[j]=1/zs[j];
        }
        if (sys && !sys->factor_admm(iry,sigma,1e-12,end)) sys.reset();
        if (!sys) for (int j=0;j<n;++j) {
            double r=sigma;
            for (int l=P.p[j];l<P.p[j+1];++l) if (P.i[l]==j) r+=P.v[l];
            for (int l=A.p[j];l<A.p[j+1];++l) r+=A.v[l]*A.v[l]*zs[A.i[l]];
            diag[j]=1/std::max(r,sigma);
        }
    };
    penalty();
    if (warm) {
        for (int j=0;j<n;++j) x[j]=ox[j]/D[j];
        for (int j=0;j<m;++j) y[j]=oz[j]*cost/E[j];
    }
    A.mul(x,Ax);
    for (int j=0;j<m;++j) t[j]=equality[j] ? b[j] : std::min(b[j],Ax[j]);
    auto grad = [&](const Vec &u,Vec &v) {
        P.mul(u,v); A.mul(u,ats);
        for (int j=0;j<m;++j) ats[j]*=zs[j];
        A.trans(ats,pv1);
        for (int j=0;j<n;++j) v[j]+=sigma*u[j]+pv1[j];
    };
    double best=INFINITY, epscg=.08, est=1., dr=1., pr=1.;
    int last_polish=-80, polym=0;
    for (int k=0;k<maxit && Clock::now()<end;++k) {
        for (int j=0;j<n;++j) rh[j]=sigma*x[j]-q[j];
        for (int j=0;j<m;++j) rz[j]=t[j]-iry[j]*y[j];
        if (sys) {
            sys->solve(rh,rz,xx,xt,0);
        } else {
            for (int j=0;j<m;++j) ats[j]=rz[j]*zs[j];
            A.trans(ats,At);
            for (int j=0;j<n;++j) rh[j]+=At[j];
            grad(xx,rr);
            for (int j=0;j<n;++j) { rr[j]=rh[j]-rr[j]; pre[j]=rr[j]*diag[j]; }
            dd=pre;
            double er=dot(rr,pre);
            const double rn=norm(rr), ctol=std::max(2e-11*(1+norm(rh)),rn*epscg);
            const int steps=std::min(64,std::max(12,int(12-5*std::log10(epscg))));
            for (int u=0;u<steps && er>0 && norm(rr)>ctol;++u) {
                if ((u&7)==0 && Clock::now()>=end) return 0;
                grad(dd,cg);
                double curv=dot(dd,cg);
                if (!(curv>0)) break;
                double alpha=er/curv;
                for (int j=0;j<n;++j) { xx[j]+=alpha*dd[j]; rr[j]-=alpha*cg[j]; pre[j]=rr[j]*diag[j]; }
                double nr=dot(rr,pre), be=nr/er;
                for (int j=0;j<n;++j) dd[j]=pre[j]+be*dd[j];
                er=nr;
            }
        }
        const bool event=(k%25==24 || k==9 || k==maxit-1);
        if (event) { yprev=y; xprev=x; }
        A.mul(xx,Ax);
        for (int j=0;j<n;++j) x[j]=relax*xx[j]+(1-relax)*x[j];
        for (int j=0;j<m;++j) {
            double v=relax*Ax[j]+(1-relax)*t[j]+iry[j]*y[j];
            t[j]=equality[j] ? b[j] : std::min(v,b[j]);
            y[j]=zs[j]*(v-t[j]);
        }
        if (!event) continue;
        A.mul(x,Ax); P.mul(x,Px); A.trans(y,At);
        pr=dr=0.;
        for (int j=0;j<m;++j) pr=std::max(pr,std::abs(Ax[j]-t[j]));
        for (int j=0;j<n;++j) dr=std::max(dr,std::abs(Px[j]+q[j]+At[j]));
        pr/=1+std::max(norm(Ax),norm(t)); dr/=1+std::max({norm(Px),norm(q),norm(At)});
        est=std::max(pr,dr);
        if (dbg>=2 && k%100==99)
            std::fprintf(stderr,"ADMM %d, rp=%.2g rd=%.2g rho=%.2g (%s)\n",k,pr,dr,rho,sys?"direct":"CG");
        if (!std::isfinite(est) || !finite(x) || !finite(y)) return 0;
        if (est<.011) {
            for (int j=0;j<n;++j) origx[j]=D[j]*x[j];
            for (int j=0;j<m;++j) { origs[j]=(b[j]-t[j])/E[j]; origz[j]=E[j]*y[j]/cost; }
            const double err=o.verify(origx,origs,origz,8.7e-9);
            if (err<=8.7e-9) {
                std::copy(origx.begin(),origx.end(),ox); std::copy(origs.begin(),origs.end(),os);
                std::copy(origz.begin(),origz.end(),oz);
                return 1;
            }
            if ((err<.006 || est<.0015) && k-last_polish>=65 && polym<5 && err<.88*best) {
                last_polish=k; best=err; ++polym;
                Time until=std::min(end,conic::deadline(.055+2e-6*(A.nz()+P.nz())));
                if (polish(o,A,P,b,q,D,E,cost,std::min(.0059,err),origx.data(),
                           origs.data(),origz.data(),until,dbg)) {
                    std::copy(origx.begin(),origx.end(),ox); std::copy(origs.begin(),origs.end(),os);
                    std::copy(origz.begin(),origz.end(),oz);
                    return 1;
                }
            }
        } else if (k>=74 && (k%100==99 || k>maxit-25)) {
            for (int j=0;j<m;++j) origz[j]=E[j]*(y[j]-yprev[j]);
            if (o.certp(origz,8.8e-9)) {
                std::copy(origz.begin(),origz.end(),oz); return 2;
            }
            for (int j=0;j<n;++j) origx[j]=D[j]*(x[j]-xprev[j]);
            o.A.mul(origx,origs);
            for (double &r:origs) r=-r;
            if (o.certd(origx,origs,8.8e-9)) {
                std::copy(origx.begin(),origx.end(),ox); std::copy(origs.begin(),origs.end(),os);
                return 3;
            }
        }
        epscg=std::clamp(.28*std::sqrt(est),.00025,.1);
        if (k%75==74 && std::min(dr,pr)>1e-13) {
            double adj=std::sqrt(pr/dr);
            if (adj<.27 || adj>3.7) {
                double newrho=std::clamp(rho*std::clamp(adj,.12,8.),1e-5,1e5);
                if (newrho!=rho) { rho=newrho; penalty(); }
            }
        }
    }
    return 0;
}
} // namespace

extern "C" int fast_ipm(int n, int m, int nb, const int *blk, const int *ap, const int *ai, const double *av,
                        const int *pp, const int *pi, const double *pv, const double *q, const double *b,
                        double seconds, int mode, double fraction, double expwt, int equil, int maxit,
                        int dbg, int homogeneous, double reg, double *ox, double *os, double *oz) {
    try {
        Original orig(CSC{pp,pi,pv,n,n},CSC{ap,ai,av,m,n},q,b,nb,blk);
        return solve(orig,seconds,mode,fraction,expwt,equil,maxit,dbg,homogeneous,reg,ox,os,oz);
    } catch (const std::exception &e) {
        if (dbg>=2) std::fprintf(stderr,"native solver: %s\n",e.what());
        return 0;
    }
}

extern "C" int fast_admm(int n, int m, int nb, const int *blk, const int *ap, const int *ai, const double *av,
                         const int *pp, const int *pi, const double *pv, const double *q, const double *b,
                         double seconds, int debug, int method, int maxit, int warm,
                         double *ox, double *os, double *oz) {
    try {
        Original o(CSC{pp,pi,pv,n,n},CSC{ap,ai,av,m,n},q,b,nb,blk);
        return admm(o,seconds,debug,method,maxit,warm,ox,os,oz);
    } catch (const std::exception &e) {
        if (debug>=2) std::fprintf(stderr,"ADMM: %s\n",e.what());
        return 0;
    }
}

extern "C" int fast_simple(int n, int m, int nb, const int *blk, const int *ap, const int *ai, const double *av,
                           const int *pp, const int *pi, const double *pv, const double *q, const double *b,
                           double *ox, double *os, double *oz) {
    try {
        Original o(CSC{pp,pi,pv,n,n},CSC{ap,ai,av,m,n},q,b,nb,blk);
        return simple(o,ox,os,oz);
    } catch (...) { return 0; }
}

extern "C" int fast_check(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                          const int *pp,const int *pi,const double *pv,const double *q,const double *b,
                          int status,double *ox,double *os,double *oz) {
    try {
        Original o(CSC{pp,pi,pv,n,n},CSC{ap,ai,av,m,n},q,b,nb,blk);
        Vec x(n),s(m),z(m);
        if (status==1 || status==3) { std::copy_n(ox,n,x.begin()); std::copy_n(os,m,s.begin()); }
        if (status==1 || status==2) std::copy_n(oz,m,z.begin());
        constexpr double tol=8.65e-9;
        bool ok=(status==1 ? o.verify(x,s,z,tol)<=tol :
                 status==2 ? o.certp(z,tol) : status==3 && o.certd(x,s,tol));
        if (!ok) return 0;
        if (status==1 || status==3) { std::copy(x.begin(),x.end(),ox); std::copy(s.begin(),s.end(),os); }
        if (status==1 || status==2) std::copy(z.begin(),z.end(),oz);
        return status;
    } catch (...) { return 0; }
}

extern "C" int fast_polish(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                           const int *pp,const int *pi,const double *pv,const double *q0,const double *b0,
                           double seconds,int debug,double *x,double *s,double *z) {
    try {
        Original o(CSC{pp,pi,pv,n,n},CSC{ap,ai,av,m,n},q0,b0,nb,blk);
        for (int k=0;k<nb;++k) if (o.blocks[5*k]==PSD) return 0;
        Vec vx(x,x+n),vs(s,s+m),vz(z,z+m);
        const double est=o.verify(vx,vs,vz,8.7e-9);
        if (est<=8.7e-9) {
            std::copy(vx.begin(),vx.end(),x); std::copy(vs.begin(),vs.end(),s);
            std::copy(vz.begin(),vz.end(),z);
            return 1;
        }
        if (!std::isfinite(est) || est>.006) return 0;
        const auto until=conic::deadline(seconds);
        Vec q=q0 ? o.q : Vec(n), b=o.b, D(n),E(m), at(av,av+ap[n]),pt(pv,pv+pp[n]);
        CSC A{ap,ai,at.data(),m,n},P{pp,pi,pt.data(),n,n};
        double cost;
        equilibrate(n,m,nb,o.blocks.data(),ai,ap,at.data(),pi,pp,pt.data(),
                    b.data(),q.data(),D.data(),E.data(),&cost,8);
        return polish(o,A,P,b,q,D,E,cost,est,x,s,z,until,debug) ? 1 : 0;
    } catch (...) { return 0; }
}
