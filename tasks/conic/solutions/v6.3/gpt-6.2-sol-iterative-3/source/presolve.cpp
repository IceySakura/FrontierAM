#include "sparse_factor.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <tuple>

extern "C" {
void csc_transpose(int,int,const int *,const int *,const double *,int *,int *,double *);
void csc_mv(int,int,const int *,const int *,const double *,const double *,double *,int);
void canonical_csc(int,int *,int *,double *);
int fast_simple(int,int,int,const int *,const int *,const int *,const double *,
                const int *,const int *,const double *,const double *,const double *,
                double *,double *,double *);
int fast_ipm(int,int,int,const int *,const int *,const int *,const double *,
             const int *,const int *,const double *,const double *,const double *,
             double,int,double,double,int,int,int,int,double,double *,double *,double *);
int fast_check(int,int,int,const int *,const int *,const int *,const double *,
               const int *,const int *,const double *,const double *,const double *,
               int,double *,double *,double *);
void scipy_dgemv_(const char *,const int *,const int *,const double *,const double *,const int *,
                  const double *,const int *,const double *,double *,const int *);
}

namespace {
using IVec = std::vector<int>;
using DVec = std::vector<double>;
using conic::Clock;
enum { ZERO, NONNEG, SOC, EXP, PSD };
struct Matrix {
    IVec p,i;
    DVec v;
};

struct AffineSet {
    IVec parent,depth;
    DVec scale,shift;
    int anchor;
    explicit AffineSet(int n):parent(n+1),depth(n+1),scale(n+1,1.),shift(n+1),anchor(n) {
        std::iota(parent.begin(),parent.end(),0);
    }
    int root(int i) {
        if (parent[i]==i) return i;
        int p=parent[i],r=root(p);
        shift[i]=std::fma(scale[i],shift[p],shift[i]);
        scale[i]*=scale[p];
        parent[i]=r;
        return r;
    }
    bool merge(int i,int j,double a,double c,double rhs) {
        int u=root(i),v=root(j);
        if (u==v) return false;
        rhs-=a*shift[i]+c*shift[j];
        a*=scale[i]; c*=scale[j];
        if (u==anchor ||
            (v!=anchor && (std::abs(c)>1e4*std::abs(a) ||
              (depth[v]<depth[u] && std::abs(a)<=1e4*std::abs(c))))) {
            std::swap(u,v); std::swap(a,c);
        }
        if (u==anchor || a==0.) return false;
        const double d=-c/a,b=rhs/a;
        if (!std::isfinite(b) || std::abs(d)>1e6 || std::abs(b)>1e80 ||
            (v!=anchor && !(std::abs(d)>=1e-6))) return false;
        parent[u]=v; scale[u]=(v==anchor ? 0. : d); shift[u]=b;
        if (depth[u]>=depth[v]) depth[v]=depth[u]+1;
        return true;
    }
};

struct Link {
    int i,j,r;
    double a,b;
};

Matrix transform(int n,int nred,const int *p,const int *i,const double *v,
                 const IVec &newcol,const IVec &newrow,const DVec &scale,const DVec *rscale) {
    Matrix x;
    x.p.assign(nred+1,0);
    for (int j=0;j<n;++j) if (newcol[j]>=0) {
        int add=0;
        for (int l=p[j];l<p[j+1];++l) add+=newrow[i[l]]>=0;
        x.p[newcol[j]+1]+=add;
    }
    for (int j=0;j<nred;++j) x.p[j+1]+=x.p[j];
    x.v.resize(x.p.back()); x.i.resize(x.p.back());
    IVec cur=x.p;
    for (int j=0;j<n;++j) if (newcol[j]>=0) {
        for (int l=p[j];l<p[j+1];++l) if (newrow[i[l]]>=0) {
            int k=cur[newcol[j]]++;
            x.i[k]=newrow[i[l]];
            x.v[k]=v[l]*scale[j]*(rscale ? (*rscale)[i[l]] : 1.);
        }
    }
    canonical_csc(nred,x.p.data(),x.i.data(),x.v.data());
    x.v.resize(x.p.back()); x.i.resize(x.p.back());
    return x;
}

int reduce(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
           const int *pp,const int *pi,const double *pv,const double *q,const double *b,
           double seconds,int debug,double *x,double *s,double *z) {
    int neq=0;
    bool exp=false;
    for (int k=0;k<nb;++k) {
        if (blk[5*k]==PSD && blk[5*k+2]>1) return 0;
        if (blk[5*k]==ZERO) neq+=blk[5*k+2];
        exp|=blk[5*k]==EXP;
    }
    if (n==0 || neq<std::min(25,std::max(6,n/12))) return 0;
    auto start=Clock::now(),end=conic::deadline(seconds);
    // Count cheap equalities before allocating transposed coefficients.
    IVec degree(m);
    for (int k=0;k<ap[n];++k) ++degree[ai[k]];
    int cheap=0;
    for (int k=0;k<nb;++k) if (blk[5*k]==ZERO) {
        const int p=blk[5*k+1],r=p+blk[5*k+2];
        for (int j=p;j<r;++j) cheap+=(degree[j]==1 || degree[j]==2);
    }
    int min_elems=std::min(36,std::max(6,n/13));
    if (cheap<min_elems) return 0;
    IVec adjp(m+1),adjidx(ap[n]);
    DVec adjval(ap[n]);
    csc_transpose(n,m,ap,ai,av,adjp.data(),adjidx.data(),adjval.data());
    std::vector<Link> links;
    links.reserve(cheap);
    IVec rowid(m,-1),colid(n,-1);
    AffineSet set(n);
    // First fix variables; then reduce two-term rows.
    for (int pass=1;pass<=2;++pass) {
        for (int k=0;k<nb;++k) if (blk[5*k]==ZERO) {
            const int p=blk[5*k+1],r=p+blk[5*k+2];
            for (int j=p;j<r;++j) if (degree[j]==pass) {
                const int l=adjp[j], u=adjidx[l], v=pass==1 ? n : adjidx[l+1];
                const double a=adjval[l],c=pass==1 ? 0. : adjval[l+1];
                if (set.merge(u,v,a,c,b[j])) rowid[j]=-2, links.push_back(Link{u,v,j,a,c});
            }
        }
    }
    if (static_cast<int>(links.size())<min_elems || Clock::now()>=end) return 0;
    IVec blkr;
    int mr=0,nr=0;
    for (int k=0;k<nb;++k) {
        const int *p=blk+5*k;
        const int lo=p[1],hi=lo+p[2],st=mr;
        for (int r=lo;r<hi;++r) if (rowid[r]!=-2) rowid[r]=mr++;
        if (mr>st) blkr.insert(blkr.end(),{p[0],st,mr-st,0,0});
    }
    for (int j=0;j<n;++j) if (set.root(j)==j) colid[j]=nr++;
    DVec shift(n),scale(n);
    for (int j=0;j<n;++j) {
        const int r=set.root(j);
        shift[j]=set.shift[j]; scale[j]=set.scale[j];
        if (!std::isfinite(shift[j]) || !std::isfinite(scale[j]) || std::abs(shift[j])>1e80 ||
            (r!=n && (std::abs(scale[j])<1e-10 || std::abs(scale[j])>1e10))) return 0;
        colid[j]=r==n ? -1 : colid[r];
    }
    DVec br(mr),qr(nr),workm(m),workn(n);
    csc_mv(n,m,ap,ai,av,shift.data(),workm.data(),0);
    for (int j=0;j<m;++j) if (rowid[j]>=0) br[rowid[j]]=b[j]-workm[j];
    csc_mv(n,n,pp,pi,pv,shift.data(),workn.data(),0);
    for (int j=0;j<n;++j) if (colid[j]>=0) qr[colid[j]]+=(q[j]+workn[j])*scale[j];
    Matrix Ar=transform(n,nr,ap,ai,av,colid,rowid,scale,nullptr);
    Matrix Pr=transform(n,nr,pp,pi,pv,colid,colid,scale,&scale);
    DVec xr(nr),sr(mr),zr(mr);
    int nblk=blkr.size()/5;
    if (debug>=2) std::fprintf(stderr,"affine elimination: n=%d->%d, m=%d->%d\n",n,nr,m,mr);
    const auto left=[&](){return std::chrono::duration<double>(end-Clock::now()).count();};
    int status=fast_simple(nr,mr,nblk,blkr.data(),Ar.p.data(),Ar.i.data(),Ar.v.data(),Pr.p.data(),
                           Pr.i.data(),Pr.v.data(),qr.data(),br.data(),xr.data(),sr.data(),zr.data());
    if (!(status>=1 && status<=3) && left()>.018) {
        status=fast_ipm(nr,mr,nblk,blkr.data(),Ar.p.data(),Ar.i.data(),Ar.v.data(),Pr.p.data(),
                        Pr.i.data(),Pr.v.data(),qr.data(),br.data(),left()*.95,0,.985,.55,8,
                        90,debug,1,exp ? 3e-12 : 1e-8,xr.data(),sr.data(),zr.data());
    }
    if (!(status>=1 && status<=3)) return 0;
    if (status!=2) {
        for (int j=0;j<n;++j) x[j]=status==1 ? shift[j] : 0.;
        for (int j=0;j<n;++j) if (colid[j]>=0) x[j]+=scale[j]*xr[colid[j]];
        std::copy_n(x,n,workn.begin());
        csc_mv(n,m,ap,ai,av,workn.data(),s,0);
        for (int j=0;j<m;++j) s[j]=(status==1 ? b[j] : 0.)-s[j];
        for (int j=0;j<m;++j) if (rowid[j]>=0) s[j]=sr[rowid[j]];
    }
    if (status!=3) {
        std::fill_n(z,m,0.);
        for (int j=0;j<m;++j) if (rowid[j]>=0) z[j]=zr[rowid[j]];
        csc_mv(n,m,ap,ai,av,z,workn.data(),1);
        if (status==1) {
            DVec px(n);
            csc_mv(n,n,pp,pi,pv,x,px.data(),0);
            for (int j=0;j<n;++j) workn[j]+=px[j]+q[j];
        }
        // Elimination rows form a forest. On a leaf the corresponding
        // multiplier is determined by stationarity in that coordinate.
        IVec head(n+1,-1),degree(n+1),edge(2*links.size()),next(edge.size());
        int counter=0;
        for (int j=0;j<static_cast<int>(links.size());++j) {
            for (int k:{links[j].i,links[j].j}) {
                edge[counter]=j; next[counter]=head[k]; head[k]=counter++; ++degree[k];
            }
        }
        std::vector<unsigned char> done(links.size(),0);
        IVec queue;
        queue.reserve(n);
        for (int j=0;j<n;++j) if (degree[j]==1) queue.push_back(j);
        for (size_t l=0;l<queue.size();++l) {
            const int j=queue[l];
            if (degree[j]!=1) continue;
            for (int k=head[j];k>=0;k=next[k]) if (!done[edge[k]]) {
                const auto &u=links[edge[k]];
                const bool first=(j==u.i);
                const double a=first ? u.a : u.b, b=first ? u.b : u.a;
                int other=first ? u.j : u.i;
                if (a==0.) return 0;
                z[u.r]=-workn[j]/a;
                if (other<n) workn[other]+=b*z[u.r];
                --degree[j]; --degree[other]; done[edge[k]]=1;
                if (other<n && degree[other]==1) queue.push_back(other);
                break;
            }
        }
    }
    return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,status,x,s,z);
}

struct Substitute {
    int row,column;
    double scale,shift,penalty;
    IVec index;
    DVec weight;
};

int eliminate_free(int n,int m,int nb,const int *blk,const int *ap,const int *ai,
                   const double *av,const int *pp,const int *pi,const double *pv,
                   const double *q,const double *b,double seconds,int debug,double *x,double *s,double *z) {
    if (n<30 || ap[n]>12LL*n+5LL*m) return 0;
    int n_eq=0,n_free=0;
    bool exp=false;
    for (int k=0;k<nb;++k) {
        const int *p=blk+5*k;
        if (p[0]==ZERO) n_eq+=p[2];
        if (p[0]==PSD && p[2]>1) return 0;
        exp|=p[0]==EXP;
    }
    const int needed=std::min(60,std::max(10,n/9));
    if (n_eq<needed) return 0;
    std::vector<unsigned char> allow(n,0),taken(m,0);
    DVec vmax(n),pdiag(n);
    for (int j=0;j<n;++j) {
        const int ncol=pp[j+1]-pp[j], nrow=ap[j+1]-ap[j];
        if (nrow<1 || nrow>5) continue;
        if (ncol!=0) {
            if (ncol!=1 || pi[pp[j]]!=j || !(pv[pp[j]]>0.) || nrow>2) continue;
            pdiag[j]=pv[pp[j]];
        }
        allow[j]=1;
        ++n_free;
        for (int l=ap[j];l<ap[j+1];++l) vmax[j]=std::max(vmax[j],std::abs(av[l]));
    }
    if (n_free<needed) return 0;
    const auto end=conic::deadline(seconds);
    IVec tp(m+1),ti(ap[n]);
    DVec tv(ap[n]);
    csc_transpose(n,m,ap,ai,av,tp.data(),ti.data(),tv.data());
    std::vector<Substitute> cut;
    IVec which(n,-1);
    for (int pass=1;pass<=3;++pass) {
        for (int k=0;k<nb;++k) if (blk[5*k]==ZERO) {
            const int u=blk[5*k+1],v=u+blk[5*k+2];
            for (int r=u;r<v;++r) {
                if (taken[r]) continue;
                int l0=tp[r],l1=tp[r+1],len=l1-l0;
                if (!len || len>9) continue;
                bool blocked=false;
                double max=0.;
                for (int l=l0;l<l1;++l) {
                    if (which[ti[l]]>=0) { blocked=true; break; }
                    max=std::max(max,std::abs(tv[l]));
                }
                if (blocked) continue;
                int best=-1;
                double score=0.;
                for (int l=l0;l<l1;++l) {
                    const int j=ti[l], degree=ap[j+1]-ap[j];
                    if (!allow[j] || (pass<3 && degree>pass)) continue;
                    if (len>5 && degree>2) continue;
                    if (pdiag[j] && len>6) continue;
                    double a=std::abs(tv[l]);
                    if (a<.08*max || a<.04*vmax[j]) continue;
                    if ((degree-1)*(len-1)>degree+len+3) continue;
                    double w=(a/max)/(degree*degree)*(pdiag[j] ? .7 : 1.);
                    if (w>score) { score=w; best=l; }
                }
                if (best<0) continue;
                const int j=ti[best];
                const double a=tv[best], value=b[r]/a;
                if (!std::isfinite(value) || std::abs(value)>1e60) continue;
                Substitute item{r,j,a,value,pdiag[j],{},{}};
                for (int l=l0;l<l1;++l) if (l!=best) {
                    allow[ti[l]]=0;
                    item.index.push_back(ti[l]);
                    item.weight.push_back(-tv[l]/a);
                }
                which[j]=cut.size();
                cut.push_back(std::move(item));
                taken[r]=1;
            }
        }
        if (Clock::now()>=end) return 0;
    }
    if (static_cast<int>(cut.size())<needed) return 0;
    int nr=0,mr=0;
    IVec pc(n,-1),pr(m,-1),spec;
    for (int j=0;j<n;++j) if (which[j]<0) pc[j]=nr++;
    for (int k=0;k<nb;++k) {
        const int *p=blk+5*k;
        int begin=mr;
        for (int r=p[1];r<p[1]+p[2];++r) if (!taken[r]) pr[r]=mr++;
        if (mr>begin) spec.insert(spec.end(),{p[0],begin,mr-begin,0,0});
    }
    DVec br(mr),qr(nr),ones(n,1.);
    for (int j=0;j<n;++j) if (pc[j]>=0) qr[pc[j]]=q[j];
    for (int j=0;j<m;++j) if (pr[j]>=0) br[pr[j]]=b[j];
    Matrix Ar,Pr=transform(n,nr,pp,pi,pv,pc,pc,ones,nullptr);
    int64_t extra=0;
    for (const auto &f:cut) if (f.penalty) extra+=f.index.size()*f.index.size();
    if (extra>4'500'000 || extra>2.5*ap[n]+1000) return 0;
    if (extra) {
        Matrix U;
        U.p.resize(nr+1);
        for (int j=0;j<nr;++j) U.p[j+1]=Pr.p[j+1]-Pr.p[j];
        for (const auto &f:cut) if (f.penalty)
            for (int j:f.index) U.p[pc[j]+1]+=f.index.size();
        for (int j=0;j<nr;++j) U.p[j+1]+=U.p[j];
        U.i.resize(U.p.back()); U.v.resize(U.p.back());
        IVec cur=U.p;
        for (int j=0;j<nr;++j) for (int l=Pr.p[j];l<Pr.p[j+1];++l) {
            int k=cur[j]++;
            U.i[k]=Pr.i[l]; U.v[k]=Pr.v[l];
        }
        for (const auto &f:cut) if (f.penalty) {
            for (size_t i=0;i<f.index.size();++i) {
                const double a=f.penalty*f.weight[i];
                for (size_t j=0;j<f.index.size();++j) {
                    int l=cur[pc[f.index[i]]]++;
                    U.i[l]=pc[f.index[j]];
                    U.v[l]=a*f.weight[j];
                }
            }
        }
        canonical_csc(nr,U.p.data(),U.i.data(),U.v.data());
        U.i.resize(U.p.back()); U.v.resize(U.p.back());
        Pr=std::move(U);
    }
    Ar.p.assign(nr+1,0);
    for (int j=0;j<n;++j) {
        int nz=0;
        for (int l=ap[j];l<ap[j+1];++l) nz+=pr[ai[l]]>=0;
        if (pc[j]>=0) Ar.p[pc[j]+1]+=nz;
        else for (int v:cut[which[j]].index) Ar.p[pc[v]+1]+=nz;
    }
    for (int j=0;j<nr;++j) Ar.p[j+1]+=Ar.p[j];
    if (Ar.p.back()>1.23*ap[n]+250) return 0;
    Ar.i.resize(Ar.p.back()); Ar.v.resize(Ar.p.back());
    IVec cursor=Ar.p;
    auto write=[&](int col,int row,double val) {
        int l=cursor[col]++;
        Ar.i[l]=row; Ar.v[l]=val;
    };
    for (int j=0;j<n;++j) {
        if (pc[j]>=0) {
            for (int l=ap[j];l<ap[j+1];++l) if (pr[ai[l]]>=0)
                write(pc[j],pr[ai[l]],av[l]);
        } else {
            const auto &u=cut[which[j]];
            const double lg=q[j]+u.penalty*u.shift;
            for (size_t t=0;t<u.index.size();++t) qr[pc[u.index[t]]]+=lg*u.weight[t];
            for (int l=ap[j];l<ap[j+1];++l) if (pr[ai[l]]>=0) {
                const int r=pr[ai[l]];
                const double a=av[l];
                br[r]-=a*u.shift;
                for (size_t t=0;t<u.index.size();++t) write(pc[u.index[t]],r,a*u.weight[t]);
            }
        }
    }
    canonical_csc(nr,Ar.p.data(),Ar.i.data(),Ar.v.data());
    Ar.i.resize(Ar.p.back()); Ar.v.resize(Ar.p.back());
    auto secs=std::chrono::duration<double>(end-Clock::now()).count();
    if (secs<.018) return 0;
    DVec xr(nr),sr(mr),zr(mr);
    if (debug>=2) std::fprintf(stderr,"short-row substitution: %d -> %d variables\n",n,nr);
    const int st=fast_ipm(nr,mr,spec.size()/5,spec.data(),Ar.p.data(),Ar.i.data(),Ar.v.data(),
                          Pr.p.data(),Pr.i.data(),Pr.v.data(),qr.data(),br.data(),secs*.96,
                          0,.985,.55,8,90,debug,1,exp ? 3e-12 : 1e-8,xr.data(),sr.data(),zr.data());
    if (st<1 || st>3) return 0;
    if (st!=2) {
        for (int j=0;j<n;++j) if (pc[j]>=0) x[j]=xr[pc[j]];
        for (const auto &f:cut) {
            double a=st==1 ? f.shift : 0.;
            for (size_t j=0;j<f.index.size();++j) a+=f.weight[j]*x[f.index[j]];
            x[f.column]=a;
        }
        for (int j=0;j<m;++j) s[j]=pr[j]>=0 ? sr[pr[j]] : 0.;
    }
    if (st!=3) {
        for (int j=0;j<m;++j) z[j]=pr[j]>=0 ? zr[pr[j]] : 0.;
        for (const auto &f:cut) {
            double a=st==1 ? (q[f.column]+f.penalty*x[f.column]) : 0.;
            for (int l=ap[f.column];l<ap[f.column+1];++l) a+=av[l]*z[ai[l]];
            z[f.row]=-a/f.scale;
        }
    }
    return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,st,x,s,z);
}

int low_rank(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
             const int *pp,const int *pi,const double *pv,const double *q,const double *b,
             double seconds,int debug,double *x,double *s,double *z) {
    if (n<180 || n>23000 || pp[n]<std::min(185000.,.22*double(n)*n) ||
        pp[n]<14LL*n) return 0;
    for (int k=0;k<nb;++k) if (blk[5*k]==PSD && blk[5*k+2]>1) return 0;
    auto end=conic::deadline(seconds);
    auto detect=conic::deadline(std::min(.22,.05+.07*seconds));
    DVec diag(n),v(n),L;
    std::vector<unsigned char> taken(n);
    for (int i=0;i<n;++i) {
        auto j=std::lower_bound(pi+pp[i],pi+pp[i+1],i);
        if (j!=pi+pp[i+1] && *j==i) diag[i]=pv[j-pi];
    }
    const double mx=std::max_element(diag.begin(),diag.end())[0];
    if (!(mx>0.)) return 0;
    const double target=9e-14*mx;
    const int maxrank=std::min({180,n/3,2'600'000/n});
    L.reserve(static_cast<size_t>(maxrank)*n);
    double residual;
    int r=0;
    constexpr char normal='N';
    for (;r<=maxrank;++r) {
        auto it=std::max_element(diag.begin(),diag.end());
        residual=*it;
        if (residual<=target) break;
        if (r==maxrank || (r==44 && residual>.17*mx) || Clock::now()>=detect) return 0;
        int p=it-diag.begin();
        std::fill(v.begin(),v.end(),0.);
        for (int j=pp[p];j<pp[p+1];++j) v[pi[j]]=pv[j];
        if (r) {
            const int one=1;
            const double plus=1.,minus=-1.;
            scipy_dgemv_(&normal,&n,&r,&minus,L.data(),&n,L.data()+p,&n,&plus,v.data(),&one);
        }
        if (!(v[p]>target*.25)) return 0;
        const double s=1/std::sqrt(v[p]);
        for (int j=0;j<n;++j) {
            double u=taken[j] ? 0. : s*v[j];
            diag[j]=std::fma(-u,u,diag[j]);
            L.push_back(u);
        }
        taken[p]=1;
        diag[p]=0.;
    }
    if (!r || residual>target) return 0;
    if (debug>=2) std::fprintf(stderr,"Hessian factor: %d variables, numerical rank %d\n",n,r);
    const int N=n+r,M=m+r;
    Matrix A,P;
    A.p.resize(N+1);
    A.i.reserve(ap[n]+static_cast<size_t>(n)*r+r);
    A.v.reserve(A.i.capacity());
    auto push=[&](int i,double a) { A.i.push_back(i); A.v.push_back(a); };
    for (int j=0;j<n;++j) {
        A.p[j]=A.i.size();
        for (int l=ap[j];l<ap[j+1];++l) push(ai[l],av[l]);
        for (int l=0;l<r;++l) {
            double a=L[static_cast<size_t>(l)*n+j];
            if (a!=0.) push(m+l,a);
        }
    }
    for (int j=0;j<r;++j) {
        A.p[n+j]=A.i.size();
        push(m+j,-1.);
    }
    A.p[N]=A.i.size();
    P.p.resize(N+1);
    P.i.resize(r); P.v.assign(r,1.);
    for (int j=0;j<r;++j) { P.p[n+j+1]=j+1; P.i[j]=n+j; }
    IVec B(blk,blk+5*nb);
    B.insert(B.end(),{ZERO,m,r,0,0});
    DVec qr(N),br(M),xx(N),ss(M),zz(M);
    std::copy_n(q,n,qr.begin()); std::copy_n(b,m,br.begin());
    const double work=std::chrono::duration<double>(end-Clock::now()).count();
    if (work<.027) return 0;
    int st=fast_ipm(N,M,nb+1,B.data(),A.p.data(),A.i.data(),A.v.data(),
                    P.p.data(),P.i.data(),P.v.data(),qr.data(),br.data(),work*.96,
                    0,.986,.55,8,85,debug,1,1e-9,xx.data(),ss.data(),zz.data());
    if (st<1 || st>3) return 0;
    if (st!=2) { std::copy_n(xx.begin(),n,x); std::copy_n(ss.begin(),m,s); }
    if (st!=3) std::copy_n(zz.begin(),m,z);
    return fast_check(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,st,x,s,z);
}
} // namespace

extern "C" int fast_reduce(int n,int m,int nb,const int *blk,const int *ap,const int *ai,
                           const double *av,const int *pp,const int *pi,const double *pv,
                           const double *q,const double *b,double seconds,int debug,
                           double *x,double *s,double *z) {
    try {
        const auto end=conic::deadline(seconds);
        int st=reduce(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,seconds,debug,x,s,z);
        if (st) return st;
        const double left=std::chrono::duration<double>(end-Clock::now()).count();
        if (left>.055)
            return eliminate_free(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,left,debug,x,s,z);
        return 0;
    } catch (...) { return 0; }
}

extern "C" int fast_low_rank(int n,int m,int nb,const int *blk,const int *ap,const int *ai,
                             const double *av,const int *pp,const int *pi,const double *pv,
                             const double *q,const double *b,double seconds,int debug,
                             double *x,double *s,double *z) {
    try { return low_rank(n,m,nb,blk,ap,ai,av,pp,pi,pv,q,b,seconds,debug,x,s,z); }
    catch (...) { return 0; }
}
