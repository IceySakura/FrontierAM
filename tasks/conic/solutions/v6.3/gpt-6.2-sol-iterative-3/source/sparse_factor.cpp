#include "sparse_factor.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

extern "C" {
void scipy_dsytrf_(const char *, const int *, double *, const int *, int *,
                   double *, const int *, int *);
void scipy_dsytrs_(const char *, const int *, const int *, const double *, const int *,
                   const int *, double *, const int *, int *);
void scipy_dpotrf_(const char *, const int *, double *, const int *, int *);
void scipy_dpotrs_(const char *, const int *, const int *, const double *, const int *,
                   double *, const int *, int *);
void scipy_dsyrk_(const char *, const char *, const int *, const int *, const double *, const double *,
                  const int *, const double *, double *, const int *);
}

namespace conic {
namespace {
using Vec = std::vector<double>;

struct Buckets {
    int first;
    std::vector<int> head, pred, next, key;
    explicit Buckets(int n) : first(n), head(n+1,-1), pred(n,-1), next(n,-1), key(n,-1) {}
    void erase(int k) {
        if (key[k]<0) return;
        const int p=pred[k], q=next[k];
        if (p>=0) next[p]=q; else head[key[k]]=q;
        if (q>=0) pred[q]=p;
        key[k]=-1;
    }
    void add(int k, int d) {
        const int q=head[d];
        next[k]=q; pred[k]=-1;
        if (q>=0) pred[q]=k;
        head[d]=k; key[k]=d;
        first=std::min(first,d);
    }
    int pop() {
        const int n=static_cast<int>(key.size());
        while (first<=n && head[first]<0) ++first;
        if (first>n) return -1;
        int v=head[first];
        erase(v);
        return v;
    }
};

std::vector<int> min_degree(int n, const int *p, const int *i, Time end) {
    // Quotient graph: an eliminated vertex represents a clique on its live
    // neighbors. Approximate the external degree of that clique only once.
    std::vector<std::vector<int>> graph(n), elements(n), link(n);
    std::vector<int> deg(n), alive(n,1), weight(n), wstamp(n,-1), stamp(n,-1);
    for (int j=0;j<n;++j)
        for (int k=p[j];k<p[j+1];++k) if (i[k]!=j) ++deg[j],++deg[i[k]];
    for (int j=0;j<n;++j) graph[j].reserve(deg[j]);
    for (int j=0;j<n;++j) {
        for (int k=p[j];k<p[j+1];++k) if (i[k]!=j) {
            graph[j].push_back(i[k]); graph[i[k]].push_back(j);
        }
    }
    Buckets queue(n);
    for (int j=n-1;j>=0;--j) queue.add(j,deg[j]);
    std::vector<int> order, nb, remain;
    order.reserve(n);
    int64_t cost=0, checkpoint=0;
    for (int k=queue.pop(); k>=0; k=queue.pop()) {
        if (cost>=checkpoint) {
            if (Clock::now()>=end || cost>1'100'000'000) return {};
            checkpoint=cost+131072;
        }
        alive[k]=0;
        order.push_back(k);
        nb.clear();
        auto push = [&](int j) {
            if (alive[j] && stamp[j]!=k) {
                nb.push_back(j); stamp[j]=k;
            }
        };
        for (int j:graph[k]) push(j);
        cost+=graph[k].size();
        for (int j:link[k]) {
            cost+=elements[j].size();
            for (int v:elements[j]) push(v);
            std::vector<int>().swap(elements[j]);
        }
        std::vector<int>().swap(graph[k]);
        std::vector<int>().swap(link[k]);
        if (nb.empty()) continue;
        for (int j:nb) {
            queue.erase(j);
            cost+=link[j].size();
            for (int e:link[j]) if (!elements[e].empty()) {
                if (wstamp[e]!=k) {
                    wstamp[e]=k;
                    weight[e]=static_cast<int>(elements[e].size());
                }
                --weight[e];
            }
        }
        remain.clear();
        for (int j:nb) {
            int d=0,r=0;
            auto &g=graph[j];
            cost+=g.size();
            for (int v:g) if (alive[v] && stamp[v]!=k) g[r++]=v;
            g.resize(r);
            d+=r;
            r=0;
            auto &el=link[j];
            for (int e:el) {
                if (!elements[e].empty()) {
                    if (weight[e]>0) {
                        el[r++]=e;
                        d=std::min(n-1,d+weight[e]);
                    } else {
                        std::vector<int>().swap(elements[e]);
                    }
                }
            }
            el.resize(r);
            if (d==0) {
                // No exterior adjacency; eliminating this vertex cannot
                // add any fill outside the clique already being formed.
                alive[j]=0;
                order.push_back(j);
                std::vector<int>().swap(g);
                std::vector<int>().swap(el);
            } else {
                remain.push_back(j);
                deg[j]=d;
            }
        }
        const int s=static_cast<int>(remain.size());
        if (s>0) {
            elements[k].swap(remain);
            for (int j:elements[k]) {
                queue.add(j,std::min(n-1,deg[j]+s-1));
                if (s>1) link[j].push_back(k);
            }
            if (s==1) elements[k].clear();
        }
    }
    return order;
}

bool finite(const std::vector<double> &x) {
    for (double a:x) if (!std::isfinite(a)) return false;
    return true;
}
} // namespace

SymFactor::SymFactor(int dim, const int *ap, const int *ai, const double *sign, Time end, int ordering,
                     const std::vector<int> *hint)
    : n(dim), p(ap), i(ai), diag(n,-1), scales(n), temp(n), residual(n),
      step(n), candidate(n), check(n) {
    if (n==0) { ready=true; return; }
    for (int j=0;j<n;++j) for (int k=p[j];k<p[j+1];++k) if (i[k]==j) diag[j]=k;
    if (n<126 || (n<=4200 && 4LL*p[n]>static_cast<int64_t>(n)*n)) {
        sgn.assign(sign,sign+n); make_dense(); return;
    }
    if (hint && hint->size()==static_cast<size_t>(n)) {
        perm=*hint;
    } else if (ordering==1) {
        perm.resize(n);
        std::iota(perm.begin(),perm.end(),0);
    } else {
        perm=min_degree(n,p,i,end);
    }
    if (static_cast<int>(perm.size())!=n) return;
    pos.resize(n);
    for (int k=0;k<n;++k) pos[perm[k]]=k;
    sgn.resize(n);
    for (int k=0;k<n;++k) sgn[k]=sign[perm[k]];
    cp.assign(n+1,0);
    for (int j=0;j<n;++j) {
        int pj=pos[j];
        for (int k=p[j];k<p[j+1];++k) ++cp[1+std::max(pj,pos[i[k]])];
    }
    for (int j=0;j<n;++j) cp[j+1]+=cp[j];
    ci.resize(p[n]); src.resize(p[n]);
    curs.assign(cp.begin(),cp.begin()+n);
    for (int j=0;j<n;++j) {
        int pj=pos[j];
        for (int k=p[j];k<p[j+1];++k) {
            int r=pos[i[k]], dest=curs[std::max(pj,r)]++;
            ci[dest]=std::min(pj,r); src[dest]=k;
        }
    }
    if (symbolize(end)) ready=true;
    else if (n<=2350 && Clock::now()<end) {
        sgn.assign(sign,sign+n); make_dense();
    }
}

void SymFactor::make_dense() {
    dense=true; ready=true;
    tail=0;
    mat.resize(static_cast<size_t>(n)*n);
    workbuf.resize(static_cast<size_t>(n)*64);
    pivot.resize(n);
    range=static_cast<int64_t>(n)*(n-1)/2;
    work=static_cast<int64_t>(n)*n*n/3;
    std::vector<int>().swap(perm);
    std::vector<int>().swap(pos);
}

bool SymFactor::symbolize(Time end) {
    std::vector<int> parent(n,-1), visited(n,-1), count(n,0);
    int64_t fill=0;
    for (int k=0;k<n;++k) {
        if ((k&1023)==0 && Clock::now()>=end) return false;
        visited[k]=k;
        for (int s=cp[k];s<cp[k+1];++s) {
            int j=ci[s];
            while (visited[j]!=k) {
                visited[j]=k;
                if (parent[j]==-1) parent[j]=k;
                ++count[j];
                j=parent[j];
                ++fill;
            }
        }
        if (fill>34'000'000LL) return false;
    }
    range=fill;
    work=0;
    lp.resize(n+1);
    int64_t tnz=0, tw=0, useful=0;
    for (int j=0;j<n;++j) {
        lp[j+1]=lp[j]+count[j];
        work+=(int64_t)count[j]*(count[j]+3)/2;
    }
    // A dense Schur suffix can use level-3 BLAS and pivoted factorization.
    for (int j=n-1;j>=std::max(0,n-4300);--j) {
        const int k=n-j;
        tnz+=count[j];
        tw+=(int64_t)count[j]*(count[j]+3)/2;
        if (k>=104 && tnz>=.29*double(k)*k) {
            tail=k;
            useful=tw;
        }
    }
    if (work-useful>7'000'000'000LL || (n<=1750 && work>.135*double(n)*n*n)) return false;
    li.resize(fill); lx.resize(fill);
    std::fill(visited.begin(),visited.end(),-1);
    curs.assign(lp.begin(),lp.begin()+n);
    up.resize(n+1);
    for (int k=0;k<n;++k) {
        if ((k&1023)==0 && Clock::now()>=end) return false;
        visited[k]=k;
        int cnt=0;
        for (int s=cp[k];s<cp[k+1];++s) {
            int j=ci[s];
            while (visited[j]!=k) {
                visited[j]=k;
                li[curs[j]++]=k;
                ++cnt; j=parent[j];
            }
        }
        up[k+1]=up[k]+cnt;
    }
    ui.resize(fill);
    curs.assign(up.begin(),up.begin()+n);
    for (int j=0;j<n;++j) for (int s=lp[j];s<lp[j+1];++s) ui[curs[li[s]]++]=j;
    sy.resize(n);
    invd.resize(n);
    if (tail) {
        mat.resize(static_cast<size_t>(tail)*tail);
        workbuf.resize(static_cast<size_t>(tail)*64);
        update_p.resize(static_cast<size_t>(tail)*64);
        update_m.resize(static_cast<size_t>(tail)*64);
        pivot.resize(tail);
        const int cut=n-tail;
        lend.resize(cut);
        for (int j=0;j<cut;++j)
            lend[j]=std::lower_bound(li.begin()+lp[j],li.begin()+lp[j+1],cut)-li.begin();
    }
    return true;
}

bool SymFactor::dense_factor(int dim,const double *sign) {
    int info=0;
    constexpr char u='U';
    int side=sign[0]>0 ? 1 : -1;
    if (dim>=80) {
        bool uniform=true;
        for (int j=1;j<dim;++j) if (side*sign[j]<0) { uniform=false; break; }
        if (uniform) {
            // dpotrf works on the upper triangle. Keep the untouched lower
            // triangle as a backup for a pivoted retry.
            for (int j=0;j<dim;++j)
                for (int i=0;i<j;++i) mat[static_cast<size_t>(i)*dim+j]=mat[static_cast<size_t>(j)*dim+i];
            for (int j=0;j<dim;++j) workbuf[j]=mat[static_cast<size_t>(j)*dim+j];
            if (side<0) for (int j=0;j<dim;++j)
                for (int i=0;i<=j;++i) mat[static_cast<size_t>(j)*dim+i]*=-1;
            scipy_dpotrf_(&u,&dim,mat.data(),&dim,&info);
            if (info==0) {
                chol_sign=side;
                return true;
            }
            for (int j=0;j<dim;++j) {
                for (int i=0;i<j;++i) mat[static_cast<size_t>(j)*dim+i]=mat[static_cast<size_t>(i)*dim+j];
                mat[static_cast<size_t>(j)*dim+j]=workbuf[j];
            }
        }
    }
    chol_sign=0;
    int lw=static_cast<int>(workbuf.size());
    scipy_dsytrf_(&u,&dim,mat.data(),&dim,pivot.data(),workbuf.data(),&lw,&info);
    return info==0;
}

void SymFactor::dense_solve(int dim,double *out) {
    int one=1,info;
    constexpr char u='U';
    if (chol_sign) {
        if (chol_sign<0) for (int j=0;j<dim;++j) out[j]*=-1;
        scipy_dpotrs_(&u,&dim,&one,mat.data(),&dim,out,&dim,&info);
    } else {
        scipy_dsytrs_(&u,&dim,&one,mat.data(),&dim,pivot.data(),out,&dim,&info);
    }
}

bool SymFactor::factor(const double *v, double reg, Time end) {
    if (!ready) return false;
    values=v;
    modified=0;
    if (n==0) return true;
    for (int j=0;j<n;++j) {
        double d=(diag[j]<0 ? 0. : std::abs(v[diag[j]]));
        scales[j]=1/std::sqrt(std::max(1.,d));
    }
    if (dense) {
        std::fill(mat.begin(),mat.end(),0.);
        for (int j=0;j<n;++j) {
            double *col=mat.data()+size_t(j)*n;
            for (int k=p[j];k<p[j+1];++k) col[i[k]]=v[k]*scales[j]*scales[i[k]];
            col[j]+=reg*sgn[j];
        }
        return dense_factor(n,sgn.data());
    }
    std::fill(sy.begin(),sy.end(),0.);
    std::copy_n(lp.begin(),n,curs.begin());
    int64_t cost=0, checkpoint=0;
    const int cut=n-tail;
    for (int k=0;k<cut;++k) {
        if (cost>=checkpoint) {
            if (Clock::now()>=end) return false;
            checkpoint=cost+262144;
        }
        const double ds=scales[perm[k]];
        for (int j=cp[k];j<cp[k+1];++j) {
            const int l=ci[j];
            sy[l]=v[src[j]]*ds*scales[perm[l]];
        }
        double dk=sy[k]+reg*sgn[k];
        sy[k]=0.;
        for (int u=up[k];u<up[k+1];++u) {
            const int l=ui[u], end_l=curs[l]++;
            const double f=sy[l];
            sy[l]=0.;
            if (f!=0.) {
                for (int j=lp[l];j<end_l;++j) sy[li[j]]-=lx[j]*f;
            }
            const double g=f*invd[l];
            dk-=f*g;
            lx[end_l]=g;
            cost+=end_l-lp[l]+1;
        }
        if (sgn[k]*dk<1e-14) {
            dk=sgn[k]*std::max(5e-12,reg);
            ++modified;
        }
        if (!std::isfinite(dk)) return false;
        invd[k]=1/dk;
    }
    if (tail) {
        std::fill(mat.begin(),mat.end(),0.);
        // Compute the rectangular L block and initialize the dense
        // principal block before accumulating its Schur complement.
        for (int k=cut;k<n;++k) {
            if ((k&15)==0 && Clock::now()>=end) return false;
            const double ds=scales[perm[k]];
            double *col=mat.data()+static_cast<size_t>(k-cut)*tail;
            for (int j=cp[k];j<cp[k+1];++j) {
                int l=ci[j];
                double a=v[src[j]]*ds*scales[perm[l]];
                if (l<cut) sy[l]=a;
                else col[l-cut]=a;
            }
            col[k-cut]+=reg*sgn[k];
            for (int u=up[k];u<up[k+1];++u) {
                int l=ui[u];
                if (l>=cut) break;
                double f=sy[l];
                sy[l]=0.;
                const int stop=lend[l];
                if (f!=0.)
                    for (int j=lp[l];j<stop;++j) sy[li[j]]-=lx[j]*f;
                lx[curs[l]++]=f*invd[l];
            }
        }
        constexpr char upper='U', normal='N';
        double one=1.;
        auto flush = [&](double sign, int &k, Vec &buffer) {
            if (k) {
                scipy_dsyrk_(&upper,&normal,&tail,&k,&sign,buffer.data(),&tail,&one,mat.data(),&tail);
                k=0;
            }
        };
        int pc=0, mc=0;
        for (int j=0;j<cut;++j) {
            const int q=lend[j], r=lp[j+1], num=r-q;
            if (!num) continue;
            const double d=1/invd[j];
            if (num>std::max(36,tail/9)) {
                int &k=d<0 ? pc : mc;
                Vec &U=d<0 ? update_p : update_m;
                double *u=U.data()+static_cast<size_t>(k)*tail;
                std::fill_n(u,tail,0.);
                double sf=std::sqrt(std::abs(d));
                for (int l=q;l<r;++l) u[li[l]-cut]=lx[l]*sf;
                if (++k==64) flush(d<0 ? 1. : -1.,k,U);
            } else {
                for (int l=q;l<r;++l) {
                    double *v=mat.data()+static_cast<size_t>(li[l]-cut)*tail;
                    const double sf=lx[l]*d;
                    for (int t=q;t<=l;++t) v[li[t]-cut]-=sf*lx[t];
                }
            }
        }
        flush(1.,pc,update_p); flush(-1.,mc,update_m);
        if (!dense_factor(tail,sgn.data()+cut)) return false;
    }
    return true;
}

void SymFactor::linear(const double *b, double *x) {
    if (n==0) return;
    if (dense) {
        for (int j=0;j<n;++j) x[j]=b[j]*scales[j];
        dense_solve(n,x);
        for (int j=0;j<n;++j) x[j]*=scales[j];
    } else {
        auto &y=temp;
        for (int j=0;j<n;++j) y[j]=b[perm[j]]*scales[perm[j]];
        const int cut=n-tail;
        for (int j=0;j<cut;++j) {
            const double r=y[j];
            if (r!=0.) for (int k=lp[j];k<lp[j+1];++k) y[li[k]]-=r*lx[k];
        }
        for (int j=0;j<cut;++j) y[j]*=invd[j];
        if (tail) dense_solve(tail,y.data()+cut);
        for (int j=cut-1;j>=0;--j) {
            double r=y[j];
            for (int k=lp[j];k<lp[j+1];++k) r-=lx[k]*y[li[k]];
            y[j]=r;
        }
        for (int j=0;j<n;++j) x[perm[j]]=y[j]*scales[perm[j]];
    }
}

void SymFactor::mul(const double *x, double *y) const {
    std::fill_n(y,n,0.);
    for (int j=0;j<n;++j) {
        const double v=x[j];
        double u=0;
        for (int k=p[j];k<p[j+1];++k) {
            const int l=i[k];
            const double a=values[k];
            if (l==j) u+=a*v;
            else {
                u+=a*x[l];
                y[l]+=a*v;
            }
        }
        y[j]+=u;
    }
}

double SymFactor::solve(const double *b, double *x, int refine) {
    if (!n) return 0.;
    linear(b,x);
    auto error = [&](const double *xx,double *r) {
        mul(xx,r);
        double d=0;
        for (int j=0;j<n;++j) {
            r[j]=b[j]-r[j];
            d=std::max(d,std::abs(r[j]));
        }
        return d;
    };
    double err=0, bn=0;
    if (refine) {
        err=error(x,residual.data());
        for (int j=0;j<n;++j) bn=std::max(bn,std::abs(b[j]));
        for (int it=0;it<refine && err>3e-14*(1+bn);++it) {
            linear(residual.data(),step.data());
            for (int j=0;j<n;++j) candidate[j]=x[j]+step[j];
            const double newerr=error(candidate.data(),check.data());
            if (!(newerr<.96*err) || !finite(candidate)) break;
            std::copy_n(candidate.data(),n,x);
            std::swap(check,residual);
            err=newerr;
        }
    }
    return err;
}
} // namespace conic

extern "C" {
void *sym_new(int n, const int *p, const int *i, const double *sgn, double seconds, int ordering) {
    try {
        auto *F = new conic::SymFactor(n,p,i,sgn,conic::deadline(seconds),ordering);
        if (F->ready) return F;
        delete F;
    } catch (...) {}
    return nullptr;
}
void sym_free(void *f) { delete static_cast<conic::SymFactor *>(f); }
int sym_factor(void *f, const double *a, double reg, double seconds) {
    return static_cast<conic::SymFactor *>(f)->factor(a,reg,conic::deadline(seconds));
}
double sym_solve(void *f, const double *b, double *x, int refine) {
    return static_cast<conic::SymFactor *>(f)->solve(b,x,refine);
}
int64_t sym_work(void *f) { return static_cast<conic::SymFactor *>(f)->work; }
}
