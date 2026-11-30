#include "sparse_factor.hpp"
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <queue>

extern "C" {
int box_rows(int,int,const int *,const int *,const double *,const double *,const unsigned char *,
            double *,double *,int *,int *,double *,double *,int *);
void csc_mv(int,int,const int *,const int *,const double *,const double *,double *,int);
int fast_check(int,int,int,const int *,const int *,const int *,const double *,
               const int *,const int *,const double *,const double *,const double *,
               int,double *,double *,double *);
}

namespace {
using conic::Clock;
using conic::Time;
struct Edge {
    int u,v,index;
    double a,c,lo,hi,f;
};

struct Graph {
    int N;
    std::vector<int> begin,next,now;
    std::vector<double> price,excess,distance;
    std::vector<Edge> arcs;
    Time until;
    static constexpr double etol=3e-13, ctol=2e-14;

    Graph(int n,Time e):N(n),begin(n,-1),now(n),price(n),excess(n),distance(n),until(e) {}
    void arc(Edge a) {
        int j=arcs.size()*2;
        next.push_back(begin[a.u]); begin[a.u]=j;
        next.push_back(begin[a.v]); begin[a.v]=j+1;
        arcs.push_back(a);
    }
    int to(int i) const {
        const Edge &e=arcs[i/2];
        return (i&1) ? e.u : e.v;
    }
    double cap(int i) const {
        const Edge &e=arcs[i/2];
        return (i&1) ? e.f-e.lo : e.hi-e.f;
    }
    double rc(int i) const {
        const Edge &e=arcs[i/2];
        const double c=e.c+(price[e.u]-price[e.v]);
        return (i&1) ? -c : c;
    }
    void push(int i,double d) {
        Edge &e=arcs[i/2];
        if (i&1) { e.f=std::max(e.lo,e.f-d); excess[e.v]-=d; excess[e.u]+=d; }
        else { e.f=std::min(e.hi,e.f+d); excess[e.u]-=d; excess[e.v]+=d; }
    }

    // Reverse shortest paths to all current deficit vertices.
    int global_price(double eps) {
        std::fill(distance.begin(),distance.end(),INFINITY);
        using Key=std::pair<double,int>;
        std::priority_queue<Key,std::vector<Key>,std::greater<Key>> todo;
        for (int j=0;j<N;++j) if (excess[j]<-etol) {
            distance[j]=0.; todo.emplace(0.,j);
        }
        int64_t scan=0;
        while (!todo.empty()) {
            auto [d,i]=todo.top();
            todo.pop();
            if (d!=distance[i]) continue;
            if ((++scan&2047)==0 && Clock::now()>=until) return 0;
            for (int j=begin[i];j>=0;j=next[j]) if (cap(j^1)>ctol) {
                const int l=to(j);
                const double e=d+std::max(0.,rc(j^1)+eps);
                if (e<distance[l]) {
                    distance[l]=e; todo.emplace(e,l);
                }
            }
        }
        bool blocked=false;
        for (int i=0;i<N;++i) {
            if (!std::isfinite(distance[i])) blocked|=excess[i]>etol;
            else price[i]-=distance[i];
        }
        now=begin;
        return blocked ? -1 : 1;
    }

    int refine(double eps) {
        for (int j=0;j<static_cast<int>(arcs.size());++j) {
            int i=2*j;
            const double c=rc(i);
            if (c>1e-17) i^=1;
            if (std::abs(c)>1e-17) {
                const double a=cap(i);
                if (a>ctol) push(i,a);
            }
        }
        int rs=global_price(eps);
        if (rs!=1) return rs;
        std::deque<int> todo;
        std::vector<unsigned char> queued(N);
        for (int i=0;i<N;++i) if (excess[i]>etol) {
            todo.push_back(i); queued[i]=1;
        }
        const int64_t freq=std::max<int64_t>(2048,4LL*N+arcs.size()/2);
        int64_t relabels=0,ops=0,timer=0;
        while (!todo.empty()) {
            int u=todo.front();
            todo.pop_front();
            queued[u]=0;
            while (excess[u]>etol) {
                if (++ops>=timer) {
                    if (Clock::now()>=until) return 0;
                    timer=ops+4096;
                }
                int i=now[u];
                while (i>=0 && (!(rc(i)<0.) || cap(i)<=ctol)) i=next[i];
                if (i>=0) {
                    int v=to(i);
                    double a=cap(i), d=std::min(a,excess[u]);
                    push(i,d);
                    if (!queued[v] && excess[v]>etol) {
                        queued[v]=1; todo.push_back(v);
                    }
                    now[u]=d>=a ? next[i] : i;
                } else {
                    double min=INFINITY;
                    for (int j=begin[u];j>=0;j=next[j]) if (cap(j)>ctol) min=std::min(min,rc(j));
                    if (!std::isfinite(min) || ++relabels>=freq) {
                        rs=global_price(eps);
                        if (rs!=1) return rs;
                        relabels=0;
                    } else {
                        double p=price[u]-min-eps;
                        if (p==price[u]) p=std::nextafter(p,-INFINITY);
                        price[u]=p;
                        now[u]=begin[u];
                    }
                }
            }
        }
        return 1;
    }

    void repair_prices() {
        std::vector<double> d(N,0.);
        std::vector<unsigned char> seen(N,1);
        std::deque<int> todo;
        for (int i=0;i<N;++i) todo.push_back(i);
        int64_t ops=0, lim=std::max<int64_t>(100,18LL*arcs.size());
        while (!todo.empty()) {
            int u=todo.front(); todo.pop_front(); seen[u]=0;
            for (int i=begin[u];i>=0;i=next[i]) if (cap(i)>ctol) {
                int v=to(i);
                double w=d[u]+rc(i);
                if (w<d[v]-3e-15) {
                    d[v]=w;
                    if (!seen[v]) {
                        seen[v]=1;
                        if (!todo.empty() && w<d[todo.front()]) todo.push_front(v);
                        else todo.push_back(v);
                    }
                }
            }
            if (++ops>lim || ((ops&8191)==0 && Clock::now()>=until)) return;
        }
        for (int i=0;i<N;++i) price[i]+=d[i];
    }
};

int solve(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
          const double *q,const double *b,double budget,int debug,double *x,double *s,double *z) {
    if (n<20 || m<6 || ap[n]>6LL*n || n>1600000) return 0;
    const auto until=conic::deadline(budget);
    std::vector<unsigned char> equality(m);
    for (int j=0;j<nb;++j) {
        const int *a=blk+5*j;
        if (a[0]==0) std::fill_n(equality.begin()+a[1],a[2],1);
        else if (a[0]!=1 && !(a[0]==4 && a[2]==1)) return 0;
    }
    std::vector<double> lo(n),hi(n),lc(n),uc(n),balance;
    std::vector<int> li(n),ui(n),keep(m),map(m,-1);
    int k=box_rows(n,m,ap,ai,av,b,equality.data(),lo.data(),hi.data(),li.data(),ui.data(),lc.data(),uc.data(),keep.data());
    if (k<6) return 0;
    for (int i=0;i<k;++i) {
        const int j=keep[i];
        if (!equality[j]) return 0;
        map[j]=i;
    }
    const int dummy=k;
    double bs=0,cs=0;
    long double sum=0,inf=0;
    balance.resize(k+1);
    for (int i=0;i<k;++i) {
        const double d=b[keep[i]];
        sum+=d; inf+=std::abs(d); bs=std::max(bs,std::abs(d));
        balance[i]=d;
    }
    balance[dummy]=-static_cast<double>(sum);
    bs=std::max(bs,1.);
    Graph g(k+1,until);
    g.arcs.reserve(n);
    g.next.reserve(2*n);
    for (int j=0;j<n;++j) {
        if ((j&16383)==0 && Clock::now()>=until) return 0;
        int u=dummy,v=dummy;
        double a=0.;
        bool neg=false,pos=false;
        if (lo[j]>hi[j]) return 0;
        for (int l=ap[j];l<ap[j+1];++l) {
            int r=map[ai[l]];
            if (r<0) continue;
            const double e=av[l];
            if (a && std::abs(e)!=a) return 0;
            a=std::abs(e);
            if (e<0.) { if (neg) return 0; neg=true; u=r; }
            else { if (pos) return 0; pos=true; v=r; }
        }
        if (!a) {
            x[j]=q[j]>0 ? lo[j] : q[j]<0 ? hi[j] : std::clamp(0.,lo[j],hi[j]);
            if (!std::isfinite(x[j])) return 0;
            continue;
        }
        const double u0=lo[j]*a/bs,v0=hi[j]*a/bs;
        if (std::isfinite(u0)) inf+=std::abs(u0)*bs;
        if (std::isfinite(v0)) inf+=std::abs(v0)*bs;
        double c=q[j]/a;
        if (!std::isfinite(c) || std::abs(c)>1e90) return 0;
        cs=std::max(cs,std::abs(c));
        g.arc(Edge{u,v,j,a,c,u0,v0,0.});
    }
    if (g.arcs.empty() || inf>1e20L*bs) return 0;
    if (debug>=2) std::fprintf(stderr,"flow: %d nodes, %zu arcs\n",k,g.arcs.size());
    cs=std::max(cs,1e-100);
    const double cap=2.+static_cast<double>(inf/bs);
    std::vector<int> pp(n+1,0);
    int zero=0;
    double empty=0.;
    for (int j=0;j<=k;++j) g.excess[j]=-balance[j]/bs;
    for (Edge &e:g.arcs) {
        e.c/=cs;
        if (!std::isfinite(e.lo)) e.lo=-cap;
        if (!std::isfinite(e.hi)) e.hi=cap;
        const double f=std::clamp(0.,e.lo,e.hi);
        if (f>0) g.push((&e-g.arcs.data())*2,f);
        if (f<0) g.push((&e-g.arcs.data())*2+1,-f);
        e.f=f;
    }
    auto check = [&](int status) {
        return fast_check(n,m,nb,blk,ap,ai,av,pp.data(),&zero,&empty,q,b,status,x,s,z);
    };
    auto certificate = [&]() {
        std::fill_n(z,m,0.);
        const int dg=std::isfinite(g.distance[dummy]) ? 0 : 1;
        for (int i=0;i<k;++i) z[keep[i]]=(!std::isfinite(g.distance[i]) ? 1 : 0)-dg;
        for (const Edge &e:g.arcs) {
            const int u=(!std::isfinite(g.distance[e.u]) ? 1 : 0),v=(!std::isfinite(g.distance[e.v]) ? 1 : 0);
            if (u<v && li[e.index]>=0) z[li[e.index]]=-e.a/lc[e.index];
            if (v<u && ui[e.index]>=0) z[ui[e.index]]=e.a/uc[e.index];
        }
        return check(2);
    };
    std::vector<double> gradient(n);
    for (int iter=0;iter<21 && Clock::now()<until;++iter) {
        const double eps=std::ldexp(1.,-3*(iter+1));
        const int result=g.refine(eps);
        if (result==0) return 0;
        if (result<0) return certificate();
        if (iter<7) continue;
        if (iter==12 || iter==17) g.repair_prices();
        std::fill_n(z,m,0.);
        for (int j=0;j<k;++j) z[keep[j]]=(g.price[dummy]-g.price[j])*cs;
        for (const Edge &e:g.arcs) x[e.index]=e.f*bs/e.a;
        csc_mv(n,m,ap,ai,av,z,gradient.data(),1);
        for (int j=0;j<n;++j) {
            double d=q[j]+gradient[j];
            if (d>0 && li[j]>=0) z[li[j]]=-d/lc[j];
            if (d<0 && ui[j]>=0) z[ui[j]]=-d/uc[j];
        }
        csc_mv(n,m,ap,ai,av,x,s,0);
        for (int j=0;j<m;++j) s[j]=b[j]-s[j];
        if (check(1)) return 1;
    }
    return 0;
}
} // namespace

extern "C" int fast_network(int n,int m,int nb,const int *blk,const int *ap,const int *ai,const double *av,
                            const double *q,const double *b,double seconds,int dbg,double *x,double *s,double *z) {
    try { return solve(n,m,nb,blk,ap,ai,av,q,b,seconds,dbg,x,s,z); }
    catch (...) { return 0; }
}
