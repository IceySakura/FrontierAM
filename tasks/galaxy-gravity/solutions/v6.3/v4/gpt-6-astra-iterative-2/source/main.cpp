#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <sys/stat.h>
#include <sys/resource.h>
#include <vector>

constexpr double EPS2 = 0.0001;
using V = double __attribute__((vector_size(32)));
static inline V vsqrt(V x) { return (V)_mm256_sqrt_pd((__m256d)x); }
static inline V splat(double x) { return V{x,x,x,x}; }
static inline double hsum(V x) {
    __m128d a = _mm_add_pd(_mm256_castpd256_pd128((__m256d)x),
                         _mm256_extractf128_pd((__m256d)x,1));
    return _mm_cvtsd_f64(_mm_add_sd(a,_mm_unpackhi_pd(a,a)));
}
static inline V load(const double* p) { return (V)_mm256_loadu_pd(p); }
static inline void store(double* p, V x) { _mm256_storeu_pd(p,(__m256d)x); }
static inline V invsqrt(V r2) {
    return splat(1)/vsqrt(r2);
}
static double cpu_time() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}
static double env_double(const char* name, double fallback) {
    const char* p = getenv(name);
    return p ? atof(p) : fallback;
}
static double rotation[3][3]={{1,0,0},{0,1,0},{0,0,1}};
static double flattening=1;
static bool uniform_masses=true;
static double common_mass=1;
static volatile double kernel_sink=0;
constexpr int nterms(int p) { return (p+1)*(p+2)*(p+3)/6; }
#include "kernels.h"

struct Particle {
    double x[3], m;
    int id;
};
struct Node {
    double c[3], r, mass, rms, acceleration;
    int begin, end, child[8], nc, mi;
    bool source_leaf;
    bool leaf() const { return nc==0; }
};
template<int P> class Solver {
    static constexpr int NM = nterms(P);
    static constexpr int FM = nterms(P-1);
    static constexpr int HM = P*P;
    static constexpr int HIGH = NM-FM;
    static constexpr int NL = nterms(P);
    std::vector<Particle> pts;
    std::vector<Node> nodes;
    std::vector<double> x,y,z,m,ax,ay,az;
    std::vector<int> original;
    std::vector<double> moments,high_moments,harmonic_moments;
    std::vector<double> powers;
    double binomial[P+1][P+1]{};
    std::array<std::array<int,3>,NL> exponent;
    int indices[P+1][P+1][P+1];
    int n,nn=1,leaf_size,target_leaf;
    double theta,tolerance;
    long long far_count=0,near_count=0,pair_count=0,point_count=0;
    bool profile=getenv("GALAXY_VERBOSE")!=nullptr;
    bool harmonic=P>=8 && env_double("GALAXY_HARMONIC",1)>0;
    bool use_power=env_double("GALAXY_POWER",1)>0;
    bool aos=env_double("GALAXY_AOS",1)>0;
    int direct_pair_limit=(int)env_double("GALAXY_PAIR_LIMIT",P<=12?1100:2200);
    int direct_point_limit=(int)env_double("GALAXY_POINT_LIMIT",P<=12?320:600);
    double correction_factor=env_double("GALAXY_CORRECTION_FACTOR",16);
    double low_correction_factor=env_double("GALAXY_LOW_CORRECTION_FACTOR",flattening<.06?.1:.5);
    double timing[7]{};
    bool estimates_ready=false;
    double budget=env_double("GALAXY_CPU_LIMIT_S",0);
    bool automatic=budget>0 && !getenv("GALAXY_TOLERANCE");
    struct Costs {
        double full,fast,faster,pfull,pfast,pfaster,direct,shift,evaluate;
    } costs{};
    std::vector<double> node_work;
    double total_work=0,done_work=0,last_work=0,last_cpu=0,output_reserve=0;
    int completed_nodes=0;
    int moment_stride() const { return aos?-FM:nn; }
    int harmonic_stride() const { return aos?-HM:nn; }
    size_t moment_index(int id, int coefficient) const {
        return aos?(size_t)id*FM+coefficient:(size_t)coefficient*nn+id;
    }
    double get_moment(int id, int k) const {
        if(k<FM) return moments[moment_index(id,k)];
        k-=FM;
        return high_moments[aos?(size_t)id*HIGH+k:(size_t)k*nn+id];
    }
    void set_moment(int id, int k, double value) {
        if(k<FM) moments[moment_index(id,k)]=value;
        else {
            k-=FM;
            high_moments[aos?(size_t)id*HIGH+k:(size_t)k*nn+id]=value;
        }
    }

    int build(int begin, int end, bool active=true) {
        int id=nodes.size();
        nodes.emplace_back();
        Node v{};
        v.begin=begin; v.end=end; v.nc=0;
        v.mi=active?nn++:-1;
        v.source_leaf=end-begin<=leaf_size;
        double lo[3]={INFINITY,INFINITY,INFINITY};
        double hi[3]={-INFINITY,-INFINITY,-INFINITY};
        for(int i=begin;i<end;++i) {
            v.mass+=pts[i].m;
            for(int k=0;k<3;++k) {
                v.c[k]+=pts[i].m*pts[i].x[k];
                lo[k]=std::min(lo[k],pts[i].x[k]);
                hi[k]=std::max(hi[k],pts[i].x[k]);
            }
        }
        for(int k=0;k<3;++k) v.c[k]/=v.mass;
        double r2=0;
        for(int i=begin;i<end;++i) {
            double d2=0;
            for(int k=0;k<3;++k) {
                double d=pts[i].x[k]-v.c[k]; d2+=d*d;
            }
            r2=std::max(r2,d2);
            v.rms+=pts[i].m*d2;
        }
        v.r=std::sqrt(r2);
        v.rms=std::sqrt(v.rms/v.mass);
        if(end-begin>target_leaf) {
            std::array<std::pair<int,int>,8> ranges;
            ranges[0]={begin,end};
            int count=1;
            double max_span=std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]});
            for(int dim=0;dim<3;++dim) {
                if(hi[dim]-lo[dim]<0.5*max_span) continue;
                double split=(lo[dim]+hi[dim])*0.5;
                for(int k=count-1;k>=0;--k) {
                    auto [a,b]=ranges[k];
                    int mid=std::partition(pts.begin()+a,pts.begin()+b,
                        [dim,split](const Particle& p) { return p.x[dim]<split; })-pts.begin();
                    ranges[2*k]={a,mid}; ranges[2*k+1]={mid,b};
                }
                count*=2;
            }
            for(int k=0;k<count;++k) {
                auto [a,b]=ranges[k];
                if(a<b && b-a<end-begin) v.child[v.nc++]=build(a,b,active&&!v.source_leaf);
            }
            if(v.nc==0) {
                int mid=(begin+end)/2;
                v.child[v.nc++]=build(begin,mid,active&&!v.source_leaf);
                v.child[v.nc++]=build(mid,end,active&&!v.source_leaf);
            }
        }
        nodes[id]=v;
        return id;
    }
    void initialize_indices() {
        for(int p=0;p<=P;++p) {
            binomial[p][0]=1;
            for(int k=1;k<=p;++k) binomial[p][k]=binomial[p][k-1]*(p+1-k)/k;
        }
        int idx=0;
        for(int d=0;d<=P;++d)
            for(int i=d;i>=0;--i)
                for(int j=d-i;j>=0;--j) {
                    int k=d-i-j;
                    exponent[idx]={i,j,k};
                    indices[i][j][k]=idx++;
                }
    }
    void assign_sources(int id, bool active=true) {
        Node& v=nodes[id];
        v.mi=active?nn++:-1;
        v.source_leaf=v.end-v.begin<=leaf_size;
        for(int k=0;k<v.nc;++k) assign_sources(v.child[k],active&&!v.source_leaf);
    }
    void scalar_monomials(double dx,double dy,double dz,double* mon) {
        double xx[P+1],yy[P+1],zz[P+1];
        xx[0]=yy[0]=zz[0]=1;
        for(int i=1;i<=P;++i) {
            xx[i]=xx[i-1]*dx/i; yy[i]=yy[i-1]*dy/i; zz[i]=zz[i-1]*dz/i;
        }
        for(int i=0;i<NL;++i) {
            auto e=exponent[i];
            mon[i]=xx[e[0]]*yy[e[1]]*zz[e[2]];
        }
    }
    void upward(int id) {
        const Node& v=nodes[id];
        int mi=v.mi;
        if(v.source_leaf) {
            V sum[NM]{}, mon[NM];
            int i=v.begin;
            for(;i+4<=v.end;i+=4) {
                monomials<P>(splat(v.c[0])-load(&x[i]),splat(v.c[1])-load(&y[i]),
                               splat(v.c[2])-load(&z[i]),mon);
                V mass=load(&m[i]);
                for(int k=0;k<NM;++k) sum[k]+=mass*mon[k];
            }
            for(int k=0;k<NM;++k) set_moment(mi,k,hsum(sum[k]));
            for(;i<v.end;++i) {
                double monscalar[NL];
                scalar_monomials(v.c[0]-x[i],v.c[1]-y[i],v.c[2]-z[i],monscalar);
                for(int k=0;k<NM;++k) set_moment(mi,k,get_moment(mi,k)+m[i]*monscalar[k]);
            }
        } else {
            double sum[NM]{};
            for(int ci=0;ci<v.nc;++ci) {
                int ch=v.child[ci];
                upward(ch);
                const Node& w=nodes[ch];
                double child[NM];
                for(int b=0;b<NM;++b) child[b]=get_moment(w.mi,b);
                m2m_kernel<P>(child,v.c[0]-w.c[0],v.c[1]-w.c[1],v.c[2]-w.c[2],sum);
            }
            for(int b=0;b<NM;++b) set_moment(mi,b,sum[b]);
        }
        moments[moment_index(mi,0)]=v.mass;
        for(int k=1;k<=3;++k) moments[moment_index(mi,k)]=0;
    }
    void reduce_moments() {
        if(!harmonic) return;
        harmonic_moments.resize((size_t)HM*nn);
        int hindex[FM],count=0;
        for(int k=0;k<FM;++k) if(exponent[k][2]<2) hindex[k]=count++;
        struct Reduction {int from,to;double factor;};
        std::vector<Reduction> reduction;
        for(int k=0;k<FM;++k) {
            auto a=exponent[k];
            int h=a[2]/2;
            double binomial=(h%2)?-1:1;
            for(int j=0;j<=h;++j) {
                int dest=hindex[indices[a[0]+2*j][a[1]+2*(h-j)][a[2]%2]];
                reduction.push_back({k,dest,binomial});
                binomial*=double(h-j)/(j+1);
            }
        }
        if(aos) {
            for(int i=0;i<nn;++i) {
                const double* src=&moments[(size_t)i*FM];
                double* dst=&harmonic_moments[(size_t)i*HM];
                for(auto r:reduction) dst[r.to]+=r.factor*src[r.from];
            }
        } else {
            for(auto r:reduction) {
                double* dst=&harmonic_moments[(size_t)r.to*nn];
                const double* src=&moments[(size_t)r.from*nn];
                for(int i=0;i<nn;++i) dst[i]+=r.factor*src[i];
            }
        }
    }
    void compute_powers() {
        if(!use_power) return;
        powers.resize((size_t)nn*2*(P+1));
        for(int i=0;i<nn;i+=4) {
            V pp[2*(P+1)]{};
            multipole_powers<P>(moments.data(),moment_stride(),
                                high_moments.data(),aos?-HIGH:nn,i,pp);
            for(int j=0;j<std::min(4,nn-i);++j)
                for(int k=0;k<2*(P+1);++k)
                    powers[(size_t)(i+j)*2*(P+1)+k]=pp[k][j];
        }
        if constexpr(P%2) {
            for(const Node& s:nodes) if(s.mi>=0)
                powers[(size_t)s.mi*2*(P+1)+2*P+1]=s.r*powers[(size_t)s.mi*2*(P+1)+2*P];
        }
    }
    template<bool Equal> void direct_impl(int id, const std::vector<int>& src) {
        const Node& v=nodes[id];
        double mass_scale=Equal?common_mass:1;
        int i=v.begin;
        for(;i+4<=v.end;i+=4) {
            V xx=load(&x[i]), yy=load(&y[i]), zz=load(&z[i]);
            V fx{},fy{},fz{};
            for(int sid:src) {
                const Node& s=nodes[sid];
                for(int j=s.begin;j<s.end;++j) {
                    V dx=splat(x[j])-xx,dy=splat(y[j])-yy,dz=splat(z[j])-zz;
                    V r2=dx*dx+dy*dy+dz*dz+splat(EPS2);
                    V f=(Equal?splat(1):splat(m[j]))/(r2*vsqrt(r2));
                    fx+=dx*f; fy+=dy*f; fz+=dz*f;
                }
            }
            for(int k=0;k<4;++k) {
                ax[i+k]+=mass_scale*fx[k];ay[i+k]+=mass_scale*fy[k];az[i+k]+=mass_scale*fz[k];
            }
        }
        int count=v.end-i;
        if(!count) return;
        static const uint64_t masks[4][4] __attribute__((aligned(32))) = {
            {0,0,0,0},{~0ULL,0,0,0},{~0ULL,~0ULL,0,0},{~0ULL,~0ULL,~0ULL,0}};
        auto source_vector=[count](int size) {return count*((size+3)&~3)*112 < size*400;};
        for(int target=i;target<v.end;++target) {
            V xx=splat(x[target]),yy=splat(y[target]),zz=splat(z[target]);
            V fx{},fy{},fz{};
            for(int sid:src) {
                const Node& s=nodes[sid];
                if(!source_vector(s.end-s.begin)) continue;
                int j=s.begin;
                for(;j+4<=s.end;j+=4) {
                    V dx=load(&x[j])-xx,dy=load(&y[j])-yy,dz=load(&z[j])-zz;
                    V r2=dx*dx+dy*dy+dz*dz+splat(EPS2);
                    V f=(Equal?splat(1):load(&m[j]))/(r2*vsqrt(r2));
                    fx+=dx*f;fy+=dy*f;fz+=dz*f;
                }
                if(j<s.end) {
                    V dx=load(&x[j])-xx,dy=load(&y[j])-yy,dz=load(&z[j])-zz;
                    V r2=dx*dx+dy*dy+dz*dz+splat(EPS2);
                    V f=(Equal?splat(1):load(&m[j]))/(r2*vsqrt(r2));
                    __m256i mask=_mm256_load_si256((const __m256i*)masks[s.end-j]);
                    f=(V)_mm256_and_pd((__m256d)f,_mm256_castsi256_pd(mask));
                    fx+=dx*f;fy+=dy*f;fz+=dz*f;
                }
            }
            ax[target]+=mass_scale*hsum(fx);
            ay[target]+=mass_scale*hsum(fy);
            az[target]+=mass_scale*hsum(fz);
        }
        V xx=load(&x[i]),yy=load(&y[i]),zz=load(&z[i]),fx{},fy{},fz{};
        for(int sid:src) {
            const Node& s=nodes[sid];
            if(source_vector(s.end-s.begin)) continue;
            for(int j=s.begin;j<s.end;++j) {
                V dx=splat(x[j])-xx,dy=splat(y[j])-yy,dz=splat(z[j])-zz;
                V r2=dx*dx+dy*dy+dz*dz+splat(EPS2);
                V f=(Equal?splat(1):splat(m[j]))/(r2*vsqrt(r2));
                fx+=dx*f;fy+=dy*f;fz+=dz*f;
            }
        }
        for(int k=0;k<count;++k) {
            ax[i+k]+=mass_scale*fx[k];ay[i+k]+=mass_scale*fy[k];az[i+k]+=mass_scale*fz[k];
        }
    }
    void direct(int id,const std::vector<int>& src) {
        if(uniform_masses && P>=14) direct_impl<true>(id,src);
        else direct_impl<false>(id,src);
    }
    template<int Q> void harmonic_far(int id,const std::vector<int>& src,double* local,double* hl) {
        const Node& v=nodes[id];
        int ns=src.size();
        for(int k=0;k<ns;k+=4) {
            int ids[4]{};
            V dx{},dy{},dz{};
            for(int j=0;j<4;++j) {
                if(k+j<ns) {
                    const Node& s=nodes[src[k+j]];
                    ids[j]=s.mi;
                    dx[j]=v.c[0]-s.c[0];dy[j]=v.c[1]-s.c[1];dz[j]=v.c[2]-s.c[2];
                } else dx[j]=1;
            }
            harmonic_m2l<P>(harmonic_moments.data(),harmonic_stride(),ids,dx,dy,dz,hl);
            correction_m2l<Q>(moments.data(),moment_stride(),ids,dx,dy,dz,local);
        }
    }
    void far(int id, std::vector<int>& src, double* local) {
        if(src.empty()) return;
        const Node& v=nodes[id];
        std::vector<int> hsrc,lsrc,ssrc;
        if(harmonic) {
            for(int sid:src) {
                const Node& s=nodes[sid];
                double dx=v.c[0]-s.c[0],dy=v.c[1]-s.c[1],dz=v.c[2]-s.c[2];
                double d2=dx*dx+dy*dy+dz*dz;
                if(accurate_correction(v.r+s.rms,d2,s.mass,v.acceleration)) {
                    if(accurate_low_correction(v.r+s.rms,d2,s.mass,v.acceleration)) lsrc.push_back(sid);
                    else hsrc.push_back(sid);
                }
                else ssrc.push_back(sid);
            }
            // Fill otherwise idle SIMD lanes by upgrading to the higher-order kernel.
            while(ssrc.size()%4 && !hsrc.empty()) {ssrc.push_back(hsrc.back());hsrc.pop_back();}
            while(ssrc.size()%4 && !lsrc.empty()) {ssrc.push_back(lsrc.back());lsrc.pop_back();}
            while(hsrc.size()%4 && !lsrc.empty()) {hsrc.push_back(lsrc.back());lsrc.pop_back();}
        }
        const std::vector<int>& full=harmonic?ssrc:src;
        int ns=full.size();
        for(int k=0;k<ns;k+=4) {
            int ids[4];
            V dx{},dy{},dz{};
            for(int j=0;j<4;++j) {
                int sid=(k+j<ns)?full[k+j]:0;
                ids[j]=(k+j<ns)?nodes[sid].mi:0;
                if(k+j<ns) {
                    dx[j]=v.c[0]-nodes[sid].c[0];
                    dy[j]=v.c[1]-nodes[sid].c[1];
                    dz[j]=v.c[2]-nodes[sid].c[2];
                } else dx[j]=1;
            }
            m2l_kernel<P>(moments.data(),moment_stride(),ids,dx,dy,dz,local);
        }
        if(harmonic) {
            if(!hsrc.empty() || !lsrc.empty()) {
                double hl[NL]{};
                harmonic_far<P-4>(id,hsrc,local,hl);
                harmonic_far<P-6>(id,lsrc,local,hl);
                for(int k=1;k<NL;++k) {
                    auto a=exponent[k];
                    if(a[2]>=2)
                        hl[k]=-hl[indices[a[0]+2][a[1]][a[2]-2]]
                              -hl[indices[a[0]][a[1]+2][a[2]-2]];
                    local[k]+=hl[k];
                }
            }
        }
    }
    void point(int id, const std::vector<int>& src) {
        if(src.empty()) return;
        const Node& v=nodes[id];
        point_count+=(long long)(v.end-v.begin)*src.size();
        for(int i=v.begin;i<v.end;i+=4) {
            V xx=load(&x[i]),yy=load(&y[i]),zz=load(&z[i]);
            V fx{},fy{},fz{};
            for(int sid:src) {
                const Node& s=nodes[sid];
                V dx=xx-splat(s.c[0]),dy=yy-splat(s.c[1]),dz=zz-splat(s.c[2]);
                bool hs=false;
                if constexpr(P>=8) {
                    V r2=dx*dx+dy*dy+dz*dz;
                    double d2=std::min({r2[0],r2[1],r2[2],r2[3]});
                    bool low=harmonic && accurate_low_correction(s.rms,d2,s.mass,v.acceleration);
                    bool high=P==12 && harmonic && accurate_correction(s.rms,d2,s.mass,v.acceleration);
                    if(low || high) {
                        harmonic_m2p<P>(harmonic_moments.data(),harmonic_stride(),s.mi,dx,dy,dz,fx,fy,fz);
                        if(low) correction_m2p<P-6>(moments.data(),moment_stride(),s.mi,dx,dy,dz,fx,fy,fz);
                        else correction_m2p<P-4>(moments.data(),moment_stride(),s.mi,dx,dy,dz,fx,fy,fz);
                        hs=true;
                    }
                }
                if(!hs) m2p_kernel<P>(moments.data(),moment_stride(),s.mi,dx,dy,dz,fx,fy,fz);
            }
            for(int k=0;k<std::min(4,v.end-i);++k) {
                ax[i+k]+=fx[k]; ay[i+k]+=fy[k]; az[i+k]+=fz[k];
            }
        }
    }
    void approximate(const Node& t, int sid, double* acc) {
        const Node& s=nodes[sid];
        double dx=s.c[0]-t.c[0],dy=s.c[1]-t.c[1],dz=s.c[2]-t.c[2];
        double d2=dx*dx+dy*dy+dz*dz+EPS2;
        if(s.r*s.r<0.36*d2) {
            double f=s.mass/(d2*std::sqrt(d2));
            acc[0]+=f*dx;acc[1]+=f*dy;acc[2]+=f*dz;
        } else if(s.source_leaf) {
            V fx{},fy{},fz{};
            for(int j=s.begin;j<s.end;j+=4) {
                V dx=load(&x[j])-splat(t.c[0]),dy=load(&y[j])-splat(t.c[1]),
                  dz=load(&z[j])-splat(t.c[2]);
                V r=invsqrt(dx*dx+dy*dy+dz*dz+splat(EPS2));
                V f=load(&m[j])*r*r*r;
                for(int k=s.end-j;k<4;++k) f[k]=0;
                fx+=dx*f;fy+=dy*f;fz+=dz*f;
            }
            acc[0]+=hsum(fx);acc[1]+=hsum(fy);acc[2]+=hsum(fz);
        } else {
            for(int ci=0;ci<s.nc;++ci) approximate(t,s.child[ci],acc);
        }
    }
    void prepare_estimates(int id=0, double inherited=0) {
        Node& v=nodes[id];
        if(v.mi<0) v.acceleration=inherited;
        else {
            double a[3]{};
            approximate(v,0,a);
            v.acceleration=std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])+1e-30;
        }
        for(int k=0;k<v.nc;++k) prepare_estimates(v.child[k],v.acceleration);
    }
    template<int K=P> bool accurate(double r, double d2, double mass, double acceleration,
                                  double factor=1) const {
        double q2=r*r/d2;
        double power=1;
        for(int k=0;k<K/2;++k) power*=q2;
        if constexpr(K%2) power*=std::sqrt(q2);
        return (K+1)*mass*power < factor*tolerance*acceleration*d2;
    }
    template<int K=P> bool accurate_pair(double tr, const Node& s, double d2, double acceleration,
                                        double factor=1) const {
        if(!use_power) return accurate<K>(tr+s.rms,d2,s.mass,acceleration,factor);
        const double* pp=&powers[(size_t)s.mi*2*(P+1)];
        double harm=pp[0],radial=pp[P+1];
        for(int k=1;k<=K;++k) {
            harm=harm*tr+binomial[K][k]*pp[k];
            radial=radial*tr+binomial[K][k]*pp[P+1+k];
        }
        double norm=radial;
        if(d2>10*EPS2)
            norm=std::min(radial,harm+0.25*(K+2)*(K+3)*EPS2/(d2-EPS2)*radial);
        double inv=1/d2,scale=1;
        for(int k=0;k<K/2;++k) scale*=inv;
        if constexpr(K%2) scale*=std::sqrt(inv);
        return (K+1)*norm*scale < factor*tolerance*acceleration*d2;
    }
    template<int K=P> bool accurate_correction(double r, double d2, double mass, double acceleration,
                                             double factor=1) const {
        if constexpr(K<8) return false;
        if(d2<25*EPS2 || tolerance==0) return false;
        double q2=r*r/d2, power=1;
        for(int k=0;k<(K-4)/2;++k) power*=q2;
        if constexpr(K%2) power*=std::sqrt(q2);
        return (K-3)*(K-2)*(K-1)*0.25*EPS2/d2*mass*power <
            factor*correction_factor*tolerance*acceleration*d2;
    }
    bool accurate_low_correction(double r,double d2,double mass,double acceleration) const {
        if(low_correction_factor<=0 || d2<25*EPS2 || tolerance==0) return false;
        double q2=r*r/d2,power=1;
        for(int k=0;k<(P-6)/2;++k) power*=q2;
        return (P-5)*(P-4)*(P-3)*0.25*EPS2/d2*mass*power <
            low_correction_factor*tolerance*acceleration*d2;
    }
    void count_modes(int id,const std::vector<int>& src,int& nf,int& nh,int& nl) const {
        nf=nh=nl=0;
        const Node& t=nodes[id];
        for(int sid:src) {
            const Node& s=nodes[sid];
            double d2=0;
            for(int k=0;k<3;++k) {double d=t.c[k]-s.c[k];d2+=d*d;}
            if(harmonic && accurate_correction(t.r+s.rms,d2,s.mass,t.acceleration)) {
                if(accurate_low_correction(t.r+s.rms,d2,s.mass,t.acceleration)) ++nl;
                else ++nh;
            } else ++nf;
        }
        int move=std::min((4-nf%4)%4,nh);nf+=move;nh-=move;
        move=std::min((4-nf%4)%4,nl);nf+=move;nl-=move;
        move=std::min((4-nh%4)%4,nl);nh+=move;nl-=move;
    }
    void classify(int tid, int sid, std::vector<int>& accepted,
                  std::vector<int>& deferred, std::vector<int>& close,
                  std::vector<int>& points) {
        const Node& t=nodes[tid];
        const Node& s=nodes[sid];
        double d2=0;
        for(int k=0;k<3;++k) { double d=t.c[k]-s.c[k]; d2+=d*d; }
        double r=t.r+s.r;
        if(t.leaf() && (long long)(s.end-s.begin)*(t.end-t.begin)<=direct_pair_limit) {
            close.push_back(sid); ++near_count;
            pair_count+=(long long)(t.end-t.begin)*(s.end-s.begin);
        } else if(r*r<theta*theta*(d2+EPS2) && tid!=sid &&
           (tolerance==0 || accurate_pair(t.r,s,d2+EPS2,t.acceleration))) {
            accepted.push_back(sid); ++far_count;
        } else if(t.leaf() && tid!=sid && d2>t.r*t.r &&
                  s.r*s.r < 0.36*(std::sqrt(d2)-t.r)*(std::sqrt(d2)-t.r) &&
                  tolerance>0 && accurate_pair(0,s,
                    (std::sqrt(d2)-t.r)*(std::sqrt(d2)-t.r)+EPS2,t.acceleration)) {
            if(s.end-s.begin>direct_point_limit) points.push_back(sid);
            else {
                close.push_back(sid); ++near_count;
                pair_count+=(long long)(t.end-t.begin)*(s.end-s.begin);
            }
        } else if(t.leaf() && s.source_leaf) {
            close.push_back(sid); ++near_count;
            pair_count+=(long long)(t.end-t.begin)*(s.end-s.begin);
        } else if(s.source_leaf || (!t.leaf() && t.r>=s.r)) {
            deferred.push_back(sid);
        } else {
            for(int ci=0;ci<s.nc;++ci) classify(tid,s.child[ci],accepted,deferred,close,points);
        }
    }
    void calibrate() {
        constexpr int repeats=P==12?256:128;
        double local[NL]{},parent[NL]{};
        for(int k=0;k<NL;++k) parent[k]=0.1/(k+1);
        V dx{3,4,5,6},dy{.3,.4,.5,.6},dz{.6,.7,.8,.9};
        int ids[4];
        double start=cpu_time();
        for(int rep=0;rep<repeats;++rep) {
            for(int k=0;k<4;++k) ids[k]=1+(rep*17+k*19)%(nn-1);
            m2l_kernel<P>(moments.data(),moment_stride(),ids,dx,dy,dz,local);
        }
        costs.full=(cpu_time()-start)/(4*repeats);
        kernel_sink=local[1];
        costs.fast=costs.full;
        costs.faster=costs.full;
        if constexpr(P>=8) if(harmonic) {
            start=cpu_time();
            for(int rep=0;rep<repeats;++rep) {
                for(int k=0;k<4;++k) ids[k]=1+(rep*17+k*19)%(nn-1);
                harmonic_m2l<P>(harmonic_moments.data(),harmonic_stride(),ids,dx,dy,dz,local);
                correction_m2l<P-4>(moments.data(),moment_stride(),ids,dx,dy,dz,local);
            }
            costs.fast=(cpu_time()-start)/(4*repeats);
            kernel_sink=local[1];
            costs.faster=costs.fast;
            if(low_correction_factor>0) {
                start=cpu_time();
                for(int rep=0;rep<repeats;++rep) {
                    for(int k=0;k<4;++k) ids[k]=1+(rep*17+k*19)%(nn-1);
                    harmonic_m2l<P>(harmonic_moments.data(),harmonic_stride(),ids,dx,dy,dz,local);
                    correction_m2l<P-6>(moments.data(),moment_stride(),ids,dx,dy,dz,local);
                }
                costs.faster=(cpu_time()-start)/(4*repeats);
                kernel_sink=local[1];
            }
        }
        V fx{},fy{},fz{};
        start=cpu_time();
        for(int rep=0;rep<repeats;++rep)
            m2p_kernel<P>(moments.data(),moment_stride(),1+(rep*17)%(nn-1),dx,dy,dz,fx,fy,fz);
        costs.pfull=(cpu_time()-start)/(4*repeats);
        kernel_sink=hsum(fx+fy+fz);
        costs.pfast=costs.pfull;
        costs.pfaster=costs.pfull;
        if constexpr(P>=8) if(harmonic) {
            if constexpr(P==12) {
                start=cpu_time();
                for(int rep=0;rep<repeats;++rep) {
                    int mi=1+(rep*17)%(nn-1);
                    harmonic_m2p<P>(harmonic_moments.data(),harmonic_stride(),mi,dx,dy,dz,fx,fy,fz);
                    correction_m2p<P-4>(moments.data(),moment_stride(),mi,dx,dy,dz,fx,fy,fz);
                }
                costs.pfast=(cpu_time()-start)/(4*repeats);
                kernel_sink=hsum(fx+fy+fz);
            }
            if(low_correction_factor>0) {
                start=cpu_time();
                for(int rep=0;rep<repeats;++rep) {
                    int mi=1+(rep*17)%(nn-1);
                    harmonic_m2p<P>(harmonic_moments.data(),harmonic_stride(),mi,dx,dy,dz,fx,fy,fz);
                    correction_m2p<P-6>(moments.data(),moment_stride(),mi,dx,dy,dz,fx,fy,fz);
                }
                costs.pfaster=(cpu_time()-start)/(4*repeats);
                kernel_sink=hsum(fx+fy+fz);
            }
        }
        start=cpu_time();
        for(int rep=0;rep<repeats;++rep) {
            l2l_kernel<P>(parent,0.01,0.02,0.03,local);
            kernel_sink=local[1];
        }
        costs.shift=(cpu_time()-start)/repeats;
        int target=0;
        for(int i=0;i<(int)nodes.size();++i)
            if(nodes[i].leaf() && (!nodes[target].leaf() ||
               nodes[i].end-nodes[i].begin>nodes[target].end-nodes[target].begin)) target=i;
        int a=nodes[target].begin,b=nodes[target].end;
        int eval_repeats=P==12?256:std::max(8,1024/(b-a));
        start=cpu_time();
        for(int rep=0;rep<eval_repeats;++rep) evaluate(target,parent);
        costs.evaluate=(cpu_time()-start)/(eval_repeats*((b-a+3)/4));
        Node src=nodes[0];
        src.begin=0;src.end=std::min(n,4096);
        int sid=nodes.size();
        nodes.push_back(src);
        std::vector<int> one{sid};
        int direct_repeats=P==12?32:std::max(2,1048576/(((b-a+3)/4)*4*src.end));
        start=cpu_time();
        for(int rep=0;rep<direct_repeats;++rep) direct(target,one);
        costs.direct=(cpu_time()-start)/(double(direct_repeats)*((b-a+3)/4)*4*src.end);
        nodes.pop_back();
        for(int i=a;i<b;++i) ax[i]=ay[i]=az[i]=0;
        costs.direct*=1.08;
        double predicted=0,measured=0;
        int stride=std::max(1,(int)nodes.size()/32);
        for(int start_id=0;start_id<(int)nodes.size();start_id+=stride) {
            int tid=start_id;
            while(tid<std::min((int)nodes.size(),start_id+stride) &&
                  (nodes[tid].end-nodes[tid].begin<32 ||
                   nodes[tid].end-nodes[tid].begin>256)) ++tid;
            if(tid>=std::min((int)nodes.size(),start_id+stride)) continue;
            std::vector<int> accepted,deferred,close,points;
            classify(tid,0,accepted,deferred,close,points);
            int nf,nh,nl;
            count_modes(tid,accepted,nf,nh,nl);
            predicted+=4*((nf+3)/4)*costs.full+4*((nh+3)/4)*costs.fast+4*((nl+3)/4)*costs.faster;
            start=cpu_time();
            far(tid,accepted,local);
            measured+=cpu_time()-start;
        }
        double adjust=std::clamp(measured/std::max(predicted,1e-12),.35,1.4);
        costs.full*=adjust;costs.fast*=adjust;costs.faster*=adjust;
        costs.shift*=1.15;costs.evaluate*=1.15;
        if(profile) fprintf(stderr,"cost ns: m2l %.1f/%.1f m2p %.1f/%.1f direct %.3f shift %.1f eval %.1f\n",
            costs.full*1e9,costs.fast*1e9,costs.pfull*1e9,costs.pfaster*1e9,
            costs.direct*1e9,costs.shift*1e9,costs.evaluate*1e9);
    }
    double plan_interactions(int id, const std::vector<int>& sources) {
        const Node& t=nodes[id];
        std::vector<int> accepted,deferred,close,points;
        accepted.reserve(128); deferred.reserve(128); close.reserve(128);
        for(int sid:sources) classify(id,sid,accepted,deferred,close,points);
        int nf,nh,nl;
        count_modes(id,accepted,nf,nh,nl);
        double work=(id?costs.shift:0)+4*((nf+3)/4)*costs.full+4*((nh+3)/4)*costs.fast+
                    4*((nl+3)/4)*costs.faster;
        if(nh || nl) work+=NL*1e-9;
        if(t.leaf()) {
            int padded=((t.end-t.begin+3)/4)*4;
            double pairs=0;
            int nt=t.end-t.begin,tail=nt%4;
            for(int sid:close) {
                int ns=nodes[sid].end-nodes[sid].begin;
                pairs+=(double)(nt-tail)*ns;
                if(tail) pairs+=std::min(4.0*ns,tail*((ns+3)&~3)*1.12);
            }
            work+=pairs*costs.direct+padded/4*costs.evaluate;
            for(int sid:points) {
                const Node& s=nodes[sid];
                double d2=0;
                for(int k=0;k<3;++k) {double d=t.c[k]-s.c[k];d2+=d*d;}
                double d=std::max(0.0,std::sqrt(d2)-t.r);
                bool l=harmonic && accurate_low_correction(s.rms,d*d,s.mass,t.acceleration);
                bool h=P==12 && harmonic && accurate_correction(s.rms,d*d,s.mass,t.acceleration);
                work+=padded*(l?costs.pfaster:(h?costs.pfast:costs.pfull));
            }
        }
        node_work[id]=work;
        double sum=work;
        for(int k=0;k<t.nc;++k) sum+=plan_interactions(t.child[k],deferred);
        return sum;
    }
    void reset_counts() {
        far_count=near_count=pair_count=point_count=0;
    }
    void tune_budget() {
        output_reserve=0.006+n*5e-8;
        calibrate();
        node_work.resize(nodes.size());
        double initial=flattening<.06?1e-7*std::sqrt(n/65536.0):1e-6;
        tolerance=initial*std::pow((n/65536.0)/std::max(.15,budget-cpu_time()),P/3.0);
        tolerance=std::clamp(tolerance,1e-13,1e-2);
        double previous_tolerance=0,previous_cost=0;
        for(int pass=0;pass<2;++pass) {
            reset_counts();
            double start=cpu_time();
            double raw=plan_interactions(0,std::vector<int>{0});
            double plan_time=cpu_time()-start;
            double factor=(raw+plan_time)/std::max(raw,1e-12);
            for(double& w:node_work) w*=factor;
            total_work=raw+plan_time;
            double available=std::max(.02,(P==12?.90:.92)*budget-output_reserve-cpu_time());
            if(profile) fprintf(stderr,"plan %d tol %.3g work %.4f planning %.4f available %.4f\n",
                                pass,tolerance,total_work,plan_time,available);
            double ratio=total_work/available;
            double exponent=P/3.0;
            if(pass && std::abs(std::log(tolerance/previous_tolerance))>.05) {
                double slope=-std::log(total_work/previous_cost)/std::log(tolerance/previous_tolerance);
                if(slope>0) exponent=std::clamp(1/slope,P/5.0,P/1.5);
            }
            if(pass==1 && ratio>.97 && ratio<1.02) break;
            if(pass==0 && ratio>.92 && ratio<1.03) break;
            double change=std::pow(ratio,exponent);
            change=std::clamp(change,pass?.35:.02,100.0);
            previous_tolerance=tolerance;
            previous_cost=total_work;
            tolerance=std::clamp(tolerance*change,1e-14,0.02);
        }
        reset_counts();
        done_work=last_work=0;
        last_cpu=cpu_time();
        if(profile) fprintf(stderr,"chosen tolerance %.4g compute starts %.4f limit %.4f\n",
                            tolerance,last_cpu,budget);
    }
    void update_budget(int id) {
        if(!automatic) return;
        done_work+=node_work[id];
        if((++completed_nodes&(P==12?127:31))!=0) return;
        double now=cpu_time();
        if(now-last_cpu<std::max(.012,budget*.02)) return;
        double remain=total_work-done_work;
        if(remain<=0 || done_work<=last_work) return;
        double actual=(now-last_cpu)/(done_work-last_work);
        double allowed=((P==12?.94:.96)*budget-output_reserve-now)/remain;
        double ratio=actual/std::max(1e-5,allowed);
        if(ratio>1.08) {
            double change=std::clamp(std::pow(ratio,P/3.0*.7),1.1,5.0);
            tolerance=std::min(.1,tolerance*change);
        } else if(ratio<.9 && done_work>.15*total_work && remain>.15*total_work) {
            tolerance*=std::clamp(std::pow(ratio,P/3.0*.3),.7,1.0);
        }
        if(tolerance>.025) theta=std::min(.94,theta*1.01);
        last_cpu=now;
        last_work=done_work;
    }
    void interact(int id, const std::vector<int>& sources, const double* parent=nullptr,
                  const Node* parent_node=nullptr) {
        double local[NL]{};
        const Node& v=nodes[id];
        double time=profile?cpu_time():0;
        if(parent) {
            l2l_kernel<P>(parent,v.c[0]-parent_node->c[0],v.c[1]-parent_node->c[1],
                           v.c[2]-parent_node->c[2],local);
        }
        if(profile) {double t=cpu_time();timing[0]+=t-time;time=t;}
        std::vector<int> accepted,deferred,close,points;
        accepted.reserve(128); deferred.reserve(128); close.reserve(128);
        if(tolerance>0 && !estimates_ready) {
            if(v.mi<0 && parent_node) nodes[id].acceleration=parent_node->acceleration;
            else {
                double a[3]{};
                approximate(nodes[id],0,a);
                nodes[id].acceleration=std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])+1e-30;
            }
        }
        if(profile) {double t=cpu_time();timing[1]+=t-time;time=t;}
        for(int sid:sources) classify(id,sid,accepted,deferred,close,points);
        if(profile) {double t=cpu_time();timing[2]+=t-time;time=t;}
        far(id,accepted,local);
        if(profile) {double t=cpu_time();timing[3]+=t-time;time=t;}
        if(nodes[id].leaf()) {
            assert(deferred.empty());
            direct(id,close);
            if(profile) {double t=cpu_time();timing[4]+=t-time;time=t;}
            point(id,points);
            if(profile) {double t=cpu_time();timing[5]+=t-time;time=t;}
            evaluate(id,local);
            if(profile) {double t=cpu_time();timing[6]+=t-time;time=t;}
            update_budget(id);
        } else {
            update_budget(id);
            for(int ci=0;ci<nodes[id].nc;++ci) interact(nodes[id].child[ci],deferred,local,&v);
        }
    }
    void evaluate(int id, const double* local) {
        const Node& v=nodes[id];
            for(int i=v.begin;i<v.end;i+=4) {
                V mon[nterms(P-1)];
                monomials<P-1>(load(&x[i])-splat(v.c[0]),load(&y[i])-splat(v.c[1]),
                               load(&z[i])-splat(v.c[2]),mon);
                V fx{},fy{},fz{};
                for(int b=0;b<nterms(P-1);++b) {
                    auto e=exponent[b];
                    fx+=local[indices[e[0]+1][e[1]][e[2]]]*mon[b];
                    fy+=local[indices[e[0]][e[1]+1][e[2]]]*mon[b];
                    fz+=local[indices[e[0]][e[1]][e[2]+1]]*mon[b];
                }
                for(int k=0;k<std::min(4,v.end-i);++k) {
                    ax[i+k]+=fx[k]; ay[i+k]+=fy[k]; az[i+k]+=fz[k];
                }
            }
    }
public:
    Solver(std::vector<Particle>&& data, int leaf, double opening)
        :pts(std::move(data)),n(pts.size()),leaf_size(leaf),
         target_leaf(std::min(leaf,(int)env_double("GALAXY_TLEAF",P<=12?64:128))),theta(opening),
         tolerance(env_double("GALAXY_TOLERANCE",1e-6)) {}
    bool run(const char* output) {
        double t0=cpu_time();
        initialize_indices();
        nodes.reserve(4*n/target_leaf+128);
        build(0,n);
        while((double)nn*8*(std::max(NM,FM+(harmonic?HM:0))+2*(P+1))+
              nodes.capacity()*sizeof(Node)+(double)n*84>1.8*1073741824.0) {
            leaf_size*=2;
            nn=1;
            assign_sources(0);
        }
        nn=(nn+3)&~3;
        // The extra, zero-mass node pads four-lane multipole batches.
        x.resize(n+4);y.resize(n+4);z.resize(n+4);m.resize(n+4);
        ax.resize(n+4);ay.resize(n+4);az.resize(n+4);original.resize(n);
        for(int i=0;i<n;++i) {
            x[i]=pts[i].x[0];y[i]=pts[i].x[1];z[i]=pts[i].x[2];m[i]=pts[i].m;
            original[i]=pts[i].id;
        }
        pts.clear();pts.shrink_to_fit();
        moments.resize((size_t)FM*nn+4);
        high_moments.resize((size_t)HIGH*nn+4);
        double t1=cpu_time();
        upward(0);
        compute_powers();
        high_moments.clear();high_moments.shrink_to_fit();
        reduce_moments();
        double t2=cpu_time();
        if(tolerance>0) {prepare_estimates();estimates_ready=true;}
        if(automatic && n>1024) tune_budget();
        else automatic=false;
        double tc=cpu_time();
        interact(0,std::vector<int>{0});
        double t3=cpu_time();
        double t4=cpu_time();
        std::vector<std::array<double,3>> out(n);
        for(int i=0;i<n;++i) {
            for(int k=0;k<3;++k)
                out[original[i]][k]=rotation[k][0]*ax[i]+rotation[k][1]*ay[i]+rotation[k][2]*az[i];
        }
        FILE* fp=fopen(output,"wb");
        if(!fp) return false;
        bool ok=fwrite(out.data(),24,n,fp)==(size_t)n;
        ok=(fclose(fp)==0)&&ok;
        if(getenv("GALAXY_VERBOSE")) {
            fprintf(stderr,"P=%d theta=%.4f tol=%.3g leaf=%d/%d N=%d nodes=%d/%zu far=%lld near=%lld pairs=%lld point=%lld\n",
                    P,theta,tolerance,leaf_size,target_leaf,n,nn,nodes.size(),far_count,near_count,pair_count,point_count);
            fprintf(stderr,"build %.4f up %.4f prepare %.4f interactions %.4f down %.4f total %.4f\n",
                    t1-t0,t2-t1,tc-t2,t3-tc,t4-t3,cpu_time());
            fprintf(stderr,"l2l %.4f estimate %.4f classify %.4f m2l %.4f direct %.4f m2p %.4f eval %.4f\n",
                    timing[0],timing[1],timing[2],timing[3],timing[4],timing[5],timing[6]);
            rusage usage{};
            getrusage(RUSAGE_SELF,&usage);
            fprintf(stderr,"peak RSS %.2f MiB\n",usage.ru_maxrss/1024.0);
        }
        return ok;
    }
};

int main(int argc,char** argv) {
    if(argc!=3) return 2;
    struct stat st{};
    if(stat(argv[1],&st) || st.st_size<=0 || st.st_size%32) return 2;
    size_t n=st.st_size/32;
    FILE* fp=fopen(argv[1],"rb");
    if(!fp) return 2;
    std::vector<std::array<double,4>> raw(n);
    bool ok=fread(raw.data(),32,n,fp)==n;
    fclose(fp);
    if(!ok) return 2;
    std::vector<Particle> data(n);
    common_mass=raw[0][0];
    for(size_t i=0;i<n;++i) {
        uniform_masses=uniform_masses && raw[i][0]==common_mass;
        data[i]={{raw[i][1],raw[i][2],raw[i][3]},raw[i][0],(int)i};
    }
    raw.clear();raw.shrink_to_fit();
    double center[3]{};
    double total_mass=0;
    for(const auto& p:data) {
        total_mass+=p.m;
        for(int k=0;k<3;++k) center[k]+=p.m*p.x[k];
    }
    for(int k=0;k<3;++k) center[k]/=total_mass;
    double covariance[3][3]{};
    for(auto& p:data) {
        for(int k=0;k<3;++k) p.x[k]-=center[k];
        for(int j=0;j<3;++j) for(int k=0;k<3;++k)
            covariance[j][k]+=p.m*p.x[j]*p.x[k];
    }
    if(env_double("GALAXY_ROTATE",1)>0) {
        for(int iteration=0;iteration<20;++iteration) {
            int p=0,q=1;
            if(std::abs(covariance[0][2])>std::abs(covariance[p][q])) {p=0;q=2;}
            if(std::abs(covariance[1][2])>std::abs(covariance[p][q])) {p=1;q=2;}
            if(std::abs(covariance[p][q])<1e-15*(covariance[0][0]+covariance[1][1]+covariance[2][2])) break;
            double angle=0.5*std::atan2(2*covariance[p][q],covariance[q][q]-covariance[p][p]);
            double c=std::cos(angle),s=std::sin(angle);
            for(int k=0;k<3;++k) {
                double a=covariance[k][p],b=covariance[k][q];
                covariance[k][p]=c*a-s*b;covariance[k][q]=s*a+c*b;
                a=rotation[k][p];b=rotation[k][q];
                rotation[k][p]=c*a-s*b;rotation[k][q]=s*a+c*b;
            }
            for(int k=0;k<3;++k) {
                double a=covariance[p][k],b=covariance[q][k];
                covariance[p][k]=c*a-s*b;covariance[q][k]=s*a+c*b;
            }
        }
        double smallest=std::min({covariance[0][0],covariance[1][1],covariance[2][2]});
        double largest=std::max({covariance[0][0],covariance[1][1],covariance[2][2]});
        flattening=largest>0?smallest/largest:1;
        if(smallest<0.25*largest) {
            for(auto& p:data) {
                double a[3]{};
                for(int j=0;j<3;++j) for(int k=0;k<3;++k) a[j]+=rotation[k][j]*p.x[k];
                for(int j=0;j<3;++j) p.x[j]=a[j];
            }
        } else {
            for(int j=0;j<3;++j) for(int k=0;k<3;++k) rotation[j][k]=(j==k);
        }
    }
    int order=(int)env_double("GALAXY_ORDER",flattening<.06?14:12);
    int leaf=(int)env_double("GALAXY_LEAF",order<=12?64:128);
    double theta=env_double("GALAXY_THETA",0.75);
    switch(order) {
        case 12: ok=Solver<12>(std::move(data),leaf,theta).run(argv[2]); break;
        case 14: ok=Solver<14>(std::move(data),leaf,theta).run(argv[2]); break;
        default: return 2;
    }
    return ok?0:3;
}
