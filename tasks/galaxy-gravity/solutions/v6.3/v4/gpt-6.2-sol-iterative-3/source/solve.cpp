#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <time.h>
#include <sys/stat.h>

namespace {

constexpr double eps2 = 0.0001;
constexpr int maxp = 16;
constexpr int ncoef(int p) { return (p+1)*(p+2)*(p+3)/6; }
constexpr int index(int d, int z, int y) {
    return d*(d+1)*(d+2)/6 + z*(d+1) - z*(z-1)/2 + y;
}
constexpr int ind(int x, int y, int z) { return index(x+y+z,z,y); }
constexpr int cap = ncoef(maxp);
constexpr int padded = (cap+7)&~3;
static_assert(32*padded<65536,"Translation offsets fit in sixteen bits");

double cpu() {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);
    return t.tv_sec + t.tv_nsec*1e-9;
}
double env(const char* name, double fallback) {
    const char* v = std::getenv(name);
    return v ? std::atof(v) : fallback;
}

template<class T> struct Aligned {
    T* v = nullptr;
    Aligned() = default;
    Aligned(const Aligned&) = delete;
    ~Aligned() { std::free(v); }
    void alloc(size_t n, bool zero=false) {
        std::free(v);
        if (posix_memalign(reinterpret_cast<void**>(&v),64,n*sizeof(T))) throw std::bad_alloc();
        if (zero) std::memset(v,0,n*sizeof(T));
    }
    T& operator[](size_t i) { return v[i]; }
    const T& operator[](size_t i) const { return v[i]; }
};

struct Input { double m, x, y, z; };
struct Point { double q[3]; int orig; };
struct Out { double x,y,z; };
static_assert(sizeof(Input)==32 && sizeof(Out)==24,"Binary snapshot layout");

struct Node {
    double c[3], r;
    double rf, inva, rmsrc, rhsrc;
    int start, end, left, right;
    int leaves, selected, parent;
    int amp_bucket;
    bool watch;
    uint8_t used_f,used_h;
    int cnt() const { return end-start; }
    bool leaf() const { return left<0; }
};

using V = __m256d;
using Fv = __m256;
inline V vb(double a) { return _mm256_set1_pd(a); }
inline V vz() { return _mm256_setzero_pd(); }
inline V vl(const double* a) { return _mm256_loadu_pd(a); }
inline void vs(double* a,V b) { _mm256_storeu_pd(a,b); }
inline V fm(V a,V b,V c) { return _mm256_fmadd_pd(a,b,c); }
inline V fnm(V a,V b,V c) { return _mm256_fnmadd_pd(a,b,c); }
inline void transpose(V &a,V &b,V &c,V &d) {
    V t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b);
    V t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
    a=_mm256_permute2f128_pd(t0,t2,0x20);
    b=_mm256_permute2f128_pd(t1,t3,0x20);
    c=_mm256_permute2f128_pd(t0,t2,0x31);
    d=_mm256_permute2f128_pd(t1,t3,0x31);
}
inline Fv pack8(V a,V b) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(a)),_mm256_cvtpd_ps(b),1);
}
inline double hsum(V x) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(x),_mm256_extractf128_pd(x,1));
    return _mm_cvtsd_f64(_mm_add_sd(s,_mm_unpackhi_pd(s,s)));
}
inline V mask4(int n) {
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(n),_mm256_set_epi64x(3,2,1,0)));
}
template<bool estrin=false>
inline V inv3(V q) {
    // Accurately correct the hardware reciprocal square root in double precision.
    V y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(q)));
    V y2 = y*y;
    V e = fnm(q,y2,vb(1.));
    if constexpr(estrin) {
        V e2=e*e;
        V hi=fm(vb(2.4609375),e2,fm(vb(2.1875),e,vb(1.875)));
        return (y*y2)*fm(e2,hi,fm(vb(1.5),e,vb(1.)));
    }
    V c = fm(vb(2.4609375),e,vb(2.1875));
    c = fm(c,e,vb(1.875));
    c = fm(c,e,vb(1.5));
    c = fm(c,e,vb(1.));
    return (y*y2)*c;
}
inline Fv finv3(Fv q) {
    Fv y=_mm256_rsqrt_ps(q), yy=_mm256_mul_ps(y,y);
    Fv e=_mm256_fnmadd_ps(q,yy,_mm256_set1_ps(1.f));
    Fv c=_mm256_fmadd_ps(e,_mm256_set1_ps(1.875f),_mm256_set1_ps(1.5f));
    c=_mm256_fmadd_ps(e,c,_mm256_set1_ps(1.f));
    return _mm256_mul_ps(_mm256_mul_ps(y,yy),c);
}
inline double sumf8(Fv v) {
    return hsum(_mm256_cvtps_pd(_mm256_castps256_ps128(v))+_mm256_cvtps_pd(_mm256_extractf128_ps(v,1)));
}

struct Translation {
    struct Row {
        int d,z,begin,len;
        std::vector<uint16_t> offsets;
    };
    std::vector<Row> rows;
    double fact[3*maxp+1], scale[cap+4];
    int parity[padded]{};
    V signs[padded/4]{};
    struct Term {
        uint16_t ix,iy,iz,ix2,iy2,iz2;
        double ax,ay,az,bx,by,bz;
    };
    std::vector<Term> terms;
    std::vector<std::array<uint16_t,6>> vector_terms;
    struct PairOffset { uint16_t a[4]; };
    struct Group {
        int begin, deg, len, max_deg;
        std::vector<PairOffset> off;
    };
    std::vector<Group> groups;
    std::array<uint16_t,3> grad[cap];
    uint16_t leaf_order[cap]{};
    struct Line { uint16_t at[maxp+1]; int n; };
    std::vector<Line> lines[3];
    int p = maxp;
    bool batched=true;

    void init(int pp) {
        p=pp;
        fact[0]=1;
        for (int i=1;i<=3*maxp;i++) fact[i]=fact[i-1]*i;
        terms.resize(ncoef(p));
        vector_terms.resize(ncoef(p));
        for (int d=0;d<=p;++d) for (int z=0;z<=d;++z) {
            Row row{d,z,index(d,z,0),d-z+1,{}};
            row.offsets.reserve(ncoef(p-d));
            for (int b=0;b<=p-d;++b) for (int bz=0;bz<=b;++bz)
                for (int by=0;by<=b-bz;++by)
                    row.offsets.push_back(index(d+b,z+bz,by));
            rows.push_back(std::move(row));
            for (int y=0;y<=d-z;++y) {
                int x=d-y-z, i=ind(x,y,z);
                scale[i]=1./(fact[x]*fact[y]*fact[z]);
                inv_scale[i]=fact[x]*fact[y]*fact[z];
                parity[i]=d&1;
                if(d<p) grad[i]={uint16_t(ind(x+1,y,z)),uint16_t(ind(x,y+1,z)),uint16_t(ind(x,y,z+1))};
                if (!d) continue;
                double a=(1.-2.*d)/d, b=(1.-d)/d;
                terms[i]={
                    uint16_t(x?ind(x-1,y,z):0),uint16_t(y?ind(x,y-1,z):0),
                    uint16_t(z?ind(x,y,z-1):0),uint16_t(x>1?ind(x-2,y,z):0),
                    uint16_t(y>1?ind(x,y-2,z):0),uint16_t(z>1?ind(x,y,z-2):0),
                    x*a,y*a,z*a,x*(x-1)*b,y*(y-1)*b,z*(z-1)*b
                };
                auto o=[](int j) { return uint16_t(j*sizeof(V)); };
                vector_terms[i]={
                    o(x?ind(x-1,y,z):padded-1),o(y?ind(x,y-1,z):padded-1),
                    o(z?ind(x,y,z-1):padded-1),o(x>1?ind(x-2,y,z):padded-1),
                    o(y>1?ind(x,y-2,z):padded-1),o(z>1?ind(x,y,z-2):padded-1)
                };
            }
        }
        if (batched) {
            auto xyz=[&](int j, int d) {
                int z=0;
                while (z<d && index(d,z+1,0)<=j) ++z;
                int y=j-index(d,z,0);
                return std::array<int,2>{z,y};
            };
            for (int d=1;d<=p;++d) for (int a=ncoef(d-1);a<ncoef(d);a+=4) {
                Group g{a,d,std::min(4,ncoef(d)-a),p-d,{}};
                g.off.reserve(ncoef(p-d));
                std::array<int,2> as[4]{};
                for (int i=0;i<4;++i) as[i]=xyz(a+std::min(i,g.len-1),d);
                for (int b=0;b<=p-d;++b) for (int z=0;z<=b;++z) for (int y=0;y<=b-z;++y) {
                    PairOffset u{};
                    for (int i=0;i<4;++i) u.a[i]=index(d+b,z+as[i][0],y+as[i][1])*int(sizeof(V));
                    g.off.push_back(u);
                }
                groups.push_back(std::move(g));
            }
        }
        for (int a=0;a<3;++a) for (int i=0;i<=p;++i) for (int j=0;j<=p-i;++j) {
            Line l{}; l.n=p-i-j+1;
            for (int k=0;k<l.n;++k) {
                int q[3]; q[a]=k; q[(a+1)%3]=i; q[(a+2)%3]=j;
                l.at[k]=ind(q[0],q[1],q[2]);
            }
            lines[a].push_back(l);
        }
        for(int j=0;j<padded;j+=4) signs[j/4]=_mm256_castsi256_pd(_mm256_set_epi64x(
            parity[j+3]?INT64_MIN:0,parity[j+2]?INT64_MIN:0,parity[j+1]?INT64_MIN:0,parity[j]?INT64_MIN:0));
        for(int z=0,k=0;z<=p;++z) for(int y=0;y<=p-z;++y)
            for(int x=0;x<=p-y-z;++x) leaf_order[k++]=ind(x,y,z);
    }
    void m2p(const double* m,int order,V x,V y,V z,V r2,V g[3],bool correction) const {
        V a=vz(),b=vz(),c=vz();
        V d[padded];
        vderivatives(d,order,x,y,z,r2+vb(eps2));
        if(correction) {
            V e[padded];
            vderivatives(e,order,x,y,z,r2);
            for(int k=1;k<ncoef(order);++k) d[k]=d[k]-e[k];
        }
        for(int k=0;k<ncoef(order-1);++k) {
            V f=vb(parity[k]?-m[k]:m[k]);
            const auto& j=grad[k];
            a=fm(f,d[j[0]],a); b=fm(f,d[j[1]],b); c=fm(f,d[j[2]],c);
        }
        g[0]=g[0]+a; g[1]=g[1]+b; g[2]=g[2]+c;
    }
    void derivatives(double* d, int order, double x, double y, double z, double rr) const {
        double s=1./rr, sx=x*s, sy=y*s, sz=z*s;
        d[0]=std::sqrt(s);
        int end=ncoef(order);
        for (int i=1;i<end;++i) {
            const Term& t=terms[i];
            // (1 + 2 R.x/S^2 + x.x/S^2) x.grad(g) = -(R.x + x.x) g/S^2.
            double a=t.ax*d[t.ix]*sx + t.ay*d[t.iy]*sy + t.az*d[t.iz]*sz;
            double b=t.bx*d[t.ix2] + t.by*d[t.iy2] + t.bz*d[t.iz2];
            d[i]=a+s*b;
        }
        d[end]=d[end+1]=d[end+2]=0.;
    }
    void vderivatives(V* d, int order,V x,V y,V z,V rr) const {
        V s=_mm256_div_pd(vb(1.),rr), sx=x*s,sy=y*s,sz=z*s;
        d[0]=_mm256_sqrt_pd(s);
        constexpr int dummy=padded-1;
        d[dummy]=vz();
        const char* base=reinterpret_cast<const char*>(d);
        auto load=[&](uint16_t i) { return *reinterpret_cast<const V*>(base+i); };
        for(int deg=1;deg<=order;++deg) {
            V a=vb((1.-2.*deg)/deg),b=s*vb((1.-deg)/deg);
            for(int i=ncoef(deg-1);i<ncoef(deg);++i) {
                const auto& t=vector_terms[i];
                V linear=fm(sx,load(t[0]),fm(sy,load(t[1]),sz*load(t[2])));
                d[i]=fm(a,linear,b*(load(t[3])+load(t[4])+load(t[5])));
            }
        }
        for (int i=1;i<ncoef(order);++i) d[i]=d[i]*vb(inv_scale[i]);
    }
    double inv_scale[cap];
    template<bool local>
    void shift(const double* src, double* dst, double dx, double dy, double dz,int active=-1) const {
        double buf[2][cap];
        const double h[3]={dx,dy,dz};
        int limit=active<0?p:active;
        for (int a=0;a<3;++a) {
            double v[maxp+1]; v[0]=1.;
            for (int k=1;k<=limit;++k) v[k]=h[a]*v[k-1]/k;
            const double* from=a==0?src:buf[a-1];
            double* to=a==2?dst:buf[a];
            for (const Line& l:lines[a]) {
                int len=l.n-p+limit;
                if(len<=0) continue;
                double f[maxp+1];
                for (int k=0;k<len;++k) f[k]=from[l.at[k]];
                for (int k=0;k<len;++k) {
                    double sum=f[k];
                    if constexpr(local) {
                        for (int t=k+1;t<len;++t) sum+=v[t-k]*f[t];
                    } else {
                        for (int t=0;t<k;++t) sum+=v[k-t]*f[t];
                    }
                    if (a==2) to[l.at[k]]+=sum;
                    else to[l.at[k]]=sum;
                }
            }
        }
    }
    void m2l(const double* ma, const double* mb, double* la, double* lb,
             int order,double x,double y,double z,double rr) const {
        double d[cap+4];
        derivatives(d,order,x,y,z,rr);
        for (const Row& row:rows) {
            if (row.d>order) break;
            int m=ncoef(order-row.d);
            const uint16_t* off=row.offsets.data();
            V row_sign=vb((row.d&1)?-1.:1.);
            for (int k=0;k<row.len;k+=4) {
                V sa0=vz(),sb0=vz(),sa1=vz(),sb1=vz();
                const double* base=d+k;
                int j=0;
                for (;j+1<m;j+=2) {
                    V u=vl(base+off[j]),v=vl(base+off[j+1]);
                    sa0=fm(u,vb(parity[j]?-mb[j]:mb[j]),sa0);
                    sb0=fm(u,vb(ma[j]),sb0);
                    sa1=fm(v,vb(parity[j+1]?-mb[j+1]:mb[j+1]),sa1);
                    sb1=fm(v,vb(ma[j+1]),sb1);
                }
                if (j<m) {
                    V u=vl(base+off[j]);
                    sa0=fm(u,vb(parity[j]?-mb[j]:mb[j]),sa0);
                    sb0=fm(u,vb(ma[j]),sb0);
                }
                double* a=la+row.begin+k;
                double* b=lb+row.begin+k;
                V va=vl(a)+(sa0+sa1), vb_=fm(row_sign,sb0+sb1,vl(b));
                if (k+4<=row.len) { vs(a,va); vs(b,vb_); }
                else {
                    V mask=mask4(row.len-k);
                    _mm256_maskstore_pd(a,_mm256_castpd_si256(mask),va);
                    _mm256_maskstore_pd(b,_mm256_castpd_si256(mask),vb_);
                }
            }
        }
    }

    template<int k,bool one=false>
    static inline void group_dot(const V* d, const V* ma, const V* mb, V* aa, V* bb,
                                 const PairOffset* off,int m,int first=0) {
        V la[k],lb[k];
        const char* value=reinterpret_cast<const char*>(d);
        for (int i=0;i<k;++i) la[i]=lb[i]=vz();
        for (int j=first;j<m;++j) {
            V u=one?vz():ma[j],v=mb[j];
            const auto& at=off[j];
            for(int i=0;i<k;++i) {
                V t=*reinterpret_cast<const V*>(value+at.a[i]);
                la[i]=fm(v,t,la[i]);
                if constexpr(!one) lb[i]=fm(u,t,lb[i]);
            }
        }
        for (int i=0;i<k;++i) {
            aa[i]=la[i];
            if constexpr(!one) bb[i]=lb[i];
        }
    }

    template<bool one=false>
    void batch(const double* const a[4],const double* const b[4],
               double* const la[4],double* const lb[4],int cnt,int order,V x,V y,V z,
               bool correction=false) const {
        V ma[padded], mb[padded], d[padded], va[padded+4], vb_[padded+4];
        const int m=ncoef(order-1), l=ncoef(order);
        for(int j=0;j<m;j+=4) {
            if constexpr(!one) {
                V a0=vl(a[0]+j),a1=vl(a[1]+j),a2=vl(a[2]+j),a3=vl(a[3]+j);
                transpose(a0,a1,a2,a3); ma[j]=a0;ma[j+1]=a1;ma[j+2]=a2;ma[j+3]=a3;
            }
            V s=signs[j/4];
            V b0=_mm256_xor_pd(s,vl(b[0]+j)), b1=_mm256_xor_pd(s,vl(b[1]+j));
            V b2=_mm256_xor_pd(s,vl(b[2]+j)), b3=_mm256_xor_pd(s,vl(b[3]+j));
            transpose(b0,b1,b2,b3); mb[j]=b0;mb[j+1]=b1;mb[j+2]=b2;mb[j+3]=b3;
        }
        V r2=fm(x,x,fm(y,y,z*z));
        vderivatives(d,order,x,y,z,r2+vb(eps2));
        if (correction) {
            V lap[padded];
            vderivatives(lap,order,x,y,z,r2);
            for(int j=0;j<l;++j) d[j]=d[j]-lap[j];
        }
        va[0]=vb_[0]=vz();
        for (int j=l;j<l+4;++j) va[j]=vb_[j]=vz();
        for(const Group& g:groups) {
            if (g.deg>order) break;
            int n=ncoef(order-g.deg);
            auto fa=va+g.begin,fb=vb_+g.begin;
            const auto* off=g.off.data();
            switch(g.len) {
                case 4: group_dot<4,one>(d,ma,mb,fa,fb,off,n); break;
                case 3: group_dot<3,one>(d,ma,mb,fa,fb,off,n); break;
                case 2: group_dot<2,one>(d,ma,mb,fa,fb,off,n); break;
                case 1: group_dot<1,one>(d,ma,mb,fa,fb,off,n); break;
            }
        }
        for(int j=0;j<l;j+=4) {
            V v0=va[j],v1=va[j+1],v2=va[j+2],v3=va[j+3];
            transpose(v0,v1,v2,v3);
            if constexpr(one) {
                vs(la[0]+j,vl(la[0]+j)+v0);
                if(cnt>1) vs(la[1]+j,vl(la[1]+j)+v1);
                if(cnt>2) vs(la[2]+j,vl(la[2]+j)+v2);
                if(cnt>3) vs(la[3]+j,vl(la[3]+j)+v3);
                continue;
            }
            V w0=vb_[j],w1=vb_[j+1],w2=vb_[j+2],w3=vb_[j+3];
            transpose(w0,w1,w2,w3);
            V sign=signs[j/4];
            vs(la[0]+j,vl(la[0]+j)+v0); vs(lb[0]+j,vl(lb[0]+j)+_mm256_xor_pd(sign,w0));
            if (cnt>1) {
                vs(la[1]+j,vl(la[1]+j)+v1); vs(lb[1]+j,vl(lb[1]+j)+_mm256_xor_pd(sign,w1));
                if (cnt>2) {
                    vs(la[2]+j,vl(la[2]+j)+v2); vs(lb[2]+j,vl(lb[2]+j)+_mm256_xor_pd(sign,w2));
                    if (cnt>3) {
                        vs(la[3]+j,vl(la[3]+j)+v3); vs(lb[3]+j,vl(lb[3]+j)+_mm256_xor_pd(sign,w3));
                    }
                }
            }
        }
    }
};

constexpr int maxh=24;
constexpr int nh(int p) { return (p+1)*(p+1); }
constexpr int ih(int d,int z,int y) { return d*d+z*(d+1)+y; }
constexpr int nhd(int p) { return 1+3*p*(p+1)/2; }
constexpr int idh(int d,int z,int y) { return (d?nhd(d-1):0)+z*(d+1)-z*(z-1)/2+y; }
constexpr int hcap=nh(maxh);
constexpr int hpad=(hcap+7)&~3;
constexpr int hdpad=(nhd(maxh)+7)&~3;

struct Harmonic {
    struct Parents { uint16_t i,j,k,l,m; };
    struct Zterm { uint16_t from, coeff; };
    struct Hcoeff {
        uint16_t prev[5];
        uint16_t me;
        double ifac;
    };
    struct HLine { uint16_t at[maxh+1]; int n; };
    using Group=Translation::Group;
    std::vector<Group> groups;
    std::vector<Parents> pol;
    std::vector<Hcoeff> der[2];
    std::vector<std::vector<Zterm>> zs_up,zs_down;
    std::vector<HLine> lines[2];
    int h=0;
    bool contiguous=false;
    std::array<uint16_t,3> grad[hcap];
    double f[maxh+1];
    V parsign[hpad/4];
    int term_count[2][maxh+1]{};
    int nchoose[maxh/2+2][maxh/2+2]{};
    struct PowerTerm { uint16_t at; double c; };
    std::vector<std::array<std::vector<PowerTerm>,2>> power_rows[maxh+1];

    static constexpr int zstride=(maxh/2+2)*2;
    static constexpr int ztable=(maxh+1)*zstride;
    int zsindex(int z,int k,int ix) const { return k*zstride+2*ix+z; }

    void init(int p) {
        h=p;
        pol.resize(nh(h));
        zs_up.resize(nh(h)); zs_down.resize(nh(h));
        f[0]=1.;
        for(int d=1;d<=h;++d) f[d]=d*f[d-1];
        for(int n=0;n<=maxh/2+1;++n) {
            nchoose[n][0]=nchoose[n][n]=1;
            for(int k=1;k<n;++k) nchoose[n][k]=nchoose[n-1][k]+nchoose[n-1][k-1];
        }
        const auto hp=[&](int x,int y,int z) -> uint16_t {
            return x>=0 && y>=0 && z>=0 ? ih(x+y+z,z,y) : hpad-1;
        };
        const auto dp=[&](int x,int y,int z) -> uint16_t {
            return x>=0 && y>=0 && z>=0 ? idh(x+y+z,z,y) : hdpad-1;
        };
        for(int d=0;d<=h;++d) {
            for (int z=0;z<=std::min(1,d);++z) for(int y=0;y<=d-z;++y) {
                int x=d-y-z, i=ih(d,z,y);
                pol[i]={hp(x-1,y,z),hp(x,y-1,z),
                    hp(x,y,z-1),hp(x-2,y,1),hp(x,y-2,1)};
                if(d<h) grad[i]={dp(x+1,y,z),dp(x,y+1,z),dp(x,y,z+1)};
                if (d) der[z].push_back({{dp(x-1,y,z),dp(x,y-1,z),dp(x,y,z-1),
                        dp(x-2,y,z),dp(x,y-2,z)},dp(x,y,z),f[x]*f[y]});
                for(int k=1;k<=h-d;++k) {
                    int half=(z+k)/2, z2=(z+k)&1;
                    for(int j=0;j<=half;++j) {
                        int a=ih(d+k,z2,y+2*j);
                        const int c=zsindex(z,k,j);
                        zs_up[a].push_back({uint16_t(i),uint16_t(c)});
                        zs_down[i].push_back({uint16_t(a),uint16_t(c)});
                    }
                }
            }
            for(int i=0;i<2;++i) term_count[i][d]=int(der[i].size());
            if (!d) continue;
            for (int a=nh(d-1);a<nh(d);a+=4) {
                Group g{a,d,std::min(4,nh(d)-a),p-d,{}};
                g.off.reserve(nh(p-d));
                int ay[4],az[4];
                for(int t=0;t<4;++t) {
                    int i=a+std::min(t,g.len-1)-d*d;
                    az[t]=i>d;
                    ay[t]=i-az[t]*(d+1);
                }
                for (int b=0;b<=p-d;++b) for(int z=0;z<=std::min(1,b);++z) for(int y=0;y<=b-z;++y) {
                    Translation::PairOffset t{};
                    for(int i=0;i<4;++i) t.a[i]=idh(d+b,az[i]+z,ay[i]+y)*int(sizeof(V));
                    g.off.push_back(t);
                }
                groups.push_back(std::move(g));
            }
        }
        for (int a=0;a<2;++a) for(int z=0;z<2;++z) for(int j=0;j<=h-z;++j) {
            HLine l{}; l.n=h-j-z+1;
            for(int k=0;k<l.n;++k) l.at[k]=ih(z+j+k,z,a==0?j:k);
            lines[a].push_back(l);
        }
        for(int i=0,d=0;i<hpad;i+=4) {
            alignas(32) int64_t s[4];
            for(int j=0;j<4;++j) {
                while (i+j>=nh(d)) ++d;
                s[j]=(d&1)?INT64_MIN:0;
            }
            parsign[i/4]=_mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
        }
    }

    void init_power() {
        double fact[2*maxh+1], comb[maxh+1][maxh+1]{};
        fact[0]=1.;
        for(int i=1;i<=2*h;++i) fact[i]=i*fact[i-1];
        for(int i=0;i<=h;++i) {
            comb[i][0]=comb[i][i]=1.;
            for(int j=1;j<i;++j) comb[i][j]=comb[i-1][j]+comb[i-1][j-1];
        }
        for(int d=1;d<=h;++d) {
            for(int m=0;m<=d;++m) {
                int z=(d-m)&1, l=d-z, s=(l-m)/2, k=(l+m)/2;
                // The two low-z slices of a normalized solid spherical harmonic.
                double factor=std::sqrt(fact[d-m]/fact[d+m]);
                factor*=fact[2*k]/(std::exp2(k+s)*fact[k]*fact[s]);
                if(z) factor*=d+m;
                std::array<std::vector<PowerTerm>,2> row;
                for(int y=0;y<=d-z;++y) {
                    double c=0.;
                    for(int j=y&1;j<=std::min(m,y);j+=2) {
                        int t=(y-j)/2;
                        if(t<=s) c+=((j&2)?-1.:1.)*comb[m][j]*comb[s][t];
                    }
                    c*=factor*fact[d-z-y]*fact[y];
                    if(c!=0.) row[y&1].push_back({uint16_t(ih(d,z,y)),c});
                }
                power_rows[d].push_back(std::move(row));
            }
        }
    }

    double source_radius(const double* mom,const Node& t,int step,double envelope,double& amp) const {
        amp=1.;
        if(t.r==0.) return 0.;
        double rv=1./t.r, v=rv/mom[0], e=0.;
        double norms[maxh+1]{};
        for(int d=1;d<=h;++d,v*=rv) {
            if(d>2 && d%step && d<h-1) continue;
            double sum=0.;
            int idx=0;
            for(const auto& row:power_rows[d]) {
                double r=0.,i=0.;
                for(const auto& t:row[0]) r+=mom[t.at]*t.c;
                for(const auto& t:row[1]) i+=mom[t.at]*t.c;
                sum+=(idx++?2.:1.)*(r*r+i*i);
            }
            if(sum>0.) {
                norms[d]=std::sqrt(sum)*v;
                e=std::max(e,std::pow(norms[d],1./d));
            }
        }
        if(envelope>0.) {
            e=std::clamp(e*1.16,.28,1.);
            double f=1./e,s=f,a=0.;
            for(int d=1;d<=h;++d,s*=f) a=std::max(a,norms[d]*s);
            amp=std::pow(std::clamp(a*1.12,.045,1.),envelope);
        }
        return std::min(t.r,std::max(e*t.r,.25*t.rmsrc));
    }

    void derivative(V* t,int p,V x,V y,V z) const {
        V r2=fm(x,x,fm(y,y,z*z));
        V s=_mm256_div_pd(vb(1.),r2),sx=x*s,sy=y*s,sz=z*s;
        t[0]=_mm256_sqrt_pd(s);
        t[hdpad-1]=vz();
        for (int d=1;d<=p;++d) {
            V a=vb((1.-2.*d)/d),b=s*vb((1.-d)/d);
            for(int j=term_count[0][d-1];j<term_count[0][d];++j) {
                const Hcoeff& e=der[0][j];
                V m=fm(sx,t[e.prev[0]],sy*t[e.prev[1]]);
                t[e.me]=fm(a,m,b*(t[e.prev[3]]+t[e.prev[4]]));
            }
            for(int j=term_count[1][d-1];j<term_count[1][d];++j) {
                const Hcoeff& e=der[1][j];
                V m=fm(sx,t[e.prev[0]],fm(sy,t[e.prev[1]],sz*t[e.prev[2]]));
                t[e.me]=fm(a,m,b*(t[e.prev[3]]+t[e.prev[4]]));
            }
        }
        for(int z=0;z<2;++z) for(int j=0;j<term_count[z][p];++j) {
            const Hcoeff& e=der[z][j];
            t[e.me]=vb(e.ifac)*t[e.me];
        }
        for(int d=2;d<=p;++d) for(int j=0;j<=d-2;++j)
            t[idh(d,2,j)]=vz()-(t[idh(d,0,j)]+t[idh(d,0,j+2)]);
    }

    void batch(const double* const a[4],const double* const b[4],
               double* const la[4],double* const lb[4],int cnt,int p,V x,V y,V z,int low=0) const {
        V ma[hpad],mb[hpad],d[hdpad],aa[hpad+4],bb[hpad+4];
        const int m=nh(p-1),l=nh(p);
        for(int j=0;j<m;j+=4) {
            V a0=vl(a[0]+j),a1=vl(a[1]+j),a2=vl(a[2]+j),a3=vl(a[3]+j);
            transpose(a0,a1,a2,a3); ma[j]=a0;ma[j+1]=a1;ma[j+2]=a2;ma[j+3]=a3;
            V s=parsign[j/4];
            V b0=_mm256_xor_pd(s,vl(b[0]+j)),b1=_mm256_xor_pd(s,vl(b[1]+j));
            V b2=_mm256_xor_pd(s,vl(b[2]+j)),b3=_mm256_xor_pd(s,vl(b[3]+j));
            transpose(b0,b1,b2,b3); mb[j]=b0;mb[j+1]=b1;mb[j+2]=b2;mb[j+3]=b3;
        }
        derivative(d,p,x,y,z);
        aa[0]=bb[0]=vz();
        for(int j=l;j<l+4;++j) aa[j]=bb[j]=vz();
        for(const Group& g:groups) {
            if(g.deg>p) break;
            int n=nh(p-g.deg),f=g.deg>low?0:nh(low-g.deg);
            auto a=aa+g.begin,b=bb+g.begin;
            const auto* o=g.off.data();
            switch(g.len) {
                case 4: Translation::group_dot<4>(d,ma,mb,a,b,o,n,f); break;
                case 3: Translation::group_dot<3>(d,ma,mb,a,b,o,n,f); break;
                case 2: Translation::group_dot<2>(d,ma,mb,a,b,o,n,f); break;
                case 1: Translation::group_dot<1>(d,ma,mb,a,b,o,n,f); break;
            }
        }
        for(int j=0;j<l;j+=4) {
            V v0=aa[j],v1=aa[j+1],v2=aa[j+2],v3=aa[j+3];
            transpose(v0,v1,v2,v3);
            V w0=bb[j],w1=bb[j+1],w2=bb[j+2],w3=bb[j+3];
            transpose(w0,w1,w2,w3);
            V s=parsign[j/4];
            vs(la[0]+j,vl(la[0]+j)+v0); vs(lb[0]+j,vl(lb[0]+j)+_mm256_xor_pd(s,w0));
            if (cnt>1) {
                vs(la[1]+j,vl(la[1]+j)+v1); vs(lb[1]+j,vl(lb[1]+j)+_mm256_xor_pd(s,w1));
                if (cnt>2) {
                    vs(la[2]+j,vl(la[2]+j)+v2); vs(lb[2]+j,vl(lb[2]+j)+_mm256_xor_pd(s,w2));
                    if (cnt>3) {
                        vs(la[3]+j,vl(la[3]+j)+v3); vs(lb[3]+j,vl(lb[3]+j)+_mm256_xor_pd(s,w3));
                    }
                }
            }
        }
    }

    template<int k>
    static inline void high_dot(const Fv* d,const Fv* ma,const Fv* mb,Fv* aa,Fv* bb,
                                const Translation::PairOffset* off,int first,int end) {
        Fv a[k],b[k];
        const char* value=reinterpret_cast<const char*>(d);
        for(int i=0;i<k;++i) a[i]=b[i]=_mm256_setzero_ps();
        for(int j=first;j<end;++j) {
            Fv u=ma[j],v=mb[j];
            const auto& o=off[j];
            for(int i=0;i<k;++i) {
                Fv q=*reinterpret_cast<const Fv*>(value+o.a[i]);
                a[i]=_mm256_fmadd_ps(q,v,a[i]);
                b[i]=_mm256_fmadd_ps(q,u,b[i]);
            }
        }
        for(int i=0;i<k;++i) { aa[i]=a[i]; bb[i]=b[i]; }
    }

    void high_batch(const double* const a[8],const double* const b[8],double* const la[8],
                    double* const lb[8],int cnt,int p,int low,const double* x,const double* y,const double* z) const {
        V sc[2][maxh+2], t[2][hdpad];
        Fv d[hdpad],ma[hpad],mb[hpad],g[hpad+4],j[hpad+4];
        for(int k=0;k<2;++k) {
            V xx=vl(x+4*k),yy=vl(y+4*k),zz=vl(z+4*k);
            V r=_mm256_sqrt_pd(fm(xx,xx,fm(yy,yy,zz*zz)));
            sc[k][0]=vb(1.); sc[k][1]=_mm256_div_pd(vb(1.),r);
            for(int d=2;d<=p+1;++d) sc[k][d]=sc[k][d-1]*sc[k][1];
            derivative(t[k],p,xx*sc[k][1],yy*sc[k][1],zz*sc[k][1]);
        }
        for(int k=nhd(low);k<nhd(p);++k) d[k]=pack8(t[0][k],t[1][k]);
        for(int u=0,k=0;u<nh(p-1);u+=4) {
            Fv m[4],n[4];
            V a0[2][4],b0[2][4];
            for(int j=0;j<2;++j) {
                for(int i=0;i<4;++i) { a0[j][i]=vl(a[4*j+i]+u); b0[j][i]=vl(b[4*j+i]+u); }
                transpose(a0[j][0],a0[j][1],a0[j][2],a0[j][3]);
                transpose(b0[j][0],b0[j][1],b0[j][2],b0[j][3]);
            }
            for(int v=0;v<4;++v) {
                while(u+v>=nh(k)) ++k;
                V s=(k&1)?vb(-1.):vb(1.);
                m[v]=pack8(a0[0][v]*sc[0][k],a0[1][v]*sc[1][k]);
                n[v]=pack8(b0[0][v]*(s*sc[0][k]),b0[1][v]*(s*sc[1][k]));
                ma[u+v]=m[v]; mb[u+v]=n[v];
            }
        }
        g[0]=j[0]=_mm256_setzero_ps();
        for(int i=nh(p);i<nh(p)+4;++i) g[i]=j[i]=_mm256_setzero_ps();
        for(const Group& u:groups) {
            if(u.deg>p) break;
            int end=nh(p-u.deg),first=u.deg>low?0:nh(low-u.deg);
            auto a=g+u.begin,b=j+u.begin;
            const auto* o=u.off.data();
            switch(u.len) {
                case 4: high_dot<4>(d,ma,mb,a,b,o,first,end); break;
                case 3: high_dot<3>(d,ma,mb,a,b,o,first,end); break;
                case 2: high_dot<2>(d,ma,mb,a,b,o,first,end); break;
                case 1: high_dot<1>(d,ma,mb,a,b,o,first,end); break;
            }
        }
        for(int u=0,k=0;u<nh(p);u+=4) {
            int deg[4];
            for(int i=0;i<4;++i) {
                while(u+i>=nh(k) && k<p) ++k;
                deg[i]=k;
            }
            for(int b=0;b<2 && 4*b<cnt;++b) {
                V g0[4],g1[4];
                for(int i=0;i<4;++i) {
                    __m128 f=b?_mm256_extractf128_ps(g[u+i],1):_mm256_castps256_ps128(g[u+i]);
                    __m128 z=b?_mm256_extractf128_ps(j[u+i],1):_mm256_castps256_ps128(j[u+i]);
                    V s=sc[b][deg[i]+1];
                    g0[i]=_mm256_cvtps_pd(f)*s; g1[i]=_mm256_cvtps_pd(z)*((deg[i]&1)?-s:s);
                }
                transpose(g0[0],g0[1],g0[2],g0[3]); transpose(g1[0],g1[1],g1[2],g1[3]);
                for(int i=0;i<4 && 4*b+i<cnt;++i) {
                    double* a=la[4*b+i]+u; double* c=lb[4*b+i]+u;
                    vs(a,vl(a)+g0[i]); vs(c,vl(c)+g1[i]);
                }
            }
        }
    }

    void m2p(const double* m,int p,V x,V y,V z,V g[3]) const {
        V d[hdpad];
        derivative(d,p,x,y,z);
        V ax=vz(),ay=vz(),az=vz();
        for(int k=0;k<p;++k) {
            for(int j=k*k;j<nh(k);++j) {
                V z=vb((k&1)?-m[j]:m[j]);
                const auto& t=grad[j];
                ax=fm(z,d[t[0]],ax); ay=fm(z,d[t[1]],ay); az=fm(z,d[t[2]],az);
            }
        }
        g[0]=g[0]+ax; g[1]=g[1]+ay; g[2]=g[2]+az;
    }

    void polys(V* b,int p,V x,V y,V z,V one) const {
        b[0]=one; b[hpad-1]=vz();
        if(contiguous) {
            for(int d=1;d<=p;++d) {
                V id=vb(1./d);
                const V* prev=b+ih(d-1,0,0);
                const V* prev1=b+ih(d-1,1,0);
                V* out=b+ih(d,0,0);
                V* out1=b+ih(d,1,0);
                if(d==1) {
                    out[0]=x*one; out[1]=y*one; out1[0]=z*one;
                    continue;
                }
                out[0]=id*fnm(z,prev1[0],x*prev[0]);
                int j=1;
                if(d>=3) out[j++]=id*fnm(z,prev1[1],fm(x,prev[1],y*prev[0]));
                for(;j<=d-2;++j)
                    out[j]=id*fnm(z,prev1[j]+prev1[j-2],fm(x,prev[j],y*prev[j-1]));
                V v= fm(x,prev[d-1],y*prev[d-2]);
                if(d>=3) v=fnm(z,prev1[d-3],v);
                out[d-1]=id*v;
                out[d]=id*fnm(z,prev1[d-2],y*prev[d-1]);
                out1[0]=id*fm(x,prev1[0],z*prev[0]);
                for(int j=1;j<d-1;++j)
                    out1[j]=id*fm(x,prev1[j],fm(y,prev1[j-1],z*prev[j]));
                out1[d-1]=id*fm(y,prev1[d-2],z*prev[d-1]);
            }
            return;
        }
        for (int d=1;d<=p;++d) {
            V id=vb(1./d);
            for(int i=ih(d,0,0);i<ih(d,1,0);++i) {
                const Parents& e=pol[i];
                b[i]=id*fnm(z,b[e.l]+b[e.m],fm(x,b[e.i],y*b[e.j]));
            }
            for(int i=ih(d,1,0);i<nh(d);++i) {
                const Parents& e=pol[i];
                b[i]=id*fm(x,b[e.i],fm(y,b[e.j],z*b[e.k]));
            }
        }
    }
    void leaf_m(const double* const q[3],const Node& t,double* m) const {
        V sum[hcap], b[hpad];
        for(int j=0;j<nh(h);++j) sum[j]=vz();
        V x=vb(t.c[0]),y=vb(t.c[1]),z=vb(t.c[2]);
        for(int i=t.start;i<t.end;i+=4) {
            V one=vb(1.);
            if(i+4>t.end) one=_mm256_and_pd(one,mask4(t.end-i));
            polys(b,h,vl(q[0]+i)-x,vl(q[1]+i)-y,vl(q[2]+i)-z,one);
            for(int j=0;j<nh(h);++j) sum[j]=sum[j]+b[j];
        }
        for(int j=0;j<nh(h);++j) m[j]=hsum(sum[j]);
    }
    void leaf_l(const double* const q[3],double* const a[3],const Node& t,const double* l,int h) const {
        double c[3][hcap]{};
        V b[hpad];
        for (int d=1;d<=h;++d) for(int i=nh(d-1);i<nh(d);++i) {
            bool zz=i>=ih(d,1,0);
            const Parents& e=pol[i];
            if(e.i!=hpad-1) c[0][e.i]=l[i];
            if(e.j!=hpad-1) c[1][e.j]=l[i];
            if(zz) c[2][e.k]+=l[i];
            else {
                if(e.l!=hpad-1) c[2][e.l]-=l[i];
                if(e.m!=hpad-1) c[2][e.m]-=l[i];
            }
        }
        V x=vb(t.c[0]),y=vb(t.c[1]),z=vb(t.c[2]);
        for(int i=t.start;i<t.end;i+=4) {
            V one=vb(1.);
            if(i+4>t.end) one=_mm256_and_pd(one,mask4(t.end-i));
            polys(b,h-1,vl(q[0]+i)-x,vl(q[1]+i)-y,vl(q[2]+i)-z,one);
            V x=vz(),y=vz(),z=vz(),xx=vz(),yy=vz(),zz=vz();
            int j=0,m=nh(h-1);
            for(;j+1<m;j+=2) {
                x=fm(b[j],vb(c[0][j]),x); xx=fm(b[j+1],vb(c[0][j+1]),xx);
                y=fm(b[j],vb(c[1][j]),y); yy=fm(b[j+1],vb(c[1][j+1]),yy);
                z=fm(b[j],vb(c[2][j]),z); zz=fm(b[j+1],vb(c[2][j+1]),zz);
            }
            if(j<m) { x=fm(b[j],vb(c[0][j]),x); y=fm(b[j],vb(c[1][j]),y); z=fm(b[j],vb(c[2][j]),z); }
            vs(a[0]+i,vl(a[0]+i)+(x+xx));
            vs(a[1]+i,vl(a[1]+i)+(y+yy));
            vs(a[2]+i,vl(a[2]+i)+(z+zz));
        }
    }
    template<bool local>
    void shift(const double* src,double* dst,double dx,double dy,double dz,int active=-1) const {
        double buf[2][hcap];
        double sh[]={dx,dy,dz},v[maxh+1];
        int limit=active<0?h:active;
        for(int axis=0;axis<2;++axis) {
            const double* from=axis==0?src:buf[0];
            double* to=buf[axis];
            v[0]=1.;
            for(int k=1;k<=limit;++k) v[k]=v[k-1]*sh[axis]/k;
            for(const auto& l:lines[axis]) {
                int len=l.n-h+limit;
                if(len<=0) continue;
                double f[maxh+1];
                for(int k=0;k<len;++k) f[k]=from[l.at[k]];
                for(int k=0;k<len;++k) {
                    double s=f[k];
                    if constexpr(local) {
                        for(int j=k+1;j<len;++j) s+=f[j]*v[j-k];
                    } else {
                        for(int j=0;j<k;++j) s+=f[j]*v[k-j];
                    }
                    to[l.at[k]]=s;
                }
            }
        }
        double zm[ztable];
        v[0]=1.;
        for(int k=1;k<=limit;++k) {
            v[k]=v[k-1]*dz/k;
            for(int z=0;z<=1;++z) {
                int n=(z+k)/2;
                double a=(n&1)?-v[k]:v[k];
                for(int j=0;j<=n;++j) zm[zsindex(z,k,j)]=a*nchoose[n][j];
            }
        }
        const auto& rows=local?zs_down:zs_up;
        for(int i=0;i<nh(limit);++i) {
            double s=buf[1][i];
            for(const Zterm& z:rows[i]) {
                if constexpr(local) if(z.from>=nh(limit)) break;
                s+=zm[z.coeff]*buf[1][z.from];
            }
            dst[i]+=s;
        }
    }
};

struct Count {
    double near=0, nearf=0, calls=0, visit=0;
    double far[maxp+1]{};
    double correct[maxp+1]{}, harmonic[maxh+1]{};
    double banded=0.;
    double oneway=0.;
};

struct Solver {
    std::vector<Point> pt;
    std::vector<int> permutation;
    std::vector<Node> n;
    Aligned<double> q[3], a[3], mp, loc;
    Aligned<int32_t> fixed_pos[3];
    Aligned<int32_t> fine_pos[3];
    Aligned<double> hm,hl;
    Translation tr;
    Harmonic hr;
    int stride=0,hstride=0;
    int leaf=64, p=12, minp=5, h=18;
    double tolerance=1e-7, limit=1.;
    double threshold[maxh+1][256]{},cor_threshold[maxp+1][256]{};
    double cost_f[maxp+1]{},cost_c[maxp+1]{},cost_h[maxh+1]{};
    double bound=.96;
    double geometry=1.;
    double recenter=0.;
    double weight=1.;
    double radial=.25;
    double cor_amp=.35;
    int shape=0;
    int mixed=0;
    int cart_mixed=0;
    bool band=false;
    bool active_order=true;
    double band_cost[maxh+1][maxp+1]{};
    double shape_mix=.92, power_pen=.6;
    double envelope=0.;
    double exact=0.;
    double asymmetric=0.;
    double lookahead=0.;
    int float_direct=0;
    int direct_kernel=0;
    double f_range=.92, f_weak=.075, f_scale=0., f_cost=1.16e-9;
    double fine_range=0., fine_scale=0.;
    double f_live=.075, f_adapt=0.;
    float f_eps2=0.f,fine_eps2=0.f;
    int direct_floor=0;
    double halo=0.,typical_r=0.;
    bool concentrated=true;
    double median_c[3]{};
    double post=0.;
    double polish=0.;
    struct Concern { double severity, norm, distance_inv, source_scale; int order; };
    std::vector<std::array<Concern,2>> concerns;
    int tail_start=0;
    double tail_frac=0.,tail_tol=1e-10;
    double pt_thresh[maxh+1]{},pt_cor_thresh[maxp+1][256]{};
    int tail_mode=0;
    bool rotated=false;
    double rotation[3][3]{};
    double aspect=1.;
    double cost_near=2.27e-9,cost_dot=.42e-9,cost_der=1.60e-9,cost_walk=14.e-9;
    int diag=0;
    Count count;
    bool fastplan=true, clockguard=true;
    double calibration=0.;
    int sample_div=8;
    std::vector<double> inv_sample;
    struct Task { int a,b; double expense; bool done=false; };
    std::vector<Task> jobs;
    double work_spent=0., planned_work=0., safe_end=0.;
    double guard_scale=1., plan_slope=.18;
    int guard_updates=0;
    bool hard_stop=false;
    double watchdog=0.;
    std::array<std::array<int,2>,8> queue[6][maxh+1]{};
    int queued[6][maxh+1]{};
    struct BandQueue { std::array<std::array<int,2>,8> id{}; int count=0; };
    BandQueue band_queue[maxh+1][maxp+1]{};

    double* moment(int i) { return mp.v+size_t(i)*stride; }
    double* local(int i) { return loc.v+size_t(i)*stride; }
    double* hmoment(int i) { return hm.v+size_t(i)*hstride; }
    double* hlocal(int i) { return hl.v+size_t(i)*hstride; }

    void orient() {
        const unsigned N=pt.size();
        if(N<2048) return;
        const int s=std::min(N,8192u);
        double mean[3]{},c[3][3]{};
        auto at=[&](uint32_t i) -> const Point& { return pt[(i*UINT32_C(2654435761))%N]; };
        for(int i=0;i<s;++i) for(int j=0;j<3;++j) mean[j]+=at(i).q[j]/s;
        for(int i=0;i<s;++i) {
            double d[3];
            for(int j=0;j<3;++j) d[j]=at(i).q[j]-mean[j];
            for(int j=0;j<3;++j) for(int k=0;k<=j;++k) c[j][k]+=d[j]*d[k];
        }
        for(int j=0;j<3;++j) {
            rotation[j][j]=1.;
            for(int k=0;k<j;++k) c[k][j]=c[j][k];
        }
        for(int j=0;j<7;++j) for(int u=0;u<3;++u) for(int v=u+1;v<3;++v) {
            if(std::abs(c[u][v])<1e-16*(std::abs(c[u][u])+std::abs(c[v][v]))) continue;
            double a=.5*std::atan2(2.*c[u][v],c[u][u]-c[v][v]), f=std::cos(a),g=std::sin(a);
            for(int i=0;i<3;++i) {
                double k=c[u][i], l=c[v][i];
                c[u][i]=f*k+g*l; c[v][i]=f*l-g*k;
                k=rotation[u][i]; l=rotation[v][i];
                rotation[u][i]=f*k+g*l; rotation[v][i]=f*l-g*k;
            }
            for(int i=0;i<3;++i) {
                double k=c[i][u],l=c[i][v];
                c[i][u]=f*k+g*l; c[i][v]=f*l-g*k;
            }
        }
        int order[3]={0,1,2};
        std::sort(order,order+3,[&](int a,int b) { return c[a][a]>c[b][b]; });
        if(c[order[0]][order[0]]>0.) aspect=std::max(0.,c[order[2]][order[2]]/c[order[0]][order[0]]);
        if(!(aspect<env("G_ROTATE",.065))) return;
        double base[3][3];
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) base[i][j]=rotation[order[i]][j];
        std::memcpy(rotation,base,sizeof(rotation));
        rotated=true;
        for(auto& point:pt) {
            const double x=point.q[0]-mean[0],y=point.q[1]-mean[1],z=point.q[2]-mean[2];
            for(int j=0;j<3;++j) point.q[j]=rotation[j][0]*x+rotation[j][1]*y+rotation[j][2]*z;
        }
    }
    Out result(int k,double mass) const {
        double ax=mass*a[0][k],ay=mass*a[1][k],az=mass*a[2][k];
        if(!rotated) return {ax,ay,az};
        auto orig=[&](int j) { return rotation[0][j]*ax+rotation[1][j]*ay+rotation[2][j]*az; };
        return {orig(0),orig(1),orig(2)};
    }
    void halo_setup() {
        if((halo<=0. && post<=0.) || pt.size()<2048) return;
        const uint32_t N=pt.size(), count=std::min(N,4096u);
        auto at=[&](uint32_t i) -> const Point& { return pt[hash32(i+18542u)%N]; };
        std::vector<double> vals(count);
        for(int k=0;k<3;++k) {
            for(uint32_t i=0;i<count;++i) vals[i]=at(i).q[k];
            std::nth_element(vals.begin(),vals.begin()+count/2,vals.end());
            median_c[k]=vals[count/2];
        }
        for(uint32_t i=0;i<count;++i) {
            const Point& t=at(i);
            double x=t.q[0]-median_c[0],y=t.q[1]-median_c[1],z=t.q[2]-median_c[2];
            vals[i]=x*x+y*y+z*z;
        }
        std::nth_element(vals.begin(),vals.begin()+count/2,vals.end());
        typical_r=std::sqrt(vals[count/2]);
        std::nth_element(vals.begin(),vals.begin()+count/20,vals.begin()+count/2);
        double inner=std::sqrt(vals[count/20]);
        concentrated=inner<.10 && inner<.090*typical_r;
    }

    int tree(int l,int r,int forced=0,int parent=-1) {
        double lo[3]={pt[l].q[0],pt[l].q[1],pt[l].q[2]}, hi[3]={lo[0],lo[1],lo[2]};
        double s[3]={0.,0.,0.};
        int il[3]={l,l,l},ih[3]={l,l,l};
        for (int i=l;i<r;++i) {
            for (int j=0;j<3;++j) {
                double x=pt[i].q[j];
                if (x<lo[j]) { lo[j]=x; il[j]=i; }
                if (x>hi[j]) { hi[j]=x; ih[j]=i; }
                s[j]+=x;
            }
        }
        int id=int(n.size());
        Node t{};
        t.start=l; t.end=r; t.left=t.right=-1;
        t.parent=parent;
        int axis=0;
        for (int j=1;j<3;++j) if (hi[j]-lo[j]>hi[axis]-lo[axis]) axis=j;
        double r2=0.,p4=0.,p16=0.,p40=0.;
        if (geometry!=0.) {
            const int idx[6]={il[0],ih[0],il[1],ih[1],il[2],ih[2]};
            double dl=0.;
            int u=l,v=l;
            for (int j=0;j<6;++j) for (int k=0;k<j;++k) {
                double x=pt[idx[j]].q[0]-pt[idx[k]].q[0],y=pt[idx[j]].q[1]-pt[idx[k]].q[1],z=pt[idx[j]].q[2]-pt[idx[k]].q[2];
                double d=x*x+y*y+z*z;
                if (d>dl) { dl=d; u=idx[j]; v=idx[k]; }
            }
            for (int j=0;j<3;++j) t.c[j]=.5*(pt[u].q[j]+pt[v].q[j]);
            double rad=.5*std::sqrt(dl), rad2=rad*rad;
            for (int i=l;i<r;++i) {
                double x=pt[i].q[0]-t.c[0],y=pt[i].q[1]-t.c[1],z=pt[i].q[2]-t.c[2];
                double rr=x*x+y*y+z*z;
                if (rr>rad2) {
                    double d=std::sqrt(rr);
                    double f=.5*(1.-rad/d);
                    t.c[0]+=f*x; t.c[1]+=f*y; t.c[2]+=f*z;
                    rad=.5*(rad+d);
                    rad2=rad*rad;
                }
            }
            if (geometry!=1.) for (int j=0;j<3;++j) t.c[j]=geometry*t.c[j]+(1.-geometry)*s[j]/(r-l);
        } else {
            for (int j=0;j<3;++j) t.c[j]=.75*(s[j]/(r-l))+.125*(lo[j]+hi[j]);
        }
        double rc[3]{},rweight=0.;
        for (int i=l;i<r;++i) {
            double x=pt[i].q[0]-t.c[0],y=pt[i].q[1]-t.c[1],z=pt[i].q[2]-t.c[2];
            double rr=x*x+y*y+z*z;
            r2=std::max(r2,rr);
            p4+=rr*rr;
            if(shape) {
                double r4=rr*rr,r8=r4*r4,r16=r8*r8;
                p16+=r16;
                p40+=(r16*r16)*r8;
            }
            if(recenter>0.) {
                double q=rr*rr*rr,v=q*q;
                rc[0]+=v*x; rc[1]+=v*y; rc[2]+=v*z; rweight+=v;
            }
        }
        if(recenter>0. && rweight>0.) {
            double c[3];
            for(int k=0;k<3;++k) c[k]=t.c[k]+recenter*rc[k]/rweight;
            double u2=0.,u4=0.,u16=0.,u40=0.;
            for(int i=l;i<r;++i) {
                double x=pt[i].q[0]-c[0],y=pt[i].q[1]-c[1],z=pt[i].q[2]-c[2];
                double rr=x*x+y*y+z*z,q4=rr*rr;
                u2=std::max(u2,rr); u4+=q4;
                if(shape) {
                    double q8=q4*q4,q16=q8*q8;
                    u16+=q16; u40+=(q16*q16)*q8;
                }
            }
            double d=1./(r-l);
            auto score=[&](double r2,double p4,double p16,double p40) {
                if(shape) return .39*std::sqrt(r2)+.23*std::pow(p16*d,.0625)+.38*std::pow(p40*d,.025);
                return .70*std::sqrt(r2)+.30*std::sqrt(std::sqrt(p4*d));
            };
            if(score(u2,u4,u16,u40)<score(r2,p4,p16,p40)) {
                for(int k=0;k<3;++k) t.c[k]=c[k];
                r2=u2; p4=u4; p16=u16; p40=u40;
            }
        }
        t.r=std::sqrt(r2);
        t.rf=shape?((1.-radial)*t.r+radial*std::pow(p40/(r-l),.025)):
            ((1.-radial)*t.r+radial*std::sqrt(std::sqrt(p4/(r-l))));
        t.rmsrc=shape?((1.-shape_mix)*t.r+shape_mix*std::pow(p16/(r-l),.0625)):t.rf;
        t.rhsrc=t.rmsrc;
        t.inva=1.;
        t.amp_bucket=144;
        double far=0.;
        if(typical_r>0.) {
            double x=t.c[0]-median_c[0],y=t.c[1]-median_c[1],z=t.c[2]-median_c[2];
            far=std::sqrt(x*x+y*y+z*z);
            t.watch=post>0. && far+t.r>5.5*typical_r && far>2.8*typical_r;
        }
        n.push_back(t);
        int capacity=leaf;
        if(halo>0. && typical_r>0. && r-l<=leaf && r-l>7) {
            double ratio=far/(3.5*typical_r);
            if(ratio>1.) capacity=std::max(7,int(leaf/std::min(5.,1.+halo*(ratio-1.))));
        }
        if (r-l>capacity || forced) {
            double mid=.5*(lo[axis]+hi[axis]);
            int k=forced?forced:int(std::partition(pt.begin()+l,pt.begin()+r,[axis,mid](const Point& u) {
                return u.q[axis]<mid;
            })-pt.begin());
            if (k<=l || k>=r) k=l+(r-l)/2;
            int a=tree(l,k,0,id),b=tree(k,r,0,id);
            n[id].left=a; n[id].right=b;
        }
        return id;
    }

    int partition_tail() {
        int N=int(pt.size());
        if(N<2048 || tail_frac<=0.) return N;
        auto sample_id=[&](uint32_t i) { return (i*UINT32_C(2654435761))%N; };
        int m=std::min(N,4096);
        double center[3]{};
        std::vector<double> tmp(m);
        for(int axis=0;axis<3;++axis) {
            for(int i=0;i<m;++i) tmp[i]=pt[sample_id(i)].q[axis];
            std::nth_element(tmp.begin(),tmp.begin()+m/2,tmp.end());
            center[axis]=tmp[m/2];
        }
        auto r2=[&](const Point& p) {
            double x=p.q[0]-center[0],y=p.q[1]-center[1],z=p.q[2]-center[2];
            return x*x+y*y+z*z;
        };
        for(int i=0;i<m;++i) tmp[i]=r2(pt[sample_id(i)]);
        int k=std::clamp(int((1.-tail_frac)*m),m/2+1,m-1);
        std::nth_element(tmp.begin(),tmp.begin()+m/2,tmp.end());
        double mid=tmp[m/2];
        std::nth_element(tmp.begin()+m/2+1,tmp.begin()+k,tmp.end());
        double cut=std::max(tmp[k],mid*env("G_TAIL_RAD",12.25));
        if(tmp[m/2]<=0. || cut<=0.) return N;
        int l=int(std::partition(pt.begin(),pt.end(),[&](const Point& p) { return r2(p)<=cut; })-pt.begin());
        return l==0?N:l;
    }

    void pilot_eval(int i,double x,double y,double z,double a[3]) const {
        const Node& t=n[i];
        double dx=t.c[0]-x,dy=t.c[1]-y,dz=t.c[2]-z;
        double r2=dx*dx+dy*dy+dz*dz+eps2;
        if (t.r*t.r<.57*r2) {
            double f=t.cnt()/(r2*std::sqrt(r2));
            a[0]+=dx*f; a[1]+=dy*f; a[2]+=dz*f;
        } else if (t.leaf()) {
            V ax=vz(),ay=vz(),az=vz();
            V xx=vb(x),yy=vb(y),zz=vb(z);
            for (int j=t.start;j<t.end;j+=4) {
                V dx=vl(q[0].v+j)-xx,dy=vl(q[1].v+j)-yy,dz=vl(q[2].v+j)-zz;
                V rr=fm(dx,dx,fm(dy,dy,fm(dz,dz,vb(eps2))));
                V f=_mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(rr)));
                f=f*f*f;
                if (j+4>t.end) f=_mm256_and_pd(f,mask4(t.end-j));
                ax=fm(dx,f,ax); ay=fm(dy,f,ay); az=fm(dz,f,az);
            }
            a[0]+=hsum(ax); a[1]+=hsum(ay); a[2]+=hsum(az);
        } else {
            pilot_eval(t.left,x,y,z,a);
            pilot_eval(t.right,x,y,z,a);
        }
    }
    void pilot(int i) {
        Node& t=n[i];
        if (t.leaf()) {
            int s=std::min(4,t.cnt());
            double mean=0., inv=0.;
            double v[4];
            for (int k=0;k<s;++k) {
                int j=t.start+(2*k+1)*t.cnt()/(2*s);
                double a[3]{};
                pilot_eval(0,q[0][j],q[1][j],q[2][j],a);
                double r=a[0]*a[0]+a[1]*a[1]+a[2]*a[2];
                mean+=(v[k]=r);
            }
            double floor=mean/(s*16.)+1e-40;
            for (int k=0;k<s;++k) inv+=1./std::max(v[k],floor);
            t.inva=std::sqrt(inv/s);
        } else {
            pilot(t.left); pilot(t.right);
            const Node &a=n[t.left],&b=n[t.right];
            t.inva=std::sqrt((a.inva*a.inva*a.cnt()+b.inva*b.inva*b.cnt())/t.cnt());
        }
    }

    static int bucket(double imp) {
        uint64_t q;
        std::memcpy(&q,&imp,sizeof(q));
        return std::clamp(int(q>>49)-(1023<<3)+144,0,255);
    }

    static uint32_t hash32(uint32_t x) {
        x^=x>>16; x*=UINT32_C(0x7feb352d);
        x^=x>>15; x*=UINT32_C(0x846ca68b);
        return x^(x>>16);
    }
    void select(int i,uint32_t salt) {
        Node& t=n[i];
        if(t.leaf()) {
            t.leaves=1;
            t.selected=(hash32(uint32_t(t.start)+salt)&(sample_div-1))==0;
        } else {
            select(t.left,salt); select(t.right,salt);
            t.leaves=n[t.left].leaves+n[t.right].leaves;
            t.selected=n[t.left].selected+n[t.right].selected;
        }
    }
    double sample_weight(int a,int b) const {
        return inv_sample[n[a].leaves+(a==b?0:n[b].leaves)];
    }

    template<bool calc>
    void query(int i,V x,V y,V z,V g[3]) {
        const Node& u=n[i];
        V dx=x-vb(u.c[0]),dy=y-vb(u.c[1]),dz=z-vb(u.c[2]);
        V r2=fm(dx,dx,fm(dy,dy,dz*dz));
        __m128d a=_mm_min_pd(_mm256_castpd256_pd128(r2),_mm256_extractf128_pd(r2,1));
        double r=_mm_cvtsd_f64(_mm_min_sd(a,_mm_unpackhi_pd(a,a)));
        double rb=u.r*u.r,rr=r+eps2;
        int lap=0,cor=0,full=0;
        if(rb<pt_thresh[p]*rr) {
            full=p;
            while(full>minp && rb<pt_thresh[full-1]*rr) --full;
        }
        double hrb=u.rhsrc*u.rhsrc;
        if(h && r>32.*eps2 && hrb<pt_thresh[h]*r && rb<.64*r) {
            lap=h;
            while(lap>6 && hrb<pt_thresh[lap-1]*r) --lap;
            int k=bucket(eps2/r);
            if(rb<pt_cor_thresh[p][k]*r) {
                cor=p;
                while(cor>minp && rb<pt_cor_thresh[cor-1][k]*r) --cor;
            }
            if(!cor || (full && nh(lap)+2*ncoef(cor)>ncoef(full))) lap=0;
        }
        int estimate=lap?(nh(lap)+2*ncoef(cor)):full?ncoef(full):10000000;
        if((lap || full) && (!u.leaf() || u.cnt()*8>estimate)) {
            if constexpr(calc) {
                if(lap) {
                    hr.m2p(hmoment(i),lap,dx,dy,dz,g);
                    tr.m2p(moment(i),cor,dx,dy,dz,r2,g,true);
                } else tr.m2p(moment(i),full,dx,dy,dz,r2,g,false);
            }
        } else if(!u.leaf()) {
            query<calc>(u.left,x,y,z,g); query<calc>(u.right,x,y,z,g);
        } else if constexpr(calc) {
            for(int j=u.start;j<u.end;++j) {
                V xj=vb(q[0][j])-x,yj=vb(q[1][j])-y,zj=vb(q[2][j])-z;
                V r2=fm(xj,xj,fm(yj,yj,fm(zj,zj,vb(eps2))));
                V f=inv3(r2);
                g[0]=fm(f,xj,g[0]); g[1]=fm(f,yj,g[1]); g[2]=fm(f,zj,g[2]);
            }
        }
    }
    void point_thresholds() {
        for(int k=minp;k<=std::max(p,h);++k) {
            pt_thresh[k]=std::pow(tail_tol,2./k);
            if(k<=p) for(int j=0;j<256;++j)
                pt_cor_thresh[k][j]=std::min(.8,std::pow(tail_tol*std::exp2(-(j-144)/8.)/(cor_amp*(k+2)*(k+2)),2./k));
        }
    }
    void refine_points(int i,int end) {
        V v[3];
        const V mask=mask4(end-i);
        for(int axis=0;axis<3;++axis) {
            v[axis]=vl(q[axis].v+i);
            if(i+4>end) v[axis]=_mm256_blendv_pd(vb(q[axis][i]),v[axis],mask);
        }
        V g[3]={vz(),vz(),vz()};
        query<true>(0,v[0],v[1],v[2],g);
        if(i+4<=end) for(int j=0;j<3;++j) vs(a[j].v+i,g[j]);
        else for(int j=0;j<3;++j) _mm256_maskstore_pd(a[j].v+i,_mm256_castpd_si256(mask),g[j]);
    }
    void refine_tail() {
        point_thresholds();
        for(const Node& t:n) if(t.leaf() && t.start>=tail_start) {
            for(int i=t.start;i<t.end;i+=4) refine_points(i,t.end);
        }
    }
    void note_concern(int a,int b,double rr,int order,double rad,double amplitude) {
        const Node& t=n[a];
        if(!t.watch || t.r<.65*rad || !order) return;
        double sn=1./std::sqrt(rr),q0=(t.r+rad)*sn;
        if(q0==0. || q0>.97) return;
        double w=amplitude*n[b].cnt()*order/(rr*(1.-q0*q0));
        double est=w*std::pow(q0,order);
        auto& s=concerns[a];
        if(est>s[0].severity) {
            s[1]=s[0];
            s[0]={est,w,sn,rad,order};
        } else if(est>s[1].severity) s[1]={est,w,sn,rad,order};
    }
    int finish_distant() {
        if((concerns.empty() && polish<=0.) || guard_updates>3) return 0;
        double deadline=.972*limit-.004-3.5e-8*permutation.size(), start=cpu();
        if(deadline-start<.023*limit+.002) return 0;
        struct Block { int start,end; double err; };
        std::vector<Block> todo;
        for(size_t j=0;j<n.size();++j) if(n[j].leaf() && (n[j].watch || polish>0.)) {
            const Node& t=n[j];
            const double weak=polish>0.?1./(t.inva*t.inva*polish*polish):0.;
            for(int i=t.start;i<t.end;i+=4) {
                double e=0.;
                for(int k=i;k<std::min(t.end,i+4);++k) {
                    double g=0.;
                    if(!concerns.empty() && t.watch) for(int u=int(j);u>=0;u=n[u].parent) {
                        if(!concerns[u][0].order) continue;
                        const Node& p=n[u];
                        double x=q[0][k]-p.c[0],y=q[1][k]-p.c[1],z=q[2][k]-p.c[2];
                        double r=std::sqrt(x*x+y*y+z*z);
                        for(const Concern& c:concerns[u]) if(c.order)
                            g+=c.norm*std::pow((r+c.source_scale)*c.distance_inv,c.order);
                    }
                    double r2=a[0][k]*a[0][k]+a[1][k]*a[1][k]+a[2][k]*a[2][k];
                    if(r2<weak) g=std::max(g,.0625*tolerance/t.inva);
                    if(g>0.) {
                        e=std::max(e,g/std::sqrt(r2+1e-40));
                    }
                }
                if(e>tolerance*post) todo.push_back({i,t.end,e});
            }
        }
        std::sort(todo.begin(),todo.end(),[](const Block& a,const Block& b) { return a.err>b.err; });
        tail_tol=std::clamp(tolerance*.004,2e-14,8e-11);
        point_thresholds();
        int done=0;
        int check=permutation.size()>1048576?4:8;
        for(const auto& t:todo) {
            if((done%check)==0 && cpu()>deadline) break;
            refine_points(t.start,t.end);
            ++done;
        }
        return done;
    }

    void leaf_moment(const Node& t,double* m) const {
        V cm[cap];
        for (int k=0;k<ncoef(p);++k) cm[k]=vz();
        for (int i=t.start;i<t.end;i+=4) {
            V xx[maxp+1],yy[maxp+1],zz[maxp+1];
            xx[0]=i+4<=t.end?vb(1.):_mm256_and_pd(vb(1.),mask4(t.end-i));
            yy[0]=zz[0]=vb(1.);
            V x=vl(q[0].v+i)-vb(t.c[0]),y=vl(q[1].v+i)-vb(t.c[1]),z=vl(q[2].v+i)-vb(t.c[2]);
            for (int k=1;k<=p;++k) {
                xx[k]=xx[k-1]*x;
                yy[k]=yy[k-1]*y;
                zz[k]=zz[k-1]*z;
            }
            for (int z=0,k=0;z<=p;++z) for (int y=0;y<=p-z;++y) {
                V yz=yy[y]*zz[z];
                for (int x=0;x<=p-y-z;++x,++k) cm[k]=fm(yz,xx[x],cm[k]);
            }
        }
        for (int k=0;k<ncoef(p);++k) {
            int j=tr.leaf_order[k];
            m[j]=hsum(cm[k])*tr.scale[j];
        }
    }
    void upward(int i) {
        const Node& t=n[i];
        double* m=moment(i);
        double* mh=h?hmoment(i):nullptr;
        if (t.leaf()) {
            leaf_moment(t,m);
            if(h) {
                const double* qv[3]={q[0].v,q[1].v,q[2].v};
                hr.leaf_m(qv,t,mh);
            }
        } else {
            for (int j:{t.left,t.right}) {
                upward(j);
                const Node& u=n[j];
                double x=u.c[0]-t.c[0],y=u.c[1]-t.c[1],z=u.c[2]-t.c[2];
                tr.shift<false>(moment(j),m,x,y,z);
                if(h) hr.shift<false>(hmoment(j),mh,x,y,z);
            }
        }
        if(shape && h) {
            double amp=1.;
            n[i].rhsrc=(1.-shape_mix)*t.r+shape_mix*hr.source_radius(mh,t,shape,envelope,amp);
            n[i].amp_bucket=bucket(amp);
        }
    }

    template<int nt,bool estrin=false>
    void near_row(int i,int l,int r) {
        V x[nt],y[nt],z[nt],ax[nt],ay[nt],az[nt];
        for (int u=0;u<nt;++u) {
            x[u]=vb(q[0][i+u]); y[u]=vb(q[1][i+u]); z[u]=vb(q[2][i+u]);
            ax[u]=ay[u]=az[u]=vz();
        }
        auto block=[&](int j, V mask) {
            V xx=vl(q[0].v+j), yy=vl(q[1].v+j), zz=vl(q[2].v+j);
            V bx=vl(a[0].v+j), by=vl(a[1].v+j), bz=vl(a[2].v+j);
            for (int u=0;u<nt;++u) {
                V dx=xx-x[u], dy=yy-y[u], dz=zz-z[u];
                V f=inv3<estrin>(fm(dx,dx,fm(dy,dy,fm(dz,dz,vb(eps2)))));
                f=_mm256_and_pd(f,mask);
                ax[u]=fm(f,dx,ax[u]); ay[u]=fm(f,dy,ay[u]); az[u]=fm(f,dz,az[u]);
                bx=fnm(f,dx,bx); by=fnm(f,dy,by); bz=fnm(f,dz,bz);
            }
            vs(a[0].v+j,bx); vs(a[1].v+j,by); vs(a[2].v+j,bz);
        };
        int j=l;
        V all=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        for (;j+4<=r;j+=4) block(j,all);
        if (j<r) block(j,mask4(r-j));
        for (int u=0;u<nt;++u) {
            a[0][i+u]+=hsum(ax[u]); a[1][i+u]+=hsum(ay[u]); a[2][i+u]+=hsum(az[u]);
        }
    }
    void p2p(const Node& t,const Node& u,bool self) {
        if (self) {
            if(direct_kernel>=2) for (int i=t.start;i+1<t.end;++i) near_row<1,true>(i,i+1,t.end);
            else for (int i=t.start;i+1<t.end;++i) near_row<1>(i,i+1,t.end);
        } else {
            const bool flip=t.cnt()>u.cnt();
            const Node& a=flip?u:t;
            const Node& b=flip?t:u;
            int i=a.start;
            if(direct_kernel==1) for(;i<a.end;++i) near_row<1>(i,b.start,b.end);
            if(direct_kernel==2) for (;i+2<=a.end;i+=2) near_row<2,true>(i,b.start,b.end);
            if(direct_kernel==3) for (;i+3<=a.end;i+=3) near_row<3,true>(i,b.start,b.end);
            for (;i+2<=a.end;i+=2) near_row<2>(i,b.start,b.end);
            if (i<a.end) near_row<1>(i,b.start,b.end);
        }
    }
    int can_float(const Node& x,const Node& y,bool self) const {
        if(!float_direct || self || x.cnt()>512 || y.cnt()>512 || x.cnt()<12 || y.cnt()<12) return false;
        double dx=x.c[0]-y.c[0],dy=x.c[1]-y.c[1],dz=x.c[2]-y.c[2];
        double r2=dx*dx+dy*dy+dz*dz, r=x.r+y.r;
        double room=f_range-r;
        if(room<=0. || r2>=room*room) return false;
        if(float_direct==1 && (r*r>=.90*r2 || std::max(x.cnt()*y.inva,y.cnt()*x.inva)>=f_live*(r2+eps2))) return 0;
        double extra=fine_range-r;
        return extra>0. && r2<extra*extra?2:1;
    }
    void near_float(const Node& x,const Node& y,int level) {
        const Node &u=x.cnt()>y.cnt()?y:x,&v=x.cnt()>y.cnt()?x:y;
        const int l=v.start,n=v.cnt(),aligned=(n+7)&~7;
        Fv ep=_mm256_set1_ps(level==2?fine_eps2:f_eps2);
        const Fv zero=_mm256_setzero_ps();
        const __m256i idx=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
        double s=level==2?fine_scale:f_scale,conv=s*s;
        const auto* fixed=level==2?fine_pos:fixed_pos;
        alignas(32) float acc[3][520];
        for(int i0=u.start;i0<u.end;i0+=16) {
            for(int k=0;k<3;++k) std::fill(acc[k],acc[k]+aligned,0.f);
            int i1=std::min(i0+16,u.end);
            for(int i=i0;i<i1;++i) {
                __m256i X=_mm256_set1_epi32(fixed[0][i]),Y=_mm256_set1_epi32(fixed[1][i]),Z=_mm256_set1_epi32(fixed[2][i]);
                Fv ax=zero,ay=zero,az=zero;
                for(int j=0;j<aligned;j+=8) {
                    auto diff=[&](int axis,__m256i target) {
                        __m256i p=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(fixed[axis].v+l+j));
                        return _mm256_cvtepi32_ps(_mm256_sub_epi32(p,target));
                    };
                    Fv dx=diff(0,X),dy=diff(1,Y),dz=diff(2,Z);
                    Fv r2=_mm256_fmadd_ps(dx,dx,_mm256_fmadd_ps(dy,dy,_mm256_fmadd_ps(dz,dz,ep)));
                    Fv f=finv3(r2);
                    if(j+8>n) f=_mm256_and_ps(f,_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n-j),idx)));
                    ax=_mm256_fmadd_ps(f,dx,ax); ay=_mm256_fmadd_ps(f,dy,ay); az=_mm256_fmadd_ps(f,dz,az);
                    _mm256_store_ps(acc[0]+j,_mm256_fnmadd_ps(f,dx,_mm256_load_ps(acc[0]+j)));
                    _mm256_store_ps(acc[1]+j,_mm256_fnmadd_ps(f,dy,_mm256_load_ps(acc[1]+j)));
                    _mm256_store_ps(acc[2]+j,_mm256_fnmadd_ps(f,dz,_mm256_load_ps(acc[2]+j)));
                }
                a[0][i]+=conv*sumf8(ax); a[1][i]+=conv*sumf8(ay); a[2][i]+=conv*sumf8(az);
            }
            for(int k=0;k<3;++k) {
                int j=0;
                V c=vb(conv);
                for(;j+4<=n;j+=4) {
                    V w=_mm256_cvtps_pd(_mm_load_ps(acc[k]+j));
                    vs(a[k].v+l+j,fm(c,w,vl(a[k].v+l+j)));
                }
                for(;j<n;++j) a[k][l+j]+=conv*acc[k][j];
            }
        }
    }

    void cart_high(const double* const a[8],const double* const b[8],double* const la[8],
                   double* const lb[8],int cnt,int p,int low,const double* x,const double* y,const double* z) const {
        V sc[2][maxp+2],t[2][padded];
        Fv d[padded],ma[padded],mb[padded],g[padded+4],j[padded+4];
        for(int k=0;k<2;++k) {
            V xx=vl(x+4*k),yy=vl(y+4*k),zz=vl(z+4*k);
            V r=_mm256_sqrt_pd(fm(xx,xx,fm(yy,yy,fm(zz,zz,vb(eps2)))));
            sc[k][0]=vb(1.); sc[k][1]=_mm256_div_pd(vb(1.),r);
            for(int i=2;i<=p+1;++i) sc[k][i]=sc[k][i-1]*sc[k][1];
            tr.vderivatives(t[k],p,xx*sc[k][1],yy*sc[k][1],zz*sc[k][1],vb(1.));
        }
        for(int k=ncoef(low);k<ncoef(p);++k) d[k]=pack8(t[0][k],t[1][k]);
        for(int u=0,k=0;u<ncoef(p-1);u+=4) {
            V a0[2][4],b0[2][4];
            V sign=tr.signs[u/4];
            for(int j=0;j<2;++j) {
                for(int i=0;i<4;++i) {
                    a0[j][i]=vl(a[4*j+i]+u);
                    b0[j][i]=_mm256_xor_pd(sign,vl(b[4*j+i]+u));
                }
                transpose(a0[j][0],a0[j][1],a0[j][2],a0[j][3]);
                transpose(b0[j][0],b0[j][1],b0[j][2],b0[j][3]);
            }
            for(int v=0;v<4;++v) {
                while(u+v>=ncoef(k)) ++k;
                ma[u+v]=pack8(a0[0][v]*sc[0][k],a0[1][v]*sc[1][k]);
                mb[u+v]=pack8(b0[0][v]*sc[0][k],b0[1][v]*sc[1][k]);
            }
        }
        g[0]=j[0]=_mm256_setzero_ps();
        for(int i=ncoef(p);i<ncoef(p)+4;++i) g[i]=j[i]=_mm256_setzero_ps();
        for(const auto& u:tr.groups) {
            if(u.deg>p) break;
            int end=ncoef(p-u.deg),first=u.deg>low?0:ncoef(low-u.deg);
            auto a=g+u.begin,b=j+u.begin;
            const auto* o=u.off.data();
            switch(u.len) {
                case 4: Harmonic::high_dot<4>(d,ma,mb,a,b,o,first,end); break;
                case 3: Harmonic::high_dot<3>(d,ma,mb,a,b,o,first,end); break;
                case 2: Harmonic::high_dot<2>(d,ma,mb,a,b,o,first,end); break;
                case 1: Harmonic::high_dot<1>(d,ma,mb,a,b,o,first,end); break;
            }
        }
        for(int u=0,k=0;u<ncoef(p);u+=4) {
            int deg[4];
            for(int i=0;i<4;++i) {
                while(u+i>=ncoef(k) && k<p) ++k;
                deg[i]=k;
            }
            for(int b=0;b<2 && 4*b<cnt;++b) {
                V g0[4],g1[4];
                for(int i=0;i<4;++i) {
                    __m128 f=b?_mm256_extractf128_ps(g[u+i],1):_mm256_castps256_ps128(g[u+i]);
                    __m128 z=b?_mm256_extractf128_ps(j[u+i],1):_mm256_castps256_ps128(j[u+i]);
                    V d=sc[b][deg[i]+1];
                    g0[i]=_mm256_cvtps_pd(f)*d;
                    g1[i]=_mm256_cvtps_pd(z)*((deg[i]&1)?-d:d);
                }
                transpose(g0[0],g0[1],g0[2],g0[3]); transpose(g1[0],g1[1],g1[2],g1[3]);
                for(int i=0;i<4 && 4*b+i<cnt;++i) {
                    double* a=la[4*b+i]+u; double* c=lb[4*b+i]+u;
                    vs(a,vl(a)+g0[i]); vs(c,vl(c)+g1[i]);
                }
            }
        }
    }
    int batch_size(int type) const { return type==3 || type==5?8:4; }
    void flush(int type,int order,int low=0) {
        const bool bq=low!=0;
        auto& pairs=bq?band_queue[order][low].id:queue[type][order];
        int& stored=bq?band_queue[order][low].count:queued[type][order];
        int num=stored;
        if (!num) return;
        const double* ma[8]; const double* mb[8]; double* la[8]; double* lb[8];
        alignas(32) double x[8],y[8],z[8];
        for (int i=0;i<batch_size(type);++i) {
            int a=pairs[i<num?i:0][0],b=pairs[i<num?i:0][1];
            if(type==2 || type==3) {
                ma[i]=hmoment(a); mb[i]=hmoment(b); la[i]=hlocal(a); lb[i]=hlocal(b);
                n[a].used_h=std::max(n[a].used_h,uint8_t(order));
                n[b].used_h=std::max(n[b].used_h,uint8_t(order));
            } else {
                ma[i]=moment(a); mb[i]=moment(b); la[i]=local(a); lb[i]=local(b);
                n[a].used_f=std::max(n[a].used_f,uint8_t(order));
                if(type!=4) n[b].used_f=std::max(n[b].used_f,uint8_t(order));
            }
            x[i]=n[a].c[0]-n[b].c[0]; y[i]=n[a].c[1]-n[b].c[1]; z[i]=n[a].c[2]-n[b].c[2];
        }
        if(type==3) {
            if(mixed>low) for(int i=0;i<num;i+=4)
                hr.batch(ma+i,mb+i,la+i,lb+i,std::min(num-i,4),mixed,vl(x+i),vl(y+i),vl(z+i),low);
            hr.high_batch(ma,mb,la,lb,num,order,std::max(low,mixed),x,y,z);
        }
        else if(type==2) hr.batch(ma,mb,la,lb,num,order,vl(x),vl(y),vl(z),low);
        else if(type==4) tr.batch<true>(ma,mb,la,lb,num,order,vl(x),vl(y),vl(z));
        else if(type==5) {
            for(int i=0;i<num;i+=4)
                tr.batch(ma+i,mb+i,la+i,lb+i,std::min(num-i,4),cart_mixed,vl(x+i),vl(y+i),vl(z+i));
            cart_high(ma,mb,la,lb,num,order,cart_mixed,x,y,z);
        }
        else tr.batch(ma,mb,la,lb,num,order,vl(x),vl(y),vl(z),type==1);
        stored=0;
    }
    void enqueue(int type,int order,int a,int b) {
        int& n=queued[type][order];
        queue[type][order][n++]={a,b};
        if(n==batch_size(type)) flush(type,order);
    }
    void enqueue_cart(int order,int a,int b) {
        enqueue(cart_mixed && order>=cart_mixed+3?5:0,order,a,b);
    }
    bool mix_band(int h,int low) const {
        return mixed && h>=std::max(mixed,low)+4;
    }
    void enqueue_band(int high,int low,int a,int b) {
        BandQueue& q=band_queue[high][low];
        q.id[q.count++]={a,b};
        int typ=mix_band(high,low)?3:2;
        if(q.count==(typ==3?8:4)) flush(typ,high,low);
    }
    double hybrid_cost(int lap,int cor) const {
        return band?band_cost[lap][cor]:cost_h[lap]+cost_c[cor];
    }
    template<bool calc>
    void direct(int a,int b,double w) {
        const Node &x=n[a],&y=n[b];
        double size=a==b ? double(x.cnt())*(x.cnt()-1)*.5 : double(x.cnt())*y.cnt();
        const int f=can_float(x,y,a==b);
        if constexpr(calc) {
            if(f) near_float(x,y,f);
            else p2p(x,y,a==b);
            work_spent+=(f?f_cost:cost_near)*size+22e-9;
        }
        else {
            count.calls+=w;
            if(f) count.nearf+=w*size;
            else count.near+=w*size;
        }
    }
    template<size_t Nd>
    static int get_order(const double (&th)[Nd][256],int bucket,double rr,double rad2,int lo,int hi) {
        if(rad2>=th[hi][bucket]*rr) return 0;
        while(hi>lo && rad2<th[hi-1][bucket]*rr) --hi;
        return hi;
    }
    template<size_t Nd>
    static int order_both(const double (&th)[Nd][256],int a,int b,double rr,double d1,double d2,int lo,int hi) {
        if(d1>=th[hi][a]*rr || d2>=th[hi][b]*rr) return 0;
        while(hi>lo && d1<th[hi-1][a]*rr && d2<th[hi-1][b]*rr) --hi;
        return hi;
    }
    struct Asym {
        int big,small,lp,point;
        double cost;
    };
    Asym asym_pair(int a,int b,double r2,int wa,int wb,double ra2,double rb2) const {
        if(n[a].cnt()<n[b].cnt()) {
            std::swap(a,b); std::swap(wa,wb); std::swap(ra2,rb2);
        }
        const Node& u=n[a],&v=n[b];
        if(v.cnt()>2*leaf || v.cnt()*12>u.cnt() || v.r<.65*u.r) return {};
        int lp=get_order(threshold,wa,r2+eps2,ra2,minp,p);
        if(!lp) return {};
        double d=std::max(0.,std::sqrt(r2)-v.r),rr=d*d+eps2;
        if(u.r*u.r>.46*rr) return {};
        int jt=std::min(255,wb+28);
        int point=get_order(threshold,jt,rr,u.rmsrc*u.rmsrc,minp,p);
        if(!point) return {};
        double cost=.79*cost_f[lp]+(v.cnt()+3)/4*(3.55e-9*ncoef(point)+19.e-9);
        return {a,b,lp,point,cost};
    }
    void asym_force(const Asym& p) {
        enqueue(4,p.lp,p.big,p.small);
        const Node& src=n[p.big],&tgt=n[p.small];
        V sx=vb(src.c[0]),sy=vb(src.c[1]),sz=vb(src.c[2]);
        const double* m=moment(p.big);
        for(int i=tgt.start;i<tgt.end;i+=4) {
            V x=vl(q[0].v+i)-sx,y=vl(q[1].v+i)-sy,z=vl(q[2].v+i)-sz;
            V mask=mask4(tgt.end-i);
            if(i+4>tgt.end) {
                x=_mm256_blendv_pd(vb(q[0][i]-src.c[0]),x,mask);
                y=_mm256_blendv_pd(vb(q[1][i]-src.c[1]),y,mask);
                z=_mm256_blendv_pd(vb(q[2][i]-src.c[2]),z,mask);
            }
            V rr=fm(x,x,fm(y,y,z*z)),g[3]={vz(),vz(),vz()};
            tr.m2p(m,p.point,x,y,z,rr,g,false);
            for(int k=0;k<3;++k) {
                if(i+4>tgt.end) g[k]=_mm256_and_pd(mask,g[k]);
                vs(a[k].v+i,vl(a[k].v+i)+g[k]);
            }
        }
    }

    struct Choice { int full,lap,cor; Asym one; double x,y,z,r2,rr; };
    Choice choose(int ia,int ib,bool try_asym) const {
        const Node &t=n[ia],&u=n[ib];
        Choice c{};
        c.x=t.c[0]-u.c[0]; c.y=t.c[1]-u.c[1]; c.z=t.c[2]-u.c[2];
        c.r2=c.x*c.x+c.y*c.y+c.z*c.z; c.rr=c.r2+eps2;
        double rfull=t.r+u.r,rs=rfull*rfull;
        if(rs>=bound*c.rr) return c;
        double f=std::max(.12,1.-rs/c.rr);
        bool ta=tail_mode==2 && t.start>=tail_start, tb=tail_mode==2 && u.start>=tail_start;
        double inv=1./(c.rr*(shape ? (1.-power_pen*(1.-f)) : f*f));
        int wa=weight==0.?144:bucket((ta?0.:u.cnt()*t.inva)*inv);
        int wb=weight==0.?144:bucket((tb?0.:t.cnt()*u.inva)*inv);
        int j=std::max(wa,wb);
        double rad=t.rf+u.rf,rad2=rad*rad;
        double ra=t.rf+u.rmsrc,rb=u.rf+t.rmsrc,ra2=ta?0.:ra*ra,rb2=tb?0.:rb*rb;
        double ha=t.rf+u.rhsrc,hb=u.rf+t.rhsrc,ha2=ta?0.:ha*ha,hb2=tb?0.:hb*hb;
        c.full=shape?order_both(threshold,wa,wb,c.rr,ra2,rb2,minp,p):
            get_order(threshold,j,c.rr,rad2,minp,p);
        if(h && rs<bound*c.r2 && c.r2>32.*eps2 && (!c.full || c.full>=8)) {
            if(envelope>0. && weight>.10 && shape) {
                int a=std::clamp(wa+int((u.amp_bucket-144)/weight),0,255);
                int b=std::clamp(wb+int((t.amp_bucket-144)/weight),0,255);
                c.lap=order_both(threshold,a,b,c.r2,ha2,hb2,6,h);
                if(c.lap) {
                    int mono=order_both(threshold,wa,wb,c.r2,ta?0.:t.rf*t.rf,tb?0.:u.rf*u.rf,6,h);
                    c.lap=mono?std::max(c.lap,mono):0;
                }
            } else c.lap=shape?order_both(threshold,wa,wb,c.r2,ha2,hb2,6,h):
                 get_order(threshold,j,c.r2,rad2,6,h);
            if(c.lap && (band || !c.full || cost_h[c.lap]<cost_f[c.full])) {
                int e=bucket(eps2/c.r2);
                int cb=std::clamp(e+int(weight*(j-144)),0,255);
                c.cor=shape?order_both(cor_threshold,std::clamp(e+int(weight*(wa-144)),0,255),
                    std::clamp(e+int(weight*(wb-144)),0,255),c.r2,ra2,rb2,minp,p):
                    get_order(cor_threshold,cb,c.r2,rad2,minp,p);
                if(c.cor && band && c.cor>=c.lap) {
                    if(!c.full || c.cor<c.full) c.full=c.cor;
                    c.lap=0;
                }
                else if(!c.cor || (c.full && hybrid_cost(c.lap,c.cor)>cost_f[c.full])) c.lap=0;
            } else c.lap=0;
        }
        if(try_asym && asymmetric && shape && !(ta || tb)) {
            Asym a=asym_pair(ia,ib,c.r2,wa,wb,ra2,rb2);
            if(a.lp && a.cost<asymmetric*double(t.cnt())*u.cnt()*cost_near &&
                    (c.lap?a.cost<asymmetric*hybrid_cost(c.lap,c.cor):!c.full || a.cost<asymmetric*cost_f[c.full])) c.one=a;
        }
        return c;
    }
    double preview(int a,int b) const {
        const Node &x=n[a],&y=n[b];
        double direct=double(x.cnt())*y.cnt()*(can_float(x,y,false)?f_cost:cost_near)+22e-9;
        if(direct_floor && uint64_t(x.cnt())*y.cnt()<=unsigned(direct_floor)) return direct;
        Choice c=choose(a,b,false);
        if(c.lap||c.full) {
            double far=c.lap?hybrid_cost(c.lap,c.cor):cost_f[c.full];
            return exact && direct<exact*far?direct:far;
        }
        if(x.leaf() && y.leaf()) return direct;
        return 1e6;
    }

    template<bool calc,bool sampled=false>
    void walk(int ia,int ib) {
        const Node &t=n[ia],&u=n[ib];
        if constexpr(sampled) if(!(t.selected || u.selected)) return;
        if(tail_mode==2 && t.start>=tail_start && u.start>=tail_start) return;
        double w=sampled?sample_weight(ia,ib):1.;
        if constexpr(!calc) count.visit+=w;
        else {
            work_spent+=cost_walk;
            if(clockguard && (hard_stop || work_spent>=watchdog)) {
                if(!hard_stop) {
                    double remaining=safe_end-cpu();
                    if(remaining<.003+.0035*limit) { hard_stop=true; guard_updates+=10; }
                    watchdog=work_spent+std::max(.0002,std::min(.010*limit,.30*remaining));
                }
                if(hard_stop) {
                    emergency({ia,ib,0.,false});
                    return;
                }
            }
        }
        if(direct_floor && uint64_t(t.cnt())*u.cnt()<=unsigned(direct_floor)) {
            direct<calc>(ia,ib,w);
            return;
        }
        if(ia!=ib) {
            Choice c=choose(ia,ib,true);
            int lap=c.lap,cor=c.cor,order=c.full;
            double rr=c.rr,r2=c.r2;
            if(c.one.lp) {
                if constexpr(calc) { asym_force(c.one); work_spent+=c.one.cost; }
                else count.oneway+=w*c.one.cost;
                return;
            }
            if(lookahead && (lap>=16 || (!lap && order>=11)) && !(t.leaf() && u.leaf())) {
                double budget=lookahead*(lap?hybrid_cost(lap,cor):cost_f[order]);
                double p2=double(t.cnt())*u.cnt()*(can_float(t,u,false)?f_cost:cost_near);
                if(exact && p2<budget*exact) budget=p2*lookahead;
                bool first=!t.leaf() && (u.leaf() || t.r>u.r);
                if(first && preview(t.left,ib)+preview(t.right,ib)+2*cost_walk<budget) {
                    walk<calc,sampled>(t.left,ib); walk<calc,sampled>(t.right,ib);
                    return;
                }
                if(!first && preview(ia,u.left)+preview(ia,u.right)+2*cost_walk<budget) {
                    walk<calc,sampled>(ia,u.left); walk<calc,sampled>(ia,u.right);
                    return;
                }
            }
            {
                if (lap) {
                    double cost=hybrid_cost(lap,cor);
                    if(exact && double(t.cnt())*u.cnt()*(can_float(t,u,false)?f_cost:cost_near)<exact*cost) {
                        direct<calc>(ia,ib,w);
                        return;
                    }
                    if constexpr(calc) {
                        if(band) { enqueue_band(lap,cor,ia,ib); enqueue_cart(cor,ia,ib); }
                        else { enqueue(mixed && lap>=mixed+4?3:2,lap,ia,ib); enqueue(1,cor,ia,ib); }
                        work_spent+=cost;
                        if(post>0.) {
                            note_concern(ia,ib,r2,lap,u.rhsrc,1.);
                            note_concern(ib,ia,r2,lap,t.rhsrc,1.);
                            double amp=cor_amp*(cor+2)*(cor+2)*eps2/r2;
                            note_concern(ia,ib,rr,cor,u.rmsrc,amp);
                            note_concern(ib,ia,rr,cor,t.rmsrc,amp);
                        }
                    }
                    else { count.harmonic[lap]+=w; count.correct[cor]+=w; count.banded+=w*cost; }
                    return;
                }
                if(order) {
                    if(exact && double(t.cnt())*u.cnt()*(can_float(t,u,false)?f_cost:cost_near)<exact*cost_f[order]) {
                        direct<calc>(ia,ib,w);
                        return;
                    }
                    if constexpr(calc) {
                        if (tr.batched && order>=6) enqueue_cart(order,ia,ib);
                        else {
                            tr.m2l(moment(ia),moment(ib),local(ia),local(ib),order,c.x,c.y,c.z,rr);
                            n[ia].used_f=std::max(n[ia].used_f,uint8_t(order));
                            n[ib].used_f=std::max(n[ib].used_f,uint8_t(order));
                        }
                        work_spent+=cost_f[order];
                        if(post>0.) {
                            note_concern(ia,ib,rr,order,u.rmsrc,1.);
                            note_concern(ib,ia,rr,order,t.rmsrc,1.);
                        }
                    }
                    else count.far[order]+=w;
                    return;
                }
            }
        }
        if (t.leaf() && u.leaf()) direct<calc>(ia,ib,w);
        else if (ia==ib) {
            walk<calc,sampled>(t.left,t.left);
            walk<calc,sampled>(t.left,t.right);
            walk<calc,sampled>(t.right,t.right);
        } else if (!t.leaf() && (u.leaf() || t.r>u.r)) {
            walk<calc,sampled>(t.left,ib);
            walk<calc,sampled>(t.right,ib);
        } else {
            walk<calc,sampled>(ia,u.left);
            walk<calc,sampled>(ia,u.right);
        }
    }
    void eval(const Node& t,const double* l,int p) {
        double lc[cap];
        // Reorder coefficients for nested Horner evaluation of the gradient.
        int k=0;
        for (int z=p;z>=0;--z) for (int y=p-z;y>=0;--y) for (int x=p-y-z;x>=0;--x) {
            int h=ind(x,y,z);
            lc[k++]=l[h]*tr.scale[h];
        }
        for (int i=t.start;i<t.end;i+=4) {
            V x=vl(q[0].v+i)-vb(t.c[0]),y=vl(q[1].v+i)-vb(t.c[1]),z=vl(q[2].v+i)-vb(t.c[2]);
            V val=vz(),ax=vz(),ay=vz(),az=vz();
            const double* b=lc;
            for (int nz=0;nz<=p;++nz) {
                V w=vz(),wx=vz(),wy=vz();
                for (int ny=0;ny<=nz;++ny) {
                    V f=vb(*b++),fx=vz();
                    for (int nx=0;nx<ny;++nx) {
                        fx=fm(fx,x,f);
                        f=fm(f,x,vb(*b++));
                    }
                    wy=fm(wy,y,w);
                    wx=fm(wx,y,fx);
                    w=fm(w,y,f);
                }
                az=fm(az,z,val);
                ax=fm(ax,z,wx);
                ay=fm(ay,z,wy);
                val=fm(val,z,w);
            }
            if (i+4>t.end) {
                V mask=mask4(t.end-i);
                ax=_mm256_and_pd(ax,mask); ay=_mm256_and_pd(ay,mask); az=_mm256_and_pd(az,mask);
            }
            vs(a[0].v+i,vl(a[0].v+i)+ax);
            vs(a[1].v+i,vl(a[1].v+i)+ay);
            vs(a[2].v+i,vl(a[2].v+i)+az);
        }
    }
    void downward(int i) {
        const Node& t=n[i];
        if(tail_mode==2 && t.start>=tail_start) return;
        double* l=local(i);
        int f=active_order?t.used_f:p,g=active_order?t.used_h:h;
        if (t.leaf()) {
            if(f) eval(t,l,f);
            if(g) {
                const double* qp[3]={q[0].v,q[1].v,q[2].v};
                double* ap[3]={a[0].v,a[1].v,a[2].v};
                hr.leaf_l(qp,ap,t,hlocal(i),g);
            }
        } else for (int j:{t.left,t.right}) {
            Node& u=n[j];
            double x=u.c[0]-t.c[0],y=u.c[1]-t.c[1],z=u.c[2]-t.c[2];
            if(f) {
                tr.shift<true>(l,local(j),x,y,z,f);
                u.used_f=std::max(u.used_f,uint8_t(f));
            }
            if(g) {
                hr.shift<true>(hlocal(i),hlocal(j),x,y,z,g);
                u.used_h=std::max(u.used_h,uint8_t(g));
            }
            downward(j);
        }
    }

    void set_tolerance(double tol) {
        tolerance=tol;
        f_live=f_weak*(f_adapt>0.?std::min(1.,tol/f_adapt):1.);
        for (int k=minp;k<=std::max(p,h);++k)
            for (int j=0;j<256;++j) {
                threshold[k][j]=std::min(bound, std::pow(tol*std::exp2(-weight*(j-144)/8.),2./k));
                if(k<=p) cor_threshold[k][j]=std::min(bound,
                    std::pow(tol*std::exp2(-(j-144)/8.)/(cor_amp*(k+2)*(k+2)),2./k));
            }
    }
    void init_cost() {
        double batched_cost[maxp+1]{};
        for (int k=minp;k<=p;++k) {
            int nv=0,ns=0;
            for (int d=1;d<=k;++d) ns+=(ncoef(d)-ncoef(d-1))*ncoef(k-d);
            for (const auto& r:tr.rows) {
                if (r.d>k) break;
                nv+=((r.len+3)/4)*ncoef(k-r.d);
            }
            cost_f[k]=tr.batched && k>=6 ? cost_dot*ns+cost_der*ncoef(k) : .95e-9*nv+3.0e-9*ncoef(k);
            batched_cost[k]=cost_dot*ns+cost_der*ncoef(k);
            cost_c[k]=cost_dot*ns+1.75*cost_der*ncoef(k);
            if(cart_mixed && k>=cart_mixed+3)
                cost_f[k]=batched_cost[k]=cost_f[cart_mixed]+.55*cost_dot*ns+.65*cost_der*ncoef(k)+.22e-6;
        }
        int entries[maxh+1]{};
        for(int k=1;k<=h;++k) {
            int ns=0;
            for(int d=1;d<=k;++d) ns+=(2*d+1)*nh(k-d);
            entries[k]=ns;
            cost_h[k]=cost_dot*ns+cost_der*nh(k);
            if(mixed && k>=mixed+4)
                cost_h[k]=cost_h[mixed]+.56*cost_dot*ns+.60*cost_der*nh(k)+.10e-6;
        }
        if(band) for(int k=6;k<=h;++k) for(int j=minp;j<std::min(k,p+1);++j) {
            double cost=cost_dot*(entries[k]-entries[j])+cost_der*nh(k);
            if(mix_band(k,j)) {
                int d=std::max(mixed,j);
                cost=cost_dot*(entries[d]-entries[j]+.56*(entries[k]-entries[d]))
                    +.85*cost_der*nh(k)+.20e-6;
            }
            band_cost[k][j]=cost+batched_cost[j];
        }
    }
    double estimate() const {
        double cost=cost_near*count.near+f_cost*count.nearf+22e-9*count.calls+cost_walk*count.visit;
        for(int k=minp;k<=p;++k) cost+=count.far[k]*cost_f[k];
        cost+=count.banded+count.oneway;
        return cost;
    }
    void make_jobs(int ia,int ib,int depth) {
        const Node &t=n[ia],&u=n[ib];
        if(depth==0 || (t.leaf() && u.leaf()) || (direct_floor && uint64_t(t.cnt())*u.cnt()<=unsigned(direct_floor))) {
            jobs.push_back({ia,ib,0.});
        } else {
            const double prod=double(t.cnt())*u.cnt();
            const auto descend=[&](int a,int b) {
                double p=double(n[a].cnt())*n[b].cnt();
                make_jobs(a,b,depth-(p>.77*prod?0:1));
            };
            if(ia==ib) {
                descend(t.left,t.left); descend(t.left,t.right); descend(t.right,t.right);
            } else if(!t.leaf() && (u.leaf() || t.r>u.r)) {
                descend(t.left,ib); descend(t.right,ib);
            } else {
                descend(ia,u.left); descend(ia,u.right);
            }
        }
    }
    double sample_plan(double logtol,bool sample,size_t first=0) {
        set_tolerance(std::exp(logtol));
        count=Count{};
        double cost=0.;
        for(size_t j=first;j<jobs.size();++j) {
            Task& t=jobs[j];
            if(t.done) continue;
            if(sample) walk<false,true>(t.a,t.b);
            else {
                walk<false>(t.a,t.b);
                double next=estimate();
                t.expense=next-cost;
                cost=next;
            }
        }
        return sample?estimate():cost;
    }
    void plan(double t_up) {
        make_jobs(0,0,8);
        double forced=env("G_TOL",0.);
        double goal=env("G_TARGET",permutation.size()>=262144?.928:.911)*limit;
        safe_end=env("G_SAFE",.965)*limit-(t_up*1.02+3e-8*permutation.size()+.005);
        if(forced>0.) {
            clockguard=false;
            set_tolerance(forced);
            if(diag) sample_plan(std::log(forced),false);
            return;
        }
        if(fastplan) {
            sample_div=permutation.size()<=65536?8:16;
            const uint32_t seed=uint32_t(env("GALAXY_RUN_SEED",0.));
            select(0,UINT32_C(0xab168893)+seed*UINT32_C(0xec472129));
            inv_sample.resize(n[0].leaves+1);
            double no=1., p0=1.-1./sample_div;
            for(int j=1;j<=n[0].leaves;++j) {
                no*=p0;
                inv_sample[j]=1./(1.-no);
            }
        }
        const double fixed=t_up*.91+3e-8*permutation.size()+.006;
        auto left=[&]() {
            return std::max(.065*limit,goal-cpu()-fixed);
        };
        double lo=std::log(1e-16),hi=0.;
        double t=std::clamp(std::log(env("G_TGUESS",aspect<.065?1e-7:5e-6)),lo+1.,hi-1.);
        double cur=0., lastCost=0., lastT=0.;
        for(int iter=0;iter<(fastplan?4:6);++iter) {
            cur=sample_plan(t,fastplan);
            double remain=left();
            if(iter && lastCost>0. && std::abs(t-lastT)>.08) {
                double s=std::log(lastCost/cur)/(t-lastT);
                if(s>0.) plan_slope=std::clamp(s,.075,.68);
            }
            double err=std::log(cur/remain);
            if(err>0.) lo=std::max(t,lo);
            else hi=std::min(t,hi);
            if(std::abs(err)<.013) break;
            double tn=t+std::clamp(err/plan_slope,-8.,8.);
            if(tn<=lo+1e-6 || tn>=hi-1e-6) tn=.5*(lo+hi);
            lastCost=cur; lastT=t; t=tn;
        }
        double cost=sample_plan(t,false), remain=left();
        if(cost>0. && std::abs(std::log(cost/remain))>.023) {
            t=std::clamp(t+std::log(cost/remain)/plan_slope,std::log(1e-16),0.);
            cost=sample_plan(t,false);
            remain=left();
            if(cost>remain*1.06) {
                t=std::min(0.,t+std::log(cost/remain)/std::max(.09,plan_slope));
                cost=sample_plan(t,false);
            }
        }
        planned_work=cost;
    }

    void emergency(const Task& job) {
        const Node &u=n[job.a],&v=n[job.b];
        auto sample=[&](const Node& t,const Node& s,double* l,bool self) {
            // A bounded-cost softened field from representative points.
            int m=std::min(16,s.cnt());
            for(int k=0;k<m;++k) {
                int j=s.start+int(uint64_t(2*k+1)*s.cnt()/(2*m));
                double x=q[0][j]-t.c[0],y=q[1][j]-t.c[1],z=q[2][j]-t.c[2];
                double r2=x*x+y*y+z*z+eps2;
                double w=(double(s.cnt())/m)/(r2*std::sqrt(r2));
                l[1]+=w*x; l[2]+=w*y; l[3]+=w*z;
                if(self) {
                    a[0][j]-=w*x;
                    a[1][j]-=w*y;
                    a[2][j]-=w*z;
                }
            }
        };
        sample(u,v,local(job.a),job.a==job.b);
        n[job.a].used_f=std::max(n[job.a].used_f,uint8_t(1));
        if(job.a!=job.b) {
            sample(v,u,local(job.b),false);
            n[job.b].used_f=std::max(n[job.b].used_f,uint8_t(1));
        }
    }
    void flush_pending() {
        for(int t=0;t<6;++t) for(int k=minp;k<=((t==2 || t==3)?h:p);++k) flush(t,k);
        if(band) for(int k=6;k<=h;++k) for(int j=minp;j<std::min(k,p+1);++j)
            flush(mix_band(k,j)?3:2,k,j);
    }
    void calibrate() {
        if(calibration<=0. || !clockguard || planned_work<1.65 || jobs.size()<30) return;
        const double work=planned_work, old_tol=tolerance;
        constexpr int bins=9;
        int pick[bins];
        double distance[bins];
        for(int k=0;k<bins;++k) { pick[k]=-1; distance[k]=1.; }
        double at=0.;
        for(size_t i=0;i<jobs.size();++i) {
            const Task& t=jobs[i];
            double f=t.expense/work;
            int k=std::clamp(int((at+t.expense*.5)*bins/work),0,bins-1);
            at+=t.expense;
            if(f<.0011 || f>.0056) continue;
            double d=std::abs(f-.0035);
            if(d<distance[k]) { pick[k]=i; distance[k]=d; }
        }
        double initial=0.;
        for(int i:pick) if(i>=0) initial+=jobs[i].expense;
        if(initial<.012*work) return;
        set_tolerance(old_tol*.25);
        double t0=cpu();
        for(int i:pick) if(i>=0) {
            auto& t=jobs[i];
            walk<true>(t.a,t.b);
            t.done=true;
        }
        flush_pending();
        double dt=cpu()-t0;
        if(dt<=0. || work_spent<=0.) return;
        double ratio=std::clamp(dt/work_spent,.71,1.35);
        double blend=rotated?.72:.57;
        guard_scale=std::max(rotated?.83:.89,1.+blend*(ratio-1.));
        double expense=work-initial;
        auto available=[&]() {
            double margin=(1.-calibration)*limit;
            return std::max(.09*work,(safe_end-cpu()-margin)/guard_scale);
        };
        double t=std::log(old_tol);
        double plan_time=cpu();
        double goal=available()-.009*work;
        t=std::clamp(t+std::clamp(std::log(expense/goal)/plan_slope,-5.,4.),std::log(1e-16),0.);
        expense=sample_plan(t,false);
        double later=available();
        if(std::abs(std::log(expense/later))>.033) {
            t=std::clamp(t+std::clamp(std::log(expense/later)/plan_slope,-2.,2.),std::log(1e-16),0.);
            expense=sample_plan(t,false);
        }
        planned_work=expense;
        if(diag) std::fprintf(stderr,"calibration model %.5f actual %.5f scale %.4f replan %.4f\n",
            work_spent,dt,guard_scale,cpu()-plan_time);
    }
    void execute_jobs() {
        double pred=planned_work, start=cpu(), last=start, ran=0.;
        double recent=0., recent_pred=0.;
        bool emergency_mode=false;
        for(size_t i=0;i<jobs.size();++i) {
            if(jobs[i].done) continue;
            double dur=jobs[i].expense;
            if(clockguard && !hard_stop && !emergency_mode && (recent_pred>=.023*planned_work || dur>=.055*planned_work || i+1==jobs.size())) {
                double now=cpu(),room=safe_end-now;
                ran+=recent_pred;
                if(recent_pred>.008*planned_work && now>last) guard_scale=
                    std::clamp(.68*guard_scale+.32*(now-last)/recent_pred,.66,1.58);
                recent_pred=0.;
                last=now;
                if(room<.003 || (room<.11*limit && room<.006+1.12*guard_scale*dur) ||
                        (room<.022*limit && pred*guard_scale>1.30*room)) {
                    emergency_mode=true;
                    guard_updates+=10;
                } else if(pred*guard_scale>1.028*room && ran>.085*planned_work && guard_updates<4) {
                    double reserve=.013*limit;
                    double shift=std::clamp(std::log(pred*guard_scale/std::max(.04*limit,room-reserve))/
                        std::max(.09,plan_slope),.10,4.);
                    double request=std::min(0.,std::log(tolerance)+shift);
                    pred=sample_plan(request,false,i);
                    dur=jobs[i].expense;
                    last=cpu();
                    ++guard_updates;
                    if(safe_end-last<.10*limit && last+1.12*guard_scale*dur>safe_end) {
                        emergency_mode=true;
                        guard_updates+=10;
                    }
                }
            }
            if(emergency_mode || hard_stop) emergency(jobs[i]);
            else walk<true>(jobs[i].a,jobs[i].b);
            pred=std::max(0.,pred-dur);
            recent_pred+=dur;
        }
    }
    void run() {
        const int N=int(pt.size());
        leaf=std::clamp(int(env("G_LEAF",N<=65536?64:N<=262144?88:N<=1048576?135:202)),16,512);
        limit=env("GALAXY_CPU_LIMIT_S",N<=65536?1.6:4e-5*N);
        if (!(limit>0.)) limit=1.;
        p=std::clamp(int(env("G_ORDER",N>=1048576?15:N>=262144?13:12)),5,maxp);
        h=std::clamp(int(env("G_HARM",N>=262144?22:limit<1.13?18:20)),0,maxh);
        if(h<6) h=0;
        minp=std::min(p,5);
        diag=env("G_DIAG",0)!=0.;
        tr.batched=env("G_BATCH",1)!=0.;
        geometry=env("G_GEOM",1.);
        recenter=env("G_REC",.12);
        weight=env("G_WEIGHT",.40);
        radial=env("G_RADIAL",.65);
        bound=env("G_BOUND",.74);
        cor_amp=env("G_CORAMP",.265);
        exact=env("G_EXACT",1.60);
        asymmetric=env("G_ASYM",1.28);
        lookahead=env("G_LOOK",.9);
        hr.contiguous=env("G_CONTIG",1.)!=0.;
        active_order=env("G_ACTIVE",1.)!=0.;
        float_direct=int(env("G_FDIRECT",N>=1048576?1:0));
        direct_kernel=int(env("G_DK",0.));
        f_weak=env("G_FWEAK",.075);
        f_cost*=env("G_FCOST",1.);
        direct_floor=std::max(0,int(env("G_DIRECT",156)));
        halo=env("G_HALO",N<=1048576?.46:.18);
        post=env("G_POST",0.);
        polish=env("G_POLISH",5.75);
        shape=std::clamp(int(env("G_SHAPE",4)),0,10);
        shape_mix=env("G_SHMIX",.92);
        power_pen=env("G_PEN",.6);
        envelope=env("G_AMP",0.);
        mixed=std::clamp(int(env("G_MIXED",11)),0,maxh);
        if(mixed<6 || mixed+4>h) mixed=0;
        cart_mixed=std::clamp(int(env("G_CMIX",N>=1048576?11:0)),0,maxp);
        if(cart_mixed<6 || cart_mixed+3>p || !tr.batched) cart_mixed=0;
        band=env("G_BAND",1.)!=0.;
        fastplan=env("G_FASTPLAN",1.)!=0.;
        clockguard=env("G_GUARD",1.)!=0.;
        calibration=env("G_CALIB",N>=262144?.975:0.);
        tail_frac=env("G_TAIL_FRAC",0.);
        tail_tol=env("G_TAIL_TOL",1e-10);
        tail_mode=int(env("G_TAIL",0));
        cost_near*=env("G_P2P_COST",1.);
        cost_dot*=env("G_M2L_COST",.61);
        cost_der*=env("G_M2L_COST",1.);
        orient();
        if(rotated) {
            if(!std::getenv("G_LEAF")) leaf=N<=65536?64:N<=262144?94:N<=1048576?124:177;
            if(!std::getenv("G_ORDER")) p=N<=65536?12:15;
            if(!std::getenv("G_HARM")) h=N<=65536?h:20;
            if(!std::getenv("G_FDIRECT")) float_direct=N>=262144?1:0;
            if(!std::getenv("G_CMIX") && N>=262144) cart_mixed=11;
        }
        f_adapt=env("G_FADAPT",N<=262144?1.25e-7:3.2e-8);
        halo_setup();
        if(N>=1048576 && !rotated && !std::getenv("G_CALIB"))
            calibration=(typical_r>0. && !concentrated)?.960:0.;
        if(N==262144 && !rotated && concentrated && limit<5.5 && !std::getenv("G_CALIB"))
            calibration=.952;
        n.reserve(4*N/leaf+100);
        tail_start=tail_mode?partition_tail():N;
        tree(0,N,tail_start<N?tail_start:0);
        for (int j=0;j<3;++j) {
            q[j].alloc(N+4,true);
            a[j].alloc(N+4,true);
            for (int k=0;k<N;++k) q[j][k]=pt[k].q[j];
        }
        permutation.resize(N);
        for(int k=0;k<N;++k) permutation[k]=pt[k].orig;
        std::vector<Point>().swap(pt);
        const int power=std::clamp(int(env("G_FSHIFT",31)),24,40);
        double coord_bound=n[0].r+std::max({std::abs(n[0].c[0]),std::abs(n[0].c[1]),std::abs(n[0].c[2])});
        if(coord_bound>=std::ldexp(1.,62-power)) float_direct=0;
        if(float_direct) {
            f_scale=std::ldexp(1.,power);
            f_range=.999*std::ldexp(1.,31-power);
            f_eps2=float(eps2*f_scale*f_scale);
            for(int k=0;k<3;++k) {
                fixed_pos[k].alloc(N+8,true);
                for(int j=0;j<N;++j) fixed_pos[k][j]=int32_t(int64_t(std::round(q[k][j]*f_scale)));
            }
            int extra=std::clamp(int(env("G_FINE",N>=1048576?3:2)),0,6);
            if(extra>0 && coord_bound<std::ldexp(1.,62-power-extra)) {
                fine_scale=std::ldexp(1.,power+extra);
                fine_range=.999*std::ldexp(1.,31-power-extra);
                fine_eps2=float(eps2*fine_scale*fine_scale);
                for(int k=0;k<3;++k) {
                    fine_pos[k].alloc(N+8,true);
                    for(int j=0;j<N;++j) fine_pos[k][j]=int32_t(int64_t(std::round(q[k][j]*fine_scale)));
                }
            }
        }
        double t0=cpu();
        if (n.size()==1) {
            p2p(n[0],n[0],true);
            return;
        }
        if (weight!=0.) pilot(0);
        auto storage=[&]() {
            return n.size()*size_t(2*((ncoef(p)+7)&~3)+(h?2*((nh(h)+7)&~3):0))*8;
        };
        while(h>16 && storage()>1500000000ULL) --h;
        while(p>10 && storage()>1500000000ULL) --p;
        if(storage()>1500000000ULL) h=0;
        while(p>minp && storage()>1500000000ULL) --p;
        if(cart_mixed+3>p) cart_mixed=0;
        if(mixed+4>h) mixed=0;
        tr.init(p);
        stride=(ncoef(p)+7)&~3;
        if(h) {
            hstride=(nh(h)+7)&~3;
            hr.init(h);
            if(shape) hr.init_power();
        }
        init_cost();
        size_t s=n.size()*size_t(stride);
        mp.alloc(s,true); loc.alloc(s,true);
        if(h) { hm.alloc(n.size()*size_t(hstride),true); hl.alloc(n.size()*size_t(hstride),true); }
        if(post>0.) concerns.resize(n.size());
        double t1=cpu();
        upward(0);
        double t2=cpu();
        plan(t2-t1);
        calibrate();
        double tplan=cpu();
        execute_jobs();
        flush_pending();
        double t3=cpu();
        downward(0);
        double t4=cpu();
        if(tail_start<N) refine_tail();
        int refined=finish_distant();
        if (diag) {
            std::fprintf(stderr,"N %d nodes %zu p %d h %d leaf %d tol %.6g limit %.3f shape %d aspect %.5g, near %llu calls %llu visits %llu est %.4fs\n",
                N,n.size(),p,h,leaf,tolerance,limit,shape,aspect,(unsigned long long)count.near,
                (unsigned long long)count.calls,(unsigned long long)count.visit,estimate());
            std::fprintf(stderr,"cpu init %.4f plan %.4f up %.4f walk %.4f down %.4f tail %d/%.4f\n",
                t1,tplan-t2,t2-t1,t3-tplan,t4-t3,N-tail_start,cpu()-t4);
            std::fprintf(stderr,"work %.4f scale %.4f guard %d slope %.4f\n",work_spent,guard_scale,guard_updates,plan_slope);
            std::fprintf(stderr,"refined %d tiles\n",refined);
            if(float_direct) std::fprintf(stderr,"float pairs %.0f\n",count.nearf);
            for (int k=minp;k<=p;++k) std::fprintf(stderr," %d:%llu",k,(unsigned long long)count.far[k]);
            std::fputc('\n',stderr);
            if(h) {
                for(int k=minp;k<=p;++k) std::fprintf(stderr," c%d:%llu",k,(unsigned long long)count.correct[k]);
                for(int k=6;k<=h;++k) std::fprintf(stderr," h%d:%llu",k,(unsigned long long)count.harmonic[k]);
                std::fputc('\n',stderr);
            }
        }
    }
};

int solve(const char* input,const char* output) {
    FILE* f=std::fopen(input,"rb");
    if (!f) return 1;
    struct stat st;
    if (fstat(fileno(f),&st) || st.st_size%sizeof(Input) || st.st_size<=0 ||
            uint64_t(st.st_size)/sizeof(Input)>4194304) { std::fclose(f); return 1; }
    int N=st.st_size/sizeof(Input);
    Solver s;
    s.pt.resize(N);
    double mass=0.;
    std::array<Input,4096> buf;
    for (int i=0;i<N;) {
        int len=std::min(N-i,int(buf.size()));
        if (std::fread(buf.data(),sizeof(Input),len,f)!=size_t(len)) { std::fclose(f); return 1; }
        if (!i) mass=buf[0].m;
        for (int j=0;j<len;++j) {
            const Input& q=buf[j];
            s.pt[i+j]={{q.x,q.y,q.z},i+j};
        }
        i+=len;
    }
    std::fclose(f);
    s.run();
    std::vector<Out> acc(N);
    for (int k=0;k<N;++k) acc[s.permutation[k]]=s.result(k,mass);
    f=std::fopen(output,"wb");
    if (!f) return 1;
    bool ok=std::fwrite(acc.data(),sizeof(Out),N,f)==size_t(N);
    if (std::fclose(f)) ok=false;
    return !ok;
}

} // namespace

int main(int argc,char** argv) {
    if (argc!=3) return 1;
    try { return solve(argv[1],argv[2]); }
    catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
