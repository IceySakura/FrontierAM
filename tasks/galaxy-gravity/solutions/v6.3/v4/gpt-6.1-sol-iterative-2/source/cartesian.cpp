#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>
#include "kernels.h"
#include "batches.h"

namespace {
constexpr int MAX_ORDER=20;
constexpr int MAX_COEFF=1771;
constexpr double EPS2=.0001;
struct Index { uint8_t a,b,c,n; };
struct Derivative {
    uint32_t one[3], two[3];
};
struct Term { uint32_t packed; };
struct ShiftTerm { uint16_t source; uint8_t power, unused; };
struct Shift {
    std::vector<uint32_t> offsets;
    std::vector<ShiftTerm> terms;
};
struct RadialTerm { uint16_t source; double coefficient; };
struct Meta {
    int order=0, nl=0, force_count=0;
    std::vector<Index> indices;
    std::vector<int> lookup;
    std::vector<Derivative> derivative;
    std::vector<uint64_t> gradient;
    std::vector<uint32_t> offsets;
    std::vector<Term> terms;
    std::array<Shift,3> mm,ll;
    std::array<std::vector<RadialTerm>,11> radial;
    int index(int a,int b,int c) const { return lookup[(a*(order+1)+b)*(order+1)+c]; }
};

// Factorial-normalized source moments pair with unnormalized local derivatives.
Meta make_meta(int order) {
    Meta m; m.order=order;
    m.lookup.assign((order+1)*(order+1)*(order+1),-1);
    for(int n=0;n<=order;++n)
        for(int a=n;a>=0;--a)
            for(int b=n-a;b>=0;--b) {
                int c=n-a-b, i=m.indices.size();
                m.indices.push_back({uint8_t(a),uint8_t(b),uint8_t(c),uint8_t(n)});
                m.lookup[(a*(order+1)+b)*(order+1)+c]=i;
            }
    m.nl=m.indices.size();
    m.force_count=order*(order+1)*(order+2)/6;
    m.derivative.resize(m.nl);
    for(int i=1;i<m.nl;++i) {
        Index v=m.indices[i];
        int dims[3]={v.a,v.b,v.c};
        int axis=dims[0] ? 0 : (dims[1] ? 1 : 2);
        Derivative d{};
        for(int k=0;k<3;++k) {
            int n=dims[k];
            if(n) {
                int p[3]={dims[0],dims[1],dims[2]}; --p[k];
                d.one[k]=m.index(p[0],p[1],p[2]);
                d.one[k]|=uint32_t(2*n-(axis==k))<<16;
            }
            if(n>=2) {
                int p[3]={dims[0],dims[1],dims[2]}; p[k]-=2;
                d.two[k]=m.index(p[0],p[1],p[2]);
            }
            d.two[k]|=uint32_t((axis==k ? 0 : order+1)+n)<<16;
        }
        m.derivative[i]=d;
    }
    m.gradient.resize(m.force_count);
    for(int i=0;i<m.force_count;++i) {
        Index a=m.indices[i];
        m.gradient[i]=uint64_t(m.index(a.a+1,a.b,a.c)) |
            (uint64_t(m.index(a.a,a.b+1,a.c))<<16) |
            (uint64_t(m.index(a.a,a.b,a.c+1))<<32) | (uint64_t(a.n&1)<<48);
    }
    for(int i=0;i<m.nl;++i) {
        m.offsets.push_back(m.terms.size());
        if(!i) continue;
        Index a=m.indices[i];
        int remaining=order-a.n;
        int count=(remaining+1)*(remaining+2)*(remaining+3)/6;
        for(int j=0;j<count;++j) {
            Index b=m.indices[j];
            if(b.n==1) continue;
            m.terms.push_back({uint32_t(j)|(uint32_t(m.index(a.a+b.a,a.b+b.b,a.c+b.c))<<16)});
        }
    }
    m.offsets.push_back(m.terms.size());
    for(int axis=0;axis<3;++axis) {
        Shift &lower=m.mm[axis], &upper=m.ll[axis];
        for(int i=0;i<m.nl;++i) {
            Index a=m.indices[i];
            int dims[3]={a.a,a.b,a.c};
            lower.offsets.push_back(lower.terms.size());
            upper.offsets.push_back(upper.terms.size());
            for(int k=0;k<=dims[axis];++k) {
                int p[3]={dims[0],dims[1],dims[2]}; p[axis]=k;
                lower.terms.push_back({uint16_t(m.index(p[0],p[1],p[2])),uint8_t(dims[axis]-k),0});
            }
            if(i)
                for(int k=dims[axis];k<=order-a.n+dims[axis];++k) {
                    int p[3]={dims[0],dims[1],dims[2]}; p[axis]=k;
                    upper.terms.push_back({uint16_t(m.index(p[0],p[1],p[2])),uint8_t(k-dims[axis]),0});
                }
        }
        lower.offsets.push_back(lower.terms.size());
        upper.offsets.push_back(upper.terms.size());
    }
    double factorial[MAX_ORDER+1]; factorial[0]=1.;
    for(int i=1;i<=order;++i) factorial[i]=factorial[i-1]*i;
    for(int i=0;i<m.nl;++i) {
        Index a=m.indices[i];
        if((a.a|a.b|a.c)&1) continue;
        int k=a.n/2;
        double coefficient=factorial[k]/(factorial[a.a/2]*factorial[a.b/2]*factorial[a.c/2]);
        coefficient*=factorial[a.a]*factorial[a.b]*factorial[a.c];
        m.radial[k].push_back({uint16_t(i),coefficient});
    }
    return m;
}

const Meta &metadata(int order) {
    static const std::array<Meta,9> table=[] {
        std::array<Meta,9> a;
        for(int i=0;i<9;++i) a[i]=make_meta(4+2*i);
        return a;
    }();
    return table[std::clamp((order-4)/2,0,8)];
}

static inline double sum_four(__m256d v) {
    __m128d a=_mm_add_pd(_mm256_castpd256_pd128(v),_mm256_extractf128_pd(v,1));
    return _mm_cvtsd_f64(_mm_add_sd(a,_mm_unpackhi_pd(a,a)));
}
__attribute__((always_inline)) static inline void add_four(double *const *p,int i,__m256d v) {
    alignas(32) double a[4]; _mm256_store_pd(a,v);
    // Different lanes may update the same node.
    p[0][i]+=a[0]; p[1][i]+=a[1]; p[2][i]+=a[2]; p[3][i]+=a[3];
}
__attribute__((always_inline)) static inline __m256d pack_four(const double *const *p,int i) {
    return _mm256_set_pd(p[3][i],p[2][i],p[1][i],p[0][i]);
}

__attribute__((noinline)) void derivatives(const Meta &m,__m256d x,__m256d y,__m256d z,
                                           __m256d scale,__m256d *d) {
    alignas(64) __m256d lx[2*MAX_ORDER+1],ly[2*MAX_ORDER+1],lz[2*MAX_ORDER+1],quad[2*(MAX_ORDER+1)];
    lx[0]=ly[0]=lz[0]=_mm256_setzero_pd();
    for(int i=1;i<=2*m.order;++i) {
        __m256d n=_mm256_set1_pd(double(i));
        lx[i]=_mm256_mul_pd(x,n); ly[i]=_mm256_mul_pd(y,n); lz[i]=_mm256_mul_pd(z,n);
    }
    for(int n=0;n<=m.order;++n) {
        quad[n]=_mm256_set1_pd(n<2 ? 0. : double((n-1)*(n-1)));
        quad[m.order+1+n]=_mm256_set1_pd(double(n*(n-1)));
    }
    const __m256d q=_mm256_div_pd(_mm256_set1_pd(1.),
        _mm256_fmadd_pd(x,x,_mm256_fmadd_pd(y,y,_mm256_fmadd_pd(z,z,_mm256_set1_pd(EPS2)))));
    const __m256d nq=_mm256_sub_pd(_mm256_setzero_pd(),q);
    d[0]=_mm256_mul_pd(_mm256_sqrt_pd(q),scale);
    for(int i=1;i<m.nl;++i) {
        const Derivative &a=m.derivative[i];
        __m256d tx=_mm256_mul_pd(quad[a.two[0]>>16],d[a.two[0]&65535]);
        __m256d ty=_mm256_mul_pd(quad[a.two[1]>>16],d[a.two[1]&65535]);
        __m256d tz=_mm256_mul_pd(quad[a.two[2]>>16],d[a.two[2]&65535]);
        tx=_mm256_fmadd_pd(lx[a.one[0]>>16],d[a.one[0]&65535],tx);
        ty=_mm256_fmadd_pd(ly[a.one[1]>>16],d[a.one[1]&65535],ty);
        tz=_mm256_fmadd_pd(lz[a.one[2]>>16],d[a.one[2]&65535],tz);
        __m256d t=_mm256_add_pd(_mm256_add_pd(tx,ty),tz);
        d[i]=_mm256_mul_pd(nq,t);
    }
}

__attribute__((noinline)) void batch(const Meta &m,const double *const *pa,const double *const *pb,
    double *const *la,double *const *lb,const double *rx,const double *ry,const double *rz,const double *scale) {
    alignas(64) __m256d ma[MAX_COEFF],mb[MAX_COEFF],d[MAX_COEFF];
    bool samea=pa[0]==pa[1] && pa[0]==pa[2] && pa[0]==pa[3];
    bool sameb=pb[0]==pb[1] && pb[0]==pb[2] && pb[0]==pb[3];
    const __m256d zero=_mm256_setzero_pd();
    for(int i=0;i<m.force_count;++i) {
        ma[i]=samea ? _mm256_set1_pd(pa[0][i]) : pack_four(pa,i);
        mb[i]=sameb ? _mm256_set1_pd(pb[0][i]) : pack_four(pb,i);
        if(m.indices[i].n&1) mb[i]=_mm256_sub_pd(zero,mb[i]);
    }
    derivatives(m,_mm256_loadu_pd(rx),_mm256_loadu_pd(ry),_mm256_loadu_pd(rz),_mm256_loadu_pd(scale),d);
    for(int i=1;i<m.nl;++i) {
        __m256d a0=zero,a1=zero,a2=zero,a3=zero,b0=zero,b1=zero,b2=zero,b3=zero;
        uint32_t j=m.offsets[i], end=m.offsets[i+1];
        for(;j+3<end;j+=4) {
            uint32_t t0=m.terms[j].packed,t1=m.terms[j+1].packed,t2=m.terms[j+2].packed,t3=m.terms[j+3].packed;
            a0=_mm256_fmadd_pd(mb[t0&65535],d[t0>>16],a0);
            b0=_mm256_fmadd_pd(ma[t0&65535],d[t0>>16],b0);
            a1=_mm256_fmadd_pd(mb[t1&65535],d[t1>>16],a1);
            b1=_mm256_fmadd_pd(ma[t1&65535],d[t1>>16],b1);
            a2=_mm256_fmadd_pd(mb[t2&65535],d[t2>>16],a2);
            b2=_mm256_fmadd_pd(ma[t2&65535],d[t2>>16],b2);
            a3=_mm256_fmadd_pd(mb[t3&65535],d[t3>>16],a3);
            b3=_mm256_fmadd_pd(ma[t3&65535],d[t3>>16],b3);
        }
        for(;j<end;++j) {
            uint32_t t=m.terms[j].packed;
            a0=_mm256_fmadd_pd(mb[t&65535],d[t>>16],a0);
            b0=_mm256_fmadd_pd(ma[t&65535],d[t>>16],b0);
        }
        __m256d av=_mm256_add_pd(_mm256_add_pd(a0,a1),_mm256_add_pd(a2,a3));
        __m256d bv=_mm256_add_pd(_mm256_add_pd(b0,b1),_mm256_add_pd(b2,b3));
        if(m.indices[i].n&1) bv=_mm256_sub_pd(zero,bv);
        add_four(la,i,av); add_four(lb,i,bv);
    }
}

void scalar_powers(int order,double x,double y,double z,double *xp,double *yp,double *zp,double mass=1.) {
    xp[0]=mass; yp[0]=zp[0]=1.;
    for(int i=1;i<=order;++i) {
        xp[i]=xp[i-1]*x/i; yp[i]=yp[i-1]*y/i; zp[i]=zp[i-1]*z/i;
    }
}
void vector_powers(int order,__m256d x,__m256d y,__m256d z,__m256d mass,
                   __m256d *xp,__m256d *yp,__m256d *zp) {
    xp[0]=mass; yp[0]=zp[0]=_mm256_set1_pd(1.);
    for(int i=1;i<=order;++i) {
        __m256d inverse=_mm256_set1_pd(1./i);
        xp[i]=_mm256_mul_pd(_mm256_mul_pd(xp[i-1],x),inverse);
        yp[i]=_mm256_mul_pd(_mm256_mul_pd(yp[i-1],y),inverse);
        zp[i]=_mm256_mul_pd(_mm256_mul_pd(zp[i-1],z),inverse);
    }
}
#ifndef GENERIC_SHIFTS
#include "fixed_shifts.h"
#endif
__attribute__((noinline)) void particle(const Meta &m,double *out,double x,double y,double z,double mass) {
    double xp[MAX_ORDER+1],yp[MAX_ORDER+1],zp[MAX_ORDER+1];
    scalar_powers(m.order,x,y,z,xp,yp,zp,mass);
    for(int i=4;i<m.nl;++i) {
        Index a=m.indices[i]; out[i]+=xp[a.a]*yp[a.b]*zp[a.c];
    }
}
__attribute__((noinline)) void leaf(const Meta &m,double *out,int start,int end,double cx,double cy,double cz,
    const double *px,const double *py,const double *pz,const double *mass) {
    alignas(64) __m256d acc[MAX_COEFF],xp[MAX_ORDER+1],yp[MAX_ORDER+1],zp[MAX_ORDER+1];
    for(int j=4;j<m.nl;++j) acc[j]=_mm256_setzero_pd();
    const __m256d vx=_mm256_set1_pd(cx),vy=_mm256_set1_pd(cy),vz=_mm256_set1_pd(cz);
    int i=start;
    for(;i+3<end;i+=4) {
        vector_powers(m.order,_mm256_sub_pd(_mm256_loadu_pd(px+i),vx),
            _mm256_sub_pd(_mm256_loadu_pd(py+i),vy),_mm256_sub_pd(_mm256_loadu_pd(pz+i),vz),
            _mm256_loadu_pd(mass+i),xp,yp,zp);
        for(int j=4;j<m.nl;++j) {
            Index a=m.indices[j];
            acc[j]=_mm256_fmadd_pd(xp[a.a],_mm256_mul_pd(yp[a.b],zp[a.c]),acc[j]);
        }
    }
    for(int j=4;j<m.nl;++j) out[j]=sum_four(acc[j]);
    for(;i<end;++i) particle(m,out,px[i]-cx,py[i]-cy,pz[i]-cz,mass[i]);
}

__attribute__((noinline)) void shift(const Meta &m,double *out,const double *in,double x,double y,double z,bool local) {
#ifndef GENERIC_SHIFTS
    switch(m.order) {
        case 4: if(local) fixed_ll4(out,in,x,y,z); else fixed_mm4(out,in,x,y,z); return;
        case 6: if(local) fixed_ll6(out,in,x,y,z); else fixed_mm6(out,in,x,y,z); return;
        case 8: if(local) fixed_ll8(out,in,x,y,z); else fixed_mm8(out,in,x,y,z); return;
        case 10: if(local) fixed_ll10(out,in,x,y,z); else fixed_mm10(out,in,x,y,z); return;
        case 12: if(local) fixed_ll12(out,in,x,y,z); else fixed_mm12(out,in,x,y,z); return;
        case 14: if(local) fixed_ll14(out,in,x,y,z); else fixed_mm14(out,in,x,y,z); return;
    }
#endif
    double xp[MAX_ORDER+1],yp[MAX_ORDER+1],zp[MAX_ORDER+1];
    double tx[MAX_COEFF],ty[MAX_COEFF];
    scalar_powers(m.order,x,y,z,xp,yp,zp);
    const double *src[3]={in,tx,ty};
    double *dest[3]={tx,ty,out};
    const double *power[3]={xp,yp,zp};
    for(int axis=0;axis<3;++axis) {
        const Shift &s=local ? m.ll[axis] : m.mm[axis];
        int begin=local ? 1 : (axis==2 ? 4 : 0);
        for(int i=begin;i<m.nl;++i) {
            double v0=0.,v1=0.,v2=0.,v3=0.;
            uint32_t j=s.offsets[i],end=s.offsets[i+1];
            for(;j+3<end;j+=4) {
                const ShiftTerm &a=s.terms[j],&b=s.terms[j+1],&c=s.terms[j+2],&d=s.terms[j+3];
                v0+=src[axis][a.source]*power[axis][a.power];
                v1+=src[axis][b.source]*power[axis][b.power];
                v2+=src[axis][c.source]*power[axis][c.power];
                v3+=src[axis][d.source]*power[axis][d.power];
            }
            if(j<end) { const ShiftTerm &a=s.terms[j++]; v0+=src[axis][a.source]*power[axis][a.power]; }
            if(j<end) { const ShiftTerm &a=s.terms[j++]; v1+=src[axis][a.source]*power[axis][a.power]; }
            if(j<end) { const ShiftTerm &a=s.terms[j]; v2+=src[axis][a.source]*power[axis][a.power]; }
            double value=(v0+v1)+(v2+v3);
            if(axis==2) dest[axis][i]+=value;
            else dest[axis][i]=value;
        }
    }
}

struct Force { __m256d x,y,z; };
__attribute__((always_inline)) static inline void mp_term(const Meta &m,const double *source,const __m256d *d,int i,Force &f) {
    uint64_t g=m.gradient[i];
    __m256d a=_mm256_set1_pd(g>>48 ? -source[i] : source[i]);
    f.x=_mm256_fmadd_pd(a,d[g&65535],f.x);
    f.y=_mm256_fmadd_pd(a,d[(g>>16)&65535],f.y);
    f.z=_mm256_fmadd_pd(a,d[(g>>32)&65535],f.z);
}
__attribute__((always_inline)) static inline uint32_t coordinates(const Index &i) {
    uint32_t value; std::memcpy(&value,&i,sizeof(value)); return value;
}
__attribute__((always_inline)) static inline void local_term(const Meta &m,const double *l,
    const __m256d *xp,const __m256d *yp,const __m256d *zp,int i,Force &f) {
    uint32_t a=coordinates(m.indices[i]);
    uint64_t g=m.gradient[i];
    __m256d basis=_mm256_mul_pd(xp[a&255],_mm256_mul_pd(yp[(a>>8)&255],zp[(a>>16)&255]));
    f.x=_mm256_fmadd_pd(basis,_mm256_set1_pd(l[g&65535]),f.x);
    f.y=_mm256_fmadd_pd(basis,_mm256_set1_pd(l[(g>>16)&65535]),f.y);
    f.z=_mm256_fmadd_pd(basis,_mm256_set1_pd(l[(g>>32)&65535]),f.z);
}
Force combine(Force a,Force b,Force c,Force d) {
    return {_mm256_add_pd(_mm256_add_pd(a.x,b.x),_mm256_add_pd(c.x,d.x)),
        _mm256_add_pd(_mm256_add_pd(a.y,b.y),_mm256_add_pd(c.y,d.y)),
        _mm256_add_pd(_mm256_add_pd(a.z,b.z),_mm256_add_pd(c.z,d.z))};
}
__attribute__((noinline)) Force point_multipole(const Meta &m,const double *source,__m256d x,__m256d y,__m256d z) {
    alignas(64) __m256d d[MAX_COEFF];
    derivatives(m,x,y,z,_mm256_set1_pd(1.),d);
    Force a{_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd()},b=a,c=a,e=a;
    mp_term(m,source,d,0,a);
    int i=4;
    for(;i+3<m.force_count;i+=4) {
        mp_term(m,source,d,i,a); mp_term(m,source,d,i+1,b);
        mp_term(m,source,d,i+2,c); mp_term(m,source,d,i+3,e);
    }
    for(;i<m.force_count;++i) mp_term(m,source,d,i,a);
    return combine(a,b,c,e);
}
__attribute__((noinline)) Force point_local(const Meta &m,const double *l,__m256d x,__m256d y,__m256d z) {
    alignas(64) __m256d xp[MAX_ORDER+1],yp[MAX_ORDER+1],zp[MAX_ORDER+1];
    vector_powers(m.order-1,x,y,z,_mm256_set1_pd(1.),xp,yp,zp);
    Force a{_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd()},b=a,c=a,e=a;
    int i=0;
    for(;i+3<m.force_count;i+=4) {
        local_term(m,l,xp,yp,zp,i,a); local_term(m,l,xp,yp,zp,i+1,b);
        local_term(m,l,xp,yp,zp,i+2,c); local_term(m,l,xp,yp,zp,i+3,e);
    }
    for(;i<m.force_count;++i) local_term(m,l,xp,yp,zp,i,a);
    return combine(a,b,c,e);
}
__attribute__((noinline)) void evaluate(const Meta &m,const double *coeff,int start,int end,
    double cx,double cy,double cz,const double *px,const double *py,const double *pz,
    double *ax,double *ay,double *az,bool multipole) {
    const __m256d vx=_mm256_set1_pd(cx),vy=_mm256_set1_pd(cy),vz=_mm256_set1_pd(cz);
    int i=start;
    for(;i+3<end;i+=4) {
        __m256d x=_mm256_sub_pd(_mm256_loadu_pd(px+i),vx),y=_mm256_sub_pd(_mm256_loadu_pd(py+i),vy);
        __m256d z=_mm256_sub_pd(_mm256_loadu_pd(pz+i),vz);
        Force f=multipole ? point_multipole(m,coeff,x,y,z) : point_local(m,coeff,x,y,z);
        _mm256_storeu_pd(ax+i,_mm256_add_pd(_mm256_loadu_pd(ax+i),f.x));
        _mm256_storeu_pd(ay+i,_mm256_add_pd(_mm256_loadu_pd(ay+i),f.y));
        _mm256_storeu_pd(az+i,_mm256_add_pd(_mm256_loadu_pd(az+i),f.z));
    }
    if(i<end) {
        alignas(32) double x[4]={},y[4]={},z[4]={},fx[4],fy[4],fz[4];
        const int count=end-i;
        for(int j=0;j<count;++j) { x[j]=px[i+j]-cx; y[j]=py[i+j]-cy; z[j]=pz[i+j]-cz; }
        for(int j=count;j<4;++j) { x[j]=x[count-1]; y[j]=y[count-1]; z[j]=z[count-1]; }
        Force f=multipole ? point_multipole(m,coeff,_mm256_load_pd(x),_mm256_load_pd(y),_mm256_load_pd(z))
                          : point_local(m,coeff,_mm256_load_pd(x),_mm256_load_pd(y),_mm256_load_pd(z));
        _mm256_store_pd(fx,f.x); _mm256_store_pd(fy,f.y); _mm256_store_pd(fz,f.z);
        for(int j=0;j<count;++j) { ax[i+j]+=fx[j]; ay[i+j]+=fy[j]; az[i+j]+=fz[j]; }
    }
}

template<int P> void batch_wrapper(const double *const *ma,const double *const *mb,double *const *la,
    double *const *lb,const double *x,const double *y,const double *z,const double *scale) {
    batch(metadata(P),ma,mb,la,lb,x,y,z,scale);
}
template<int P> void single_wrapper(const double *ma,const double *mb,double *la,double *lb,
    double x,double y,double z,double scale) {
    double dummy[MAX_COEFF]={};
    const double *a[4]={ma,ma,ma,ma}, *b[4]={mb,mb,mb,mb};
    double *pa[4]={la,dummy,dummy,dummy}, *pb[4]={lb,dummy,dummy,dummy};
    double xx[4]={x,x,x,x},yy[4]={y,y,y,y},zz[4]={z,z,z,z},ss[4]={scale,0.,0.,0.};
    batch(metadata(P),a,b,pa,pb,xx,yy,zz,ss);
}
template<int P> void particle_wrapper(double *m,double x,double y,double z,double mass) { particle(metadata(P),m,x,y,z,mass); }
template<int P> void mm_wrapper(double *out,const double *in,double x,double y,double z) { shift(metadata(P),out,in,x,y,z,false); }
template<int P> void ll_wrapper(double *out,const double *in,double x,double y,double z) { shift(metadata(P),out,in,x,y,z,true); }
template<int P> void mp_wrapper(const double *m,int begin,int end,double x,double y,double z,
    const double *px,const double *py,const double *pz,double *ax,double *ay,double *az) {
    evaluate(metadata(P),m,begin,end,x,y,z,px,py,pz,ax,ay,az,true);
}
template<int P> void lp_wrapper(const double *m,int begin,int end,double x,double y,double z,
    const double *px,const double *py,const double *pz,double *ax,double *ay,double *az) {
    evaluate(metadata(P),m,begin,end,x,y,z,px,py,pz,ax,ay,az,false);
}
template<int P> void leaf_wrapper(double *m,int begin,int end,double x,double y,double z,
    const double *px,const double *py,const double *pz,const double *mass) {
    leaf(metadata(P),m,begin,end,x,y,z,px,py,pz,mass);
}
template<int P> Kernel make_kernel() {
    const Meta &m=metadata(P);
    return {P,m.nl,m.nl,&single_wrapper<P>,&particle_wrapper<P>,&mm_wrapper<P>,&ll_wrapper<P>,
            &lp_wrapper<P>,&mp_wrapper<P>,&leaf_wrapper<P>};
}
void scalar_derivatives(const Meta &m,double x,double y,double z,double *d) {
    double lx[2*MAX_ORDER+1],ly[2*MAX_ORDER+1],lz[2*MAX_ORDER+1],quad[2*(MAX_ORDER+1)];
    for(int i=0;i<=2*m.order;++i) { lx[i]=i*x; ly[i]=i*y; lz[i]=i*z; }
    for(int i=0;i<=m.order;++i) {
        quad[i]=i<2 ? 0. : (i-1)*(i-1);
        quad[m.order+1+i]=i*(i-1);
    }
    double q=1./(x*x+y*y+z*z);
    d[0]=std::sqrt(q);
    for(int i=1;i<m.nl;++i) {
        const Derivative &a=m.derivative[i];
        d[i]=-q*(lx[a.one[0]>>16]*d[a.one[0]&65535]+ly[a.one[1]>>16]*d[a.one[1]&65535]+lz[a.one[2]>>16]*d[a.one[2]&65535]
            +quad[a.two[0]>>16]*d[a.two[0]&65535]+quad[a.two[1]>>16]*d[a.two[1]&65535]+quad[a.two[2]>>16]*d[a.two[2]&65535]);
    }
}
const std::array<std::array<double,MAX_COEFF>,13> &unit_derivatives() {
    static const auto a=[] {
        const int directions[13][3]={{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,-1,0},{1,0,1},{1,0,-1},
            {0,1,1},{0,1,-1},{1,1,1},{1,1,-1},{1,-1,1},{-1,1,1}};
        std::array<std::array<double,MAX_COEFF>,13> values{};
        for(int i=0;i<13;++i) {
            double norm=std::sqrt(double(directions[i][0]*directions[i][0]+directions[i][1]*directions[i][1]+directions[i][2]*directions[i][2]));
            scalar_derivatives(metadata(MAX_ORDER),directions[i][0]/norm,directions[i][1]/norm,directions[i][2]/norm,values[i].data());
        }
        return values;
    }();
    return a;
}
}

const Kernel &get_kernel(int order) {
    static const Kernel k[]={make_kernel<4>(),make_kernel<6>(),make_kernel<8>(),make_kernel<10>(),make_kernel<12>(),
        make_kernel<14>(),make_kernel<16>(),make_kernel<18>(),make_kernel<20>()};
    return k[std::clamp((order-4)/2,0,8)];
}
BatchKernel get_batch_kernel(int order) {
    static const BatchKernel k[]={&batch_wrapper<4>,&batch_wrapper<6>,&batch_wrapper<8>,&batch_wrapper<10>,
        &batch_wrapper<12>,&batch_wrapper<14>,&batch_wrapper<16>,&batch_wrapper<18>,&batch_wrapper<20>};
    return k[std::clamp((order-4)/2,0,8)];
}
void single_batch_m2l8(const double *a,const double *b,double *la,double *lb,double x,double y,double z,double scale) {
    single_wrapper<8>(a,b,la,lb,x,y,z,scale);
}
void single_batch_m2l10(const double *a,const double *b,double *la,double *lb,double x,double y,double z,double scale) {
    single_wrapper<10>(a,b,la,lb,x,y,z,scale);
}
void multipole_powers(const double *mom,double *powers,int max_degree,double radius) {
    const Meta &m=metadata(max_degree+1);
    const auto &coeff=unit_derivatives();
    std::fill(powers,powers+2*(MAX_ORDER+1),0.);
    powers[0]=mom[0];
    int start=4;
    for(int n=2;n<=m.order;++n) {
        int count=(n+1)*(n+2)/2;
        double square=0.;
        for(int direction=0;direction<13;++direction) {
            double value=0.;
            for(int j=0;j<count;++j) value+=mom[start+j]*coeff[direction][start+j];
            square+=value*value;
        }
        powers[n]=std::sqrt((2.*n+1.)/13.*square);
        start+=count;
    }
    double *radial=powers+MAX_ORDER+1;
    for(int k=0;k<=m.order/2;++k) {
        double value=0.;
        for(const RadialTerm &term:m.radial[k]) value+=term.coefficient*mom[term.source];
        radial[2*k]=std::max(0.,value);
    }
    for(int n=3;n<m.order;n+=2)
        radial[n]=std::sqrt(radial[n-1])*std::sqrt(radial[n+1]);
    (void)radius;
}
