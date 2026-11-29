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
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <vector>
#include "kernels.h"
#include "batches.h"

static constexpr double EPS2 = 0.0001;
static constexpr int MAX_ORDER=20;
static constexpr int MAX_COEFF=1771;
static constexpr int POWER_STRIDE=2*(MAX_ORDER+1);

static double cpu_time() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1.e-9 * ts.tv_nsec;
}

struct Particle {
    double x, y, z, m;
    uint32_t id;
};

struct Node {
    double x, y, z, radius, mass;
    double amin = 1., invamin = 1.;
    int start, end, left, right;
    bool leaf() const { return left < 0; }
    int count() const { return end - start; }
};

template<class T> struct AlignedArray {
    T *data = nullptr;
    size_t size = 0;
    void allocate(size_t n) {
        size = n;
        if (posix_memalign(reinterpret_cast<void **>(&data), 64, n*sizeof(T)))
            throw std::bad_alloc();
        std::memset(data, 0, n*sizeof(T));
    }
    ~AlignedArray() { std::free(data); }
    T &operator[](size_t i) { return data[i]; }
    const T &operator[](size_t i) const { return data[i]; }
};

static inline __m256d invsqrt(__m256d q) {
    __m128 f = _mm256_cvtpd_ps(q);
    __m256d r = _mm256_cvtps_pd(_mm_rsqrt_ps(f));
    const __m256d half = _mm256_set1_pd(0.5), onehalf = _mm256_set1_pd(1.5);
    r = _mm256_mul_pd(r, _mm256_fnmadd_pd(_mm256_mul_pd(half,q),_mm256_mul_pd(r,r),onehalf));
    r = _mm256_mul_pd(r, _mm256_fnmadd_pd(_mm256_mul_pd(half,q),_mm256_mul_pd(r,r),onehalf));
    return r;
}

static inline double horizontal(__m256d x) {
    __m128d t = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x,1));
    return _mm_cvtsd_f64(_mm_add_sd(t,_mm_unpackhi_pd(t,t)));
}

template<bool Uniform> __attribute__((noinline)) static void direct_kernel(
    const Node &a,const Node &b,bool self,double mass,
    const double * __restrict x,const double * __restrict y,const double * __restrict z,
    const double * __restrict m,double * __restrict ax,double * __restrict ay,double * __restrict az) {
    const __m256d eps=_mm256_set1_pd(EPS2), uniform_mass=_mm256_set1_pd(mass);
    for(int i=a.start;i<a.end;++i) {
        const __m256d xi=_mm256_set1_pd(x[i]), yi=_mm256_set1_pd(y[i]), zi=_mm256_set1_pd(z[i]);
        const __m256d mi=Uniform ? uniform_mass : _mm256_set1_pd(m[i]);
        __m256d sx=_mm256_setzero_pd(), sy=sx, sz=sx;
        int j=self ? i+1 : b.start;
        #pragma GCC unroll 2
        for(;j+3<b.end;j+=4) {
            const __m256d dx=_mm256_sub_pd(_mm256_loadu_pd(x+j),xi);
            const __m256d dy=_mm256_sub_pd(_mm256_loadu_pd(y+j),yi);
            const __m256d dz=_mm256_sub_pd(_mm256_loadu_pd(z+j),zi);
            const __m256d q=_mm256_fmadd_pd(dx,dx,_mm256_fmadd_pd(dy,dy,_mm256_fmadd_pd(dz,dz,eps)));
            const __m256d r=invsqrt(q);
            const __m256d rinv3=_mm256_mul_pd(r,_mm256_mul_pd(r,r));
            const __m256d wi=_mm256_mul_pd(mi,rinv3);
            const __m256d wj=Uniform ? wi : _mm256_mul_pd(_mm256_loadu_pd(m+j),rinv3);
            sx=_mm256_fmadd_pd(dx,wj,sx); sy=_mm256_fmadd_pd(dy,wj,sy); sz=_mm256_fmadd_pd(dz,wj,sz);
            _mm256_storeu_pd(ax+j,_mm256_fnmadd_pd(dx,wi,_mm256_loadu_pd(ax+j)));
            _mm256_storeu_pd(ay+j,_mm256_fnmadd_pd(dy,wi,_mm256_loadu_pd(ay+j)));
            _mm256_storeu_pd(az+j,_mm256_fnmadd_pd(dz,wi,_mm256_loadu_pd(az+j)));
        }
        double fx=horizontal(sx), fy=horizontal(sy), fz=horizontal(sz);
        for(;j<b.end;++j) {
            double dx=x[j]-x[i], dy=y[j]-y[i], dz=z[j]-z[i];
            double r=1./std::sqrt(dx*dx+dy*dy+dz*dz+EPS2), w=r*r*r;
            double mi=Uniform ? mass : m[i], mj=Uniform ? mass : m[j];
            fx+=mj*w*dx; fy+=mj*w*dy; fz+=mj*w*dz;
            ax[j]-=mi*w*dx; ay[j]-=mi*w*dy; az[j]-=mi*w*dz;
        }
        ax[i]+=fx; ay[i]+=fy; az[i]+=fz;
    }
}

struct Tree {
    std::vector<Node> nodes;
    std::vector<Particle> parts;
    AlignedArray<double> x,y,z,m,ax,ay,az;
    AlignedArray<uint32_t> original;
    int leaf_size = 32, n = 0;
    uint64_t far_pairs = 0, direct_pairs = 0, direct_particles = 0;
    double limit = 1., started = 0.;
    double uniform_mass = 0.;
    bool verbose = false;
    bool median_split = false;
    bool rotated = false;
    double rotation[3][3]={{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}};

    void align_flat() {
        if(std::getenv("GALAXY_NO_ROTATION")) return;
        double center[3]={},mass=0.;
        const double origin[3]={parts[0].x,parts[0].y,parts[0].z};
        for(const Particle &p:parts) {
            center[0]+=p.m*(p.x-origin[0]); center[1]+=p.m*(p.y-origin[1]); center[2]+=p.m*(p.z-origin[2]);
            mass+=p.m;
        }
        for(int i=0;i<3;++i) center[i]=origin[i]+center[i]/mass;
        double a[3][3]={},vectors[3][3]={{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}};
        for(const Particle &p:parts) {
            double d[3]={p.x-center[0],p.y-center[1],p.z-center[2]};
            for(int i=0;i<3;++i)
                for(int j=i;j<3;++j) a[i][j]+=p.m*d[i]*d[j];
        }
        for(int i=0;i<3;++i) for(int j=0;j<i;++j) a[i][j]=a[j][i];
        const double trace=a[0][0]+a[1][1]+a[2][2];
        if(trace<=0.) return;
        for(int sweep=0;sweep<24;++sweep) {
            int p=0,q=1;
            if(std::abs(a[0][2])>std::abs(a[p][q])) { p=0; q=2; }
            if(std::abs(a[1][2])>std::abs(a[p][q])) { p=1; q=2; }
            if(std::abs(a[p][q])<=1.e-15*trace) break;
            double tau=(a[q][q]-a[p][p])/(2.*a[p][q]);
            double t=std::copysign(1.,tau)/(std::abs(tau)+std::sqrt(1.+tau*tau));
            double c=1./std::sqrt(1.+t*t),s=t*c,off=a[p][q];
            a[p][p]-=t*off; a[q][q]+=t*off; a[p][q]=a[q][p]=0.;
            for(int k=0;k<3;++k) {
                if(k!=p && k!=q) {
                    double x=a[k][p],y=a[k][q];
                    a[k][p]=a[p][k]=c*x-s*y;
                    a[k][q]=a[q][k]=s*x+c*y;
                }
                double x=vectors[k][p],y=vectors[k][q];
                vectors[k][p]=c*x-s*y; vectors[k][q]=s*x+c*y;
            }
        }
        int axes[3]={0,1,2};
        std::sort(axes,axes+3,[&](int i,int j) {return a[i][i]>a[j][j];});
        if(a[axes[2]][axes[2]]>=.05*a[axes[0]][axes[0]]) return;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) rotation[i][j]=vectors[j][axes[i]];
        for(Particle &p:parts) {
            double d[3]={p.x-center[0],p.y-center[1],p.z-center[2]};
            p.x=rotation[0][0]*d[0]+rotation[0][1]*d[1]+rotation[0][2]*d[2];
            p.y=rotation[1][0]*d[0]+rotation[1][1]*d[1]+rotation[1][2]*d[2];
            p.z=rotation[2][0]*d[0]+rotation[2][1]*d[1]+rotation[2][2]*d[2];
        }
        rotated=true;
        if(verbose) std::fprintf(stderr,"flat alignment variance ratio=%.6g\n",a[axes[2]][axes[2]]/a[axes[0]][axes[0]]);
    }

    int build(int start, int end) {
        const int index = nodes.size();
        nodes.emplace_back();
        double xmin = parts[start].x, xmax=xmin, ymin=parts[start].y, ymax=ymin;
        double zmin=parts[start].z, zmax=zmin;
        const double xref=xmin, yref=ymin, zref=zmin;
        double cx=0, cy=0, cz=0, mass=0;
        for(int i=start;i<end;++i) {
            const Particle &v=parts[i];
            mass+=v.m; cx+=v.m*(v.x-xref); cy+=v.m*(v.y-yref); cz+=v.m*(v.z-zref);
            xmin=std::min(xmin,v.x); xmax=std::max(xmax,v.x);
            ymin=std::min(ymin,v.y); ymax=std::max(ymax,v.y);
            zmin=std::min(zmin,v.z); zmax=std::max(zmax,v.z);
        }
        cx=xref+cx/mass; cy=yref+cy/mass; cz=zref+cz/mass;
        double radius2=0;
        for(int i=start;i<end;++i) {
            double dx=parts[i].x-cx, dy=parts[i].y-cy, dz=parts[i].z-cz;
            radius2=std::max(radius2,dx*dx+dy*dy+dz*dz);
        }
        Node &node=nodes[index];
        node.x=cx; node.y=cy; node.z=cz; node.radius=std::sqrt(radius2); node.mass=mass;
        node.start=start; node.end=end; node.left=node.right=-1;
        if(end-start > leaf_size) {
            int axis=0;
            if(ymax-ymin > xmax-xmin) axis=1;
            if(zmax-zmin > (axis==0 ? xmax-xmin : ymax-ymin)) axis=2;
            int middle;
            if(median_split) {
                middle=(start+end)/2;
                std::nth_element(parts.begin()+start,parts.begin()+middle,parts.begin()+end,
                    [axis](const Particle &a,const Particle &b) {
                        return axis==0 ? a.x<b.x : (axis==1 ? a.y<b.y : a.z<b.z);
                    });
            } else {
                const double cut=axis==0 ? .5*(xmin+xmax) : (axis==1 ? .5*(ymin+ymax) : .5*(zmin+zmax));
                auto it=std::partition(parts.begin()+start,parts.begin()+end,[axis,cut](const Particle &v) {
                    return (axis==0 ? v.x : (axis==1 ? v.y : v.z))<cut;
                });
                middle=it-parts.begin();
                if(middle==start || middle==end) {
                    middle=(start+end)/2;
                    std::nth_element(parts.begin()+start,parts.begin()+middle,parts.begin()+end,
                        [axis](const Particle &a,const Particle &b) {
                            return axis==0 ? a.x<b.x : (axis==1 ? a.y<b.y : a.z<b.z);
                        });
                }
            }
            const int left=build(start,middle), right=build(middle,end);
            nodes[index].left=left; nodes[index].right=right;
            Node &parent=nodes[index];
            const Node &a=nodes[left], &b=nodes[right];
            parent.mass=a.mass+b.mass;
            const double fraction=b.mass/parent.mass;
            const double nx=a.x+fraction*(b.x-a.x), ny=a.y+fraction*(b.y-a.y), nz=a.z+fraction*(b.z-a.z);
            const double dx=nx-parent.x, dy=ny-parent.y, dz=nz-parent.z;
            parent.radius+=std::sqrt(dx*dx+dy*dy+dz*dz);
            parent.x=nx; parent.y=ny; parent.z=nz;
        }
        return index;
    }

    void prepare(const char *input) {
        int fd=open(input,O_RDONLY);
        if(fd<0) throw std::runtime_error("cannot open input");
        struct stat st;
        if(fstat(fd,&st) || st.st_size%32 || st.st_size<=0) throw std::runtime_error("invalid input length");
        n=st.st_size/32;
        if(!std::getenv("GALAXY_LEAF") && n>=4194304) leaf_size=64;
        const double *raw=static_cast<const double *>(mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0));
        if(raw==MAP_FAILED) throw std::runtime_error("cannot map input");
        parts.resize(n);
        uniform_mass=raw[0];
        for(int i=0;i<n;++i) {
            parts[i]={raw[4*i+1],raw[4*i+2],raw[4*i+3],raw[4*i],uint32_t(i)};
            if(raw[4*i]!=uniform_mass) uniform_mass=0.;
        }
        munmap(const_cast<double *>(raw),st.st_size); close(fd);
        align_flat();
        nodes.reserve(4*size_t(n)/leaf_size+16);
        build(0,n);
        const size_t padded=(size_t(n)+3)&~size_t(3);
        x.allocate(padded); y.allocate(padded); z.allocate(padded); m.allocate(padded);
        ax.allocate(padded); ay.allocate(padded); az.allocate(padded); original.allocate(padded);
        for(int i=0;i<n;++i) {
            x[i]=parts[i].x; y[i]=parts[i].y; z[i]=parts[i].z; m[i]=parts[i].m; original[i]=parts[i].id;
        }
        std::vector<Particle>().swap(parts);
    }

    __attribute__((noinline)) void direct(int ia,int ib) {
        if(ia!=ib && nodes[ia].count()>nodes[ib].count()) std::swap(ia,ib);
        const Node &a=nodes[ia], &b=nodes[ib];
        ++direct_pairs;
        direct_particles+=ia==ib ? uint64_t(a.count())*(a.count()-1)/2 : uint64_t(a.count())*b.count();
        if(uniform_mass)
            direct_kernel<true>(a,b,ia==ib,uniform_mass,x.data,y.data,z.data,m.data,ax.data,ay.data,az.data);
        else direct_kernel<false>(a,b,ia==ib,0.,x.data,y.data,z.data,m.data,ax.data,ay.data,az.data);
    }

    void output(const char *path) {
        AlignedArray<double> result;
        result.allocate(size_t(n)*3);
        for(int i=0;i<n;++i) {
            const size_t j=3*size_t(original[i]);
            if(rotated) {
                result[j]=rotation[0][0]*ax[i]+rotation[1][0]*ay[i]+rotation[2][0]*az[i];
                result[j+1]=rotation[0][1]*ax[i]+rotation[1][1]*ay[i]+rotation[2][1]*az[i];
                result[j+2]=rotation[0][2]*ax[i]+rotation[1][2]*ay[i]+rotation[2][2]*az[i];
            } else { result[j]=ax[i]; result[j+1]=ay[i]; result[j+2]=az[i]; }
        }
        FILE *out=fopen(path,"wb");
        if(!out || fwrite(result.data,24,n,out)!=size_t(n)) throw std::runtime_error("cannot write output");
        if(fclose(out)) throw std::runtime_error("cannot close output");
    }
    void estimate() {
        double largest=0.;
        for(int i=0;i<n;++i)
            largest=std::max(largest,std::sqrt(ax[i]*ax[i]+ay[i]*ay[i]+az[i]*az[i]));
        const double floor=std::max(1.e-100,largest*1.e-12);
        for(int i=int(nodes.size())-1;i>=0;--i) {
            Node &node=nodes[i];
            double a=std::numeric_limits<double>::max();
            if(node.leaf()) {
                for(int j=node.start;j<node.end;++j) {
                    double norm=std::max(floor,std::sqrt(ax[j]*ax[j]+ay[j]*ay[j]+az[j]*az[j]));
                    a=std::min(a,norm);
                }
            } else {
                const Node &l=nodes[node.left],&r=nodes[node.right];
                a=std::min(l.amin,r.amin);
            }
            node.amin=std::max(a,floor); node.invamin=1./node.amin;
        }
        clear_forces();
    }
    void clear_forces() {
        std::memset(ax.data,0,ax.size*sizeof(double));
        std::memset(ay.data,0,ay.size*sizeof(double));
        std::memset(az.data,0,az.size*sizeof(double));
        far_pairs=direct_pairs=direct_particles=0;
    }
};

struct FMM {
    const Kernel &op;
    const Kernel &source_op;
    Tree &t;
    AlignedArray<double> multipoles, locals, powers;
    AlignedArray<uint8_t> levels;
    std::array<double,MAX_ORDER+1> binomial;
    double theta2, tolerance;
    double target_theta2 = .0625;
    int direct_threshold;
    uint64_t multipole_targets = 0, m2p_calls = 0;
    bool relative, power_mac;
    bool adaptive_mp=std::getenv("GALAXY_FIXED_MP")==nullptr;
    bool adaptive_mm=std::getenv("GALAXY_FIXED_MM")==nullptr;
    bool counting=false, collecting=false, automatic=false, emergency=false;
    struct Pair { int a,b; };
    struct Work {
        uint64_t walk=0, translations=0, near=0, pp=0, mp=0;
        double mp_units=0.;
        std::array<double,9> mp_by_order{};
        std::array<uint64_t,9> mm_by_order{};
        std::array<uint64_t,9> shifts_by_order{},eval_by_order{};
    } work;
    std::vector<Pair> far_samples, near_samples, mp_samples;
    struct BufferedPair { int a,b,modea,modeb; };
    std::array<std::array<BufferedPair,4>,9> buffered;
    std::array<int,9> buffered_count{};
    alignas(64) double ignored_local[MAX_COEFF]={};
    bool batching=std::getenv("GALAXY_NO_BATCH")==nullptr;
    uint64_t random_state=0x9e3779b97f4a7c15ULL;
    double far_cost=0., pp_cost=0., mp_cost=0., walk_cost=0.;
    std::array<double,9> mp_cost_by_order{};
    std::array<double,9> far_cost_by_order{};
    double down_shift_cost=0., down_particle_cost=0.;
    std::array<double,9> target_by_order{};
    double work_started=0., deadline=1.e100, last_adjust=0.;
    FMM(Tree &tree,int order,double theta,double tol=0.):op(get_kernel(order)),
        source_op(get_kernel(order)),t(tree),theta2(theta*theta),
        tolerance(tol),relative(tol>0.),power_mac(std::getenv("GALAXY_NO_POWER")==nullptr) {
        direct_threshold=op.order>=10 ? 1600 : (op.order>=8 ? 600 : 150);
        if(const char *v=std::getenv("GALAXY_DIRECT")) direct_threshold=std::atoi(v);
        if(const char *v=std::getenv("GALAXY_TARGET_THETA")) {
            double a=std::atof(v); target_theta2=a*a;
        }
        multipoles.allocate(t.nodes.size()*source_op.nm);
        locals.allocate(t.nodes.size()*op.nl);
        levels.allocate(t.nodes.size());
        if(relative && power_mac) powers.allocate(t.nodes.size()*POWER_STRIDE);
        binomial[0]=1.;
        for(int i=1;i<=op.order;++i) binomial[i]=binomial[i-1]*(op.order+1-i)/i;
        pp_cost=2.5e-9;
        for(int p=4;p<=op.order;p+=2) {
            double terms=1.;
            for(int i=1;i<=6;++i) terms*=double(p+i)/i;
            far_cost_by_order[(p-4)/2]=terms*2.8e-10;
            mp_cost_by_order[(p-4)/2]=get_kernel(p).nl*1.4e-9;
        }
        refresh_angles();
    }
    double *M(int i) { return multipoles.data+size_t(i)*source_op.nm; }
    double *L(int i) { return locals.data+size_t(i)*op.nl; }
    const double *S(int i) const { return powers.data+size_t(i)*POWER_STRIDE; }
    static double ipower(double a,int n) {
        double r=1.;
        while(n) {
            if(n&1) r*=a;
            a*=a; n>>=1;
        }
        return r;
    }
    void refresh_angles() {
        for(int p=4;p<=op.order;p+=2) target_by_order[(p-4)/2]=std::pow(target_theta2,double(op.order)/p);
    }
    double error_bound(int target,int source,double target_radius,double distance2,int order=0) const {
        if(!order) order=op.order;
        const Node &a=t.nodes[target], &b=t.nodes[source];
        if(!power_mac) {
            double ratio2=(target_radius+b.radius)*(target_radius+b.radius)/distance2;
            return ipower(ratio2,order/2)/distance2*b.mass*a.invamin;
        }
        const double *s=S(source);
        double polynomial=0., radial_polynomial=0., coefficient=1.;
        for(int i=0;i<=order;++i) {
            polynomial=polynomial*target_radius+coefficient*s[i];
            radial_polynomial=radial_polynomial*target_radius+coefficient*s[MAX_ORDER+1+i];
            coefficient*=double(order-i)/(i+1);
        }
        const double invd2=1./distance2;
        const double soft=std::min(1.,EPS2*invd2*(order+2)*(order+2));
        double radius2=(target_radius+b.radius)*(target_radius+b.radius);
        double inverse_power=ipower(invd2,order/2+1);
        const double ratio=std::sqrt(radius2*invd2);
        return (order+1)*(polynomial+soft*radial_polynomial)*inverse_power*a.invamin/std::max(.1,1.-ratio);
    }
    double minimum_distance2(int target,int source,double center_distance2) const {
        const Node &a=t.nodes[target], &b=t.nodes[source];
        const double distance=std::sqrt(center_distance2)-a.radius;
        double result=distance>0. ? distance*distance : 0.;
        if(a.radius*a.radius>.1225*center_distance2 && b.radius*b.radius<.25*center_distance2) {
            __m256d smallest=_mm256_set1_pd(std::numeric_limits<double>::max());
            const __m256d bx=_mm256_set1_pd(b.x), by=_mm256_set1_pd(b.y), bz=_mm256_set1_pd(b.z);
            const __m256d eps=_mm256_set1_pd(EPS2);
            int i=a.start;
            for(;i+3<a.end;i+=4) {
                __m256d x=_mm256_sub_pd(_mm256_loadu_pd(t.x.data+i),bx);
                __m256d y=_mm256_sub_pd(_mm256_loadu_pd(t.y.data+i),by);
                __m256d z=_mm256_sub_pd(_mm256_loadu_pd(t.z.data+i),bz);
                __m256d q=_mm256_fmadd_pd(x,x,_mm256_fmadd_pd(y,y,_mm256_fmadd_pd(z,z,eps)));
                smallest=_mm256_min_pd(smallest,q);
            }
            alignas(32) double values[4];
            _mm256_store_pd(values,smallest);
            result=std::min(std::min(values[0],values[1]),std::min(values[2],values[3]));
            for(;i<a.end;++i) {
                double x=t.x[i]-b.x,y=t.y[i]-b.y,z=t.z[i]-b.z;
                result=std::min(result,x*x+y*y+z*z+EPS2);
            }
        }
        return result;
    }
    int mode(int ia,int ib,double distance2,bool self) const {
        const Node &a=t.nodes[ia], &b=t.nodes[ib];
        const double radius=a.radius+b.radius;
        const double ratio2=radius*radius/distance2;
        if(emergency) return ratio2<.81 ? 1 : 0;
        if(ratio2<theta2) {
            if(!relative) return 1;
            if(a.radius*a.radius<target_theta2*distance2 && error_bound(ia,ib,a.radius,distance2)<tolerance)
                return 1;
        }
        if(relative && !self && a.leaf()) {
            double d2=minimum_distance2(ia,ib,distance2);
            if(d2>0.) {
                double r2=b.radius*b.radius/d2;
                if(r2<theta2) {
                    if(error_bound(ia,ib,0.,d2)<tolerance) {
                        if(adaptive_mp)
                            for(int order=4;order<op.order;order+=2) {
                                const double safety=order<=6 ? .25 : .5;
                                const double error=ipower(r2,order/2)/d2*b.mass*a.invamin;
                                if(error<tolerance*safety) return order+2;
                            }
                        return op.order+2;
                    }
                }
            }
        }
        return 0;
    }
    void upward() {
        for(int i=int(t.nodes.size())-1;i>=0;--i) {
            const Node &node=t.nodes[i];
            double *mom=M(i);
            mom[0]=node.mass;
            if(node.leaf()) {
                if(source_op.leaf_moment)
                    source_op.leaf_moment(mom,node.start,node.end,node.x,node.y,node.z,t.x.data,t.y.data,t.z.data,t.m.data);
                else
                    for(int j=node.start;j<node.end;++j)
                        source_op.particle(mom,t.x[j]-node.x,t.y[j]-node.y,t.z[j]-node.z,t.m[j]);
            } else {
                for(int child:{node.left,node.right}) {
                    const Node &c=t.nodes[child];
                    source_op.m2m(mom,M(child),c.x-node.x,c.y-node.y,c.z-node.z);
                }
            }
        }
        if(relative && power_mac)
            for(size_t i=0;i<t.nodes.size();++i)
                multipole_powers(M(i),powers.data+i*POWER_STRIDE,source_op.order-1,t.nodes[i].radius);
    }
    uint64_t random() {
        random_state^=random_state<<13;
        random_state^=random_state>>7;
        random_state^=random_state<<17;
        return random_state;
    }
    void sample(std::vector<Pair> &samples,Pair pair,uint64_t population) {
        if(samples.size()<128) samples.push_back(pair);
        else {
            uint64_t j=random()%population;
            if(j<128) samples[j]=pair;
        }
    }
    void near(int ia,int ib) {
        const Node &a=t.nodes[ia], &b=t.nodes[ib];
        ++work.near;
        work.pp+=ia==ib ? uint64_t(a.count())*(a.count()-1)/2 : uint64_t(a.count())*b.count();
        if(counting) {
            if(collecting) sample(near_samples,{ia,ib},work.near);
        } else t.direct(ia,ib);
    }
    void particle_multipole(int target,int source,int order) {
        const Node &a=t.nodes[target], &b=t.nodes[source];
        ++work.mp;
        const double units=4*((a.count()+3)/4);
        work.mp_units+=units;
        work.mp_by_order[(order-4)/2]+=units;
        if(counting) {
            if(collecting) sample(mp_samples,{target,source},work.mp);
            return;
        }
        ++m2p_calls; multipole_targets+=a.count();
        get_kernel(order).m2p(M(source),a.start,a.end,b.x,b.y,b.z,t.x.data,t.y.data,t.z.data,t.ax.data,t.ay.data,t.az.data);
    }
    double mp_estimate() const {
        double total=0.;
        for(int i=0;i<9;++i) total+=work.mp_by_order[i]*mp_cost_by_order[i];
        return total;
    }
    double mm_estimate() const {
        double total=0.;
        for(int i=0;i<9;++i) total+=work.mm_by_order[i]*far_cost_by_order[i];
        return total;
    }
    int translation_order(int ia,int ib,double distance2,int modea,int modeb) const {
        if(emergency) return std::min(8,op.order);
        if(!relative || !adaptive_mm) return op.order;
        const Node &a=t.nodes[ia], &b=t.nodes[ib];
        for(int p=4;p<op.order;p+=2) {
            const double bound=target_by_order[(p-4)/2]*distance2;
            if((modea==1 && a.radius*a.radius>=bound) || (modeb==1 && b.radius*b.radius>=bound)) continue;
            const double safety=p<=6 ? .25 : .5;
            if((modea!=1 || error_bound(ia,ib,a.radius,distance2,p)<tolerance*safety) &&
               (modeb!=1 || error_bound(ib,ia,b.radius,distance2,p)<tolerance*safety)) return p;
        }
        return op.order;
    }
    void mark_levels(int ia,int ib,int modea,int modeb,int order) {
        if(modea==1) levels[ia]=std::max(int(levels[ia]),order);
        if(modeb==1) levels[ib]=std::max(int(levels[ib]),order);
    }
    void downward_counts() {
        work.shifts_by_order={}; work.eval_by_order={};
        for(size_t i=0;i<t.nodes.size();++i) {
            const Node &n=t.nodes[i];
            const int order=levels[i];
            if(n.leaf()) {
                if(order) work.eval_by_order[(order-4)/2]+=n.count();
            } else {
                if(order) work.shifts_by_order[(order-4)/2]+=2;
                levels[n.left]=std::max(int(levels[n.left]),order);
                levels[n.right]=std::max(int(levels[n.right]),order);
            }
        }
    }
    double reserve_for_work() const {
        double result=t.n*4.e-8+.003;
        auto cost=[](int p) { return double((p+1)*(p+2)*(p+3)*(p+4)); };
        for(int p=4;p<=op.order;p+=2) {
            int k=(p-4)/2;
            double shift=down_shift_cost*(.05+.95*cost(p)/cost(op.order));
            double eval=down_particle_cost*(.05+.95*double(p*(p+1)*(p+2))/(op.order*(op.order+1)*(op.order+2)));
            result+=1.15*(work.shifts_by_order[k]*shift+work.eval_by_order[k]*eval);
        }
        return result;
    }
    void check_time() {
        if(!automatic || counting || emergency) return;
        const double now=cpu_time();
        const double predicted=work.walk*walk_cost+mm_estimate()+work.pp*pp_cost+mp_estimate();
        if(now>deadline*.97) {
            emergency=true;
            if(t.verbose) std::fprintf(stderr,"runtime safety fallback at %.5f\n",now);
        } else if(now>.65*t.limit && now-work_started>predicted*1.22 && now-last_adjust>.05*t.limit) {
            target_theta2*=1.06;
            tolerance*=1.2;
            refresh_angles();
            last_adjust=now;
        }
    }
    void flush_translations(int order) {
        const int which=(order-4)/2;
        int &count=buffered_count[which];
        if(!count) return;
        const Kernel &k=get_kernel(order);
        BatchKernel batch=get_batch_kernel(order);
        if(count<4 || !batch) {
            for(int i=0;i<count;++i) {
                const BufferedPair &p=buffered[which][i];
                const Node &a=t.nodes[p.a], &b=t.nodes[p.b];
                k.m2l(M(p.a),M(p.b),p.modea==1 ? L(p.a) : ignored_local,p.modeb==1 ? L(p.b) : ignored_local,
                      a.x-b.x,a.y-b.y,a.z-b.z,p.a==p.b ? .5 : 1.);
            }
        } else {
            const double *ma[4], *mb[4];
            double *la[4], *lb[4];
            double rx[4],ry[4],rz[4],ss[4];
            for(int i=0;i<4;++i) {
                const BufferedPair &p=buffered[which][i];
                const Node &a=t.nodes[p.a], &b=t.nodes[p.b];
                ma[i]=M(p.a); mb[i]=M(p.b);
                la[i]=p.modea==1 ? L(p.a) : ignored_local;
                lb[i]=p.modeb==1 ? L(p.b) : ignored_local;
                rx[i]=a.x-b.x; ry[i]=a.y-b.y; rz[i]=a.z-b.z; ss[i]=p.a==p.b ? .5 : 1.;
            }
            batch(ma,mb,la,lb,rx,ry,rz,ss);
        }
        count=0;
    }
    void translation(int ia,int ib,int modea,int modeb,int order) {
        if(!batching || !get_batch_kernel(order)) {
            const Node &a=t.nodes[ia], &b=t.nodes[ib];
            get_kernel(order).m2l(M(ia),M(ib),modea==1 ? L(ia) : ignored_local,modeb==1 ? L(ib) : ignored_local,
                                a.x-b.x,a.y-b.y,a.z-b.z,ia==ib ? .5 : 1.);
            return;
        }
        const int which=(order-4)/2;
        buffered[which][buffered_count[which]++]={ia,ib,modea,modeb};
        if(buffered_count[which]==4) flush_translations(order);
    }
    void interact(int ia,int ib) {
        ++work.walk;
        if((work.walk & (t.n<262144 ? 1023 : 8191))==0) check_time();
        const Node &a=t.nodes[ia], &b=t.nodes[ib];
        const uint64_t product=uint64_t(a.count())*b.count();
        if(ia!=ib && product<=64) {
            near(ia,ib); return;
        }
        const double dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
        const double distance2=dx*dx+dy*dy+dz*dz+EPS2;
        const int modea=mode(ia,ib,distance2,ia==ib), modeb=mode(ib,ia,distance2,ia==ib);
        if(ia!=ib && a.leaf() && b.leaf() && (modea>1 || modeb>1)) {
            near(ia,ib); return;
        }
        if(modea && modeb) {
            const int order=(modea==1 || modeb==1) ? translation_order(ia,ib,distance2,modea,modeb) : 4;
            double expansion_cost=(modea==1 || modeb==1) ? far_cost_by_order[(order-4)/2] : 0.;
            if(modea>1) expansion_cost+=4*((a.count()+3)/4)*mp_cost_by_order[(modea-6)/2];
            if(modeb>1) expansion_cost+=4*((b.count()+3)/4)*mp_cost_by_order[(modeb-6)/2];
            const uint64_t pairs=ia==ib ? uint64_t(a.count())*(a.count()-1)/2 : product;
            if(pairs*pp_cost<expansion_cost*.95) {
                near(ia,ib); return;
            }
            if(!counting) ++t.far_pairs;
            if(modea==1 || modeb==1) {
                ++work.translations;
                ++work.mm_by_order[(order-4)/2];
                mark_levels(ia,ib,modea,modeb,order);
                if(counting) {
                    if(collecting) sample(far_samples,{ia,ib},work.translations);
                } else translation(ia,ib,modea,modeb,order);
            }
            if(modea>1) particle_multipole(ia,ib,modea-2);
            if(modeb>1) particle_multipole(ib,ia,modeb-2);
        } else if(ia!=ib && product<=uint64_t(emergency ? 600 : direct_threshold)) {
            near(ia,ib);
        } else if(ia==ib) {
            if(a.leaf()) near(ia,ib);
            else {
                interact(a.left,a.left);
                interact(a.left,a.right);
                interact(a.right,a.right);
            }
        } else if(a.leaf() && b.leaf()) {
            near(ia,ib);
        } else if(!a.leaf() && (b.leaf() || a.radius>b.radius)) {
            interact(a.left,ib); interact(a.right,ib);
        } else {
            interact(ia,b.left); interact(ia,b.right);
        }
    }
    double count(bool collect) {
        counting=true; collecting=collect; work={};
        std::memset(levels.data,0,levels.size);
        if(collect) {
            far_samples.clear(); near_samples.clear(); mp_samples.clear();
        }
        const double start=cpu_time();
        interact(0,0);
        const double elapsed=cpu_time()-start;
        counting=collecting=false;
        downward_counts();
        return elapsed;
    }
    void calibrate() {
        const double duration=std::min(.015,std::max(.003,t.limit*.003));
        for(int order=4;order<=op.order;order+=2) {
            const Kernel &kernel=get_kernel(order);
            BatchKernel batch=batching ? get_batch_kernel(order) : nullptr;
            double start=cpu_time(), elapsed=0.;
            uint64_t calls=0;
            if(!far_samples.empty()) do {
                if(batch && far_samples.size()%4==0) {
                    for(size_t j=0;j<far_samples.size();j+=4) {
                        const double *ma[4], *mb[4];
                        double *la[4], *lb[4];
                        double rx[4],ry[4],rz[4],ss[4];
                        for(int i=0;i<4;++i) {
                            Pair p=far_samples[j+i];
                            const Node &a=t.nodes[p.a], &b=t.nodes[p.b];
                            ma[i]=M(p.a); mb[i]=M(p.b); la[i]=L(p.a); lb[i]=L(p.b);
                            rx[i]=a.x-b.x; ry[i]=a.y-b.y; rz[i]=a.z-b.z; ss[i]=p.a==p.b ? .5 : 1.;
                        }
                        batch(ma,mb,la,lb,rx,ry,rz,ss); calls+=4;
                    }
                } else {
                    for(Pair pair:far_samples) {
                        const Node &a=t.nodes[pair.a], &b=t.nodes[pair.b];
                        kernel.m2l(M(pair.a),M(pair.b),L(pair.a),L(pair.b),a.x-b.x,a.y-b.y,a.z-b.z,pair.a==pair.b ? .5 : 1.);
                        ++calls;
                    }
                }
                elapsed=cpu_time()-start;
            } while(elapsed<duration);
            far_cost_by_order[(order-4)/2]=calls ? elapsed/calls : 1.e-6;
        }
        far_cost=far_cost_by_order[(op.order-4)/2];
        if(!near_samples.empty()) {
            double start=cpu_time(), elapsed=0.;
            uint64_t pairs=0;
            do {
                for(Pair pair:near_samples) {
                    const Node &a=t.nodes[pair.a], &b=t.nodes[pair.b];
                    t.direct(pair.a,pair.b);
                    pairs+=pair.a==pair.b ? uint64_t(a.count())*(a.count()-1)/2 : uint64_t(a.count())*b.count();
                }
                elapsed=cpu_time()-start;
            } while(elapsed<duration);
            pp_cost=elapsed/std::max(uint64_t(1),pairs);
        } else pp_cost=3.e-9;
        for(int order=4;order<=op.order;order+=2) {
            double cost;
            if(!mp_samples.empty()) {
                const Kernel &k=get_kernel(order);
                double start=cpu_time(), elapsed=0., units=0.;
                do {
                    for(Pair pair:mp_samples) {
                        const Node &a=t.nodes[pair.a], &b=t.nodes[pair.b];
                        k.m2p(M(pair.b),a.start,a.end,b.x,b.y,b.z,t.x.data,t.y.data,t.z.data,t.ax.data,t.ay.data,t.az.data);
                        units+=4*((a.count()+3)/4);
                    }
                    elapsed=cpu_time()-start;
                } while(elapsed<duration);
                cost=elapsed/std::max(1.,units);
            } else cost=far_cost*.075*std::pow(double(order+1)/(op.order+1),3.);
            mp_cost_by_order[(order-4)/2]=cost;
        }
        mp_cost=mp_cost_by_order[(op.order-4)/2];
        std::vector<Pair> shift_samples;
        std::vector<int> leaf_samples;
        for(size_t j=0;j<t.nodes.size() && (shift_samples.size()<128 || leaf_samples.size()<128);++j) {
            const int index=(j*97)%t.nodes.size();
            const Node &node=t.nodes[index];
            if(node.leaf()) {
                if(leaf_samples.size()<128) leaf_samples.push_back(index);
            } else if(shift_samples.size()<128) shift_samples.push_back({index,node.left});
        }
        if(!shift_samples.empty()) {
            double start=cpu_time(), elapsed=0.;
            uint64_t calls=0;
            do {
                for(Pair p:shift_samples) {
                    const Node &a=t.nodes[p.a], &b=t.nodes[p.b];
                    op.l2l(L(p.b),L(p.a),b.x-a.x,b.y-a.y,b.z-a.z); ++calls;
                }
                elapsed=cpu_time()-start;
            } while(elapsed<duration);
            down_shift_cost=elapsed/calls;
        }
        if(!leaf_samples.empty()) {
            double start=cpu_time(), elapsed=0.;
            uint64_t particles=0;
            do {
                for(int i:leaf_samples) {
                    const Node &a=t.nodes[i];
                    op.l2p(L(i),a.start,a.end,a.x,a.y,a.z,t.x.data,t.y.data,t.z.data,t.ax.data,t.ay.data,t.az.data);
                    particles+=a.count();
                }
                elapsed=cpu_time()-start;
            } while(elapsed<duration);
            down_particle_cost=elapsed/particles;
        }
        t.clear_forces();
        std::memset(locals.data,0,locals.size*sizeof(double));
    }
    double estimate(double walk_time) {
        return walk_time+mm_estimate()+pp_cost*work.pp+mp_estimate();
    }
    void tune() {
        double target_theta=.30;
        target_theta2=target_theta*target_theta;
        tolerance=2.*ipower(target_theta,op.order);
        refresh_angles();
        double walk_time=count(true);
        calibrate();
        double reserve=0.;
        double predicted=0.;
        for(int iteration=0;iteration<3;++iteration) {
            reserve=reserve_for_work();
            const double available=std::max(.01,(t.limit-cpu_time()-reserve)*.88);
            predicted=estimate(walk_time);
            const double ratio=predicted/available;
            if(t.verbose) std::fprintf(stderr,"tune %d theta=%.4f tol=%.3g pred=%.4f avail=%.4f walks=%llu mm=%llu pp=%llu mp=%.0f\n",
                iteration,target_theta,tolerance,predicted,available,(unsigned long long)work.walk,
                (unsigned long long)work.translations,(unsigned long long)work.pp,work.mp_units);
            if(ratio>.88 && ratio<1.) break;
            if(iteration==2) {
                if(ratio>1.) {
                    target_theta=std::min(.60,target_theta*std::pow(ratio,1./3.)*1.02);
                    target_theta2=target_theta*target_theta;
                    tolerance=2.*ipower(target_theta,op.order);
                    refresh_angles();
                }
                break;
            }
            target_theta=std::clamp(target_theta*std::pow(ratio,1./3.),.10,.60);
            target_theta2=target_theta*target_theta;
            tolerance=2.*ipower(target_theta,op.order);
            refresh_angles();
            walk_time=count(false);
        }
        walk_cost=walk_time/std::max(uint64_t(1),work.walk);
        deadline=t.limit-reserve;
        work={}; t.clear_forces();
        std::memset(levels.data,0,levels.size);
        if(t.verbose) std::fprintf(stderr,"selected P=%d theta=%.5f tol=%.5g mmcost=%.3g ppcost=%.3g mpcost=%.3g reserve=%.4f\n",
            op.order,std::sqrt(target_theta2),tolerance,far_cost,pp_cost,mp_cost,reserve);
    }
    void downward() {
        for(size_t i=0;i<t.nodes.size();++i) {
            const Node &node=t.nodes[i];
            const int order=levels[i];
            if(node.leaf()) {
                if(order)
                    get_kernel(order).l2p(L(i),node.start,node.end,node.x,node.y,node.z,t.x.data,t.y.data,t.z.data,t.ax.data,t.ay.data,t.az.data);
            } else {
                for(int child:{node.left,node.right}) {
                    const Node &c=t.nodes[child];
                    levels[child]=std::max(int(levels[child]),order);
                    if(order) get_kernel(order).l2l(L(child),L(i),c.x-node.x,c.y-node.y,c.z-node.z);
                }
            }
        }
    }
    void solve(bool tune_parameters=false) {
        const double start=cpu_time();
        upward();
        const double up=cpu_time();
        automatic=tune_parameters;
        if(automatic) tune();
        work_started=cpu_time();
        interact(0,0);
        for(int p=4;p<=MAX_ORDER;p+=2) flush_translations(p);
        const double mid=cpu_time();
        downward();
        if(t.verbose) std::fprintf(stderr,"P=%d up=%.4f interact=%.4f down=%.4f far=%llu near=%llu pp=%llu mp=%llu mpcall=%llu\n",
            op.order,up-start,mid-up,cpu_time()-mid,(unsigned long long)t.far_pairs,
            (unsigned long long)t.direct_pairs,(unsigned long long)t.direct_particles,
            (unsigned long long)multipole_targets,(unsigned long long)m2p_calls);
    }
};

int main(int argc,char **argv) {
    if(argc!=3) return 2;
    const double start=cpu_time();
    try {
        Tree t; t.started=start;
        if(const char *v=std::getenv("GALAXY_CPU_LIMIT_S")) t.limit=std::atof(v);
        t.verbose=std::getenv("GALAXY_VERBOSE");
        t.median_split=std::getenv("GALAXY_MEDIAN");
        if(const char *v=std::getenv("GALAXY_LEAF")) t.leaf_size=std::max(8,std::atoi(v));
        t.prepare(argv[1]);
        const bool automatic=!std::getenv("GALAXY_ORDER") && !std::getenv("GALAXY_THETA") && !std::getenv("GALAXY_TOLERANCE");
        int order=automatic ? (t.limit/t.n<1.5e-5 ? 10 : 12) : 8;
        double theta=automatic ? .9 : .55;
        double tolerance=automatic ? 1.e-4 : 0.;
        if(const char *v=std::getenv("GALAXY_ORDER")) order=std::atoi(v);
        if(const char *v=std::getenv("GALAXY_THETA")) theta=std::atof(v);
        if(const char *v=std::getenv("GALAXY_TOLERANCE")) tolerance=std::atof(v);
        if(const char *v=std::getenv("GALAXY_MAX_ORDER")) order=std::clamp(std::atoi(v),4,MAX_ORDER);
        if(t.n<=256) t.direct(0,0);
        else {
            if(tolerance>0.) {
                FMM pilot(t,4,.9); pilot.solve(); t.estimate();
            }
            if(automatic) {
                while(order>4) {
                    const Kernel &k=get_kernel(order);
                    const double memory=double(t.n)*60.+t.nodes.size()*(sizeof(Node)+8.*(k.nm+k.nl+POWER_STRIDE));
                    if(memory<1.80*1024.*1024.*1024.) break;
                    order-=2;
                }
            }
            FMM fmm(t,order,theta,tolerance); fmm.solve(automatic);
        }
        t.output(argv[2]);
        if(t.verbose) std::fprintf(stderr,"n=%d nodes=%zu total=%.4f limit=%.4f\n",t.n,t.nodes.size(),cpu_time()-start,t.limit);
    } catch(const std::exception &e) {
        std::fprintf(stderr,"solve: %s\n",e.what());
        return 1;
    }
    return 0;
}
