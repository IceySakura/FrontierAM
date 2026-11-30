#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr double root2 = 1.4142135623730950488;
constexpr double ee = 2.7182818284590452354;

enum { ZERO, NONNEG, SOC, EXP, PSD };

double dot(const double *x, const double *y, int n) {
    double r = 0;
    for (int i = 0; i < n; ++i) r += x[i] * y[i];
    return r;
}
double norm2(const double *x, int n) {
    return std::sqrt(dot(x, x, n));
}
double infnorm(const double *x, int n) {
    double r = 0;
    for (int i = 0; i < n; ++i) r = std::max(r, std::abs(x[i]));
    return r;
}

double exp_error(double x, double y, double z) {
    const double f = std::max({std::abs(y), x, -z});
    if (y <= 0 || z <= 0) return f;
    return std::min(f, std::max(0., x - y * (std::log(z) - std::log(y))));
}

void soc_w(const double *w, double eta, const double *v, double *r, int n) {
    const double prod = dot(w+1, v+1, n-1);
    const double t = v[0] + prod / (1 + w[0]);
    r[0] = eta * (w[0] * v[0] + prod);
    for (int i = 1; i < n; ++i) r[i] = eta * (v[i] + w[i] * t);
}

double soc_step(const double *s, const double *d, int n, double t) {
    const double t0 = s[0] + t*d[0];
    double sum = 0;
    for (int i = 1; i < n; ++i) {
        double w = s[i] + t*d[i];
        sum += w*w;
    }
    if (t0 > 0 && t0*t0 > sum) return t;
    const double len = norm2(s+1, n-1);
    const double c = (s[0]-len)*(s[0]+len);
    const double b = s[0]*d[0] - dot(s+1,d+1,n-1);
    const double a = d[0]*d[0] - dot(d+1,d+1,n-1);
    const double q = b*b-a*c;
    const double den = -b+std::sqrt(std::max(q, 0.));
    const double bound = c/den;
    if (den > 0 && bound >= 0 && bound <= t*1.00001) return std::min(t, bound);
    double lo = 0, hi = t;
    for (int k = 0; k < 24; ++k) {
        const double w = .5*(lo+hi);
        double p = s[0] + w*d[0], a2 = 0;
        for (int i = 1; i < n; ++i) {
            const double x = s[i] + w*d[i];
            a2 += x*x;
        }
        if (p > 0 && p*p > a2) lo = w; else hi = w;
    }
    return lo;
}

bool exp_inside(double x, double y, double z, bool dual) {
    if (dual) return x < 0 && z > 0 && std::fma(-x,1+(std::log(z)-std::log(-x)),y)>0;
    return y > 0 && z > 0 && std::fma(y,std::log(z)-std::log(y),-x)>0;
}
double exp_step(const double *s, const double *d, double t, bool dual) {
    auto inside = [&](double a) {
        return exp_inside(s[0]+a*d[0], s[1]+a*d[1], s[2]+a*d[2], dual);
    };
    if (inside(t)) return t;
    double lo = 0, hi = t;
    for (int k = 0; k < 26; ++k) {
        double mid = .5*(lo+hi);
        if (inside(mid)) lo = mid; else hi = mid;
    }
    return lo;
}

struct ExpHessian {
    double u, v, log_r, invg, grad[3], curvature[9], H[9], shadow[3];
    bool calc(const double *z) {
        u = -z[0];
        v = z[2];
        if (!(u > 0 && v > 0)) return false;
        log_r = std::log(v) - std::log(u);
        double g = std::fma(u, 1+log_r, z[1]);
        if (!(g > 0)) return false;
        invg = 1/g;
        const double p = u/v;
        grad[0] = -log_r; grad[1] = 1.; grad[2] = p;
        std::fill(curvature, curvature+9, 0.);
        curvature[0] = -1/u;
        curvature[2] = curvature[6] = -1/v;
        curvature[8] = -p/v;
        for (int a = 0; a < 3; ++a) {
            shadow[a] = grad[a]*invg;
            for (int b = 0; b < 3; ++b)
                H[3*a+b] = (grad[a]*grad[b]*invg-curvature[3*a+b])*invg;
        }
        H[0] += 1/(u*u); H[8] += 1/(v*v);
        shadow[0] -= 1/u; shadow[2] += 1/v;
        return std::isfinite(H[0]+H[4]+H[8]);
    }
};

bool exp_dual_shadow(const double *s, double *zs) {
    if (!(s[1] > 0 && s[2] > 0)) return false;
    const double gap = std::log(s[2])-std::log(s[1])-s[0]/s[1];
    if (!(gap > 0)) return false;
    double t = std::max(.5*gap, gap-std::log1p(gap));
    for (int k = 0; k < 6; ++k) {
        const double d = (t+std::log1p(t)-gap) / (1+1/(1+t));
        t -= d;
        if (std::abs(d) < 4e-16*t) break;
    }
    const double u = 1/(t*s[1]);
    zs[0] = -u;
    zs[1] = u*(t-1+(s[0]/s[1]+t));
    zs[2] = (1+1/t)/s[2];
    return std::isfinite(zs[0]+zs[1]+zs[2]);
}

bool exp_scale(const double *s, const double *z, double mu, int mode, double *H) {
    ExpHessian d;
    if (!d.calc(z)) return false;
    const double sz = dot(s,z,3), loc = sz/3;
    if (!(sz > 0) || !std::isfinite(sz)) return false;
    if (mode == 0) {
        double zs[3];
        if (exp_dual_shadow(s,zs)) {
            double ds[3], dz[3];
            for (int a = 0; a < 3; ++a) {
                ds[a] = s[a] - loc*d.shadow[a];
                dz[a] = z[a] - loc*zs[a];
            }
            const double delta = dot(ds,dz,3);
            double v[3] = { z[1]*dz[2]-z[2]*dz[1], z[2]*dz[0]-z[0]*dz[2],
                            z[0]*dz[1]-z[1]*dz[0] };
            const double vl = norm2(v,3);
            if (delta > 1e-11*sz && vl > 1e-12*dot(z,z,3)) {
                for (double &a : v) a /= vl;
                double t = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        t += v[a]*(d.H[3*a+b]-d.shadow[a]*d.shadow[b]/3)*v[b];
                t *= loc;
                if (t > 0 && std::isfinite(t)) {
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            H[3*a+b] = s[a]*s[b]/sz + ds[a]*ds[b]/delta + t*v[a]*v[b];
                    return true;
                }
            }
        }
    }
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            H[3*a+b] = (mode == 2) ? mu*d.H[3*a+b] :
                s[a]*s[b]/sz + loc*(d.H[3*a+b]-d.shadow[a]*d.shadow[b]/3);
    return true;
}

bool solve3(const double *H, const double *b, double *x) {
    double sc[3] = {std::sqrt(H[0]),std::sqrt(H[4]),std::sqrt(H[8])};
    const double a = H[3]/sc[1]/sc[0], c = H[6]/sc[2]/sc[0];
    const double d = std::sqrt(1-a*a);
    const double e = (H[7]/sc[2]/sc[1] - c*a)/d;
    const double f = std::sqrt(1-c*c-e*e);
    if (!(f > 0 && d > 0)) return false;
    const double y0=b[0]/sc[0], y1=(b[1]/sc[1]-a*y0)/d, y2=(b[2]/sc[2]-c*y0-e*y1)/f;
    const double x2=y2/f, x1=(y1-e*x2)/d;
    x[0]=(y0-a*x1-c*x2)/sc[0]; x[1]=x1/sc[1]; x[2]=x2/sc[2];
    return true;
}

void exp_corr(const double *z, const double *ds, const double *dz, double smu,
              double affine_weight, double *r) {
    ExpHessian p;
    if (!p.calc(z)) {
        std::fill(r,r+3,0.);
        return;
    }
    for (int a = 0; a < 3; ++a) r[a] = -smu*p.shadow[a];
    double x[3];
    if (affine_weight == 0 || !solve3(p.H,ds,x)) return;
    const double gi = p.invg, dg = dot(p.grad,dz,3)*gi;
    double partial[3], gdir[9] = {};
    const double iu = 1/p.u, iv = 1/p.v;
    const double ux = dz[0]*iu, vz = dz[2]*iv;
    for (int a = 0; a < 3; ++a) partial[a] = dot(p.curvature+3*a,dz,3);
    gdir[0] = -ux*iu;
    gdir[2] = gdir[6] = vz*iv;
    gdir[8] = (ux+2*vz)*p.u*iv*iv;
    double weight = -.5*affine_weight;
    for (int a = 0; a < 3; ++a) {
        const double dq = (a == 0 ? 2*ux*iu*iu : a == 2 ? -2*vz*iv*iv : 0.);
        double u = dq*x[a];
        for (int b = 0; b < 3; ++b) {
            const double hprime = ((partial[a]*p.grad[b]+p.grad[a]*partial[b]
                                  -2*dg*p.grad[a]*p.grad[b])*gi
                                    + p.curvature[3*a+b]*dg - gdir[3*a+b])*gi;
            u += hprime*x[b];
        }
        if (std::isfinite(u)) r[a] += weight*u;
    }
}
} // namespace

extern "C" {
// Block records: kind, row offset, packed width, scaling offset, sparse-SOC flag.
double cone_error(int nb, const int *blocks, const double *v, int dual) {
    double err = 0;
    for (int k = 0; k < nb; ++k, blocks += 5) {
        int type = blocks[0], n = blocks[2];
        const double *x = v+blocks[1];
        if ((type == PSD && n!=1 && n!=3) || (type == ZERO && dual)) continue;
        const double nrm = infnorm(x,n), sc = std::max(1.,nrm);
        double a = 0;
        switch (type) {
            case ZERO: a = nrm/sc; break;
            case NONNEG: a = -*std::min_element(x,x+n)/sc; break;
            case SOC: {
                double ss = 0;
                for (int j=1;j<n;++j) { double y=x[j]/sc; ss += y*y; }
                a = std::sqrt(ss)-x[0]/sc;
                break;
            }
            case EXP:
                if (dual) a=exp_error(-x[1]/sc,-x[0]/sc,ee*(x[2]/sc));
                else a=exp_error(x[0]/sc,x[1]/sc,x[2]/sc);
                break;
            case PSD:
                if (n==1) a=-x[0]/sc;
                else a=std::hypot((x[0]/sc-x[2]/sc)*.5,x[1]/sc/root2)
                         -(x[0]/sc+x[2]/sc)*.5;
                break;
        }
        err = std::max(err,a);
    }
    return err;
}

int cone_scale(int nb, const int *blocks, const double *s, const double *z, double mu, int mode,
               double *scales, double *w) {
    for (int k = 0; k < nb; ++k, blocks += 5) {
        int type = blocks[0], i = blocks[1], n = blocks[2];
        const double *x=s+i, *y=z+i;
        double *H = scales+blocks[3], *v=w+i;
        if (type == NONNEG) {
            for (int j=0;j<n;++j) {
                if (!(x[j] > 0 && y[j] > 0)) return 0;
                H[j]=x[j]/y[j];
            }
        } else if (type == SOC) {
            const double nx=norm2(x+1,n-1), ny=norm2(y+1,n-1);
            if (!(x[0]>nx && y[0]>ny)) return 0;
            const double ds=std::sqrt((x[0]-nx)*(x[0]+nx));
            const double dz=std::sqrt((y[0]-ny)*(y[0]+ny));
            const double eta2=ds/dz;
            for (int j=1;j<n;++j) v[j] = x[j]/ds-y[j]/dz;
            const double t = std::sqrt(2*(1+std::max(0.,dot(x,y,n))/(ds*dz)));
            for (int j=1;j<n;++j) v[j] /= t;
            const double nv=norm2(v+1,n-1);
            v[0] = std::hypot(1.,nv);
            if (blocks[4]) {
                const double p=v[0]+nv;
                const double hp=std::sqrt(std::max(0.,(p-1)*(p+1)*eta2*.5));
                const double hm=hp/p;
                for (int j=0;j<n;++j) H[j]=eta2;
                H[n]=hp; H[2*n]=hm;
                for (int j=1;j<n;++j) {
                    const double ratio=(nv > 0) ? v[j]/nv : 0.;
                    H[n+j]=hp*ratio;
                    H[2*n+j]=-hm*ratio;
                }
                H[3*n]=eta2;
            } else {
                for (int a=0;a<n;++a) {
                    for (int b=0;b<n;++b)
                        H[a*n+b]=eta2*(2*v[a]*v[b] + (a==b ? (a ? 1. : -1.) : 0.));
                }
            }
        } else if (type == EXP && !exp_scale(x,y,mu,mode,H)) {
            return 0;
        }
    }
    return 1;
}

void cone_hprod(int nb, const int *blocks, const double *scales, const double *x, double *y) {
    for (int k=0;k<nb;++k,blocks+=5) {
        int type=blocks[0], i=blocks[1], n=blocks[2];
        const double *H=scales+blocks[3], *v=x+i;
        double *r=y+i;
        if (type == NONNEG) {
            for (int j=0;j<n;++j) r[j]=H[j]*v[j];
        } else if (type == SOC && blocks[4]) {
            double aa=dot(H+n,v,n), bb=dot(H+2*n,v,n);
            for (int j=0;j<n;++j) r[j]=H[j]*v[j]+aa*H[n+j]-bb*H[2*n+j];
        } else if (type == SOC || type == EXP) {
            for (int j=0;j<n;++j) r[j]=dot(H+j*n,v,n);
        } else if (type == ZERO) {
            std::fill(r,r+n,0.);
        }
    }
}

void cone_correct(int nb, const int *blocks, const double *s, const double *z, const double *w,
                  const double *H0, const double *ds, const double *dz,
                  double smu, double affine_weight, double exp_weight, double *out) {
    std::vector<double> tmp;
    for (int k=0;k<nb;++k,blocks+=5) {
        int type=blocks[0], i=blocks[1], n=blocks[2];
        double *r=out+i;
        if (type == ZERO || type == PSD) continue;
        if (type == NONNEG) {
            for (int j=i;j<i+n;++j) out[j]=s[j]+(affine_weight*ds[j]*dz[j]-smu)/z[j];
        } else if (type == SOC) {
            const double *v=w+i, *H=H0+blocks[3];
            double eta=std::sqrt(blocks[4] ? H[3*n] : H[0]/(2*v[0]*v[0]-1.));
            tmp.resize(4*n);
            double *u=tmp.data(), *l=u+n, *a=l+n, *b=a+n;
            u[0]=v[0];
            for (int j=1;j<n;++j) u[j]=-v[j];
            soc_w(v,eta,z+i,l,n);
            soc_w(u,1/eta,ds+i,a,n);
            soc_w(v,eta,dz+i,b,n);
            r[0]=affine_weight*dot(a,b,n)-smu;
            for (int j=1;j<n;++j) r[j]=affine_weight*(a[0]*b[j]+b[0]*a[j]);
            const double nx=norm2(s+i+1,n-1), ny=norm2(z+i+1,n-1);
            const double det=std::sqrt((s[i]-nx)*(s[i]+nx))*std::sqrt((z[i]-ny)*(z[i]+ny));
            a[0]=(r[0]*l[0]-dot(r+1,l+1,n-1))/det;
            for (int j=1;j<n;++j) a[j]=(r[j]-a[0]*l[j])/l[0];
            soc_w(v,eta,a,r,n);
            for (int j=0;j<n;++j) r[j]+=s[i+j];
        } else if (type == EXP) {
            exp_corr(z+i,ds+i,dz+i,smu,affine_weight*exp_weight,r);
            for (int j=0;j<n;++j) r[j]+=s[i+j];
        }
    }
}

void cone_steps(int nb, const int *blocks, const double *s, const double *z,
                const double *ds, const double *dz, double *a) {
    double ap=a[0], ad=a[1];
    for (int k=0;k<nb;++k,blocks+=5) {
        int type=blocks[0], i=blocks[1], n=blocks[2];
        if (type == NONNEG) {
            for (int j=i;j<i+n;++j) {
                if (ds[j]<0 && -ds[j]*ap>s[j]) ap=-s[j]/ds[j];
                if (dz[j]<0 && -dz[j]*ad>z[j]) ad=-z[j]/dz[j];
            }
        } else if (type == SOC) {
            ap=soc_step(s+i,ds+i,n,ap);
            ad=soc_step(z+i,dz+i,n,ad);
        } else if (type == EXP) {
            ap=exp_step(s+i,ds+i,ap,false);
            ad=exp_step(z+i,dz+i,ad,true);
        }
    }
    a[0]=ap; a[1]=ad;
}

void cone_init(int nb, const int *blocks, double *s, double *z) {
    for (int k=0;k<nb;++k,blocks+=5) {
        int type=blocks[0], i=blocks[1], n=blocks[2];
        double *x=s+i, *y=z+i;
        if (type == ZERO) {
            std::fill(x,x+n,0.);
        } else if (type == NONNEG) {
            double dx=1.-*std::min_element(x,x+n), dy=1.-*std::min_element(y,y+n);
            if (dx > 0) for (int j=0;j<n;++j) x[j]+=dx;
            if (dy > 0) for (int j=0;j<n;++j) y[j]+=dy;
        } else if (type == SOC) {
            x[0]=std::max(x[0],1+norm2(x+1,n-1));
            y[0]=std::max(y[0],1+norm2(y+1,n-1));
        } else if (type == EXP) {
            x[0]=-1; x[1]=1; x[2]=2;
            y[0]=-1; y[1]=0; y[2]=1;
        }
    }
}

int cone_restore(int nb,const int *blocks,double *s,double *z,double rel) {
    bool changed=false;
    for (int k=0;k<nb;++k,blocks+=5) {
        const int c=blocks[0],j=blocks[1],n=blocks[2];
        if (c==ZERO || c==PSD) continue;
        for (int dual=0;dual<2;++dual) {
            double *v=(dual ? z : s)+j;
            double mx=std::max(1e-10,infnorm(v,n)), eps=rel*mx, tight=4e-4*eps;
            if (c==NONNEG) {
                for (int i=0;i<n;++i) if (v[i]<=0. && v[i]>=-100*eps) {
                    v[i]=eps; changed=true;
                }
            } else if (c==SOC) {
                double r=norm2(v+1,n-1);
                if (v[0]<r+tight && v[0]>=r-100*eps) {
                    v[0]=std::max(r+eps,std::nextafter(r,INFINITY)); changed=true;
                }
            } else if (!exp_inside(v[0],v[1],v[2],dual)) {
                if (dual) {
                    if (v[0]>100*eps || v[2]<-100*eps) continue;
                    double u=std::max(-v[0],eps),w=std::max(v[2],eps);
                    double yy=-u*(1+std::log(w)-std::log(u))+eps;
                    if (yy<=v[1]+140*eps) {
                        v[0]=-u; v[1]=std::max(v[1],yy); v[2]=w;
                        changed=true;
                    }
                } else {
                    if (v[1]<-100*eps || v[2]<-100*eps) continue;
                    double y=std::max(v[1],eps),w=std::max(v[2],eps);
                    double xx=y*(std::log(w)-std::log(y))-eps;
                    if (xx>=v[0]-140*eps) {
                        v[0]=std::min(v[0],xx); v[1]=y; v[2]=w;
                        changed=true;
                    }
                }
            }
        }
    }
    return int(changed);
}

void equilibrate(int n, int m, int nb, const int *blocks, const int *ai, const int *ap, double *a,
                 const int *pi, const int *pp, double *p, double *b, double *q,
                 double *d, double *e, double *c, int iterations) {
    constexpr double eps = 1e-5, hi = 1e5;
    std::vector<double> rn(m), ac(n), pn(n);
    std::fill(d,d+n,1.); std::fill(e,e+m,1.);
    *c=1.;
    for (int k=0;k<iterations;++k) {
        std::fill(rn.begin(),rn.end(),0.);
        double pmean=0;
        for (int i=0;i<n;++i) {
            double x=0, y=0;
            for (int j=ap[i];j<ap[i+1];++j) {
                double v=std::abs(a[j]);
                rn[ai[j]]=std::max(rn[ai[j]],v);
                x=std::max(x,v);
            }
            for (int j=pp[i];j<pp[i+1];++j) y=std::max(y,std::abs(p[j]));
            ac[i]=std::max(x,y);
            pn[i]=y;
        }
        for (int i=0;i<n;++i) {
            const double v=ac[i];
            ac[i]=v>0 ? std::clamp(1/std::sqrt(v),eps/d[i],hi/d[i]) : 1.;
            d[i]*=ac[i];
            q[i]*=ac[i];
            pmean+=pn[i]*ac[i]*ac[i];
        }
        for (int k2=0;k2<nb;++k2) {
            const int *blk=blocks+5*k2;
            if (blk[0]>=SOC) {
                double *r=rn.data()+blk[1];
                double v=*std::max_element(r,r+blk[2]);
                std::fill(r,r+blk[2],v);
            }
        }
        for (int i=0;i<m;++i) {
            const double v=rn[i];
            rn[i]=v>0 ? std::clamp(1/std::sqrt(v),eps/e[i],hi/e[i]) : 1.;
            e[i]*=rn[i];
            b[i]*=rn[i];
        }
        const double cx=std::max(infnorm(q,n),pmean/std::max(n,1));
        const double cc=(cx>0) ? std::clamp(1/cx,eps/(*c),hi/(*c)):1.;
        *c *= cc;
        for (int i=0;i<n;++i) {
            const double psc=ac[i]*cc;
            q[i]*=cc;
            for (int j=ap[i];j<ap[i+1];++j) a[j]*=ac[i]*rn[ai[j]];
            for (int j=pp[i];j<pp[i+1];++j) p[j]*=psc*ac[pi[j]];
        }
    }
}

// Gram of sparse svec columns under X -> B X B. B is stored as a dense symmetric matrix.
void psd_gram_sparse(int n, int d, const int *ai, const int *ap, const double *a,
                     const int *row, const int *col, const double *fac, const double *B, double *out) {
    std::vector<double> weighted(ap[n]);
    for (int i=0;i<ap[n];++i) weighted[i]=a[i]*fac[ai[i]];
    for (int i=0;i<n;++i) {
        double *result=out+static_cast<size_t>(i)*n;
        std::fill(result,result+i+1,0.);
        for (int k=ap[i];k<ap[i+1];++k) {
            const int ik=ai[k];
            const double *u=B+row[ik]*d, *v=B+col[ik]*d;
            for (int j=0;j<=i;++j) {
                double r=0;
                for (int l=ap[j];l<ap[j+1];++l) {
                    const int jl=ai[l], p=row[jl], q=col[jl];
                    r+=weighted[l]*(u[p]*v[q]+u[q]*v[p]);
                }
                result[j]+=weighted[k]*r;
            }
        }
        for (int j=0;j<i;++j) out[static_cast<size_t>(j)*n+i]=result[j];
    }
}

void psd_times_dense(int n,int d,int r,const int *ap,const int *ai,const double *a,
                     const int *row,const int *col,const double *fac,const double *W,double *out) {
    for (int j=0;j<n;++j) {
        double *v=out+static_cast<size_t>(j)*d*r;
        std::fill_n(v,static_cast<size_t>(d)*r,0.);
        for (int k=ap[j];k<ap[j+1];++k) {
            const int l=ai[k],u=row[l],t=col[l];
            const double z=a[k]*fac[l];
            const double *w=W+t*r;
            for (int i=0;i<r;++i) v[u*r+i]+=z*w[i];
            if (u!=t) for (int i=0;i<r;++i) v[t*r+i]+=z*W[u*r+i];
        }
    }
}

void psd_gram_diag(int n,int d,const int *ap,const int *ai,const double *a,
                   const int *row,const int *col,const double *fac,const double *B,double *out) {
    for (int j=0;j<n;++j) {
        const int p=ap[j], q=ap[j+1];
        double g=0.;
        for (int k=p;k<q;++k) {
            const int t=ai[k];
            const double *u=B+row[t]*d,*v=B+col[t]*d;
            int start=q-p>150 ? k : p;
            int stop=q-p>150 ? k+1 : q;
            double c=0.;
            for (int l=start;l<stop;++l) {
                const int z=ai[l],r=row[z],s=col[z];
                c+=a[l]*fac[z]*(u[r]*v[s]+u[s]*v[r]);
            }
            g+=a[k]*fac[t]*c;
        }
        out[j]=std::max(0.,g);
    }
}

void scatter_add(int n, double *data, const int *i, const double *x) {
    for (int j=0;j<n;++j) data[i[j]] += x[j];
}

void canonical_csc(int n, int *ap, int *ai, double *a) {
    std::vector<std::pair<int,double>> tmp;
    int prev=0, write=0;
    for (int j=0;j<n;++j) {
        const int end = ap[j+1];
        ap[j]=write;
        int last=-1;
        bool sorted=true;
        for (int k=prev;k<end;++k) {
            if (ai[k]<=last) { sorted=false; break; }
            last=ai[k];
        }
        if (sorted) {
            for (int k=prev;k<end;++k) {
                if (a[k]==0) continue;
                ai[write]=ai[k];
                a[write++]=a[k];
            }
        } else {
            tmp.clear();
            for (int k=prev;k<end;++k) tmp.emplace_back(ai[k],a[k]);
            std::stable_sort(tmp.begin(),tmp.end(),[](auto x,auto y){return x.first<y.first;});
            int k=0;
            while (k<static_cast<int>(tmp.size())) {
                auto [i,x]=tmp[k++];
                while (k<static_cast<int>(tmp.size()) && tmp[k].first==i) x+=tmp[k++].second;
                if (x!=0) { ai[write]=i; a[write++]=x; }
            }
        }
        prev=end;
    }
    ap[n]=write;
}

void csc_mv(int n, int m, const int *ap, const int *ai, const double *a,
            const double *x, double *y, int transpose) {
    if (transpose) {
        for (int j=0;j<n;++j) {
            double val=0;
            for (int k=ap[j];k<ap[j+1];++k) val += a[k]*x[ai[k]];
            y[j]=val;
        }
    } else {
        std::fill(y,y+m,0.);
        for (int j=0;j<n;++j) {
            const double r=x[j];
            for (int k=ap[j];k<ap[j+1];++k) y[ai[k]]+=r*a[k];
        }
    }
}

void csc_transpose(int n, int m, const int *p, const int *i, const double *a,
                   int *p2, int *i2, double *a2) {
    std::fill(p2,p2+m+1,0);
    for (int k=0;k<p[n];++k) ++p2[i[k]+1];
    for (int j=0;j<m;++j) p2[j+1]+=p2[j];
    std::vector<int> ptr(p2,p2+m);
    for (int j=0;j<n;++j) {
        for (int k=p[j];k<p[j+1];++k) {
            int l=ptr[i[k]]++;
            i2[l]=j; a2[l]=a[k];
        }
    }
}

void csc_tril(int n, const int *p, const int *i, const double *a, int *p2, int *i2, double *a2) {
    int l=0;
    for (int j=0;j<n;++j) {
        p2[j]=l;
        for (int k=p[j];k<p[j+1];++k) if (i[k]>=j) {
            i2[l]=i[k]; a2[l++]=a[k];
        }
    }
    p2[n]=l;
}

void csc_diag(int n, const int *p, const int *i, const double *a, double *diag) {
    for (int j=0;j<n;++j) {
        const int *r=std::lower_bound(i+p[j],i+p[j+1],j);
        diag[j]=(r!=i+p[j+1] && *r==j) ? a[r-i] : 0.;
    }
}

// Fold univariate polyhedral rows into variable bounds and preserve their
// original row numbers for recovering multipliers.
int box_rows(int n, int m, const int *p, const int *i, const double *a, const double *b,
             const unsigned char *eq, double *lo, double *hi, int *li, int *ui, double *lc,
             double *uc, int *keep) {
    std::vector<int> column(m,-1), pos(m,-1);
    for (int j=0;j<n;++j) {
        for (int k=p[j];k<p[j+1];++k) {
            int r=i[k];
            if (column[r]==-1) { column[r]=j; pos[r]=k; }
            else column[r]=-2;
        }
    }
    const double infty=std::numeric_limits<double>::infinity();
    std::fill(lo,lo+n,-infty); std::fill(hi,hi+n,infty);
    std::fill(li,li+n,-1); std::fill(ui,ui+n,-1);
    std::fill(lc,lc+n,0.); std::fill(uc,uc+n,0.);
    int sz=0;
    for (int r=0;r<m;++r) {
        const int j=column[r];
        if (j==-2 || (j==-1 && (eq[r] ? b[r]!=0. : b[r]<0.))) {
            keep[sz++]=r;
        } else if (j>=0) {
            const double v=a[pos[r]], c=b[r]/v;
            if (!std::isfinite(c) || std::abs(c)>1e80) {
                keep[sz++]=r;
            } else {
                if ((v>0 || eq[r]) && (c<hi[j] || (c==hi[j] && std::abs(v)>std::abs(uc[j])))) {
                    hi[j]=c; ui[j]=r; uc[j]=v;
                }
                if ((v<0 || eq[r]) && (c>lo[j] || (c==lo[j] && std::abs(v)>std::abs(lc[j])))) {
                    lo[j]=c; li[j]=r; lc[j]=v;
                }
            }
        }
    }
    return sz;
}

void filter_csc(int n, int m, int nkeep, const int *keep, const int *ap, const int *ai, const double *av,
                int *bp, int *bi, double *bv) {
    std::vector<int> map(m,-1);
    for (int j=0;j<nkeep;++j) map[keep[j]]=j;
    int l=0;
    for (int j=0;j<n;++j) {
        bp[j]=l;
        for (int k=ap[j];k<ap[j+1];++k) {
            const int w=map[ai[k]];
            if (w>=0) { bi[l]=w; bv[l++]=av[k]; }
        }
    }
    bp[n]=l;
}
} // extern "C"
