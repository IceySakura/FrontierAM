#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <vector>

namespace {
constexpr int S = 32, P = 40, N = S*S*S, M = P*P*P, F = P*P*(P/2+1);
double monotonic_time();

struct Operator {
    float* real;
    fftwf_complex* freq;
    fftwf_plan forward, inverse;
    std::vector<float> hr, hi;
    Operator(const float* k) : hr(F), hi(F) {
        real = fftwf_alloc_real(M);
        freq = fftwf_alloc_complex(F);
        forward = fftwf_plan_dft_r2c_3d(P, P, P, real, freq, FFTW_MEASURE | FFTW_WISDOM_ONLY);
        inverse = fftwf_plan_dft_c2r_3d(P, P, P, freq, real, FFTW_MEASURE | FFTW_WISDOM_ONLY);
        if (!forward) forward = fftwf_plan_dft_r2c_3d(P, P, P, real, freq, FFTW_ESTIMATE);
        if (!inverse) inverse = fftwf_plan_dft_c2r_3d(P, P, P, freq, real, FFTW_ESTIMATE);
        std::fill(real, real+M, 0.f);
        for (int z=0; z<9; ++z) for (int y=0; y<9; ++y) for (int x=0; x<9; ++x)
            real[((z-4+P)%P*P+(y-4+P)%P)*P+(x-4+P)%P] = k[(z*9+y)*9+x];
        fftwf_execute(forward);
        for (int i=0; i<F; ++i) { hr[i] = freq[i][0]; hi[i] = freq[i][1]; }
    }
    ~Operator() {
        fftwf_destroy_plan(forward);
        fftwf_destroy_plan(inverse);
        fftwf_free(real);
        fftwf_free(freq);
    }
    void apply(const float* input, float* output, bool adjoint=false) {
        std::fill(real, real+M, 0.f);
        for (int z=0; z<S; ++z) for (int y=0; y<S; ++y)
            std::memcpy(real+(z*P+y)*P, input+(z*S+y)*S, S*sizeof(float));
        fftwf_execute(forward);
        for (int i=0; i<F; ++i) {
            float a=freq[i][0], b=freq[i][1], c=hr[i], d=adjoint ? -hi[i] : hi[i];
            freq[i][0] = a*c-b*d;
            freq[i][1] = a*d+b*c;
        }
        fftwf_execute(inverse);
        for (int z=0; z<S; ++z) for (int y=0; y<S; ++y) for (int x=0; x<S; ++x)
            output[(z*S+y)*S+x] = real[(z*P+y)*P+x]*(1.f/M);
    }
    // This circulant inverse preconditions CG; the data operator remains cropped.
    void precondition(const float* input, float* output, float rho) {
        std::fill(real, real+M, 0.f);
        for (int z=0; z<S; ++z) for (int y=0; y<S; ++y)
            std::memcpy(real+(z*P+y)*P, input+(z*S+y)*S, S*sizeof(float));
        fftwf_execute(forward);
        for (int i=0; i<F; ++i) {
            float d=hr[i]*hr[i]+hi[i]*hi[i]+rho;
            freq[i][0]/=d;
            freq[i][1]/=d;
        }
        fftwf_execute(inverse);
        for (int z=0; z<S; ++z) for (int y=0; y<S; ++y) for (int x=0; x<S; ++x)
            output[(z*S+y)*S+x]=real[(z*P+y)*P+x]*(1.f/M);
    }
};

void laplace(const float* x, float* out) {
    for (int z=0; z<S; ++z) for (int y=0; y<S; ++y) for (int a=0; a<S; ++a) {
        int i=(z*S+y)*S+a;
        out[i] = x[i+(z>0 ? -S*S : 0)] + x[i+(z<S-1 ? S*S : 0)]
               + x[i+(y>0 ? -S : 0)] + x[i+(y<S-1 ? S : 0)]
               + x[i+(a>0 ? -1 : 0)] + x[i+(a<S-1 ? 1 : 0)] - 6*x[i];
    }
}

using Sgemm = void (*)(int, int, int, int64_t, int64_t, int64_t, float,
                      const float*, int64_t, const float*, int64_t, float, float*, int64_t);
Sgemm sgemm = nullptr;

void convolution(const float* in, float* out, const float* weights, const float* bias,
                 int ci, int co, int s, int kernel, bool relu, bool replicate=false) {
    const int n=s*s*s;
    const int rows=ci*kernel*kernel*kernel;
    const int block=512, radius=kernel/2;
    std::vector<float> col(rows*block);
    for (int start=0; start<n; start+=block) {
        int count=std::min(block, n-start), r=0;
        for (int c=0; c<ci; ++c)
            for (int kz=0; kz<kernel; ++kz)
                for (int ky=0; ky<kernel; ++ky)
                    for (int kx=0; kx<kernel; ++kx, ++r) {
                        float* dest=col.data()+r*count;
                        int pos=0;
                        while (pos<count) {
                            int i=start+pos, z=i/(s*s), y=(i/s)%s, x=i%s;
                            int length=std::min(s-x, count-pos);
                            int zz=z+kz-radius, yy=y+ky-radius, xx=x+kx-radius;
                            if (replicate) {
                                zz=std::max(0, std::min(s-1, zz));
                                yy=std::max(0, std::min(s-1, yy));
                            }
                            if (zz<0 || zz>=s || yy<0 || yy>=s) {
                                std::fill(dest+pos, dest+pos+length, 0.f);
                            } else {
                                int lo=std::max(0, -xx), hi=std::min(length, s-xx);
                                if (lo>0) std::fill(dest+pos, dest+pos+lo,
                                                   replicate ? in[((c*s+zz)*s+yy)*s] : 0.f);
                                if (hi>lo) std::memcpy(dest+pos+lo, in+((c*s+zz)*s+yy)*s+xx+lo,
                                                      (hi-lo)*sizeof(float));
                                if (hi<length) std::fill(dest+pos+hi, dest+pos+length,
                                                        replicate ? in[((c*s+zz)*s+yy)*s+s-1] : 0.f);
                            }
                            pos += length;
                        }
                    }
        sgemm(101, 111, 111, co, count, rows, 1.f, weights, rows, col.data(), count,
              0.f, out+start, n);
    }
    for (int c=0; c<co; ++c) {
        float b=bias[c];
        float* row=out+c*n;
        if (relu) {
            for (int i=0; i<n; ++i) row[i]=std::max(row[i]+b, 0.f);
        } else {
            for (int i=0; i<n; ++i) row[i]+=b;
        }
    }
}
}

extern "C" int prepare_wisdom(const char* path, int create) {
    if (!create) return fftwf_import_wisdom_from_filename(path);
    float* real=fftwf_alloc_real(M);
    fftwf_complex* freq=fftwf_alloc_complex(F);
    auto forward=fftwf_plan_dft_r2c_3d(P, P, P, real, freq, FFTW_PATIENT);
    auto inverse=fftwf_plan_dft_c2r_3d(P, P, P, freq, real, FFTW_PATIENT);
    int ok=fftwf_export_wisdom_to_filename(path);
    fftwf_destroy_plan(forward);
    fftwf_destroy_plan(inverse);
    fftwf_free(real);
    fftwf_free(freq);
    return ok;
}

static int reconstruct_features(const float* target, const float* psf, const float* lambdas,
                                int count, int iterations, float* output, double deadline) {
    Operator op(psf);
    std::vector<float> x(N), z(N), xn(N), lap(N), reg(N), pred(N), g(N);
    for (int f=0; f<count; ++f)
        for (int i=0; i<N; ++i) output[f*N+i]=std::max(target[i], 0.f);
    int complete=0;
    for (int order=0; order<count; ++order) {
        int f=(deadline>0 && count==5) ? (order==0 ? 2 : order<=2 ? order-1 : order) : order;
        float lambda=lambdas[f], step=1.f/(1.f+144.f*lambda), t=1.f;
        for (int i=0; i<N; ++i) x[i]=z[i]=std::max(target[i], 0.f);
        int it=0;
        for (; it<iterations; ++it) {
            if (deadline>0 && (it&3)==0 && monotonic_time()>deadline) break;
            op.apply(z.data(), pred.data());
            for (int i=0; i<N; ++i) pred[i]-=target[i];
            op.apply(pred.data(), g.data(), true);
            laplace(z.data(), lap.data());
            laplace(lap.data(), reg.data());
            float tn=(1.f+std::sqrt(1.f+4.f*t*t))*.5f, beta=(t-1.f)/tn;
            for (int i=0; i<N; ++i) {
                xn[i]=std::max(z[i]-step*(g[i]+lambda*reg[i]), 0.f);
                z[i]=xn[i]+beta*(xn[i]-x[i]);
                x[i]=xn[i];
            }
            t=tn;
        }
        std::memcpy(output+f*N, x.data(), N*sizeof(float));
        if (it<iterations) break;
        ++complete;
    }
    return complete;
}

extern "C" void recon_features(const float* target, const float* psf, const float* lambdas,
                                int count, int iterations, float* output) {
    reconstruct_features(target, psf, lambdas, count, iterations, output, 0.);
}

extern "C" int recon_features_timed(const float* target, const float* psf, const float* lambdas,
                                    int count, int iterations, float* output, double deadline) {
    return reconstruct_features(target, psf, lambdas, count, iterations, output, deadline);
}

extern "C" void set_blas(void* function) { sgemm=reinterpret_cast<Sgemm>(function); }

extern "C" void chain_infer(const float* input, float* output, const float* weights,
                            const float* biases, const int* channels, const int* kernels,
                            int layers, int side) {
    int maxch=*std::max_element(channels, channels+layers+1), n=side*side*side;
    std::vector<float> a(maxch*n), b(maxch*n);
    std::memcpy(a.data(), input, channels[0]*n*sizeof(float));
    const float* w=weights;
    const float* bias=biases;
    for (int i=0; i<layers; ++i) {
        convolution(a.data(), b.data(), w, bias, channels[i], channels[i+1], side, kernels[i],
                    i<layers-1);
        w+=channels[i]*channels[i+1]*kernels[i]*kernels[i]*kernels[i];
        bias+=channels[i+1];
        a.swap(b);
    }
    std::memcpy(output, a.data(), channels[layers]*n*sizeof(float));
}

extern "C" void unet_infer(const float* input, float* output, const float* weights,
                           const float* biases, int width, int deep) {
    int n=N, half=S/2, nh=half*half*half;
    std::vector<float> a(width*n), skip(width*n), pooled(width*nh);
    std::vector<float> d0(deep*nh), d1(deep*nh), combined((width+deep)*n), b(width*n);
    const float* w=weights;
    const float* bias=biases;
    auto conv = [&](const float* x, float* y, int ci, int co, int side, int kernel, bool relu) {
        convolution(x, y, w, bias, ci, co, side, kernel, relu);
        w+=ci*co*kernel*kernel*kernel;
        bias+=co;
    };
    conv(input, a.data(), 11, width, S, 3, true);
    conv(a.data(), skip.data(), width, width, S, 3, true);
    for (int c=0; c<width; ++c)
        for (int z=0; z<half; ++z) for (int y=0; y<half; ++y) for (int x=0; x<half; ++x) {
            float sum=0;
            for (int dz=0; dz<2; ++dz) for (int dy=0; dy<2; ++dy) for (int dx=0; dx<2; ++dx)
                sum+=skip[((c*S+2*z+dz)*S+2*y+dy)*S+2*x+dx];
            pooled[((c*half+z)*half+y)*half+x]=sum*.125f;
        }
    conv(pooled.data(), d0.data(), width, deep, half, 3, true);
    conv(d0.data(), d1.data(), deep, deep, half, 3, true);
    std::memcpy(combined.data(), skip.data(), width*n*sizeof(float));
    for (int c=0; c<deep; ++c)
        for (int z=0; z<S; ++z) for (int y=0; y<S; ++y) for (int x=0; x<S; ++x)
            combined[((c+width)*S+z)*S*S+y*S+x]=d1[((c*half+z/2)*half+y/2)*half+x/2];
    conv(combined.data(), a.data(), width+deep, width, S, 3, true);
    conv(a.data(), b.data(), width, width, S, 3, true);
    conv(b.data(), output, width, 1, S, 1, false);
    for (int i=0; i<N; ++i) output[i]=std::max(output[i]+input[2*N+i], 0.f);
}

extern "C" void psf_norm(const float* psf, float* output) {
    Operator op(psf);
    std::vector<float> ones(N, 1.f);
    op.apply(ones.data(), output);
}

extern "C" void prior_infer(const float* input, float* output, const float* weights,
                           const float* biases, const int* channels, int layers, int side, int base) {
    int maxch=*std::max_element(channels, channels+layers+1), n=side*side*side;
    std::vector<float> a(maxch*n), b(maxch*n);
    std::memcpy(a.data(), input, channels[0]*n*sizeof(float));
    const float* w=weights;
    const float* bias=biases;
    for (int i=0; i<layers; ++i) {
        int kernel=(channels[0]==9 && i==layers-1) ? 1 : 3;
        convolution(a.data(), b.data(), w, bias, channels[i], channels[i+1], side, kernel,
                    i<layers-1, true);
        w+=channels[i]*channels[i+1]*kernel*kernel*kernel;
        bias+=channels[i+1];
        a.swap(b);
    }
    for (int i=0; i<n; ++i) output[i]=std::max(a[i]+input[base*n+i], 0.f);
}

extern "C" void denoise_infer(const float* input, float* output, const float* weights,
                             const float* biases, const int* channels, int layers, int side) {
    prior_infer(input, output, weights, biases, channels, layers, side, 0);
}

namespace {
double monotonic_time() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}
double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double sum=0;
    for (size_t i=0; i<a.size(); ++i) sum+=double(a[i])*b[i];
    return sum;
}
}

static int pnp_core(const float* target, const float* psf, const float* initial,
                    const float* weights, const float* biases, const int* channels, int layers,
                    float sigma_n, float regularization, float sigma_start, float sigma_end,
                    int stages, int cg_steps, float* output, double deadline,
                    int models, bool refinement, float alpha, float sigma, bool pcg=false) {
    Operator op(psf);
    std::vector<float> aty(N), z(initial, initial+N), x(N), r(N), p(N), ap(N), tmp(N), tmp2(N), u(N);
    std::vector<float> network_input(channels[0]*N);
    int model_weights=0, model_biases=0;
    for (int i=0; i<layers; ++i) {
        int volume=(refinement && i==layers-1) ? 1 : 27;
        model_weights+=channels[i]*channels[i+1]*volume;
        model_biases+=channels[i+1];
    }
    float widths[3]={0, 0, 0};
    if (refinement) {
        for (int z=0; z<9; ++z) for (int y=0; y<9; ++y) for (int x=0; x<9; ++x) {
            float k=psf[(z*9+y)*9+x];
            widths[0]+=k*(z-4)*(z-4);
            widths[1]+=k*(y-4)*(y-4);
            widths[2]+=k*(x-4)*(x-4);
        }
        for (int j=0; j<3; ++j) widths[j]=std::sqrt(widths[j])/3.f;
    }
    op.apply(target, aty.data(), true);
    double stage_estimate=.08;
    int done=0;
    for (int stage=0; stage<stages; ++stage) {
        double start=monotonic_time();
        if (deadline>0 && start+stage_estimate*1.3+.015>deadline) break;
        float fraction=stages>1 ? float(stage)/(stages-1) : 1.f;
        float sigma_d=sigma_start*std::pow(sigma_end/sigma_start, fraction);
        float rho=std::max(1e-5f, regularization*sigma_n*sigma_n/(sigma_d*sigma_d));
        x=z;
        op.apply(x.data(), tmp.data());
        op.apply(tmp.data(), tmp2.data(), true);
        for (int i=0; i<N; ++i) r[i]=aty[i]-tmp2[i];
        if (pcg) op.precondition(r.data(), u.data(), rho); else u=r;
        p=u;
        double rs=dot(r, u), rs0=dot(r, r);
        bool abandon=false;
        for (int cg=0; cg<cg_steps && rs>1e-18; ++cg) {
            if (deadline>0 && monotonic_time()+.075>deadline) { abandon=true; break; }
            op.apply(p.data(), tmp.data());
            op.apply(tmp.data(), ap.data(), true);
            for (int i=0; i<N; ++i) ap[i]+=rho*p[i];
            double denominator=dot(p, ap);
            float alpha=float(rs/std::max(denominator, 1e-25));
            for (int i=0; i<N; ++i) {
                x[i]+=alpha*p[i];
                r[i]-=alpha*ap[i];
            }
            double rnorm=dot(r, r);
            if (rnorm<rs0*1e-7) break;
            if (pcg) op.precondition(r.data(), u.data(), rho); else u=r;
            double next=dot(r, u);
            float beta=float(next/std::max(rs, 1e-25));
            for (int i=0; i<N; ++i) p[i]=u[i]+beta*p[i];
            rs=next;
        }
        if (abandon) break;
        std::memcpy(network_input.data(), x.data(), N*sizeof(float));
        std::fill(network_input.begin()+N, network_input.begin()+2*N, sigma_d);
        if (refinement) {
            std::memcpy(network_input.data()+2*N, z.data(), N*sizeof(float));
            const float values[6]={sigma_n, alpha, sigma, widths[0], widths[1], widths[2]};
            for (int j=0; j<6; ++j)
                std::fill(network_input.begin()+(3+j)*N, network_input.begin()+(4+j)*N, values[j]);
        }
        int model=std::min(stage, models-1);
        prior_infer(network_input.data(), z.data(), weights+model*model_weights,
                    biases+model*model_biases, channels, layers, S, refinement ? 2 : 0);
        stage_estimate=std::max(stage_estimate*.75, monotonic_time()-start);
        ++done;
    }
    std::memcpy(output, z.data(), N*sizeof(float));
    return done;
}

extern "C" int pnp_infer(const float* target, const float* psf, const float* initial,
                         const float* weights, const float* biases, const int* channels, int layers,
                         float sigma_n, float regularization, float sigma_start, float sigma_end,
                         int stages, int cg_steps, float* output, double deadline) {
    return pnp_core(target, psf, initial, weights, biases, channels, layers, sigma_n, regularization,
                    sigma_start, sigma_end, stages, cg_steps, output, deadline, 1, false, 0.f, 0.f);
}

extern "C" int pnp_refine(const float* target, const float* psf, const float* initial,
                          const float* weights, const float* biases, const int* channels, int layers,
                          float alpha, float sigma, float regularization, float start, float end,
                          int stages, int cg_steps, float* output, double deadline) {
    double sum=0;
    for (int i=0; i<N; ++i) sum+=target[i];
    float sigma_n=std::sqrt(sigma*sigma+alpha*std::max(float(sum/N), .005f));
    return pnp_core(target, psf, initial, weights, biases, channels, layers, sigma_n, regularization,
                    std::max(start, 2*sigma_n), std::max(.006f, end*sigma_n),
                    stages, cg_steps, output, deadline, stages, true, alpha, sigma);
}

extern "C" int pnp_refine_pcg(const float* target, const float* psf, const float* initial,
                              const float* weights, const float* biases, const int* channels, int layers,
                              float alpha, float sigma, float regularization, float start, float end,
                              int stages, int cg_steps, float* output, double deadline) {
    double sum=0;
    for (int i=0; i<N; ++i) sum+=target[i];
    float sigma_n=std::sqrt(sigma*sigma+alpha*std::max(float(sum/N), .005f));
    return pnp_core(target, psf, initial, weights, biases, channels, layers, sigma_n, regularization,
                    std::max(start, 2*sigma_n), std::max(.006f, end*sigma_n),
                    stages, cg_steps, output, deadline, stages, true, alpha, sigma, true);
}
