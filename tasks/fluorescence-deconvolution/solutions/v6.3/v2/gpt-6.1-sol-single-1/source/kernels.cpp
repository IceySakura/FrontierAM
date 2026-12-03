#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <xmmintrin.h>

namespace {
// Wraparound occupies only discarded indices 32..35 for this cropped operator.
constexpr int N = 32, P = 36, V = N*N*N, PV = P*P*P, F = P*P*(P/2+1);

void laplace(const float* x, float* out) {
    for (int z=0; z<N; ++z) for (int y=0; y<N; ++y) for (int x0=0; x0<N; ++x0) {
        int i=(z*N+y)*N+x0;
        float c=x[i];
        out[i] = x[i+(z+1<N?N*N:0)] + x[i-(z>0?N*N:0)]
               + x[i+(y+1<N?N:0)] + x[i-(y>0?N:0)]
               + x[i+(x0+1<N?1:0)] + x[i-(x0>0?1:0)] - 6.f*c;
    }
}

struct Convolver {
    float* real;
    fftwf_complex* freq;
    fftwf_complex* h;
    fftwf_plan forward, backward;
    Convolver(const float* psf) {
        real = fftwf_alloc_real(PV);
        freq = fftwf_alloc_complex(F);
        h = fftwf_alloc_complex(F);
        forward = fftwf_plan_dft_r2c_3d(P,P,P,real,freq,FFTW_ESTIMATE);
        backward = fftwf_plan_dft_c2r_3d(P,P,P,freq,real,FFTW_ESTIMATE);
        std::fill(real, real+PV, 0.f);
        for (int z=0; z<9; ++z) for (int y=0; y<9; ++y) for (int x=0; x<9; ++x)
            real[(((z-4+P)%P)*P+(y-4+P)%P)*P+(x-4+P)%P] = psf[(z*9+y)*9+x];
        fftwf_execute(forward);
        std::memcpy(h, freq, F*sizeof(fftwf_complex));
    }
    ~Convolver() {
        fftwf_destroy_plan(forward);
        fftwf_destroy_plan(backward);
        fftwf_free(real); fftwf_free(freq); fftwf_free(h);
    }
    void apply(const float* x, float* out, bool adj=false) {
        std::fill(real, real+PV, 0.f);
        for (int z=0; z<N; ++z) for (int y=0; y<N; ++y)
            std::memcpy(real+(z*P+y)*P, x+(z*N+y)*N, N*sizeof(float));
        fftwf_execute(forward);
        float sign=adj?-1.f:1.f;
        for (int i=0; i<F; ++i) {
            float ar=freq[i][0], ai=freq[i][1], br=h[i][0], bi=sign*h[i][1];
            freq[i][0]=ar*br-ai*bi;
            freq[i][1]=ar*bi+ai*br;
        }
        fftwf_execute(backward);
        for (int z=0; z<N; ++z) for (int y=0; y<N; ++y) for (int x0=0; x0<N; ++x0)
            out[(z*N+y)*N+x0]=real[(z*P+y)*P+x0]/float(PV);
    }
};
}

extern "C" {
void load_wisdom(const char* path) {
    fftwf_import_wisdom_from_filename(path);
}

float highpass_std(const float* input) {
    std::vector<float> a(input,input+V), b(V);
    double w[9], norm=0.;
    for (int j=0; j<9; ++j) norm+=(w[j]=std::exp(-.5*(j-4)*(j-4)));
    for (auto& v:w) v/=norm;
    int strides[3]={N*N,N,1};
    for (int axis=0; axis<3; ++axis) {
        int stride=strides[axis];
        for (int i=0; i<V; ++i) {
            int coord=(i/stride)%N;
            double value=0.;
            for (int k=0; k<9; ++k) {
                int j=coord+k-4;
                if (j<0) j=-j-1;
                if (j>=N) j=2*N-j-1;
                value+=w[k]*a[i+(j-coord)*stride];
            }
            b[i]=float(value);
        }
        a.swap(b);
    }
    double sum=0.;
    for (int i=0; i<V; ++i) {
        double r=input[i]-a[i];
        sum+=r*r;
    }
    return std::sqrt(sum/V);
}

void preprocess(const float* y, const float* h, float sigma, float* output) {
    // Subnormal tails carry no useful intensity but can make FFTs much slower.
    _mm_setcsr(_mm_getcsr() | 0x8040);
    Convolver op(h);
    std::vector<float> yy(V), b(V), x(V), v(V), a(V), l(V), ll(V), next(V);
    std::memcpy(output, y, V*sizeof(float));
    for (int i=0; i<V; ++i) yy[i]=y[i]==0 ? -.798f*sigma:y[i];
    op.apply(yy.data(), b.data(), true);
    int channel=1;
    for (float reg: {.006f,.06f}) {
        for (int i=0; i<V; ++i) v[i]=x[i]=std::max(yy[i],0.f);
        float t=1.f;
        float lip=1.f+144.f*reg;
        int count=reg<.01f?60:80;
        // Projected accelerated gradients with a squared Neumann Laplacian prior.
        for (int it=1; it<=count; ++it) {
            op.apply(v.data(), a.data());
            op.apply(a.data(), next.data(), true);
            laplace(v.data(), l.data());
            laplace(l.data(), ll.data());
            float tn=(1.f+std::sqrt(1.f+4.f*t*t))*.5f;
            float mom=(t-1.f)/tn;
            for (int i=0; i<V; ++i) {
                float val=std::max(v[i]-(next[i]-b[i]+reg*ll[i])/lip,0.f);
                v[i]=val+mom*(val-x[i]);
                x[i]=val;
            }
            t=tn;
            if ((reg<.01f && (it==16 || it==60)) || (reg>.01f && it==80))
                std::memcpy(output+(channel++)*V, x.data(), V*sizeof(float));
        }
    }
}

void im2col(const float* input, float* output, int channels, int n, int stride) {
    int m=(n+stride-1)/stride, mv=m*m*m;
    for (int c=0; c<channels; ++c)
    for (int kz=0; kz<3; ++kz) for (int ky=0; ky<3; ++ky) for (int kx=0; kx<3; ++kx) {
        int row=((c*3+kz)*3+ky)*3+kx;
        float* dest=output+row*mv;
        for (int z=0; z<m; ++z) for (int y=0; y<m; ++y) {
            int iz=z*stride+kz-1, iy=y*stride+ky-1;
            float* d=dest+(z*m+y)*m;
            if (iz<0 || iz>=n || iy<0 || iy>=n) {
                std::fill(d,d+m,0.f);
            } else if (stride==1) {
                int left=kx==0?1:0, right=kx==2?1:0;
                if (left) d[0]=0.f;
                if (right) d[m-1]=0.f;
                std::memcpy(d+left,input+((c*n+iz)*n+iy)*n+kx-1+left,(m-left-right)*sizeof(float));
            } else {
                const float* s=input+((c*n+iz)*n+iy)*n;
                for (int x=0; x<m; ++x) {
                    int ix=x*stride+kx-1;
                    d[x]=ix>=0&&ix<n?s[ix]:0.f;
                }
            }
        }
    }
}
}
