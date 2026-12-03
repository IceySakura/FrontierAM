#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <vector>

template<int OUT>
static void convolution(const float* input, float* output, const float* weight,
                        const float* bias, int channels, int nz, int ny, int nx,
                        bool relu, std::vector<float>& pad) {
    const int n = nz*ny*nx;
    const int px=nx+2, py=ny+2, pz=nz+2;
    const int pn=px*py*pz;
    pad.resize(channels*pn);
    for (int c=0;c<channels;c++) {
        for (int z=0;z<pz;z++) {
            int iz=z==0?1:(z==pz-1?nz-2:z-1);
            for (int y=0;y<py;y++) {
                int iy=y==0?1:(y==py-1?ny-2:y-1);
                const float* src=input+c*n+(iz*ny+iy)*nx;
                float* dst=pad.data()+c*pn+(z*py+y)*px;
                dst[0]=src[1];
                std::copy(src,src+nx,dst+1);
                dst[px-1]=src[nx-2];
            }
        }
    }
    const __m256 zero=_mm256_setzero_ps();
    for (int z=0;z<nz;z++) {
        for (int y=0;y<ny;y++) {
            for (int x=0;x<nx;x+=8) {
                __m256 sums[OUT];
                for (int o=0;o<OUT;o++) sums[o]=_mm256_set1_ps(bias[o]);
                const float* wp=weight;
                for (int c=0;c<channels;c++) {
                    for (int dz=0;dz<3;dz++) {
                        for (int dy=0;dy<3;dy++) {
                            const float* src=pad.data()+c*pn+((z+dz)*py+y+dy)*px+x;
                            for (int dx=0;dx<3;dx++) {
                                const __m256 v=_mm256_loadu_ps(src+dx);
                                for (int o=0;o<OUT;o++) {
                                    sums[o]=_mm256_fmadd_ps(v,_mm256_set1_ps(wp[o]),sums[o]);
                                }
                                wp+=OUT;
                            }
                        }
                    }
                }
                for (int o=0;o<OUT;o++) {
                    if (relu) sums[o]=_mm256_max_ps(sums[o],zero);
                    _mm256_storeu_ps(output+o*n+(z*ny+y)*nx+x,sums[o]);
                }
            }
        }
    }
}

extern "C" void denoise(const float* input, float sigma, const float* weights,
                        const float* biases, int depth, float* output,
                        int nz, int ny, int nx) {
    const int n=nz*ny*nx;
    const float scale=sigma+.015f;
    std::vector<float> a(12*n), b(12*n), pad;
    for (int i=0;i<n;i++) {
        a[i]=input[i]/scale;
        a[n+i]=sigma/scale;
    }
    const float* wp=weights;
    const float* bp=biases;
    for (int layer=0;layer<depth;layer++) {
        int cin=layer==0?2:12;
        int cout=layer==depth-1?1:12;
        if (cout==12) {
            convolution<12>(a.data(),b.data(),wp,bp,cin,nz,ny,nx,true,pad);
        } else {
            convolution<1>(a.data(),b.data(),wp,bp,cin,nz,ny,nx,false,pad);
        }
        a.swap(b);
        wp+=cin*cout*27;
        bp+=cout;
    }
    for (int i=0;i<n;i++) output[i]=input[i]-scale*a[i];
}
