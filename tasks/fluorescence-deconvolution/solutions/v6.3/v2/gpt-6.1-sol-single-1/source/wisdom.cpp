#include <fftw3.h>
int main(int argc, char** argv) {
    if (argc!=2) return 1;
    constexpr int n=36, v=n*n*n, f=n*n*(n/2+1);
    float* x=fftwf_alloc_real(v);
    fftwf_complex* y=fftwf_alloc_complex(f);
    auto a=fftwf_plan_dft_r2c_3d(n,n,n,x,y,FFTW_MEASURE);
    auto b=fftwf_plan_dft_c2r_3d(n,n,n,y,x,FFTW_MEASURE);
    fftwf_export_wisdom_to_filename(argv[1]);
    fftwf_destroy_plan(a); fftwf_destroy_plan(b);
    fftwf_free(x); fftwf_free(y);
    return 0;
}
