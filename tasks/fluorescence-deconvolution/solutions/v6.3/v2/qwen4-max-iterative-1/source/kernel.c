#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

static void conv3d(const float *restrict in, const float *restrict w,
                   const float *restrict b, float *restrict out,
                   int Cin, int Cout, int Z, int Y, int X, int relu, int dil) {
    int V = Z*Y*X;
    for (int co=0; co<Cout; ++co) {
        float *o = out + (size_t)co*V;
        float bias = b[co];
        for (int i=0;i<V;++i) o[i]=bias;
        for (int ci=0; ci<Cin; ++ci) {
            const float *ip = in + (size_t)ci*V;
            const float *wp = w + ((size_t)co*Cin+ci)*27;
            for (int dz=0; dz<3; ++dz) {
                int z0 = dz==0?dil:0;
                int z1 = dz==2?Z-dil:Z;
                for (int dy=0; dy<3; ++dy) {
                    int y0 = dy==0?dil:0;
                    int y1 = dy==2?Y-dil:Y;
                    for (int dx=0; dx<3; ++dx) {
                        int x0 = dx==0?dil:0;
                        int x1 = dx==2?X-dil:X;
                        float wv = wp[(dz*3+dy)*3+dx];
                        if (wv==0.f) continue;
                        int iz = (dz-1)*dil, iy=(dy-1)*dil, ix=(dx-1)*dil;
                        for (int z=z0; z<z1; ++z) {
                            for (int y=y0; y<y1; ++y) {
                                const float *src = ip + (size_t)(z+iz)*Y*X + (size_t)(y+iy)*X + (x0+ix);
                                float *dst = o + (size_t)z*Y*X + (size_t)y*X + x0;
                                int len=x1-x0;
                                int xv=0;
#ifdef __AVX2__
                                __m256 wvec=_mm256_set1_ps(wv);
                                for (; xv+8<=len; xv+=8) {
                                    __m256 s=_mm256_loadu_ps(src+xv);
                                    __m256 d=_mm256_loadu_ps(dst+xv);
                                    d=_mm256_fmadd_ps(wvec,s,d);
                                    _mm256_storeu_ps(dst+xv,d);
                                }
#endif
                                for (; xv<len; ++xv) {
                                    dst[xv] += wv * src[xv];
                                }
                            }
                        }
                    }
                }
            }
        }
        if (relu) for (int i=0;i<V;++i) if (o[i]<0) o[i]=0;
    }
}

void cnn_forward(const float *in, const float *w1, const float *b1,
                 const float *w2, const float *b2, const float *w3, const float *b3,
                 float *out, int Cin, int Ch, int Z, int Y, int X) {
    int V=Z*Y*X;
    float *t1=(float*)malloc((size_t)Ch*V*sizeof(float));
    float *t2=(float*)malloc((size_t)Ch*V*sizeof(float));
    conv3d(in,w1,b1,t1,Cin,Ch,Z,Y,X,1,1);
    conv3d(t1,w2,b2,t2,Ch,Ch,Z,Y,X,1,1);
    conv3d(t2,w3,b3,out,Ch,1,Z,Y,X,0,1);
    free(t1); free(t2);
}

void cnn_forward_dil(const float *in, const float *w1, const float *b1,
                     const float *w2, const float *b2, const float *w3, const float *b3,
                     float *out, int Cin, int Ch, int Z, int Y, int X) {
    int V=Z*Y*X;
    float *t1=(float*)malloc((size_t)Ch*V*sizeof(float));
    float *t2=(float*)malloc((size_t)Ch*V*sizeof(float));
    conv3d(in,w1,b1,t1,Cin,Ch,Z,Y,X,1,1);
    conv3d(t1,w2,b2,t2,Ch,Ch,Z,Y,X,1,2);
    conv3d(t2,w3,b3,out,Ch,1,Z,Y,X,0,1);
    free(t1); free(t2);
}
