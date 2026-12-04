#include <stdint.h>
#include <string.h>
#include <stdlib.h>

typedef void (*gemm_fn)(const char *, const char *, const int *, const int *,
                        const int *, const float *, const float *, const int *,
                        const float *, const int *, const float *, float *,
                        const int *);

static inline void activate(float *x, const float *bias, int n, int c, int act)
{
    for (int i=0; i<n; i++) {
        for (int j=0; j<c; j++) {
            float u = x[j]+bias[j];
            x[j] = act && u<0.0f ? u*.10f : u;
        }
        x += c;
    }
}

void conv3d(gemm_fn gemm, const float *a, const float *w, const float *bias,
            float *out, float *pad, float *cols, int d, int h, int nx, int ic,
            int oc, int stride, int ks, int act)
{
    const int nw=(nx+stride-1)/stride, nh=(h+stride-1)/stride;
    const int nd=(d+stride-1)/stride, nn=nw*nh*nd;
    const int nk=ks*ks*ks*ic;
    const float alpha=1.0f, beta=0.0f;
    if (ks==1 && stride==1) {
        gemm("T","N",&oc,&nn,&ic,&alpha,w,&ic,a,&ic,&beta,out,&oc);
        activate(out,bias,nn,oc,act);
        return;
    }
    const int nhp=h+2, ra=(nx+2)*ic, plane=nhp*ra;
    memset(pad,0,(d+2)*plane*sizeof(float));
    for (int z=0; z<d; z++)
        for (int y=0; y<h; y++)
            memcpy(pad+(z+1)*plane+(y+1)*ra+ic,a+(z*h+y)*nx*ic,nx*ic*sizeof(float));

    /* Small tiles keep most of the gathered patches in cache while gemm uses them. */
    const int tile=448;
    int z=0,y=0,x=0;
    for (int begin=0; begin<nn; begin+=tile) {
        const int mb=nn-begin<tile ? nn-begin : tile;
        float *dest=cols;
        if (ks==3)
            for (int row=0; row<mb; row++) {
                const float *p=pad+z*plane+y*ra+x*ic;
                for (int pz=0; pz<3; pz++)
                    for (int py=0; py<3; py++) {
                        memcpy(dest,p+pz*plane+py*ra,3*ic*sizeof(float));
                        dest += 3*ic;
                    }
                x+=stride;
                if (x>=nx) {
                    x=0;
                    y+=stride;
                    if (y>=h) {
                        y=0;
                        z+=stride;
                    }
                }
            }
        else
            for (int row=0; row<mb; row++) {
                memcpy(dest, a+((z*h+y)*nx+x)*ic,ic*sizeof(float));
                dest += ic;
                x+=stride;
                if (x>=nx) {
                    x=0;
                    y+=stride;
                    if (y>=h) {
                        y=0;
                        z+=stride;
                    }
                }
            }
        gemm("T","N",&oc,&mb,&nk,&alpha,w,&nk,cols,&nk,&beta,out+begin*oc,&oc);
        activate(out+begin*oc,bias,mb,oc,act);
    }
}

void up_add(const float *low, const float *skip, float *out, int d, int h, int w, int c)
{
    const int a=(h/2)*(w/2), b=(w/2);
    for (int k=0;k<d;k++)
        for (int i=0;i<h;i++)
            for (int j=0;j<w;j++) {
                const float *x=low+((k/2)*a+(i/2)*b+j/2)*c;
                for (int l=0;l<c;l++)
                    out[l]=skip[l]+x[l];
                out+=c;
                skip+=c;
            }
}
