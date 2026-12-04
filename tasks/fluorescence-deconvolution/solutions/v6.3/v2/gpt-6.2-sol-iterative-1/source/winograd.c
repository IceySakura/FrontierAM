#include <stdint.h>
#include <string.h>
#include <stdlib.h>

typedef void (*gemm_fn)(const char *, const char *, const int *, const int *,
                        const int *, const float *, const float *, const int *,
                        const float *, const int *, const float *, float *, const int *);

static void transf4(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                    const float *p0,const float *p1,const float *p2,const float *p3,int c)
{
    for (int i=0;i<c;i++) {
        q0[i]=p0[i]-p2[i];
        q1[i]=p1[i]+p2[i];
        q2[i]=p2[i]-p1[i];
        q3[i]=p1[i]-p3[i];
    }
}

static void inv4(float *restrict q0, float *restrict q1,
                 const float *p0,const float *p1,const float *p2,const float *p3,int c)
{
    for (int i=0;i<c;i++) {
        q0[i]=(p0[i]+p1[i])+p2[i];
        q1[i]=(p1[i]-p2[i])-p3[i];
    }
}

static void final2(float *restrict q0, float *restrict q1,
                   const float *p0,const float *p1,const float *p2,const float *p3,
                   const float *bias,int c,int act)
{
    for (int i=0;i<c;i++) {
        float z=(p0[i]+p1[i])+p2[i]+bias[i];
        float x=(p1[i]-p2[i])-p3[i]+bias[i];
        q0[i]=act && z<0.f ? z*.10f : z;
        q1[i]=act && x<0.f ? x*.10f : x;
    }
}

int wino3d(gemm_fn gemm, const float *a, const float *wt, const float *bias,
            float *out,int d,int h,int nx,int c,int o,int act)
{
    if ((d%2)||(h%2)||(nx%2)) return -1;
    const int X=nx/2,Y=h/2,Z=d/2, Q=X*Y*Z;
    const int rows=(nx+2)*c,plane=(h+2)*rows;
    const int B=160;
    const int stride=B*c, os=B*o;
    const float one=1.f, zero=0.f;
    size_t n0=(d+2)*plane,n1=64*stride,n2=64*os;
    float *padded=calloc(n0+n1+n2,sizeof(float));
    if (!padded) return -1;
    float *v=padded+n0,*r=v+n1;
    float x1[64*c],x2[64*c],x3[32*o],x4[16*o];
    for (int z=0;z<d;z++)
        for (int y=0;y<h;y++)
            memcpy(padded+(z+1)*plane+(y+1)*rows+c,a+(z*h+y)*nx*c,sizeof(float)*nx*c);
    int tx=0,ty=0,tz=0;
    int ox=0,oy=0,oz=0;
    const int C4=4*c,C16=16*c,R4=4*stride,R16=16*stride;
    for (int base=0;base<Q;base+=B) {
        int nt=Q-base<B ? Q-base : B;
        for (int t=0;t<nt;t++) {
            const float *p=padded+2*(tz*plane+ty*rows+tx*c);
            for (int z=0;z<4;z++)
                for (int y=0;y<4;y++) {
                    const float *u=p+z*plane+y*rows;
                    float *v1=x1+z*C16+y*C4;
                    transf4(v1,v1+c,v1+2*c,v1+3*c,u,u+c,u+2*c,u+3*c,c);
                }
            for (int z=0;z<4;z++)
                for (int x=0;x<4;x++) {
                    float *b=x2+z*C16+x*c;
                    const float *u=x1+z*C16+x*c;
                    transf4(b,b+C4,b+2*C4,b+3*C4,u,u+C4,u+2*C4,u+3*C4,c);
                }
            for (int t2=0;t2<16;t2++) {
                const float *u=x2+t2*c;
                float *b=v+t2*stride+t*c;
                transf4(b,b+R16,b+2*R16,b+3*R16,u,u+C16,u+2*C16,u+3*C16,c);
            }
            if (++tx==X) { tx=0; if (++ty==Y) {ty=0;tz++;} }
        }
        for (int i=0;i<64;i++)
            gemm("T","N",&o,&nt,&c,&one,wt+i*o*c,&c,v+i*stride,&c,&zero,r+i*os,&o);
        for (int t=0;t<nt;t++) {
            for (int d2=0;d2<16;d2++) {
                const float *u=r+d2*os+t*o;
                float *b=x3+d2*o;
                inv4(b,b+16*o,u,u+16*os,u+32*os,u+48*os,o);
            }
            for (int z=0;z<2;z++)
                for (int x=0;x<4;x++) {
                    const float *u=x3+(z*16+x)*o;
                    float *b=x4+(z*8+x)*o;
                    inv4(b,b+4*o,u,u+4*o,u+8*o,u+12*o,o);
                }
            float *dst=out+2*((oz*h+oy)*nx+ox)*o;
            for (int z=0;z<2;z++)
                for (int y=0;y<2;y++) {
                    float *b=dst+(z*h+y)*nx*o;
                    const float *u=x4+(z*8+y*4)*o;
                    final2(b,b+o,u,u+o,u+2*o,u+3*o,bias,o,act);
                }
            if (++ox==X) { ox=0; if (++oy==Y) {oy=0;oz++;} }
        }
    }
    free(padded);
    return 0;
}
