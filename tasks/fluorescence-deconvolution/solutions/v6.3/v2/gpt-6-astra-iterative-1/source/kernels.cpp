#include <algorithm>
#include <cmath>
#include <cstddef>

extern "C" void hessian_dual(float* __restrict__ p, const float* __restrict__ x, int nz, int ny, int nx,
                             float sigma, float regularization) {
    const int yz = ny*nx;
    const int n = nz*yz;
    const float root2 = 1.4142135623730951f;
    for (int z=0; z<nz; ++z) {
        for (int y=0; y<ny; ++y) {
            const int row = z*yz+y*nx;
            for (int a=0; a<nx; ++a) {
                const int i = row+a;
                const float center = x[i];
                float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
                if (z>0 && z+1<nz)
                    v0 = p[i]+sigma*(x[i-yz]+x[i+yz]-2*center);
                if (y>0 && y+1<ny)
                    v1 = p[n+i]+sigma*(x[i-nx]+x[i+nx]-2*center);
                if (a>0 && a+1<nx)
                    v2 = p[2*n+i]+sigma*(x[i-1]+x[i+1]-2*center);
                if (z+1<nz && y+1<ny)
                    v3 = p[3*n+i]+sigma*root2*(x[i+yz+nx]-x[i+yz]-x[i+nx]+center);
                if (z+1<nz && a+1<nx)
                    v4 = p[4*n+i]+sigma*root2*(x[i+yz+1]-x[i+yz]-x[i+1]+center);
                if (y+1<ny && a+1<nx)
                    v5 = p[5*n+i]+sigma*root2*(x[i+nx+1]-x[i+nx]-x[i+1]+center);
                const float norm = std::sqrt(v0*v0+v1*v1+v2*v2+v3*v3+v4*v4+v5*v5);
                const float scale = regularization/std::max(norm,regularization);
                p[i]=v0*scale; p[n+i]=v1*scale; p[2*n+i]=v2*scale;
                p[3*n+i]=v3*scale; p[4*n+i]=v4*scale; p[5*n+i]=v5*scale;
            }
        }
    }
}

extern "C" void hessian_primal(const float* __restrict__ p, float* __restrict__ x, float* __restrict__ xbar,
                               const float* __restrict__ data_gradient,
                               int nz, int ny, int nx, float tau) {
    const int yz=ny*nx;
    const int n=nz*yz;
    const float root2=1.4142135623730951f;
    for (int z=0; z<nz; ++z) {
        for (int y=0; y<ny; ++y) {
            const int row=z*yz+y*nx;
            for (int a=0; a<nx; ++a) {
                const int i=row+a;
                float g=data_gradient[i]-2*(p[i]+p[n+i]+p[2*n+i]);
                if (z>0) g+=p[i-yz];
                if (z+1<nz) g+=p[i+yz];
                if (y>0) g+=p[n+i-nx];
                if (y+1<ny) g+=p[n+i+nx];
                if (a>0) g+=p[2*n+i-1];
                if (a+1<nx) g+=p[2*n+i+1];
                float cross=p[3*n+i]+p[4*n+i]+p[5*n+i];
                if (z>0) cross-=p[3*n+i-yz]+p[4*n+i-yz];
                if (y>0) cross-=p[3*n+i-nx]+p[5*n+i-nx];
                if (a>0) cross-=p[4*n+i-1]+p[5*n+i-1];
                if (z>0 && y>0) cross+=p[3*n+i-yz-nx];
                if (z>0 && a>0) cross+=p[4*n+i-yz-1];
                if (y>0 && a>0) cross+=p[5*n+i-nx-1];
                g+=root2*cross;
                const float previous=x[i];
                const float next=std::max(previous-tau*g,0.0f);
                xbar[i]=2*next-previous;
                x[i]=next;
            }
        }
    }
}
