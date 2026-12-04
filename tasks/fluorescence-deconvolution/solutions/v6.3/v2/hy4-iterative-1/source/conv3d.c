/* Dense zero-padded 3D convolution/correlation for the fullcnn residual prior.
 *
 * Dependency-free C99 shared library.  It accepts channel-first float32 arrays
 * and performs the same cross-correlation as torch.nn.Conv3d:
 *
 *   out[o,z,y,x] = bias[o]
 *                + sum_{i,dz,dy,dx} W[o,i,dz,dy,dx] *
 *                  in[i,z*stride+dz*dilation-pad,
 *                     y*stride+dy*dilation-pad,
 *                     x*stride+dx*dilation-pad]
 *
 * with zero for out-of-range input samples.  A pointwise 1x1x1 convolution is
 * represented by ksize=1, pad=0, stride=1, dilation=1.  Stride-2 convolution
 * is used for the 16^3 scale of the multi-scale network; dilated 3x3x3
 * convolutions enlarge its receptive field.  Optional residual addition and
 * ReLU are applied after bias and convolution:
 *
 *   out = relu(out + res_scale * residual)
 *
 * The weight layout is contiguous (cout, cin, ksize^3), with the last axis in
 * PyTorch Conv3d order (dz major, then dy, then dx).  All arrays must be
 * C-contiguous float32.  The function returns 0 on success, 1 for invalid
 * arguments and 2 on allocation failure.
 *
 * Build:
 *   gcc -O3 -std=c11 -fPIC -shared -o conv3d.so conv3d.c -lm
 */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define RESTRICT __restrict__
#else
#define RESTRICT
#endif

int conv3d(const float *RESTRICT input,
           const float *RESTRICT weight,
           const float *RESTRICT bias,
           float *RESTRICT output,
           const float *RESTRICT residual,
           int cin, int cout,
           int nz, int ny, int nx,
           int oz, int oy, int ox,
           int ksize, int stride, int dilation, int pad,
           int relu, float res_scale)
{
    if (!input || !weight || !output || cin <= 0 || cout <= 0 ||
        nz <= 0 || ny <= 0 || nx <= 0 || oz <= 0 || oy <= 0 || ox <= 0 ||
        ksize <= 0 || (ksize & 1) == 0 || stride <= 0 || dilation <= 0 ||
        pad < 0) {
        return 1;
    }
    const int eff = dilation * (ksize - 1);
    if ((nz + 2 * pad - eff - 1) / stride + 1 != oz ||
        (ny + 2 * pad - eff - 1) / stride + 1 != oy ||
        (nx + 2 * pad - eff - 1) / stride + 1 != ox) {
        return 1;
    }
    const int kvol = ksize * ksize * ksize;
    const int sz = nz + 2 * pad;
    const int sy = ny + 2 * pad;
    const int sx = nx + 2 * pad;
    const size_t src_plane = (size_t)sy * (size_t)sx;
    const size_t src_volume = (size_t)sz * src_plane;
    const size_t in_plane = (size_t)ny * (size_t)nx;
    const size_t in_volume = (size_t)nz * in_plane;
    const size_t out_plane = (size_t)oy * (size_t)ox;
    const size_t out_volume = (size_t)oz * out_plane;

    float *padbuf = NULL;
    const float *src_base = input;
    if (pad != 0) {
        const size_t total = (size_t)cin * src_volume;
        padbuf = (float *)calloc(total, sizeof(float));
        if (!padbuf) return 2;
        for (int ic = 0; ic < cin; ++ic) {
            const float *RESTRICT s = input + (size_t)ic * in_volume;
            float *RESTRICT d = padbuf + (size_t)ic * src_volume;
            for (int z = 0; z < nz; ++z) {
                for (int y = 0; y < ny; ++y) {
                    memcpy(d + (size_t)(z + pad) * src_plane +
                               (size_t)(y + pad) * sx + pad,
                           s + (size_t)z * in_plane + (size_t)y * nx,
                           (size_t)nx * sizeof(float));
                }
            }
        }
        src_base = padbuf;
    }

    for (int oc = 0; oc < cout; ++oc) {
        const float b = bias ? bias[oc] : 0.0f;
        for (int z = 0; z < oz; ++z) {
            for (int y = 0; y < oy; ++y) {
                float *RESTRICT d = output + (size_t)oc * out_volume +
                                    (size_t)z * out_plane + (size_t)y * ox;
                for (int x = 0; x < ox; ++x) d[x] = b;

                for (int ic = 0; ic < cin; ++ic) {
                    const float *RESTRICT wk = weight +
                        ((size_t)oc * (size_t)cin + (size_t)ic) * (size_t)kvol;
                    const float *RESTRICT svol = src_base +
                        (size_t)ic * src_volume;
                    for (int k = 0; k < kvol; ++k) {
                        const float w = wk[k];
                        if (w == 0.0f) continue;
                        const int dz = k / (ksize * ksize);
                        const int dy = (k / ksize) % ksize;
                        const int dx = k % ksize;
                        const size_t row =
                            ((size_t)(z * stride + dz * dilation) * (size_t)sy +
                             (size_t)(y * stride + dy * dilation)) * (size_t)sx +
                            (size_t)(dx * dilation);
                        const float *RESTRICT s = svol + row;
                        if (stride == 1) {
#if defined(__GNUC__)
#pragma GCC ivdep
#endif
                            for (int x = 0; x < ox; ++x) d[x] += w * s[x];
                        } else {
                            for (int x = 0; x < ox; ++x) {
                                d[x] += w * s[(size_t)x * stride];
                            }
                        }
                    }
                }

                if (residual) {
                    const float *RESTRICT r = residual +
                        (size_t)oc * out_volume + (size_t)z * out_plane +
                        (size_t)y * ox;
                    for (int x = 0; x < ox; ++x) d[x] += res_scale * r[x];
                }
                if (relu) {
                    for (int x = 0; x < ox; ++x) {
                        if (d[x] < 0.0f) d[x] = 0.0f;
                    }
                }
            }
        }
    }
    free(padbuf);
    return 0;
}
