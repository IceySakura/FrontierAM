/* Direct 3-D cross-correlation on r4's float32 activations. Each register
 * holds a vector of output channels. The input is zero-padded CDHW and the
 * prepacked weights are contiguous [C*27, M], in r4's reduction order. */
#if defined(__AVX512F__)
#define LANES 16
#elif defined(__AVX2__)
#define LANES 8
#else
#define LANES 4
#endif
typedef float vec __attribute__((vector_size(LANES * 4), aligned(4), may_alias));

/* P adjacent voxels and Q vectors of output channels per register tile.
 * Inline with constant P, Q so the compiler can fully unroll the two loops. */
static inline __attribute__((always_inline)) void
kernel(const float *restrict x, const float *restrict weights,
       const float *restrict bias, float *restrict out,
       int c, int d, int h, int w, int m, int P, int Q)
{
    const int row = w + 2, plane = row * (h + 2), volume = plane * (d + 2);
    int offsets[27 * c];
    for (int k = 0; k < 27 * c; ++k)
        offsets[k] = (k / 27) * volume + (k / 9 % 3) * plane + (k / 3 % 3) * row + k % 3;

    for (int z = 0; z < d; ++z)
    for (int y = 0; y < h; ++y)
    for (int i = 0; i < w; i += P) {
        const float *base = x + z * plane + y * row + i;
        for (int o = 0; o < m; o += Q * LANES) {
            vec acc[24] = {0};
            for (int k = 0; k < 27 * c; ++k) {
                const float *pixels = base + offsets[k];
                const vec *v = (const vec *)(weights + k * m + o);
                #pragma GCC unroll 16
                for (int p = 0; p < P; ++p)
                    for (int q = 0; q < Q; ++q)
                        acc[p * Q + q] += pixels[p] * v[q];
            }
            for (int p = 0; p < P; ++p)
                for (int q = 0; q < Q; ++q)
                    ((vec *)(out + p * m + o))[q] = acc[p * Q + q] + ((const vec *)(bias + o))[q];
        }
        out += P * m;
    }
}

void conv(const float *x, const float *weights, const float *bias, float *out,
          int c, int d, int h, int w, int m)
{
#if LANES == 16
    if (m == 16 && w % 16 == 0)
        return kernel(x, weights, bias, out, c, d, h, w, 16, 16, 1);
    if (m == 32 && w % 8 == 0)
        return kernel(x, weights, bias, out, c, d, h, w, 32, 8, 2);
    if (m == 48 && w % 8 == 0)
        return kernel(x, weights, bias, out, c, d, h, w, 48, 8, 3);
    if (m == 64 && w % 4 == 0)
        return kernel(x, weights, bias, out, c, d, h, w, 64, 4, 4);
#endif
    if (w % 4 == 0 && m % (2 * LANES) == 0)
        return kernel(x, weights, bias, out, c, d, h, w, m, 4, 2);
    kernel(x, weights, bias, out, c, d, h, w, m, 1, 1);
}
