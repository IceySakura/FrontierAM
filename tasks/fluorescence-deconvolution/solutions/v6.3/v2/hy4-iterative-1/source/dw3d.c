/* Depthwise 3x3x3 correlation with zero padding, C=channel-major float32. */
#include <string.h>
#include <stddef.h>

void dw3d(const float *restrict a, const float *restrict k,
          float *restrict out, int C, int Z, int Y, int X) {
    const size_t plane = (size_t)Y * (size_t)X;
    const size_t vol = (size_t)Z * plane;
    memset(out, 0, (size_t)C * vol * sizeof(float));
    for (int c = 0; c < C; ++c) {
        const float *ac = a + (size_t)c * vol;
        float *oc = out + (size_t)c * vol;
        for (int dz = 0; dz < 3; ++dz) {
            int z0 = 1 - dz; if (z0 < 0) z0 = 0;
            int z1 = Z + 1 - dz; if (z1 > Z) z1 = Z;
            for (int dy = 0; dy < 3; ++dy) {
                int y0 = 1 - dy; if (y0 < 0) y0 = 0;
                int y1 = Y + 1 - dy; if (y1 > Y) y1 = Y;
                for (int dx = 0; dx < 3; ++dx) {
                    float w = k[((dz * 3 + dy) * 3 + dx) * C + c];
                    if (w == 0.0f) continue;
                    int x0 = 1 - dx; if (x0 < 0) x0 = 0;
                    int x1 = X + 1 - dx; if (x1 > X) x1 = X;
                    int oz = dz - 1, oy = dy - 1, ox = dx - 1;
                    for (int z = z0; z < z1; ++z) {
                        const float *ip = ac + ((size_t)(z + oz) * Y + (y0 + oy)) * X;
                        float *op = oc + ((size_t)z * Y + y0) * X;
                        for (int y = y0; y < y1; ++y) {
                            for (int x = x0; x < x1; ++x) op[x] += w * ip[x + ox];
                            ip += X; op += X;
                        }
                    }
                }
            }
        }
    }
}
