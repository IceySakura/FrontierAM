/* Fast symmetric CSR matvec for FAMEXP2.
 *
 * L is real symmetric; only the strictly upper triangle (CSR, sorted by column)
 * and the diagonal are stored.  y = L*x = U*x + U^T*x + d*x.
 * y must be pre-zeroed by the caller.
 */
#include <stddef.h>

void symv1(const int *restrict indptr, const int *restrict indices,
           const double *restrict data, const double *restrict diag,
           const double *restrict x, double *restrict y, int n)
{
    for (int i = 0; i < n; i++) {
        const double xi = x[i];
        double s = diag[i] * xi;
        const int e = indptr[i + 1];
        for (int p = indptr[i]; p < e; p++) {
            const int j = indices[p];
            const double a = data[p];
            s += a * x[j];
            y[j] += a * xi;
        }
        y[i] += s;
    }
}

void symv2(const int *restrict indptr, const int *restrict indices,
           const double *restrict data, const double *restrict diag,
           const double *restrict x0, const double *restrict x1,
           double *restrict y0, double *restrict y1, int n)
{
    for (int i = 0; i < n; i++) {
        const double xi0 = x0[i], xi1 = x1[i];
        double s0 = diag[i] * xi0, s1 = diag[i] * xi1;
        const int e = indptr[i + 1];
        for (int p = indptr[i]; p < e; p++) {
            const int j = indices[p];
            const double a = data[p];
            s0 += a * x0[j];
            s1 += a * x1[j];
            y0[j] += a * xi0;
            y1[j] += a * xi1;
        }
        y0[i] += s0;
        y1[i] += s1;
    }
}

/* Full (both triangles stored) CSR matvec, used only for the symmetry audit. */
void fullmv(const int *restrict indptr, const int *restrict indices,
            const double *restrict data, const double *restrict x,
            double *restrict y, int n)
{
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        const int e = indptr[i + 1];
        for (int p = indptr[i]; p < e; p++)
            s += data[p] * x[indices[p]];
        y[i] = s;
    }
}
