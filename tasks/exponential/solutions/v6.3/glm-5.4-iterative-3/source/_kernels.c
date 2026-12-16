"""C source for performance-critical kernels: symmetric CSR matvec and
sparse triangular solves for the shift-invert path.

Build: compiled by build.sh into _famexp.cpython-*.so (see build.sh).
Only the strict upper triangle of the symmetric L is stored (plus diagonal);
a matvec costs nnz_upper + n fused multiply-adds instead of nnz_full.
*/
#include <stddef.h>
#include <string.h>

/* y = L*x where L = D + U + U^T, U strictly upper, CSR (sorted rows).
   y must be zero on entry. */
void symv_upper(const int *restrict indptr, const int *restrict indices,
                const double *restrict data, const double *restrict diag,
                const double *restrict x, double *restrict y, int n)
{
    memset(y, 0, (size_t)n * sizeof(double));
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

/* Two matvecs with the same matrix (block size 2), sharing the index stream. */
void symv_upper2(const int *restrict indptr, const int *restrict indices,
                 const double *restrict data, const double *restrict diag,
                 const double *restrict x0, const double *restrict x1,
                 double *restrict y0, double *restrict y1, int n)
{
    memset(y0, 0, (size_t)n * sizeof(double));
    memset(y1, 0, (size_t)n * sizeof(double));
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

/* Full CSR matvec (both triangles stored); used for the symmetry audit only. */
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

/* Forward solve L x = b with unit lower-triangular CSR L (SuperLU stores
   unit diagonal implicitly).  x may alias b. */
void unit_lower_solve(const int *restrict indptr, const int *restrict indices,
                      const double *restrict data, const double *restrict b,
                      double *restrict x, int n)
{
    for (int i = 0; i < n; i++) {
        double s = b[i];
        const int e = indptr[i + 1];
        for (int p = indptr[i]; p < e; p++)
            s -= data[p] * x[indices[p]];
        x[i] = s;
    }
}

/* Backward solve U x = b with upper-triangular CSR U (explicit diagonal). */
void upper_solve(const int *restrict indptr, const int *restrict indices,
                 const double *restrict data, const double *restrict b,
                 double *restrict x, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        const int e = indptr[i + 1];
        int p = e - 1;
        double d = 0.0;
        /* diagonal is the last entry of the row (sorted columns) */
        for (; p >= indptr[i]; p--) {
            const int j = indices[p];
            if (j == i) { d = data[p]; continue; }
            s -= data[p] * x[j];
        }
        x[i] = s / d;
    }
}
