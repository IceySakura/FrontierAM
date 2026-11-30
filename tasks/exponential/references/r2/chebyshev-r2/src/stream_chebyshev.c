/*
 * Independent C99 Chebyshev action for
 *   y = exp(-t L)b0 + t phi_1(-t L)b1.
 *
 * Retuned parameter configuration (chebyshev-r2) over the panel/chebyshev
 * literature implementation (same algorithm: Gershgorin bound, Miller backward
 * Bessel recurrence, Chebyshev division recurrence for phi_1, matrix Clenshaw
 * recurrence with certified a-posteriori output-norm check).
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEFAULT_SAFETY_FACTOR 12.0L
#define DEFAULT_SEPARATE_DEGREE 1
#define DEFAULT_SKIP_PROBE 1
#define MAX_HEADER 4096
#define MAX_DEGREE 4096

static int n_rows;
static uint64_t *row_ptr;
static uint32_t *col_idx;
static double *a_val;
static double lambda_upper;

static long double safety_factor = DEFAULT_SAFETY_FACTOR;
static int separate_degree = DEFAULT_SEPARATE_DEGREE;
static int skip_probe = DEFAULT_SKIP_PROBE;

static void die(const char *s) {
    fprintf(stderr, "stream_chebyshev: %s\n", s);
    exit(2);
}

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static void read_exact(void *p, size_t bytes) {
    unsigned char *q = (unsigned char *)p;
    while (bytes) {
        ssize_t got = read(STDIN_FILENO, q, bytes);
        if (got <= 0) die("short input");
        q += (size_t)got;
        bytes -= (size_t)got;
    }
}

static void write_all(const void *p, size_t bytes) {
    const unsigned char *q = (const unsigned char *)p;
    while (bytes) {
        ssize_t put = write(STDOUT_FILENO, q, bytes);
        if (put <= 0) die("short output");
        q += (size_t)put;
        bytes -= (size_t)put;
    }
}

static double json_number(const char *json, const char *key) {
    char needle[32];
    snprintf(needle, sizeof needle, "\"%s\"", key);
    const char *p = strstr(json, needle);
    if (!p || !(p = strchr(p + strlen(needle), ':'))) die("missing JSON field");
    errno = 0;
    char *end;
    double value = strtod(p + 1, &end);
    if (end == p + 1 || errno) die("invalid JSON number");
    return value;
}

static int vector_is_zero(const double *x) {
    for (int i = 0; i < n_rows; ++i)
        if (x[i] != 0.0) return 0;
    return 1;
}

/* y=Lx. Accumulation order follows the supplied CSR. */
static void spmv_l(const double *restrict x, double *restrict y) {
    const uint64_t *restrict rp = row_ptr;
    const uint32_t *restrict ci = col_idx;
    const double *restrict av = a_val;
    for (int i = 0; i < n_rows; ++i) {
        double s = 0.0;
        for (uint64_t k = rp[i]; k < rp[i + 1]; ++k)
            s += av[k] * x[ci[k]];
        y[i] = s;
    }
}

/* y=(2L/lambda-I)x. */
static void spmv_scaled(const double *restrict x, double *restrict y) {
    const double alpha = 2.0 / lambda_upper;
    const uint64_t *restrict rp = row_ptr;
    const uint32_t *restrict ci = col_idx;
    const double *restrict av = a_val;
    for (int i = 0; i < n_rows; ++i) {
        double s = 0.0;
        for (uint64_t k = rp[i]; k < rp[i + 1]; ++k)
            s += av[k] * x[ci[k]];
        y[i] = alpha * s - x[i];
    }
}

static int make_coefficients(double t, double **q_out, long double **q_tail_out,
                             double **f_out, long double **f_tail_out) {
    long double aa = (long double)t * (long double)lambda_upper * 0.5L;
    int top = (int)ceill(12.0L * sqrtl(aa + 1.0L) + 128.0L);
    if (top < 160) top = 160;
    if (top > MAX_DEGREE - 2) die("spectral interval exceeds coefficient capacity");

    long double *ratio = xmalloc((size_t)(top + 1) * sizeof *ratio);
    long double *e = xmalloc((size_t)(top + 1) * sizeof *e);
    long double *f = xmalloc((size_t)(top + 1) * sizeof *f);
    long double *q = xmalloc((size_t)(top + 1) * sizeof *q);
    long double *q_tail = xmalloc((size_t)(top + 2) * sizeof *q_tail);
    long double *f_tail = xmalloc((size_t)(top + 2) * sizeof *f_tail);

    ratio[top] = 0.0L;
    for (int k = top; k >= 1; --k)
        ratio[k - 1] = 1.0L / (2.0L * (long double)k / aa + ratio[k]);
    e[0] = 1.0L;
    long double norm = 1.0L;
    for (int k = 1; k <= top; ++k) {
        e[k] = e[k - 1] * ratio[k - 1];
        norm += 2.0L * e[k];
    }
    for (int k = 0; k <= top; ++k) e[k] /= norm;
    f[0] = e[0];
    for (int k = 1; k <= top; ++k)
        f[k] = (k & 1 ? -2.0L : 2.0L) * e[k];

    memset(q, 0, (size_t)(top + 1) * sizeof *q);
    long double q_next = 0.0L, q_here = 0.0L;
    for (int j = top; j >= 2; --j) {
        long double rj = -f[j] / aa;
        long double q_prev = 2.0L * (rj - q_here) - q_next;
        q[j - 1] = q_prev;
        q_next = q_here;
        q_here = q_prev;
    }
    q[0] = -f[1] / aa - q[1] - 0.5L * q[2];

    double *qd = xmalloc((size_t)(top + 1) * sizeof *qd);
    double *fd = xmalloc((size_t)(top + 1) * sizeof *fd);
    for (int k = 0; k <= top; ++k) {
        qd[k] = (double)((long double)t * q[k]);
        fd[k] = (double)f[k];
    }
    q_tail[top + 1] = 0.0L;
    f_tail[top + 1] = 0.0L;
    for (int k = top; k >= 0; --k) {
        q_tail[k] = q_tail[k + 1] + (long double)t * fabsl(q[k]);
        f_tail[k] = f_tail[k + 1] + fabsl(f[k]);
    }

    free(ratio);
    free(e);
    free(f);
    free(q);
    *q_out = qd;
    *q_tail_out = q_tail;
    *f_out = fd;
    *f_tail_out = f_tail;
    return top;
}

static int choose_degree_common(int top,
                                const long double *f_tail, long double b0_norm,
                                const long double *q_tail, long double b1_norm,
                                double atol, double rtol, long double scale) {
    long double budget = ((long double)atol + (long double)rtol * scale) /
                         safety_factor;
    for (int d = 0; d < top; ++d)
        if (f_tail[d + 1] * b0_norm + q_tail[d + 1] * b1_norm <= budget)
            return d;
    return top;
}

static int choose_degree_single(int top, const long double *tail,
                                long double b_norm, long double budget) {
    if (b_norm == 0.0L || tail[0] * b_norm <= budget) return -1;
    for (int d = 0; d < top; ++d)
        if (tail[d + 1] * b_norm <= budget)
            return d;
    return top;
}

static void evaluate_series(int degree, const double *q, const double *c,
                            double *y,
                            double *v0, double *v1, double *v2) {
    if (degree < 0) {
        memset(y, 0, (size_t)n_rows * sizeof *y);
        return;
    }
    if (degree == 0) {
        double q0 = q[0];
        for (int i = 0; i < n_rows; ++i) y[i] = q0 * c[i];
        return;
    }
    memset(v0, 0, (size_t)n_rows * sizeof *v0);
    memset(v1, 0, (size_t)n_rows * sizeof *v1);
    double *bk1 = v0, *bk2 = v1, *work = v2;
    for (int k = degree; k >= 1; --k) {
        double qk = q[k];
        if (k == degree) {
            /* bk1 and bk2 are zero on the first Clenshaw step: skip 1 SpMV! */
            for (int i = 0; i < n_rows; ++i)
                work[i] = qk * c[i];
        } else if (k == degree - 1) {
            /* bk2 is still zero on the second Clenshaw step */
            spmv_scaled(bk1, work);
            for (int i = 0; i < n_rows; ++i)
                work[i] = 2.0 * work[i] + qk * c[i];
        } else {
            spmv_scaled(bk1, work);
            for (int i = 0; i < n_rows; ++i)
                work[i] = 2.0 * work[i] - bk2[i] + qk * c[i];
        }
        double *tmp = bk2; bk2 = bk1; bk1 = work; work = tmp;
    }
    spmv_scaled(bk1, y);
    double q0 = q[0];
    if (degree == 1) {
        for (int i = 0; i < n_rows; ++i)
            y[i] = y[i] + q0 * c[i];
    } else {
        for (int i = 0; i < n_rows; ++i)
            y[i] = y[i] - bk2[i] + q0 * c[i];
    }
}

static void solve_one(double t, double atol, double rtol, int coeff_top,
                      const double *q, const long double *q_tail,
                      const double *f, const long double *f_tail,
                      const double *b0, const double *b1, double *y,
                      double *yf, double *yq, double *v0, double *v1, double *v2) {
    if (t == 0.0 || lambda_upper == 0.0) {
        for (int i = 0; i < n_rows; ++i) y[i] = b0[i] + t * b1[i];
        return;
    }
    if (!skip_probe) {
        spmv_l(b0, yq);
        for (int i = 0; i < n_rows; ++i) yq[i] = b1[i] - yq[i];
        if (vector_is_zero(yq)) {
            memcpy(y, b0, (size_t)n_rows * sizeof *y);
            return;
        }
    }
    long double b0_2 = 0.0L, b1_2 = 0.0L, scale = 0.0L;
    for (int i = 0; i < n_rows; ++i) {
        b0_2 += (long double)b0[i] * (long double)b0[i];
        b1_2 += (long double)b1[i] * (long double)b1[i];
        long double s0 = fabsl((long double)b0[i]);
        long double s1 = fabsl((long double)t * (long double)b1[i]);
        if (s0 > scale) scale = s0;
        if (s1 > scale) scale = s1;
    }
    if (b0_2 == 0.0L && b1_2 == 0.0L) {
        memset(y, 0, (size_t)n_rows * sizeof *y);
        return;
    }
    long double b0_norm = sqrtl(b0_2);
    long double b1_norm = sqrtl(b1_2);

    if (!separate_degree) {
        int degree = choose_degree_common(coeff_top, f_tail, b0_norm, q_tail, b1_norm,
                                          atol, rtol, scale);
        for (;;) {
            evaluate_series(degree, f, b0, y, v0, v1, v2);
            evaluate_series(degree, q, b1, yq, v0, v1, v2);
            long double y_inf = 0.0L;
            for (int i = 0; i < n_rows; ++i) {
                y[i] += yq[i];
                long double yi = fabsl((long double)y[i]);
                if (yi > y_inf) y_inf = yi;
            }
            long double tail_bound = f_tail[degree + 1] * b0_norm
                                   + q_tail[degree + 1] * b1_norm;
            long double output_scale = y_inf > tail_bound ? y_inf - tail_bound : 0.0L;
            int corrected = choose_degree_common(coeff_top, f_tail, b0_norm,
                                                 q_tail, b1_norm, atol, rtol, output_scale);
            if (corrected <= degree) return;
            degree = corrected;
        }
    }

    long double budget = ((long double)atol + (long double)rtol * scale) / safety_factor;
    long double bf = (b1_norm == 0.0L) ? budget : 0.5L * budget;
    long double bq = (b0_norm == 0.0L) ? budget : 0.5L * budget;
    int df = choose_degree_single(coeff_top, f_tail, b0_norm, bf);
    int dq = choose_degree_single(coeff_top, q_tail, b1_norm, bq);
    int eval_df = -2, eval_dq = -2;

    for (;;) {
        if (df != eval_df) {
            evaluate_series(df, f, b0, yf, v0, v1, v2);
            eval_df = df;
        }
        if (dq != eval_dq) {
            evaluate_series(dq, q, b1, yq, v0, v1, v2);
            eval_dq = dq;
        }
        long double y_inf = 0.0L;
        for (int i = 0; i < n_rows; ++i) {
            y[i] = yf[i] + yq[i];
            long double yi = fabsl((long double)y[i]);
            if (yi > y_inf) y_inf = yi;
        }
        long double tail_bound = f_tail[df + 1] * b0_norm
                               + q_tail[dq + 1] * b1_norm;
        long double output_scale = y_inf > tail_bound ? y_inf - tail_bound : 0.0L;
        long double ob = ((long double)atol + (long double)rtol * output_scale) / safety_factor;
        long double obf = (b1_norm == 0.0L) ? ob : 0.5L * ob;
        long double obq = (b0_norm == 0.0L) ? ob : 0.5L * ob;
        int new_df = choose_degree_single(coeff_top, f_tail, b0_norm, obf);
        int new_dq = choose_degree_single(coeff_top, q_tail, b1_norm, obq);
        if (new_df <= df && new_dq <= dq) return;
        if (new_df > df) df = new_df;
        if (new_dq > dq) dq = new_dq;
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--safety")) safety_factor = strtold(argv[i + 1], NULL);
        else if (!strcmp(argv[i], "--separate")) separate_degree = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--skip-probe")) skip_probe = atoi(argv[i + 1]);
        else die("unknown argument");
    }
    write_all("READY\n", 6);

    char magic[8];
    read_exact(magic, sizeof magic);
    if (memcmp(magic, "FAMEXP2\n", 8) != 0) die("bad magic");
    uint32_t json_len;
    read_exact(&json_len, sizeof json_len);
    if (json_len == 0 || json_len > MAX_HEADER) die("bad header length");
    char json[MAX_HEADER + 1];
    read_exact(json, json_len);
    json[json_len] = '\0';

    n_rows = (int)json_number(json, "n");
    uint64_t nnz = (uint64_t)json_number(json, "nnz");
    int requests = (int)json_number(json, "requests");
    double t = json_number(json, "t");
    double rtol = json_number(json, "rtol");
    double atol = json_number(json, "atol");
    if (n_rows < 1 || nnz > 1000000 || (requests != 1 && requests != 16))
        die("invalid dimensions");

    row_ptr = xmalloc((size_t)(n_rows + 1) * sizeof *row_ptr);
    col_idx = xmalloc((size_t)(nnz ? nnz : 1) * sizeof *col_idx);
    a_val = xmalloc((size_t)(nnz ? nnz : 1) * sizeof *a_val);
    read_exact(row_ptr, (size_t)(n_rows + 1) * sizeof *row_ptr);
    read_exact(col_idx, (size_t)nnz * sizeof *col_idx);
    read_exact(a_val, (size_t)nnz * sizeof *a_val);

    long double bound = 0.0L;
    uint64_t max_row_nnz = 0;
    for (int i = 0; i < n_rows; ++i) {
        long double radius = 0.0L, diagonal = 0.0L;
        uint64_t row_nnz = row_ptr[i + 1] - row_ptr[i];
        if (row_nnz > max_row_nnz) max_row_nnz = row_nnz;
        for (uint64_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            if (col_idx[k] == (uint32_t)i) diagonal = (long double)a_val[k];
            else radius += fabsl((long double)a_val[k]);
        }
        long double edge = diagonal + radius;
        if (edge > bound) bound = edge;
    }
    if (bound < 0.0L) bound = 0.0L;
    if (bound == 0.0L) {
        lambda_upper = 0.0;
    } else {
        lambda_upper = nextafter((double)bound, INFINITY);
        lambda_upper *= 1.0 + (double)(8 + max_row_nnz) * DBL_EPSILON;
    }

    double *q_coeff = NULL, *f_coeff = NULL;
    long double *q_tail = NULL, *f_tail = NULL;
    int coeff_top = 0;
    if (t != 0.0 && lambda_upper != 0.0)
        coeff_top = make_coefficients(t, &q_coeff, &q_tail,
                                      &f_coeff, &f_tail);

    size_t bytes = (size_t)n_rows * sizeof(double);
    double *b0 = xmalloc(bytes), *b1 = xmalloc(bytes), *y = xmalloc(bytes);
    double *yf = xmalloc(bytes), *yq = xmalloc(bytes);
    double *v0 = xmalloc(bytes), *v1 = xmalloc(bytes), *v2 = xmalloc(bytes);
    for (int r = 0; r < requests; ++r) {
        read_exact(b0, bytes);
        read_exact(b1, bytes);
        solve_one(t, atol, rtol, coeff_top, q_coeff, q_tail,
                  f_coeff, f_tail, b0, b1, y, yf, yq, v0, v1, v2);
        write_all(y, bytes);
    }
    return 0;
}
