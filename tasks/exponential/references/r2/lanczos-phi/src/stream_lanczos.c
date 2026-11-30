/*
 * Adaptive Symmetric Lanczos with Spectral Tridiagonal Projection and
 * Wang-Ye (2017) Integral A-Posteriori Error Control for:
 *   y = exp(-t L) b0 + t phi_1(-t L) b1
 * on real symmetric positive semidefinite sparse matrices L >= 0.
 *
 * Published methods cited:
 *  - Y. Saad, SIAM J. Numer. Anal. 29(1):209-228, 1992 (Sec. 2-5).
 *  - V. Druskin & L. Knizhnerman, NLAA 2(3):205-217, 1995 (Sec. 3).
 *  - M. Hochbruck & C. Lubich, SIAM J. Numer. Anal. 34(5):1911-1925, 1997 (Thm. 2).
 *  - H. Wang & Q. Ye, SIAM J. Matrix Anal. Appl. 38(1):155-187, 2017 (Thm. 3.2, Sec. 4).
 *  - N. J. Higham, Functions of Matrices: Theory and Computation, SIAM, 2008 (Ch. 10, Sec. 13.2).
 *  - E. Anderson et al., LAPACK Users' Guide, 3rd ed., SIAM, 1999 (dstevd, dsyevd, dgemv).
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

#define MAX_HEADER 4096
#define DENSE_MAX 32
#define N_QUAD_PANELS 6
#define N_GL8 8
#define N_QUAD (N_QUAD_PANELS * N_GL8)

/* LAPACK & BLAS (3-clause BSD: system liblapack + libopenblas) */
extern void dstevd_(const char *jobz, const int *n, double *d, double *e,
                    double *z, const int *ldz, double *work, const int *lwork,
                    int *iwork, const int *liwork, int *info);
extern void dsteqr_(const char *compz, const int *n, double *d, double *e,
                    double *z, const int *ldz, double *work, int *info);
extern void dsyevd_(const char *jobz, const char *uplo, const int *n,
                    double *a, const int *lda, double *w, double *work,
                    const int *lwork, int *iwork, const int *liwork, int *info);
extern void dgemv_(const char *trans, const int *m, const int *n,
                   const double *alpha, const double *a, const int *lda,
                   const double *x, const int *incx, const double *beta,
                   double *y, const int *incy);

/* Tunable parameters (set via SELECTION.md / CALIBRATION.md) */
static double param_safety = 8.0;
static double param_cancel_guard = 1e-13;
static int param_check_div = 12;
static int param_force_separate = 0;
static int param_m_cap_override = 0;

/* Precomputed composite log-panel 8-point Gauss-Legendre nodes/weights on [0, 1] */
static double quad_s[N_QUAD];
static double quad_w[N_QUAD];

/* Session matrix A = t * L in compact uint32 CSR */
static int n_rows;
static uint32_t *row_ptr;
static uint32_t *col_idx;
static double *a_val;
static double a_inf_norm;

/* Dense eigendecomposition cache for tiny n <= DENSE_MAX */
static double *dense_Q = NULL;
static double *dense_lam = NULL;

/* Reusable Lanczos basis buffers (for Mode A and Mode B) */
typedef struct {
    double *V;       /* column-major n x (cap + 1) */
    int cap;         /* max columns (excl. extra work column) */
    double *alpha;   /* length cap */
    double *beta;    /* length cap + 1 (beta[j] = ||w_j||) */
    double *c;       /* length cap (spectral coeffs) */
    double beta0;
    int m;           /* current Krylov dimension built */
    int breakdown;
    double last_err;
} LanczosState;

/* Reusable eigensolver scratch */
typedef struct {
    int cap;
    double *d;
    double *e;
    double *Q;
    double *tmp;
    double *work;
    int lwork;
    int *iwork;
    int liwork;
} EigScratch;

static void die(const char *msg) {
    fprintf(stderr, "stream_lanczos: %s\n", msg);
    exit(2);
}

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xrealloc(void *ptr, size_t bytes) {
    void *p = realloc(ptr, bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static void read_exact(void *buf, size_t len) {
    unsigned char *p = (unsigned char *)buf;
    while (len) {
        ssize_t got = read(STDIN_FILENO, p, len);
        if (got <= 0) die("short input");
        p += (size_t)got;
        len -= (size_t)got;
    }
}

static void write_all(const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    while (len) {
        ssize_t put = write(STDOUT_FILENO, p, len);
        if (put <= 0) die("short output");
        p += (size_t)put;
        len -= (size_t)put;
    }
}

static double json_number(const char *json, const char *key) {
    char needle[32];
    snprintf(needle, sizeof needle, "\"%s\"", key);
    const char *p = strstr(json, needle);
    if (!p || !(p = strchr(p + strlen(needle), ':'))) die("missing JSON field");
    errno = 0;
    char *end;
    double val = strtod(p + 1, &end);
    if (end == p + 1 || errno) die("invalid JSON number");
    return val;
}

static void init_quadrature(void) {
    static const double gl8_x[4] = {
        0.183434642495649804939,
        0.525532409916328985818,
        0.796666477413626739592,
        0.960289856497536231684
    };
    static const double gl8_w[4] = {
        0.362683783378361982965,
        0.313706645877887287338,
        0.222381034453374470544,
        0.101228536290376259153
    };
    static const double edges[N_QUAD_PANELS + 1] = {
        0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0
    };
    int idx = 0;
    for (int p = 0; p < N_QUAD_PANELS; ++p) {
        double mid = 0.5 * (edges[p] + edges[p + 1]);
        double half = 0.5 * (edges[p + 1] - edges[p]);
        for (int k = 0; k < 4; ++k) {
            quad_s[idx] = mid - half * gl8_x[k];
            quad_w[idx] = half * gl8_w[k];
            idx++;
            quad_s[idx] = mid + half * gl8_x[k];
            quad_w[idx] = half * gl8_w[k];
            idx++;
        }
    }
}

/* Cancellation-free phi_1(-z) = (1 - exp(-z))/z for z >= 0 (Higham 2008). */
static inline double phi1_neg(double z) {
    if (z <= 0.0) return 1.0;
    if (z < 1e-4) {
        return 1.0 - z * (0.5 - z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0))));
    }
    return -expm1(-z) / z;
}

/* Cancellation-free phi_2(-z) = (1 - phi_1(-z))/z for z >= 0. */
static inline double phi2_neg(double z) {
    if (z <= 0.0) return 0.5;
    if (z < 1e-3) {
        return 0.5 - z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0 - z * (1.0 / 5040.0))));
    }
    return (1.0 - phi1_neg(z)) / z;
}

static void lanczos_init(LanczosState *st, int init_cap) {
    st->cap = init_cap;
    st->V = xmalloc((size_t)n_rows * (size_t)(init_cap + 1) * sizeof(double));
    st->alpha = xmalloc((size_t)init_cap * sizeof(double));
    st->beta = xmalloc((size_t)(init_cap + 1) * sizeof(double));
    st->c = xmalloc((size_t)init_cap * sizeof(double));
    st->beta0 = 0.0;
    st->m = 0;
    st->breakdown = 0;
    st->last_err = INFINITY;
}

static void lanczos_ensure(LanczosState *st, int needed, int m_cap) {
    if (needed <= st->cap) return;
    int new_cap = st->cap * 2;
    if (new_cap < needed) new_cap = needed;
    if (new_cap > m_cap) new_cap = m_cap;
    st->V = xrealloc(st->V, (size_t)n_rows * (size_t)(new_cap + 1) * sizeof(double));
    st->alpha = xrealloc(st->alpha, (size_t)new_cap * sizeof(double));
    st->beta = xrealloc(st->beta, (size_t)(new_cap + 1) * sizeof(double));
    st->c = xrealloc(st->c, (size_t)new_cap * sizeof(double));
    st->cap = new_cap;
}

static void eig_ensure(EigScratch *es, int m) {
    if (m <= es->cap) return;
    int cap = es->cap ? es->cap * 2 : 64;
    if (cap < m) cap = m;
    es->cap = cap;
    es->d = xrealloc(es->d, (size_t)cap * sizeof(double));
    es->e = xrealloc(es->e, (size_t)cap * sizeof(double));
    es->Q = xrealloc(es->Q, (size_t)cap * (size_t)cap * sizeof(double));
    es->tmp = xrealloc(es->tmp, (size_t)cap * sizeof(double));
    es->lwork = 1 + 4 * cap + cap * cap + 64;
    es->liwork = 3 + 5 * cap + 16;
    es->work = xrealloc(es->work, (size_t)es->lwork * sizeof(double));
    es->iwork = xrealloc(es->iwork, (size_t)es->liwork * sizeof(int));
}

/* y = A * x */
static void spmv_a(const double *restrict x, double *restrict y) {
    const uint32_t *restrict rp = row_ptr;
    const uint32_t *restrict ci = col_idx;
    const double *restrict av = a_val;
    const int n = n_rows;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (uint32_t k = rp[i]; k < rp[i + 1]; ++k)
            s += av[k] * x[ci[k]];
        y[i] = s;
    }
}

/* Single Lanczos step j -> j+1: w = A*v_j - beta_{j-1}*v_{j-1}, alpha_j = v_j^T w, etc. */
static void lanczos_step_1(LanczosState *st, double break_tol) {
    const int n = n_rows;
    const int j = st->m;
    const uint32_t *restrict rp = row_ptr;
    const uint32_t *restrict ci = col_idx;
    const double *restrict av = a_val;
    const double *restrict vj = st->V + (size_t)j * (size_t)n;
    double *restrict w = st->V + (size_t)(j + 1) * (size_t)n;
    double alpha = 0.0;

    if (j == 0) {
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (uint32_t k = rp[i]; k < rp[i + 1]; ++k)
                s += av[k] * vj[ci[k]];
            w[i] = s;
            alpha += vj[i] * s;
        }
    } else {
        const double *restrict vprev = st->V + (size_t)(j - 1) * (size_t)n;
        const double bprev = st->beta[j - 1];
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (uint32_t k = rp[i]; k < rp[i + 1]; ++k)
                s += av[k] * vj[ci[k]];
            double wi = s - bprev * vprev[i];
            w[i] = wi;
            alpha += vj[i] * wi;
        }
    }

    double norm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double wi = w[i] - alpha * vj[i];
        w[i] = wi;
        norm2 += wi * wi;
    }
    double beta = sqrt(norm2);
    st->alpha[j] = alpha;
    st->beta[j] = beta;
    st->m = j + 1;

    if (beta <= break_tol || st->m >= n) {
        st->breakdown = 1;
    } else {
        double inv = 1.0 / beta;
        for (int i = 0; i < n; ++i) w[i] *= inv;
    }
}

/* Fused lockstep 2-vector Lanczos step reading CSR A once and interleaved vpair[2*col]. */
static void lanczos_step_2(LanczosState *s0, LanczosState *s1, double *restrict vpair, double break_tol) {
    const int n = n_rows;
    const int j0 = s0->m;
    const int j1 = s1->m;
    const uint32_t *restrict rp = row_ptr;
    const uint32_t *restrict ci = col_idx;
    const double *restrict av = a_val;
    const double *restrict v0 = s0->V + (size_t)j0 * (size_t)n;
    const double *restrict v1 = s1->V + (size_t)j1 * (size_t)n;
    double *restrict w0 = s0->V + (size_t)(j0 + 1) * (size_t)n;
    double *restrict w1 = s1->V + (size_t)(j1 + 1) * (size_t)n;
    double a0 = 0.0, a1 = 0.0;

    if (j0 == 0 && j1 == 0) {
        for (int i = 0; i < n; ++i) {
            double acc0 = 0.0, acc1 = 0.0;
            for (uint32_t k = rp[i]; k < rp[i + 1]; ++k) {
                size_t col2 = (size_t)ci[k] * 2;
                double a = av[k];
                acc0 += a * vpair[col2];
                acc1 += a * vpair[col2 + 1];
            }
            w0[i] = acc0; a0 += vpair[(size_t)i * 2] * acc0;
            w1[i] = acc1; a1 += vpair[(size_t)i * 2 + 1] * acc1;
        }
    } else {
        const double *restrict vp0 = (j0 > 0) ? (s0->V + (size_t)(j0 - 1) * (size_t)n) : v0;
        const double *restrict vp1 = (j1 > 0) ? (s1->V + (size_t)(j1 - 1) * (size_t)n) : v1;
        const double bp0 = (j0 > 0) ? s0->beta[j0 - 1] : 0.0;
        const double bp1 = (j1 > 0) ? s1->beta[j1 - 1] : 0.0;
        for (int i = 0; i < n; ++i) {
            double acc0 = 0.0, acc1 = 0.0;
            for (uint32_t k = rp[i]; k < rp[i + 1]; ++k) {
                size_t col2 = (size_t)ci[k] * 2;
                double a = av[k];
                acc0 += a * vpair[col2];
                acc1 += a * vpair[col2 + 1];
            }
            double x0 = acc0 - bp0 * vp0[i];
            double x1 = acc1 - bp1 * vp1[i];
            w0[i] = x0; a0 += vpair[(size_t)i * 2] * x0;
            w1[i] = x1; a1 += vpair[(size_t)i * 2 + 1] * x1;
        }
    }

    double n2_0 = 0.0, n2_1 = 0.0;
    for (int i = 0; i < n; ++i) {
        double x0 = w0[i] - a0 * vpair[(size_t)i * 2];
        double x1 = w1[i] - a1 * vpair[(size_t)i * 2 + 1];
        w0[i] = x0; n2_0 += x0 * x0;
        w1[i] = x1; n2_1 += x1 * x1;
    }
    double b0 = sqrt(n2_0), b1 = sqrt(n2_1);
    s0->alpha[j0] = a0; s0->beta[j0] = b0; s0->m = j0 + 1;
    s1->alpha[j1] = a1; s1->beta[j1] = b1; s1->m = j1 + 1;

    int brk0 = (b0 <= break_tol || s0->m >= n);
    int brk1 = (b1 <= break_tol || s1->m >= n);
    if (brk0) s0->breakdown = 1;
    if (brk1) s1->breakdown = 1;

    if (!brk0 && !brk1) {
        double inv0 = 1.0 / b0, inv1 = 1.0 / b1;
        for (int i = 0; i < n; ++i) {
            double u0 = w0[i] * inv0;
            double u1 = w1[i] * inv1;
            w0[i] = u0;
            w1[i] = u1;
            vpair[(size_t)i * 2] = u0;
            vpair[(size_t)i * 2 + 1] = u1;
        }
    } else {
        if (!brk0) {
            double inv0 = 1.0 / b0;
            for (int i = 0; i < n; ++i) w0[i] *= inv0;
        }
        if (!brk1) {
            double inv1 = 1.0 / b1;
            for (int i = 0; i < n; ++i) w1[i] *= inv1;
        }
    }
}

/*
 * Solve T_m = Q Lambda Q^T, compute spectral coefficients st->c for
 *   kind == 0: exp(-scale * T_m) (beta0 * e_1)
 *   kind == 1: scale * phi_1(-scale * T_m) (beta0 * e_1)
 * and return the Wang-Ye (2017) integral a-posteriori error bound (2-norm).
 * Note: for full step, scale = 1.0.
 */
static double evaluate_tridiag_and_error(LanczosState *st, EigScratch *es,
                                         int kind, double scale) {
    const int m = st->m;
    if (m <= 0 || st->beta0 == 0.0) {
        st->last_err = 0.0;
        return 0.0;
    }
    if (m == 1) {
        double lam = st->alpha[0] > 0.0 ? st->alpha[0] : 0.0;
        double sl = scale * lam;
        st->c[0] = st->beta0 * (kind == 0 ? exp(-sl) : scale * phi1_neg(sl));
        if (st->breakdown) {
            st->last_err = 0.0;
            return 0.0;
        }
        double integral = (kind == 0) ? (scale * phi1_neg(sl))
                                      : (scale * scale * phi2_neg(sl));
        st->last_err = st->beta0 * st->beta[0] * fabs(integral);
        return st->last_err;
    }

    eig_ensure(es, m);
    memcpy(es->d, st->alpha, (size_t)m * sizeof(double));
    memcpy(es->e, st->beta, (size_t)(m - 1) * sizeof(double));

    int info = 0;
    char jobz = 'V';
    dstevd_(&jobz, &m, es->d, es->e, es->Q, &m, es->work, &es->lwork,
            es->iwork, &es->liwork, &info);
    if (info != 0) {
        /* Fallback to QR tridiagonal eigensolver */
        memcpy(es->d, st->alpha, (size_t)m * sizeof(double));
        memcpy(es->e, st->beta, (size_t)(m - 1) * sizeof(double));
        char compz = 'I';
        dsteqr_(&compz, &m, es->d, es->e, es->Q, &m, es->work, &info);
        if (info != 0) die("tridiagonal eigensolver failed");
    }

    /* Clamp tiny negative Ritz values (rounding around 0 for PSD L) */
    for (int j = 0; j < m; ++j) {
        if (es->d[j] < 0.0) es->d[j] = 0.0;
    }

    /* Compute c = Q * (beta0 * f(scale * lam) .* Q[0, :]) */
    const double *Q = es->Q;
    const double *lam = es->d;
    double *tmp = es->tmp;
    for (int j = 0; j < m; ++j) {
        double sl = scale * lam[j];
        double fval = (kind == 0) ? exp(-sl) : (scale * phi1_neg(sl));
        tmp[j] = st->beta0 * Q[(size_t)j * (size_t)m] * fval;
    }
    char trans = 'N';
    double one = 1.0, zero = 0.0;
    int inc1 = 1;
    dgemv_(&trans, &m, &m, &one, Q, &m, tmp, &inc1, &zero, st->c, &inc1);

    if (st->breakdown) {
        st->last_err = 0.0;
        return 0.0;
    }

    /* Wang-Ye (2017) integral error bound:
       err <= beta0 * beta_m * int_0^scale |e_m^T f(-s T_m) e_1| ds
       Use p_j = Q_{m-1, j} * Q_{0, j}. */
    double *pj = es->tmp; /* reuse tmp */
    double signed_int = 0.0;
    for (int j = 0; j < m; ++j) {
        double p = Q[(size_t)j * (size_t)m + (size_t)(m - 1)] * Q[(size_t)j * (size_t)m];
        pj[j] = p;
        double sl = scale * lam[j];
        if (kind == 0)
            signed_int += p * (scale * phi1_neg(sl));
        else
            signed_int += p * (scale * scale * phi2_neg(sl));
    }

    double unsigned_int = 0.0;
    if (kind == 0) {
        for (int q = 0; q < N_QUAD; ++q) {
            double s = scale * quad_s[q];
            double g = 0.0;
            for (int j = 0; j < m; ++j)
                g += pj[j] * exp(-s * lam[j]);
            unsigned_int += (scale * quad_w[q]) * fabs(g);
        }
    } else {
        for (int q = 0; q < N_QUAD; ++q) {
            double s = scale * quad_s[q];
            double g = 0.0;
            for (int j = 0; j < m; ++j)
                g += pj[j] * (s * phi1_neg(s * lam[j]));
            unsigned_int += (scale * quad_w[q]) * fabs(g);
        }
    }

    double bound_int = fmax(unsigned_int, fabs(signed_int));
    st->last_err = st->beta0 * st->beta[m - 1] * bound_int;
    return st->last_err;
}

/* y = V_m * c (or y += V_m * c if add != 0) */
static void reconstruct_vector(const LanczosState *st, double *y, int add) {
    if (st->m <= 0 || st->beta0 == 0.0) {
        if (!add) memset(y, 0, (size_t)n_rows * sizeof(double));
        return;
    }
    char trans = 'N';
    double one = 1.0, beta = add ? 1.0 : 0.0;
    int inc1 = 1;
    dgemv_(&trans, &n_rows, &st->m, &one, st->V, &n_rows, st->c, &inc1, &beta, y, &inc1);
}

static int next_check_step(int m) {
    if (m < 8) return m + 1;
    if (m < 24) return m + 2;
    int step = m / param_check_div;
    if (step < 4) step = 4;
    return m + step;
}

/* Start Lanczos state on vector v (norm v2_norm). */
static void lanczos_start(LanczosState *st, const double *v, double v2_norm) {
    st->m = 0;
    st->breakdown = 0;
    st->last_err = INFINITY;
    st->beta0 = v2_norm;
    if (v2_norm == 0.0) {
        st->breakdown = 1;
        st->last_err = 0.0;
        return;
    }
    double inv = 1.0 / v2_norm;
    double *v0 = st->V;
    for (int i = 0; i < n_rows; ++i) v0[i] = v[i] * inv;
}

/*
 * Run single-vector adaptive Lanczos for kind=0 (exp(-scale*A)v) or kind=1 (scale*phi_1(-scale*A)v).
 * If m reaches m_cap before convergence, recursively applies the exact semigroup half-step identity:
 *   exp(-s A) v = exp(-(s/2) A) [ exp(-(s/2) A) v ]
 *   s phi_1(-s A) v = w + exp(-(s/2) A) w,  where w = (s/2) phi_1(-(s/2) A) v
 * reusing the already-built m_cap basis for the first half-step at zero extra SpMV cost.
 */
static double run_single_lanczos_scaled(LanczosState *st, EigScratch *es,
                                        const double *v, double v2_norm,
                                        int kind, double scale_t,
                                        double atol, double rtol,
                                        double init_scale, int m_cap,
                                        const double *add_base, double *y,
                                        int depth) {
    if (v2_norm == 0.0) {
        if (add_base) memcpy(y, add_base, (size_t)n_rows * sizeof(double));
        else memset(y, 0, (size_t)n_rows * sizeof(double));
        return 0.0;
    }
    double break_tol = 1e-14 * (a_inf_norm > 1.0 ? a_inf_norm : 1.0);
    lanczos_start(st, v, v2_norm);

    double budget = (atol + rtol * init_scale) / param_safety;
    int next_chk = 2;

    for (;;) {
        while (!st->breakdown && st->m < m_cap) {
            lanczos_ensure(st, st->m + 2, m_cap);
            lanczos_step_1(st, break_tol);
            if (st->breakdown || st->m >= next_chk || st->m >= m_cap) {
                double err = evaluate_tridiag_and_error(st, es, kind, scale_t);
                if (err <= budget || st->breakdown) break;
                next_chk = next_check_step(st->m);
            }
        }
        /* Check if we hit m_cap without converging: apply exact semigroup half-step! */
        if (!st->breakdown && st->m >= m_cap && st->last_err > budget && depth < 6) {
            double half_t = 0.5 * scale_t;
            double *w = xmalloc((size_t)n_rows * sizeof(double));
            double half_err = evaluate_tridiag_and_error(st, es, kind, half_t);
            if (half_err <= 0.5 * budget) {
                reconstruct_vector(st, w, 0);
            } else {
                run_single_lanczos_scaled(st, es, v, v2_norm, kind, half_t,
                                          0.5 * atol, 0.5 * rtol, init_scale, m_cap, NULL, w, depth + 1);
            }
            double w2_sq = 0.0;
            for (int i = 0; i < n_rows; ++i) w2_sq += w[i] * w[i];
            double w2 = sqrt(w2_sq);
            if (kind == 0) {
                /* exp(-s A) v = exp(-(s/2) A) w */
                double err2 = run_single_lanczos_scaled(st, es, w, w2, 0, half_t,
                                                        0.5 * atol, 0.5 * rtol, init_scale, m_cap, add_base, y, depth + 1);
                free(w);
                return half_err + err2;
            } else {
                /* s phi_1(-s A) v = w + exp(-(s/2) A) w */
                double *w2_vec = xmalloc((size_t)n_rows * sizeof(double));
                double err2 = run_single_lanczos_scaled(st, es, w, w2, 0, half_t,
                                                        0.5 * atol, 0.5 * rtol, init_scale, m_cap, NULL, w2_vec, depth + 1);
                if (add_base) {
                    for (int i = 0; i < n_rows; ++i) y[i] = add_base[i] + w[i] + w2_vec[i];
                } else {
                    for (int i = 0; i < n_rows; ++i) y[i] = w[i] + w2_vec[i];
                }
                free(w2_vec);
                free(w);
                return 2.0 * half_err + err2;
            }
        }
        /* Reconstruct y and run certified output-relative check */
        reconstruct_vector(st, y, 0);
        double y_inf = 0.0;
        if (add_base) {
            for (int i = 0; i < n_rows; ++i) {
                y[i] += add_base[i];
                double ay = fabs(y[i]);
                if (ay > y_inf) y_inf = ay;
            }
        } else {
            for (int i = 0; i < n_rows; ++i) {
                double ay = fabs(y[i]);
                if (ay > y_inf) y_inf = ay;
            }
        }
        double err = st->last_err;
        double y_lb = y_inf > err ? (y_inf - err) : 0.0;
        double out_budget = (atol + rtol * y_lb) / param_safety;
        if (err <= out_budget || st->breakdown || (st->m >= m_cap && depth >= 6)) {
            return err;
        }
        /* Output was damped: tighten budget and CONTINUE the same Lanczos basis! */
        budget = out_budget;
        next_chk = next_check_step(st->m);
    }
}

static double run_single_lanczos(LanczosState *st, EigScratch *es,
                                 const double *v, double v2_norm,
                                 int kind, double atol, double rtol,
                                 double init_scale, int m_cap,
                                 const double *add_base, double *y) {
    return run_single_lanczos_scaled(st, es, v, v2_norm, kind, 1.0,
                                     atol, rtol, init_scale, m_cap, add_base, y, 0);
}

/*
 * Mode B: Separate cancellation-free evaluation of y = exp(-A)b0 + phi_1(-A)u
 * using fused lockstep 2-vector SpMV while both recurrences are active!
 */
static void run_separate_fused(LanczosState *s0, LanczosState *s1, EigScratch *es,
                               const double *b0, double b0_2,
                               const double *u, double u_2,
                               double atol, double rtol, double init_scale,
                               int m_cap, double *y, double *y0_buf, double *y1_buf,
                               double *vpair) {
    double break_tol = 1e-14 * (a_inf_norm > 1.0 ? a_inf_norm : 1.0);
    double budget = (atol + rtol * init_scale) / param_safety;

    /* Check if either term is already negligible (since ||exp(-A)||_2 <= 1, ||phi1(-A)||_2 <= 1) */
    int need0 = (b0_2 > 0.0);
    int need1 = (u_2 > 0.0);

    if (need0 && !need1) {
        run_single_lanczos(s0, es, b0, b0_2, 0, atol, rtol, init_scale, m_cap, NULL, y);
        return;
    }
    if (!need0 && need1) {
        run_single_lanczos(s1, es, u, u_2, 1, atol, rtol, init_scale, m_cap, NULL, y);
        return;
    }

    /* If u_2 <= 0.5 * budget (e.g., tiny t on bcsstk17_p4), skip u initially! */
    int skip0 = (b0_2 <= 0.5 * budget);
    int skip1 = (u_2 <= 0.5 * budget);

    if (!skip0) lanczos_start(s0, b0, b0_2);
    else { s0->m = 0; s0->beta0 = b0_2; s0->breakdown = 0; s0->last_err = b0_2; }
    if (!skip1) lanczos_start(s1, u, u_2);
    else { s1->m = 0; s1->beta0 = u_2; s1->breakdown = 0; s1->last_err = u_2; }

    int done0 = skip0, done1 = skip1;
    int eval0_m = -1, eval1_m = -1;
    int next_chk0 = 2, next_chk1 = 2;

    for (;;) {
        double b_half = 0.5 * budget;

        /* Pack current vectors into cache-interleaved vpair before lockstep loop */
        if (!done0 && !done1 && s0->m < m_cap && s1->m < m_cap) {
            const double *v0 = s0->V + (size_t)s0->m * (size_t)n_rows;
            const double *v1 = s1->V + (size_t)s1->m * (size_t)n_rows;
            for (int i = 0; i < n_rows; ++i) {
                vpair[(size_t)i * 2] = v0[i];
                vpair[(size_t)i * 2 + 1] = v1[i];
            }
        }

        /* Advance both in lockstep fused 2-vector SpMV while both are active */
        while (!done0 && !done1 && s0->m < m_cap && s1->m < m_cap) {
            lanczos_ensure(s0, s0->m + 2, m_cap);
            lanczos_ensure(s1, s1->m + 2, m_cap);
            lanczos_step_2(s0, s1, vpair, break_tol);
            if (s0->breakdown || s0->m >= next_chk0 || s0->m >= m_cap) {
                double e0 = evaluate_tridiag_and_error(s0, es, 0, 1.0);
                if (e0 <= b_half || s0->breakdown) done0 = 1;
                else next_chk0 = next_check_step(s0->m);
            }
            if (s1->breakdown || s1->m >= next_chk1 || s1->m >= m_cap) {
                double e1 = evaluate_tridiag_and_error(s1, es, 1, 1.0);
                if (e1 <= b_half || s1->breakdown) done1 = 1;
                else next_chk1 = next_check_step(s1->m);
            }
        }

        /* Finish whichever one is still active with 1-vector SpMV */
        while (!done0 && s0->m < m_cap) {
            lanczos_ensure(s0, s0->m + 2, m_cap);
            lanczos_step_1(s0, break_tol);
            if (s0->breakdown || s0->m >= next_chk0 || s0->m >= m_cap) {
                double e0 = evaluate_tridiag_and_error(s0, es, 0, 1.0);
                if (e0 <= b_half || s0->breakdown) done0 = 1;
                else next_chk0 = next_check_step(s0->m);
            }
        }
        while (!done1 && s1->m < m_cap) {
            lanczos_ensure(s1, s1->m + 2, m_cap);
            lanczos_step_1(s1, break_tol);
            if (s1->breakdown || s1->m >= next_chk1 || s1->m >= m_cap) {
                double e1 = evaluate_tridiag_and_error(s1, es, 1, 1.0);
                if (e1 <= b_half || s1->breakdown) done1 = 1;
                else next_chk1 = next_check_step(s1->m);
            }
        }

        /* Reconstruct only what changed */
        if (s0->m != eval0_m) {
            if (s0->m == 0) memset(y0_buf, 0, (size_t)n_rows * sizeof(double));
            else reconstruct_vector(s0, y0_buf, 0);
            eval0_m = s0->m;
        }
        if (s1->m != eval1_m) {
            if (s1->m == 0) memset(y1_buf, 0, (size_t)n_rows * sizeof(double));
            else reconstruct_vector(s1, y1_buf, 0);
            eval1_m = s1->m;
        }

        double y_inf = 0.0;
        for (int i = 0; i < n_rows; ++i) {
            double yi = y0_buf[i] + y1_buf[i];
            y[i] = yi;
            double ay = fabs(yi);
            if (ay > y_inf) y_inf = ay;
        }

        double total_err = s0->last_err + s1->last_err;
        double y_lb = y_inf > total_err ? (y_inf - total_err) : 0.0;
        double out_budget = (atol + rtol * y_lb) / param_safety;
        if (total_err <= out_budget) return;

        /* Tighten budget and continue whichever term(s) exceed out_budget/2 */
        budget = out_budget;
        double ob_half = 0.5 * out_budget;
        int progressed = 0;
        if (s0->last_err > ob_half && !s0->breakdown) {
            if (s0->m >= m_cap) {
                /* Hit m_cap on term 0: delegate to semigroup-safe single Lanczos */
                s0->last_err = run_single_lanczos_scaled(s0, es, b0, b0_2, 0, 1.0,
                                                         0.5 * atol, 0.5 * rtol, y_lb, m_cap, NULL, y0_buf, 0);
                eval0_m = -2;
                done0 = 1;
                progressed = 1;
            } else {
                if (s0->m == 0) lanczos_start(s0, b0, b0_2);
                done0 = 0;
                next_chk0 = next_check_step(s0->m);
                progressed = 1;
            }
        }
        if (s1->last_err > ob_half && !s1->breakdown) {
            if (s1->m >= m_cap) {
                s1->last_err = run_single_lanczos_scaled(s1, es, u, u_2, 1, 1.0,
                                                         0.5 * atol, 0.5 * rtol, y_lb, m_cap, NULL, y1_buf, 0);
                eval1_m = -2;
                done1 = 1;
                progressed = 1;
            } else {
                if (s1->m == 0) lanczos_start(s1, u, u_2);
                done1 = 0;
                next_chk1 = next_check_step(s1->m);
                progressed = 1;
            }
        }
        if (!progressed) return;
        if (done0 && done1) {
            for (int i = 0; i < n_rows; ++i) y[i] = y0_buf[i] + y1_buf[i];
            return;
        }
    }
}

static void init_dense_eig(void) {
    int n = n_rows;
    dense_Q = calloc((size_t)n * (size_t)n, sizeof(double));
    dense_lam = xmalloc((size_t)n * sizeof(double));
    if (!dense_Q) die("out of memory");
    for (int i = 0; i < n; ++i) {
        for (uint32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
            dense_Q[(size_t)col_idx[k] * (size_t)n + (size_t)i] = a_val[k];
    }
    int lwork = 1 + 6 * n + 2 * n * n + 64;
    int liwork = 3 + 5 * n + 16;
    double *work = xmalloc((size_t)lwork * sizeof(double));
    int *iwork = xmalloc((size_t)liwork * sizeof(int));
    int info = 0;
    char jobz = 'V', uplo = 'U';
    dsyevd_(&jobz, &uplo, &n, dense_Q, &n, dense_lam, work, &lwork, iwork, &liwork, &info);
    if (info != 0) die("dense dsyevd failed");
    for (int i = 0; i < n; ++i)
        if (dense_lam[i] < 0.0) dense_lam[i] = 0.0;
    free(work);
    free(iwork);
}

static void solve_dense(const double *b0, const double *u, double *y) {
    int n = n_rows;
    double tmp[DENSE_MAX];
    for (int j = 0; j < n; ++j) {
        double p0 = 0.0, p1 = 0.0;
        const double *qj = dense_Q + (size_t)j * (size_t)n;
        for (int i = 0; i < n; ++i) {
            p0 += qj[i] * b0[i];
            p1 += qj[i] * u[i];
        }
        double lam = dense_lam[j];
        tmp[j] = exp(-lam) * p0 + phi1_neg(lam) * p1;
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j)
            s += dense_Q[(size_t)j * (size_t)n + (size_t)i] * tmp[j];
        y[i] = s;
    }
}

static void warmup_blas_lapack(void) {
    /* Input-independent library/PLT initialization before READY\n */
    int n2 = 2, info = 0, lwork = 64, liwork = 32, inc1 = 1;
    double d[2] = {1.0, 2.0}, e[2] = {0.1, 0.0}, Q[4] = {0};
    double A[4] = {1.0, 0.1, 0.1, 2.0}, w[2] = {0};
    double work[64], x[2] = {1.0, 1.0}, y[2] = {0.0, 0.0};
    int iwork[32];
    char jobz = 'V', uplo = 'U', trans = 'N';
    double one = 1.0, zero = 0.0;
    dstevd_(&jobz, &n2, d, e, Q, &n2, work, &lwork, iwork, &liwork, &info);
    dsyevd_(&jobz, &uplo, &n2, A, &n2, w, work, &lwork, iwork, &liwork, &info);
    dgemv_(&trans, &n2, &n2, &one, Q, &n2, x, &inc1, &zero, y, &inc1);
}

int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--safety")) param_safety = strtod(argv[i + 1], NULL);
        else if (!strcmp(argv[i], "--cancel-guard")) param_cancel_guard = strtod(argv[i + 1], NULL);
        else if (!strcmp(argv[i], "--check-div")) param_check_div = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--force-separate")) param_force_separate = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--m-cap")) param_m_cap_override = atoi(argv[i + 1]);
        else die("unknown argument");
    }
    init_quadrature();
    warmup_blas_lapack();
    write_all("READY\n", 6);

    char magic[8];
    read_exact(magic, 8);
    if (memcmp(magic, "FAMEXP2\n", 8) != 0) die("bad magic");
    uint32_t json_len;
    read_exact(&json_len, 4);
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

    uint64_t *raw_rp = xmalloc((size_t)(n_rows + 1) * sizeof(uint64_t));
    row_ptr = xmalloc((size_t)(n_rows + 1) * sizeof(uint32_t));
    col_idx = xmalloc((size_t)(nnz ? nnz : 1) * sizeof(uint32_t));
    a_val = xmalloc((size_t)(nnz ? nnz : 1) * sizeof(double));

    read_exact(raw_rp, (size_t)(n_rows + 1) * sizeof(uint64_t));
    for (int i = 0; i <= n_rows; ++i) row_ptr[i] = (uint32_t)raw_rp[i];
    free(raw_rp);
    read_exact(col_idx, (size_t)nnz * sizeof(uint32_t));
    read_exact(a_val, (size_t)nnz * sizeof(double));

    /* Pre-scale A = t * L once per session and compute ||A||_inf */
    a_inf_norm = 0.0;
    if (t != 0.0 && nnz > 0) {
        for (int i = 0; i < n_rows; ++i) {
            double row_sum = 0.0;
            for (uint32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                double v = t * a_val[k];
                a_val[k] = v;
                row_sum += fabs(v);
            }
            if (row_sum > a_inf_norm) a_inf_norm = row_sum;
        }
    }

    if (n_rows > 1 && n_rows <= DENSE_MAX && t != 0.0 && a_inf_norm > 0.0) {
        init_dense_eig();
    }

    size_t vbytes = (size_t)n_rows * sizeof(double);
    double *b0 = xmalloc(vbytes);
    double *b1 = xmalloc(vbytes);
    double *u = xmalloc(vbytes);
    double *c = xmalloc(vbytes);
    double *y = xmalloc(vbytes);
    double *y0_buf = xmalloc(vbytes);
    double *y1_buf = xmalloc(vbytes);
    double *vpair = xmalloc(2 * vbytes);

    /* Cap Krylov dimension per basis so two bases stay well under 3.0 GiB */
    int m_cap = 2000;
    if (n_rows > 0) {
        size_t max_cols = (size_t)(1450ULL * 1024ULL * 1024ULL) / ((size_t)n_rows * sizeof(double));
        if ((int)max_cols < m_cap) m_cap = (int)max_cols;
        if (n_rows < m_cap) m_cap = n_rows;
        if (m_cap < 16) m_cap = n_rows;
    }
    if (param_m_cap_override > 0 && param_m_cap_override < m_cap) {
        m_cap = param_m_cap_override;
    }

    LanczosState st0 = {0}, st1 = {0};
    EigScratch es = {0};
    if (n_rows > DENSE_MAX && t != 0.0 && a_inf_norm > 0.0) {
        int init_cap = 64;
        if (init_cap > m_cap) init_cap = m_cap;
        lanczos_init(&st0, init_cap);
        lanczos_init(&st1, init_cap);
    }

    for (int r = 0; r < requests; ++r) {
        read_exact(b0, vbytes);
        read_exact(b1, vbytes);

        if (t == 0.0 || a_inf_norm == 0.0) {
            for (int i = 0; i < n_rows; ++i) y[i] = b0[i] + t * b1[i];
            write_all(y, vbytes);
            continue;
        }

        if (n_rows == 1) {
            long double a = (long double)a_val[0];
            long double e_val = expl(-a);
            long double p1 = (a < 1e-4L)
                ? (1.0L - a * (0.5L - a * (1.0L / 6.0L - a * (1.0L / 24.0L))))
                : (-expm1l(-a) / a);
            y[0] = (double)(e_val * (long double)b0[0] + p1 * (long double)(t * b1[0]));
            write_all(y, vbytes);
            continue;
        }

        double b0_2_sq = 0.0, u_2_sq = 0.0, b0_inf = 0.0, u_inf = 0.0;
        for (int i = 0; i < n_rows; ++i) {
            double ui = t * b1[i];
            u[i] = ui;
            b0_2_sq += b0[i] * b0[i];
            u_2_sq += ui * ui;
            double ab0 = fabs(b0[i]), au = fabs(ui);
            if (ab0 > b0_inf) b0_inf = ab0;
            if (au > u_inf) u_inf = au;
        }

        if (b0_2_sq == 0.0 && u_2_sq == 0.0) {
            memset(y, 0, vbytes);
            write_all(y, vbytes);
            continue;
        }

        if (n_rows <= DENSE_MAX) {
            solve_dense(b0, u, y);
            write_all(y, vbytes);
            continue;
        }

        double b0_2 = sqrt(b0_2_sq);
        double u_2 = sqrt(u_2_sq);
        double init_scale = fmax(b0_inf, u_inf);

        if (b0_2 == 0.0) {
            run_single_lanczos(&st0, &es, u, u_2, 1, atol, rtol, init_scale, m_cap, NULL, y);
            write_all(y, vbytes);
            continue;
        }
        if (u_2 == 0.0) {
            run_single_lanczos(&st0, &es, b0, b0_2, 0, atol, rtol, init_scale, m_cap, NULL, y);
            write_all(y, vbytes);
            continue;
        }

        /* Decide between Mode A (single-subspace ODE identity) and Mode B (separate fused) */
        int try_mode_a = 0;
        double c_2 = 0.0, c_inf = 0.0;
        if (!param_force_separate) {
            /* If u_2 is already negligible relative to budget, Mode B does 1-vector exp(-A)b0
               with ZERO cancellation and saves the extra c = u - A*b0 SpMV too! */
            double init_budget = (atol + rtol * init_scale) / param_safety;
            if (u_2 <= 0.5 * init_budget || b0_2 <= 0.5 * init_budget) {
                try_mode_a = 0;
            } else {
                spmv_a(b0, c);
                double c2_sq = 0.0;
                for (int i = 0; i < n_rows; ++i) {
                    double ci = u[i] - c[i];
                    c[i] = ci;
                    c2_sq += ci * ci;
                    double ac = fabs(ci);
                    if (ac > c_inf) c_inf = ac;
                }
                if (c2_sq == 0.0) {
                    memcpy(y, b0, vbytes);
                    write_all(y, vbytes);
                    continue;
                }
                c_2 = sqrt(c2_sq);
                /* Upfront cancellation guard */
                double est_round = (b0_inf + c_inf) * param_cancel_guard;
                if (est_round <= 0.02 * (atol + rtol * init_scale)) {
                    try_mode_a = 1;
                }
            }
        }

        if (try_mode_a) {
            run_single_lanczos(&st0, &es, c, c_2, 1, atol, rtol, init_scale, m_cap, b0, y);
            double y_inf = 0.0;
            for (int i = 0; i < n_rows; ++i) {
                double ay = fabs(y[i]);
                if (ay > y_inf) y_inf = ay;
            }
            /* A-posteriori cancellation check: if b0 + w cancelled significantly, recompute via Mode B */
            double actual_round = (b0_inf + c_inf) * param_cancel_guard;
            if (actual_round > 0.02 * (atol + rtol * y_inf) || (y_inf < 0.05 * b0_inf && rtol <= 1e-7)) {
                run_separate_fused(&st0, &st1, &es, b0, b0_2, u, u_2,
                                   atol, rtol, fmax(y_inf, atol / rtol), m_cap, y, y0_buf, y1_buf, vpair);
            }
        } else {
            run_separate_fused(&st0, &st1, &es, b0, b0_2, u, u_2,
                               atol, rtol, init_scale, m_cap, y, y0_buf, y1_buf, vpair);
        }

        write_all(y, vbytes);
    }
    return 0;
}
