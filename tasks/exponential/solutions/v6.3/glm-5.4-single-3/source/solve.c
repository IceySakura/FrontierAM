/* FAMEXP2 exponential propagation solver.
 *
 *   y = exp(-t L) b0 + t*phi1(-t L) b1,   phi1(z) = sum_k z^k/(k+1)!
 *
 * L is real symmetric PSD sparse (CSR).  Its spectrum lies in [0, lam_max],
 * lam_max <= ||L||_inf.  Both matrix functions are evaluated by a truncated
 * Chebyshev expansion on the spectral interval [0, Lam]:
 *
 *   exp(-t l)   and   t*phi1(-t l) = (1 - exp(-t l))/l   (l > 0),  = t (l = 0)
 *
 * Coefficients come from a discrete cosine transform of the function at the
 * Chebyshev nodes; the truncation index is chosen from the computed tail so
 * the remaining tail is below the requested accuracy.  The polynomial is
 * evaluated with Clenshaw's recurrence: one sparse mat-vec per degree, O(n)
 * memory.  Lam is estimated with a few Lanczos steps (always <= lam_max) and
 * inflated; the exact contraction bound ||exp(-tL)x|| <= ||x|| is checked
 * after every application and a failed check triggers a retry on the rigorous
 * interval [0, ||L||_inf].
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#define THETA 8.0

static int n;
static long nnz;
static uint64_t *ip;
static uint32_t *ix;
static double *dd;
static double tt, rtolv, atolv;

static void die(int c) { _exit(c); }

static void rdx(void *p, size_t N) {
    char *b = (char *)p;
    size_t g = 0;
    while (g < N) {
        ssize_t k = read(0, b + g, N - g);
        if (k <= 0) die(9);
        g += (size_t)k;
    }
}

static void wrx(const void *p, size_t N) {
    const char *b = (const char *)p;
    size_t g = 0;
    while (g < N) {
        ssize_t k = write(1, b + g, N - g);
        if (k <= 0) die(9);
        g += (size_t)k;
    }
}

static void *xmalloc(size_t N) {
    void *p = malloc(N ? N : 1);
    if (!p) die(8);
    return p;
}

/* ------------------------------------------------------------------ vector */
static double ddot(const double *a, const double *b) {
    long i;
    double s = 0.0;
    for (i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double dnorm(const double *a) { return sqrt(ddot(a, a)); }

static void spmv(const double *x, double *y) {
    int i;
    for (i = 0; i < n; i++) {
        uint64_t k, e = ip[i + 1];
        double s = 0.0;
        for (k = ip[i]; k < e; k++) s += dd[k] * x[ix[k]];
        y[i] = s;
    }
}

/* ------------------------------------------------------- tridiagonal top ev */
/* Largest eigenvalue of the symmetric tridiagonal matrix (al[0..m-1],
 * be[0..m-2]) by bisection on the Sturm sequence count. */
static double tridiag_max(const double *al, const double *be, int m) {
    double hi = 0.0, lo = 0.0, mid;
    int i, it;
    if (m == 1) return al[0];
    for (i = 0; i < m; i++) {
        double g = fabs(al[i]);
        if (i > 0) g += fabs(be[i - 1]);
        if (i < m - 1) g += fabs(be[i]);
        if (g > hi) hi = g;
        if (al[i] > lo) lo = al[i];
    }
    hi += 1e-12 * hi + 1e-300;
    for (it = 0; it < 120; it++) {
        double q;
        int neg = 0;
        mid = 0.5 * (lo + hi);
        if (hi - lo <= 1e-13 * hi) break;
        q = al[0] - mid;
        if (q < 0) neg++;
        for (i = 1; i < m; i++) {
            if (q == 0.0) q = 1e-300;
            q = al[i] - mid - be[i - 1] * be[i - 1] / q;
            if (q < 0) neg++;
        }
        if (neg >= m) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
}

/* --------------------------------------------------------- lambda_max (Lanczos) */
static double lam_max_lanczos(int max_steps) {
    double *V, *w, *al, *be;
    int j, i, m = 0, steps;
    double beta = 0.0, res, prev = 0.0;
    if (max_steps > n) max_steps = n;
    V = (double *)xmalloc(sizeof(double) * (size_t)max_steps * (size_t)n);
    w = (double *)xmalloc(sizeof(double) * (size_t)n);
    al = (double *)xmalloc(sizeof(double) * (size_t)max_steps);
    be = (double *)xmalloc(sizeof(double) * (size_t)max_steps);
    {
        unsigned long long s = 88172645463325252ULL;
        double nrm = 0.0;
        for (i = 0; i < n; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            V[i] = (double)(s >> 11) * (1.0 / 9007199254740992.0) - 0.5;
            nrm += V[i] * V[i];
        }
        nrm = sqrt(nrm);
        if (nrm > 0) for (i = 0; i < n; i++) V[i] /= nrm;
        else V[0] = 1.0;
    }
    for (j = 0; j < max_steps; j++) {
        double *vj = V + (size_t)j * n;
        double a;
        spmv(vj, w);
        a = ddot(w, vj);
        for (i = 0; i < n; i++) w[i] -= a * vj[i];
        if (j > 0) {
            double *vp = V + (size_t)(j - 1) * n;
            for (i = 0; i < n; i++) w[i] -= beta * vp[i];
        }
        {   /* one pass of classical Gram-Schmidt re-orthogonalisation */
            int k;
            for (k = 0; k <= j; k++) {
                double *vk = V + (size_t)k * n;
                double cc = ddot(w, vk);
                if (cc != 0.0) for (i = 0; i < n; i++) w[i] -= cc * vk[i];
            }
        }
        al[j] = a;
        beta = sqrt(ddot(w, w));
        m = j + 1;
        if (beta < 1e-12 * (fabs(a) + 1e-300) || j == max_steps - 1) break;
        be[j] = beta;
        {
            double *vn = V + (size_t)(j + 1) * n;
            double ib = 1.0 / beta;
            for (i = 0; i < n; i++) vn[i] = w[i] * ib;
        }
        /* every 8 steps check convergence of the top Ritz value */
        if (m >= 16 && (m % 8) == 0) {
            res = tridiag_max(al, be, m);
            if (res > 0 && res - prev <= 2e-4 * res) break;
            prev = res;
        }
    }
    res = tridiag_max(al, be, m);
    steps = m;
    (void)steps;
    free(V); free(w); free(al); free(be);
    return res;
}

/* ------------------------------------------------------------- chebyshev */
typedef double (*fun1)(double);

static double f_exp(double l) { return exp(-tt * l); }

static double f_phi(double l) {
    double x = tt * l;
    if (x < 1e-7) {
        double x2 = x * x;
        return tt * (1.0 - 0.5 * x + x2 / 6.0 - x2 * x / 24.0 + x2 * x2 / 120.0
                     - x2 * x2 * x / 720.0);
    }
    if (l == 0.0) return tt;
    return -expm1(-x) / l;
}

/* ---- minimal radix-2 complex FFT in extended precision ---- */
static void fft(long double *re, long double *im, int N) {
    int i, j, k, len;
    for (i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            long double t;
            t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (len = 2; len <= N; len <<= 1) {
        long double ang = -2.0L * (long double)M_PI / (long double)len;
        long double wr = cosl(ang), wi = sinl(ang);
        for (i = 0; i < N; i += len) {
            long double cr = 1.0L, ci = 0.0L;
            for (k = 0; k < len / 2; k++) {
                int a = i + k, b = i + k + len / 2;
                long double ur = re[a], ui = im[a];
                long double vr = re[b] * cr - im[b] * ci;
                long double vi = re[b] * ci + im[b] * cr;
                re[a] = ur + vr; im[a] = ui + vi;
                re[b] = ur - vr; im[b] = ui - vi;
                {
                    long double nr = cr * wr - ci * wi;
                    long double ni = cr * wi + ci * wr;
                    cr = nr; ci = ni;
                }
            }
        }
    }
}

/* Chebyshev coefficients c_k = (2/N) sum_j f_j cos(k*theta_j), theta_j =
 * pi(j+1/2)/N, for N a power of two, via the 2N-point FFT of the even
 * extension:  c_k = Re(H_k * exp(-i k pi/(2N))) / N,  c_0 halved. */
static void cheb_coeffs(const double *fv, int N, double *a) {
    int M = 2 * N, i, k;
    long double *re = (long double *)xmalloc(sizeof(long double) * (size_t)M);
    long double *im = (long double *)xmalloc(sizeof(long double) * (size_t)M);
    for (i = 0; i < N; i++) { re[i] = (long double)fv[i]; im[i] = 0.0L; }
    for (i = 0; i < N; i++) { re[N + i] = (long double)fv[N - 1 - i]; im[N + i] = 0.0L; }
    fft(re, im, M);
    for (k = 0; k < N; k++) {
        long double ph = (long double)M_PI * (long double)k / (long double)M;
        long double cp = cosl(ph), sp = sinl(ph);
        /* Re((re+i im)(cp - i sp)) = re*cp + im*sp */
        a[k] = (double)((re[k] * cp + im[k] * sp) / (long double)N);
    }
    a[0] *= 0.5;
    free(re); free(im);
}

/* Chebyshev coefficients of f on [0,Lam] (variable (2l/Lam)-1).
 * Returns the truncation index m and sets *cout to c[0..m]. */
static int cheb_series(fun1 f, double Lam, double tolc, double **cout) {
    int N, k, j, m = -1, attempt;
    double *a, *fv, D = tt * Lam, Dm = D > 1.0 ? D : 1.0, est;
    double Lg = log(2.0 / (tolc * sqrt(M_PI * Dm)));
    if (Lg < 1.0) Lg = 1.0;
    est = 1.35 * sqrt(Dm * Lg) + 24.0;
    if (est > 400000.0) est = 400000.0;
    N = 256;
    while ((double)N < est + 128.0 && N < (1 << 21)) N <<= 1;
    a = NULL;
    for (attempt = 0; attempt < 5; attempt++) {
        if (a) free(a);
        a = (double *)xmalloc(sizeof(double) * (size_t)N);
        fv = (double *)xmalloc(sizeof(double) * (size_t)N);
        for (j = 0; j < N; j++) {
            double th = M_PI * (j + 0.5) / (double)N;
            double l = Lam * (1.0 + cos(th)) * 0.5;
            fv[j] = f(l < 0.0 ? 0.0 : l);
        }
        cheb_coeffs(fv, N, a);
        {
            double acc = 0.0;
            m = -1;
            for (k = N - 1; k >= 0; k--) {
                acc += fabs(a[k]);
                if (acc > tolc) { m = k; break; }
            }
        }
        free(fv);
        if (m <= N - 128 || N >= (1 << 21)) break;
        N <<= 1;
    }
    if (m < 0) m = 0;
    if (m > N - 1) m = N - 1;
    *cout = a;
    return m;
}

/* Clenshaw evaluation of sum_{k=0}^{m} c_k T_k(A) x with A = (2L/Lam) - I.
 * y = result, wk = 3 work vectors of length n.  Returns -1 on a detected
 * blow-up (spectral interval too small), else 0. */
static int cheb_apply(const double *c, int m, double Lam, const double *x,
                      double *y, double **wk) {
    double xn, scale, lim, sumc = 0.0;
    int k, i;
    double *b1 = wk[0], *b2 = wk[1], *tmp = wk[2], *bn = wk[3];
    if (m < 0) { for (i = 0; i < n; i++) y[i] = 0.0; return 0; }
    for (k = 0; k <= m; k++) sumc += fabs(c[k]);
    if (m == 0) { for (i = 0; i < n; i++) y[i] = c[0] * x[i]; return 0; }
    for (i = 0; i < n; i++) { b1[i] = 0.0; b2[i] = 0.0; }
    xn = dnorm(x);
    scale = 4.0 / Lam;
    lim = 1e5 * (sumc * xn + 1e-300);
    for (k = m; k >= 1; k--) {
        spmv(b1, tmp);
        for (i = 0; i < n; i++)
            bn[i] = c[k] * x[i] + scale * tmp[i] - 2.0 * b1[i] - b2[i];
        { double *s = b2; b2 = b1; b1 = bn; bn = s; }
        if ((k & 31) == 0 && dnorm(b1) > lim) return -1;
    }
    spmv(b1, tmp);
    for (i = 0; i < n; i++)
        y[i] = c[0] * x[i] + scale * 0.5 * tmp[i] - b1[i] - b2[i];
    return 0;
}

/* Scaling-and-squaring: approximate f on [0, Lam/2^s] by a Chebyshev
 * polynomial p (degree m), then evaluate f(L) x as p(L)^(2^s) x, i.e.
 * apply p 2^s times.  Coefficients of exp(-t l / 2^s) are O(1) so the
 * Clenshaw recurrence is well conditioned.  Returns 0, or -1 on blow-up. */
static int cheb_apply_sq(const double *c, int m, double Lamh, const double *x,
                         double *y, double **wk, int s) {
    double xn = dnorm(x), lim;
    int k, i, reps = 1 << s;
    double sumc = 0.0;
    for (k = 0; k <= m; k++) sumc += fabs(c[k]);
    lim = 1e6 * (sumc * xn + 1e-300);
    if (cheb_apply(c, m, Lamh, x, y, wk) != 0) return -1;
    for (k = 1; k < reps; k++) {
        if (dnorm(y) > lim) return -1;
        /* y <- p(L) y : use wk[0..3] as scratch; copy y first */
        memcpy(wk[0], y, sizeof(double) * (size_t)n);
        if (cheb_apply(c, m, Lamh, wk[0], y, wk) != 0) return -1;
    }
    return 0;
}

/* Build the Chebyshev series of f on [0, Lam/2^s] with s chosen so that
 * t*Lam/2^s <= THETA.  Returns degree m; *sq receives s. */
static int cheb_series_scaled(fun1 f, double Lam, double tolc, double **cout, int *sq, double *LamOut) {
    int s = 0;
    double Lamh = Lam;
    while (tt * Lamh > THETA && s < 60) { Lamh *= 0.5; s++; }
    *sq = s;
    *LamOut = Lamh;
    return cheb_series(f, Lamh, tolc, cout);
}

/* Evaluate y = exp(-tL) b0 + t*phi1(-tL) b1 from the cached base-level series
 * on [0, Lh] (Lh = Lam/2^s, base step z = -tL/2^s), by s doubling steps:
 *   exp(2z)   = exp(z)^2
 *   phi1(2z)  = phi1(z) * (exp(z) + I) / 2
 * with P = (t/2^s) phi1(z) b1 this gives  P <- (P + exp(z) P)/2, and the
 * final P equals t phi1(-tL) b1.  Returns 0 or -1 on a detected blow-up. */
static double *gE, *gP, *gT;
static int apply_pair(const double *ce, int me, const double *cp, int mp,
                      double Lh, int s, const double *b0, const double *b1,
                      double *y, double **wk) {
    int k, i;
    double *E = gE, *P = gP, *t1 = gT;
    double n0 = dnorm(b0), n1 = dnorm(b1);
    if (n0 > 0.0) { if (cheb_apply(ce, me, Lh, b0, E, wk) != 0) return -1; }
    else for (i = 0; i < n; i++) E[i] = 0.0;
    if (n1 > 0.0 && tt > 0.0) { if (cheb_apply(cp, mp, Lh, b1, P, wk) != 0) return -1; }
    else for (i = 0; i < n; i++) P[i] = 0.0;
    for (k = 0; k < s; k++) {
        double lim = 1e6 * (dnorm(E) + dnorm(P) + 1e-300);
        /* P <- P + exp(z) P  (must use the OLD E) */
        if (cheb_apply(ce, me, Lh, P, t1, wk) != 0) return -1;
        for (i = 0; i < n; i++) P[i] += t1[i];
        memcpy(t1, E, sizeof(double) * (size_t)n);
        if (cheb_apply(ce, me, Lh, t1, E, wk) != 0) return -1;
        if (dnorm(E) + dnorm(P) > lim) return -1;
    }
    for (i = 0; i < n; i++) y[i] = E[i] + P[i];
    return 0;
}

/* ------------------------------------------------------------------- main */
static long jint(const char *s, const char *key) {
    const char *p = strstr(s, key);
    if (!p) die(7);
    p += strlen(key);
    while (*p == ' ' || *p == ':') p++;
    return strtol(p, NULL, 10);
}

static double jnum(const char *s, const char *key) {
    const char *p = strstr(s, key);
    if (!p) die(7);
    p += strlen(key);
    while (*p == ' ' || *p == ':') p++;
    return strtod(p, NULL);
}

int main(void) {
    char hdr[4200];
    unsigned char buf[4];
    unsigned int hlen;
    int requests, r, i;
    double Lam_inf, Lam, D;
    double *b0, *b1, *y, *res, *wk[4];
    double *ce = NULL, *cp = NULL;
    int me = -1, mp = -1, sq_e = 0, sq_p = 0;
    double Lh_e = 1.0, Lh_p = 1.0;
    double tol_e = 0.0, tol_p = 0.0;

    wrx("READY\n", 6);
    rdx(buf, 8);
    rdx(buf, 4);
    hlen = (unsigned int)buf[0] | ((unsigned int)buf[1] << 8) |
           ((unsigned int)buf[2] << 16) | ((unsigned int)buf[3] << 24);
    if (hlen > 4096) die(7);
    rdx(hdr, hlen);
    hdr[hlen] = 0;
    n = (int)jint(hdr, "\"n\":");
    nnz = jint(hdr, "\"nnz\":");
    requests = (int)jint(hdr, "\"requests\":");
    tt = jnum(hdr, "\"t\":");
    rtolv = jnum(hdr, "\"rtol\":");
    atolv = jnum(hdr, "\"atol\":");
    if (n < 1 || nnz < 0 || requests < 1) die(7);

    ip = (uint64_t *)xmalloc(sizeof(uint64_t) * (size_t)(n + 1));
    ix = (uint32_t *)xmalloc(sizeof(uint32_t) * (size_t)(nnz ? nnz : 1));
    dd = (double *)xmalloc(sizeof(double) * (size_t)(nnz ? nnz : 1));
    rdx(ip, sizeof(uint64_t) * (size_t)(n + 1));
    if (nnz) {
        rdx(ix, sizeof(uint32_t) * (size_t)nnz);
        rdx(dd, sizeof(double) * (size_t)nnz);
    }
    for (i = 0; i < 4; i++) wk[i] = (double *)xmalloc(sizeof(double) * (size_t)n);
    b0 = (double *)xmalloc(sizeof(double) * (size_t)n);
    b1 = (double *)xmalloc(sizeof(double) * (size_t)n);
    y = (double *)xmalloc(sizeof(double) * (size_t)n);
    res = (double *)xmalloc(sizeof(double) * (size_t)n);
    gE = (double *)xmalloc(sizeof(double) * (size_t)n);
    gP = (double *)xmalloc(sizeof(double) * (size_t)n);
    gT = (double *)xmalloc(sizeof(double) * (size_t)n);

    Lam_inf = 0.0;
    for (i = 0; i < n; i++) {
        uint64_t k, e = ip[i + 1];
        double s = 0.0;
        for (k = ip[i]; k < e; k++) s += fabs(dd[k]);
        if (s > Lam_inf) Lam_inf = s;
    }
    Lam = Lam_inf;
    D = tt * Lam_inf;
    if (D > 25.0 && n > 2) {
        double th = lam_max_lanczos(60);
        double cand = th * (1.0 + 3e-3);
        if (cand > 0.0 && cand < Lam) Lam = cand;
    }

    /* Coefficients depend only on (t, Lam, tolerance): build them once per
     * session and reuse for every request.  ||b||_2 <= sqrt(n), so the
     * tail tolerance atol/(sqrt(n)) is safe for every request. */
    {
        double nb = sqrt((double)n);
        if (nb < 1.0) nb = 1.0;
        tol_e = 0.15 * atolv / nb;
        tol_p = 0.15 * atolv / nb;
        if (tol_e <= 0.0) tol_e = 1e-18;
        if (tol_p <= 0.0) tol_p = 1e-18;
    }
    /* Build the cached series for the current spectral interval Lam. */
#define BUILD_SERIES() do { \
        if (tt > 0.0 && Lam > 0.0) { \
            sq_e = 0; \
            while (tt * Lam / (double)(1 << sq_e) > THETA && sq_e < 50) sq_e++; \
            Lh_e = Lam / (double)(1 << sq_e); Lh_p = Lh_e; \
            {   /* phi at the base level is (t/2^s) phi1(-t l / 2^s) */ \
                double save = tt; \
                tt = save / (double)(1 << sq_e); \
                mp = cheb_series(f_phi, Lh_p, tol_p, &cp); \
                tt = save; \
            } \
            me = cheb_series(f_exp, Lh_e, tol_e, &ce); \
        } \
    } while (0)

    BUILD_SERIES();
    for (r = 0; r < requests; r++) {
        int done = 0;
        rdx(b0, sizeof(double) * (size_t)n);
        rdx(b1, sizeof(double) * (size_t)n);
        if (tt <= 0.0) {
            memcpy(res, b0, sizeof(double) * (size_t)n);
            done = 1;
        } else if (Lam <= 0.0) {
            int i; for (i = 0; i < n; i++) res[i] = b0[i] + tt * b1[i];
            done = 1;
        }
        while (!done) {
            double n0 = dnorm(b0), n1 = dnorm(b1);
            double bound = 1.0001 * n0 + 1.0001 * tt * n1
                         + 50.0 * (tol_e * n0 + tol_p * n1);
            if (apply_pair(ce, me, cp, mp, Lh_e, sq_e, b0, b1, res, wk) == 0
                && dnorm(res) <= bound) {
                done = 1;
                break;
            }
            /* interval too small or numerics failed: use the rigorous one */
            if (Lam < Lam_inf) {
                Lam = Lam_inf;
                free(cp); free(ce); cp = ce = NULL;
                BUILD_SERIES();
                continue;
            }
            done = 1;   /* accept: nothing better is available */
        }
        wrx(res, sizeof(double) * (size_t)n);
    }
    (void)me; (void)mp;
    return 0;
}
