/*
 * famexp.c -- exponential propagation for symmetric PSD sparse operators.
 *
 *   y_j = exp(-t L) b0_j + t * phi1(-t L) b1_j ,  phi1(z) = sum z^k/(k+1)!
 *
 * FAMEXP2 streaming protocol (see API.md).  Single process, single thread.
 *
 * Method (chosen per session from the operator, t and the tolerance):
 *   A = t*L, c0 = b0, c1 = t*b1,  y = exp(-A) c0 + phi1(-A) c1
 *   - diagonal operator          : closed form, elementwise
 *   - small R = t*||L||inf      : truncated Taylor series on the (c0,c1) pair,
 *                                 v_{k+1} = c1 - A v_k, y = sum v_k/k!  (1 matvec/term)
 *   - otherwise                 : Chebyshev expansion of exp(-x) and phi1(-x) on
 *                                 [0, R] with R = t*lambda_max (lambda_max from a
 *                                 short Lanczos run, 5% inflated, capped by the
 *                                 rigorous Gershgorin bound t*||L||inf), applied
 *                                 to the two right-hand sides simultaneously.
 * Both iterative kernels stop adaptively on the max-norm of the last terms
 * against atol + rtol*||y||inf, with a safety factor and two consecutive hits.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ARENA_BYTES ((size_t)112 << 20)
#define KCAP 16000
#define TAYLOR_MAX_R 14.0

static char *arena;
static size_t arena_off;

static void *aalloc(size_t bytes)
{
    void *p = arena + arena_off;
    arena_off += (bytes + 63u) & ~(size_t)63u;
    return p;
}

static double wallclock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void read_exact(void *dst, size_t len)
{
    char *p = (char *)dst;
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(0, p + got, len - got);
        if (r > 0) { got += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        fprintf(stderr, "famexp: unexpected end of input\n");
        exit(2);
    }
}

static void write_all(const void *src, size_t len)
{
    const char *p = (const char *)src;
    size_t done = 0;
    while (done < len) {
        ssize_t r = write(1, p + done, len - done);
        if (r > 0) { done += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        fprintf(stderr, "famexp: write failed\n");
        exit(2);
    }
}

typedef struct {
    int n, nnz;
    const int *ptr;
    const uint32_t *idx;
    const double *val;
    double t, rtol, atol;
    int requests;
    int isdiag;
    const double *dg;          /* diagonal values when isdiag */
    double G;                  /* ||L||inf */
    double R;                  /* spectral bound of A = tL used by the kernel */
    int method;                /* 0 = Taylor, 1 = Chebyshev */
    int rigorous;              /* R already equals t*||L||inf */
    double *ca, *cg, *ctail;   /* Chebyshev coefficients and tail masses */
    int ncoef;
    double deadline;
} Prob;

typedef struct {
    double *A0, *A1, *B0, *B1, *C0, *C1, *M0, *M1;
} Work;

#if defined(__x86_64__) && defined(__GNUC__) && !defined(NO_CLONES)
#define HOT __attribute__((target_clones("avx2", "default")))
#else
#define HOT
#endif

static HOT void spmv1(const Prob *P, const double *restrict x, double *restrict y)
{
    const int n = P->n;
    const int *restrict ptr = P->ptr;
    const uint32_t *restrict idx = P->idx;
    const double *restrict val = P->val;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        const int e = ptr[i + 1];
        for (int k = ptr[i]; k < e; k++) s += val[k] * x[idx[k]];
        y[i] = s;
    }
}

static HOT void spmv2(const Prob *P, const double *restrict x0, const double *restrict x1,
                      double *restrict y0, double *restrict y1)
{
    const int n = P->n;
    const int *restrict ptr = P->ptr;
    const uint32_t *restrict idx = P->idx;
    const double *restrict val = P->val;
    for (int i = 0; i < n; i++) {
        double s0 = 0.0, s1 = 0.0;
        const int e = ptr[i + 1];
        for (int k = ptr[i]; k < e; k++) {
            const double a = val[k];
            const uint32_t j = idx[k];
            s0 += a * x0[j];
            s1 += a * x1[j];
        }
        y0[i] = s0;
        y1[i] = s1;
    }
}

/* ---------------------------------------------------------------- Chebyshev */

/* Chebyshev coefficients of f(x)=exp(-x) and g(x)=phi1(-x) on [0,R], k=0..N-1.
 * a_k = 2(-1)^k e^{-z} I_k(z), z=R/2 (Miller backward recurrence, normalised by
 * b_0 + 2 sum b_k = 1); g follows from x*g = 1 - e^{-x} by a stable downward
 * Chebyshev recurrence.  Cost O(K), K the decay index of the coefficients. */
static void cheb_coeffs(Prob *P, int N)
{
    const double R = P->R, z = 0.5 * R;
    int K = N + 64;
    if (z < 4.0e6 && K < (int)(2.0 * z) + 64) K = (int)(2.0 * z) + 64;
    double *bv = (double *)malloc(sizeof(double) * (size_t)(K + 2));
    if (!bv) { fprintf(stderr, "famexp: out of memory\n"); exit(2); }
    for (;;) {
        bv = (double *)realloc(bv, sizeof(double) * (size_t)(K + 2));
        if (!bv) { fprintf(stderr, "famexp: out of memory\n"); exit(2); }
        bv[K + 1] = 0.0;
        bv[K] = 1.0;
        for (int k = K; k >= 1; k--) {
            const double v = (2.0 * (double)k / z) * bv[k] + bv[k + 1];
            bv[k - 1] = v;
            if (v > 1e150) {
                for (int j = k - 1; j <= K + 1; j++) bv[j] *= 1e-150;
            }
        }
        double S = bv[0];
        for (int k = 1; k <= K; k++) S += 2.0 * bv[k];
        for (int k = 0; k <= K; k++) bv[k] /= S;
        if (bv[K] <= 1e-18 * fabs(bv[0]) || K >= 8000000) break;
        K *= 2;
    }
    double *ca = (double *)realloc(P->ca, sizeof(double) * (size_t)(N + 2));
    double *cg = (double *)realloc(P->cg, sizeof(double) * (size_t)(N + 2));
    double *ct = (double *)realloc(P->ctail, sizeof(double) * (size_t)(N + 2));
    if (!ca || !cg || !ct) { fprintf(stderr, "famexp: out of memory\n"); exit(2); }
    P->ca = ca; P->cg = cg; P->ctail = ct;
    ca[0] = bv[0];
    ca[N] = 0.0; ca[N + 1] = 0.0;
    for (int k = 1; k < N; k++) ca[k] = ((k & 1) ? -2.0 : 2.0) * bv[k];
    for (int k = 0; k <= N + 1; k++) cg[k] = 0.0;
    for (int k = N; k >= 2; k--)
        cg[k - 1] = (-4.0 / R) * ca[k] - 2.0 * cg[k] - cg[k + 1];
    cg[0] = 0.5 * ((4.0 / R) * (1.0 - ca[0]) - cg[1]);
    ct[N - 1] = 0.0;
    for (int k = N - 2; k >= 0; k--)
        ct[k] = ct[k + 1] + fabs(ca[k + 1]) + fabs(cg[k + 1]);
    P->ncoef = N;
    free(bv);
}

static void cheb_setup(Prob *P)
{
    int N = 512;
    if (P->R > 2000.0) N = 1024;
    cheb_coeffs(P, N);
}

/* returns 1 = converged, 2 = spectral amplification (interval too small), 3 = cap */
static int cheb_run(Prob *P, const double *c0, const double *c1, double *y, Work *W)
{
    const int n = P->n;
    const double R = P->R, s2 = 2.0 * P->t / R, s4 = 4.0 * P->t / R;
    const double atol = P->atol, rtol = P->rtol;
    double *A0 = W->A0, *A1 = W->A1, *B0 = W->B0, *B1 = W->B1;
    double *C0 = W->C0, *C1 = W->C1, *M0 = W->M0, *M1 = W->M1;
    double n0 = 0.0, n1 = 0.0, ymax = 0.0, tmax = 0.0, tprev = 1e300;
    int hits = 0;

    for (int i = 0; i < n; i++) {
        const double e0 = P->ca[0] * c0[i], e1 = P->cg[0] * c1[i];
        y[i] = e0 + e1;
        n0 += c0[i] * c0[i];
        n1 += c1[i] * c1[i];
        const double v = fabs(y[i]);
        if (v > ymax) ymax = v;
    }
    const double cn0 = n0, cn1 = n1;
    if (cn0 == 0.0 && cn1 == 0.0) return 1;

    spmv2(P, c0, c1, M0, M1);
    n0 = 0.0; n1 = 0.0;
    {
        const double a1 = P->ca[1], g1 = P->cg[1];
        for (int i = 0; i < n; i++) {
            const double u0 = s2 * M0[i] - c0[i], u1 = s2 * M1[i] - c1[i];
            B0[i] = u0; B1[i] = u1;
            const double e0 = a1 * u0, e1 = g1 * u1;
            y[i] += e0 + e1;
            n0 += u0 * u0; n1 += u1 * u1;
            double v = fabs(e0 + e1); if (v > tmax) tmax = v;
            v = fabs(y[i]); if (v > ymax) ymax = v;
        }
    }
    memcpy(A0, c0, sizeof(double) * (size_t)n);
    memcpy(A1, c1, sizeof(double) * (size_t)n);
    tprev = tmax;

    for (int k = 2; k < KCAP; k++) {
        if (k >= P->ncoef - 2) {
            const int N = P->ncoef * 2;
            if (N > 200000) return 3;
            cheb_coeffs(P, N);
        }
        spmv2(P, B0, B1, M0, M1);
        const double ck = P->ca[k], dk = P->cg[k];
        const double tfac = P->ctail[k] / (fabs(ck) + fabs(dk) + 1e-300);
        tmax = 0.0; n0 = 0.0; n1 = 0.0;
        for (int i = 0; i < n; i++) {
            const double u0 = s4 * M0[i] - 2.0 * B0[i] - A0[i];
            const double u1 = s4 * M1[i] - 2.0 * B1[i] - A1[i];
            C0[i] = u0; C1[i] = u1;
            const double e0 = ck * u0, e1 = dk * u1;
            y[i] += e0 + e1;
            n0 += u0 * u0; n1 += u1 * u1;
            double v = fabs(e0 + e1); if (v > tmax) tmax = v;
            v = fabs(y[i]); if (v > ymax) ymax = v;
        }
        double *tmp = A0; A0 = B0; B0 = C0; C0 = tmp;
        tmp = A1; A1 = B1; B1 = C1; C1 = tmp;
        if (n0 > 1.02 * cn0 || n1 > 1.02 * cn1) return 2;
        const double thr = atol + rtol * ymax;
        if (tmax * tfac <= 0.25 * thr && tmax <= 0.5 * tprev) hits++;
        else hits = 0;
        tprev = tmax;
        if (hits >= 2) return 1;
        if ((k & 7) == 0 && wallclock() > P->deadline) return 3;
    }
    return 3;
}

/* ------------------------------------------------------------------- Taylor */

static HOT void taylor_run(Prob *P, const double *c0, const double *c1, double *y, Work *W)
{
    const int n = P->n;
    const double R = P->R, atol = P->atol, rtol = P->rtol, tsc = P->t;
    double *w = W->A0, *tmp = W->M0;
    double ymax = 0.0, tmax = 0.0, tprev = 1e300;
    int hits = 0;
    memcpy(y, c0, sizeof(double) * (size_t)n);
    memcpy(w, c0, sizeof(double) * (size_t)n);
    for (int i = 0; i < n; i++) {
        const double v = fabs(y[i]);
        if (v > ymax) ymax = v;
    }
    /* w_0 = c0, w_1 = c1 - A c0, w_{k+1} = -A w_k/(k+1);  y = sum_k w_k */
    for (int k = 1; k <= KCAP; k++) {
        spmv1(P, w, tmp);
        tmax = 0.0;
        if (k == 1) {
            for (int i = 0; i < n; i++) {
                const double wn = c1[i] - tsc * tmp[i];
                w[i] = wn;
                y[i] += wn;
                double v = fabs(wn); if (v > tmax) tmax = v;
                v = fabs(y[i]); if (v > ymax) ymax = v;
            }
        } else {
            const double invk = tsc / (double)k;
            for (int i = 0; i < n; i++) {
                const double wn = -tmp[i] * invk;
                w[i] = wn;
                y[i] += wn;
                double v = fabs(wn); if (v > tmax) tmax = v;
                v = fabs(y[i]); if (v > ymax) ymax = v;
            }
        }
        const double thr = atol + rtol * ymax;
        const double rho = R / (double)(k + 1);
        if (rho < 0.5 && 2.0 * tmax <= 0.25 * thr && tmax <= 0.5 * tprev) hits++;
        else hits = 0;
        tprev = tmax;
        if (hits >= 2) break;
        if ((k & 7) == 0 && wallclock() > P->deadline) break;
    }
}

/* ----------------------------------------------------------- Lanczos lambda */

static int sturm_less(const double *d, const double *e, int k, double mu)
{
    int cnt = 0;
    double q = 1.0;
    for (int i = 0; i < k; i++) {
        double qi = d[i] - mu;
        if (i > 0) qi -= e[i - 1] * e[i - 1] / q;
        if (qi < 0.0) cnt++;
        q = qi;
        if (q > -1e-300 && q < 1e-300) q = (q < 0.0 ? -1e-300 : 1e-300);
    }
    return cnt;
}

static double tridiag_lmax(const double *d, const double *e, int k, double upper)
{
    double lo = -upper, hi = upper;
    for (int it = 0; it < 200; it++) {
        const double mid = 0.5 * (lo + hi);
        if (sturm_less(d, e, k, mid) < k) lo = mid; else hi = mid;
        if (hi - lo < 1e-12 * (fabs(hi) + 1e-30)) break;
    }
    return hi;
}

/* Largest Ritz value of a short Lanczos run on L (full reorthogonalisation). */
static double lanczos_lmax(Prob *P, int kmax, double *Q, double *wq)
{
    const int n = P->n;
    double *al = (double *)malloc(sizeof(double) * (size_t)kmax);
    double *be = (double *)malloc(sizeof(double) * (size_t)kmax);
    if (!al || !be) { fprintf(stderr, "famexp: out of memory\n"); exit(2); }
    unsigned long long seed = 88172645463325252ULL;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        const double v = (double)(seed >> 11) / 9007199254740992.0 - 0.5;
        Q[i] = v;
        nrm += v * v;
    }
    nrm = 1.0 / sqrt(nrm);
    for (int i = 0; i < n; i++) Q[i] *= nrm;

    int k = 0;
    double beta_prev = 0.0;
    for (int j = 0; j < kmax; j++) {
        const double *qj = Q + (size_t)j * n;
        spmv1(P, qj, wq);
        double a = 0.0;
        for (int i = 0; i < n; i++) a += qj[i] * wq[i];
        al[j] = a;
        for (int i = 0; i < n; i++) wq[i] -= a * qj[i];
        if (j > 0) {
            const double *qm = Q + (size_t)(j - 1) * n;
            for (int i = 0; i < n; i++) wq[i] -= beta_prev * qm[i];
        }
        /* one full reorthogonalisation pass */
        for (int l = 0; l <= j; l++) {
            const double *ql = Q + (size_t)l * n;
            double h = 0.0;
            for (int i = 0; i < n; i++) h += ql[i] * wq[i];
            for (int i = 0; i < n; i++) wq[i] -= h * ql[i];
        }
        double b2 = 0.0;
        for (int i = 0; i < n; i++) b2 += wq[i] * wq[i];
        const double b = sqrt(b2);
        k = j + 1;
        if (b < 1e-12 * (P->G + 1e-30) || j == kmax - 1) break;
        be[j] = b;
        beta_prev = b;
        double *qn = Q + (size_t)(j + 1) * n;
        const double inv = 1.0 / b;
        for (int i = 0; i < n; i++) qn[i] = wq[i] * inv;
    }
    double lam = (k > 0) ? tridiag_lmax(al, be, k, P->G) : P->G;
    free(al);
    free(be);
    return lam;
}

static void decide(Prob *P, double *Q, double *wq)
{
    const double RG = P->t * P->G;
    P->rigorous = 1;
    P->R = RG;
    if (RG <= TAYLOR_MAX_R) { P->method = 0; return; }
    P->method = 1;
    if (RG <= 600.0) { cheb_setup(P); return; }
    const double lam = lanczos_lmax(P, 24, Q, wq) * 1.05;
    double R = P->t * lam;
    if (!(R < RG)) R = RG; else P->rigorous = 0;
    P->R = R;
    if (R <= TAYLOR_MAX_R) P->method = 0;
    else { P->method = 1; cheb_setup(P); }
}

/* ------------------------------------------------------------------- solve */

static void solve(Prob *P, const double *b0, const double *b1, double *y, Work *W)
{
    const int n = P->n;
    const double t = P->t;
    if (t == 0.0) { memcpy(y, b0, sizeof(double) * (size_t)n); return; }
    if (P->isdiag) {
        const double *d = P->dg;
        for (int i = 0; i < n; i++) {
            const double a = t * d[i];
            if (a == 0.0) y[i] = b0[i] + t * b1[i];
            else y[i] = exp(-a) * b0[i] + (-expm1(-a) / a) * t * b1[i];
        }
        return;
    }
    double *c1 = W->C0;
    for (int i = 0; i < n; i++) c1[i] = t * b1[i];
    if (P->method == 0) {
        taylor_run(P, b0, c1, y, W);
        return;
    }
    int status = cheb_run(P, b0, c1, y, W);
    if (status == 2 && !P->rigorous) {
        P->R = t * P->G;
        P->rigorous = 1;
        cheb_setup(P);
        status = cheb_run(P, b0, c1, y, W);
    }
}

/* -------------------------------------------------------------------- main */

static const char *jfind(const char *s, const char *key)
{
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p && *p != ':') p++;
    if (*p == ':') p++;
    return p;
}

static double jnum(const char *s, const char *key)
{
    const char *p = jfind(s, key);
    if (!p) { fprintf(stderr, "famexp: missing metadata field %s\n", key); exit(2); }
    return strtod(p, NULL);
}

static int selftest(void)
{
    double w[2] = {0.0, 0.0};
    double x[2] = {1.0, 2.0};
    Prob P;
    memset(&P, 0, sizeof P);
    P.n = 2;
    int ptr[3] = {0, 1, 2};
    uint32_t idx[2] = {0, 1};
    double val[2] = {1.0, 2.0};
    P.ptr = ptr; P.idx = idx; P.val = val;
    spmv1(&P, x, w);
    if (fabs(w[0] - 1.0) > 1e-15 || fabs(w[1] - 4.0) > 1e-15) return 1;
    if (fabs(exp(-1.0) - 0.36787944117144233) > 1e-15) return 1;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--selftest") == 0) return selftest();

    arena = (char *)malloc(ARENA_BYTES);
    if (!arena) { fprintf(stderr, "famexp: arena allocation failed\n"); return 2; }
    memset(arena, 0, ARENA_BYTES);   /* pre-fault: input independent */

    write_all("READY\n", 6);

    const double t0 = wallclock();
    char head[12];
    read_exact(head, 12);
    if (memcmp(head, "FAMEXP2\n", 8) != 0) {
        fprintf(stderr, "famexp: bad magic\n");
        return 2;
    }
    uint32_t jlen;
    memcpy(&jlen, head + 8, 4);
    if (jlen > 4096) { fprintf(stderr, "famexp: header too long\n"); return 2; }
    char *js = (char *)aalloc((size_t)jlen + 1);
    read_exact(js, jlen);
    js[jlen] = '\0';

    Prob P;
    memset(&P, 0, sizeof P);
    P.n = (int)jnum(js, "n");
    P.nnz = (int)jnum(js, "nnz");
    P.requests = (int)jnum(js, "requests");
    P.t = jnum(js, "t");
    P.rtol = jnum(js, "rtol");
    P.atol = jnum(js, "atol");
    const int n = P.n, nnz = P.nnz;
    if (n < 1 || n > 120000 || nnz < 0 || nnz > 1000000) {
        fprintf(stderr, "famexp: size out of range\n");
        return 2;
    }
    P.deadline = t0 + (P.requests > 1 ? 120.0 : 11.0);

    uint64_t *ip = (uint64_t *)aalloc(sizeof(uint64_t) * (size_t)(n + 1));
    read_exact(ip, sizeof(uint64_t) * (size_t)(n + 1));
    int *ptr = (int *)ip;
    for (int i = 0; i <= n; i++) ptr[i] = (int)ip[i];
    P.ptr = ptr;
    uint32_t *idx = (uint32_t *)aalloc(sizeof(uint32_t) * (size_t)(nnz + 1));
    read_exact(idx, sizeof(uint32_t) * (size_t)nnz);
    P.idx = idx;
    double *val = (double *)aalloc(sizeof(double) * (size_t)(nnz + 1));
    read_exact(val, sizeof(double) * (size_t)nnz);
    P.val = val;

    /* Gershgorin bound and diagonal detection */
    double G = 0.0;
    int diagrows = 0;
    double *dg = (double *)aalloc(sizeof(double) * (size_t)n);
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        int self = 0;
        double dv = 0.0;
        const int e = ptr[i + 1];
        for (int k = ptr[i]; k < e; k++) {
            const double a = val[k];
            s += fabs(a);
            if (idx[k] == (uint32_t)i) { self = 1; dv = a; }
        }
        if (s > G) G = s;
        dg[i] = dv;
        if (self && e - ptr[i] == 1) diagrows++;
    }
    P.G = G;
    P.dg = dg;
    P.isdiag = (nnz == n && diagrows == n) || nnz == 0;
    if (nnz == 0) for (int i = 0; i < n; i++) dg[i] = 0.0;

    Work W;
    const size_t vlen = sizeof(double) * (size_t)n;
    W.A0 = (double *)aalloc(vlen); W.A1 = (double *)aalloc(vlen);
    W.B0 = (double *)aalloc(vlen); W.B1 = (double *)aalloc(vlen);
    W.C0 = (double *)aalloc(vlen); W.C1 = (double *)aalloc(vlen);
    W.M0 = (double *)aalloc(vlen); W.M1 = (double *)aalloc(vlen);
    double *Q = (double *)aalloc(vlen * 32);
    double *b0 = (double *)aalloc(vlen);
    double *b1 = (double *)aalloc(vlen);
    double *y = (double *)aalloc(vlen);

    if (!P.isdiag) decide(&P, Q, W.A0);

    for (int r = 0; r < P.requests; r++) {
        read_exact(b0, vlen);
        read_exact(b1, vlen);
        solve(&P, b0, b1, y, &W);
        write_all(y, vlen);
    }
    return 0;
}
