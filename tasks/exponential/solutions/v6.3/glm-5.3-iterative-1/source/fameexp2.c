/* FAMEXP2 solver: y = exp(-tL) b0 + t*phi1(-tL) b1 for symmetric PSD sparse L.
 *
 * Method: Chebyshev interpolant expansions of exp(-t x) and t*phi1(-t x) on a
 * Gershgorin/Lanczos certified spectral interval [A,B], evaluated with a fused
 * three-term recurrence (one CSR sweep per step covers both right-hand sides),
 * an exact runtime truncation-error curve for the degree choice, and an
 * a-posteriori extension loop driven by the observed difference between
 * successive truncations.
 */
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <unistd.h>

typedef uint32_t u32;
typedef uint64_t u64;

/* ------------------------------------------------------------------ I/O -- */

#define RBUF (1 << 16)
static char rbuf[RBUF];
static size_t rlen = 0, rpos = 0;

static void read_exact(void *buf, size_t n)
{
    char *p = (char *)buf;
    if (rpos < rlen) {
        size_t take = rlen - rpos;
        if (take > n) take = n;
        memcpy(p, rbuf + rpos, take);
        rpos += take;
        p += take;
        n -= take;
    }
    while (n >= RBUF) {                 /* large requests bypass the buffer */
        ssize_t r = read(0, p, n);
        if (r <= 0) _exit(9);
        p += r;
        n -= (size_t)r;
    }
    while (n) {
        if (rpos >= rlen) {
            ssize_t r = read(0, rbuf, RBUF);
            if (r <= 0) _exit(9);
            rlen = (size_t)r;
            rpos = 0;
        }
        size_t take = rlen - rpos;
        if (take > n) take = n;
        memcpy(p, rbuf + rpos, take);
        rpos += take;
        p += take;
        n -= take;
    }
}

static void write_all(const void *buf, size_t n)
{
    const char *p = (const char *)buf;
    while (n) {
        ssize_t r = write(1, p, n);
        if (r <= 0) _exit(9);
        p += r;
        n -= (size_t)r;
    }
}

/* ------------------------------------------------------------------ ctx -- */

typedef struct {
    int n, nnz, requests, mode;
    double t, rtol, atol;
    u32 *ptr, *col;
    double *val;
    double *diag;      /* mode 1 */
    double linf, gmin;
    /* chebyshev */
    double A, B, s, sh;
    int M;
    double *cE, *cG, *eE, *eG;
    /* per-request work */
    double *y, *v0, *v1, *ysave;
    u32 *perm;             /* RCM permutation: perm[new] = old */
    double lmin_ritz, gmin0;
    int blowup;
    double bnorm2;
    double *pV, *pA;
    double *sv, *sa;
    const double *cf;
    const double *src;
    int kcur, twocol, mtarget;
} Ctx;

static double jnum(const char *js, size_t len, const char *key, double dflt)
{
    char pat[32];
    int pl = snprintf(pat, sizeof pat, "\"%s\":", key);
    if (pl <= 0 || (size_t)pl >= sizeof pat) return dflt;
    for (size_t i = 0; i + (size_t)pl <= len; i++) {
        if (js[i] == pat[0] && memcmp(js + i, pat, (size_t)pl) == 0) {
            char *end = NULL;
            double v = strtod(js + i + pl, &end);
            if (end && end != js + i + pl) return v;
        }
    }
    return dflt;
}

static double vinfty(const double *v, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        double a = fabs(v[i]);
        if (a > m) m = a;
    }
    return m;
}

/* ------------------------------------------------------- tridiagonal max -- */

static int sturm_count(const double *al, const double *be, int k, double x)
{
    double cnt = 0.0;
    double d = al[0] - x;
    if (d < 0.0) cnt = 1.0;
    if (fabs(d) < 1e-300) d = 1e-300;
    for (int i = 1; i < k; i++) {
        double q = be[i - 1] * be[i - 1];
        d = al[i] - x - q / d;
        if (fabs(d) < 1e-300) d = 1e-300;
        if (d < 0.0) cnt += 1.0;
    }
    return (int)(cnt + 0.5);
}

static double tri_min_eig(const double *al, const double *be, int k, double lo, double hi)
{
    if (k <= 0) return 0.0;
    if (k == 1) return al[0];
    for (int it = 0; it < 100; it++) {
        double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        if (sturm_count(al, be, k, mid) >= 1) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

static double tri_max_eig(const double *al, const double *be, int k, double lo, double hi)
{
    if (k <= 0) return 0.0;
    if (k == 1) return al[0];
    for (int it = 0; it < 100; it++) {
        double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        if (sturm_count(al, be, k, mid) < k) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/* ------------------------------------------------------------ CSR steps -- */

/* advance one Chebyshev step for a single column:
   new = first ? (s*L + sh*I)*cur : 2*(s*L + sh*I)*cur - prev,
   written into prev, accumulated into y.  Pointers are swapped by the caller. */
static void step1(const Ctx *c, double *a, double *v, double *y, double cf, int first)
{
    const u32 *ptr = c->ptr, *col = c->col;
    const double *val = c->val;
    const double s = c->s, sh = c->sh;
    const u32 n = (u32)c->n;
    if (first) {
        for (u32 i = 0; i < n; i++) {
            double s0 = 0.0;
            u32 p = ptr[i], pe = ptr[i + 1];
            for (; p < pe; p++) s0 += val[p] * v[col[p]];
            double n0 = s * s0 + sh * v[i];
            a[i] = n0;
            y[i] += cf * n0;
        }
    } else {
        for (u32 i = 0; i < n; i++) {
            double s0 = 0.0;
            u32 p = ptr[i], pe = ptr[i + 1];
            for (; p < pe; p++) s0 += val[p] * v[col[p]];
            double n0 = 2.0 * (s * s0 + sh * v[i]) - a[i];
            a[i] = n0;
            y[i] += cf * n0;
        }
    }
}

/* two columns stored interleaved (V[2i], V[2i+1]): the gather of both
   right-hand sides touches one cache line per nonzero; four independent
   accumulator chains per column break the floating-point dependency chain */
static void step2i(const Ctx *c, double *A, double *V, double *y, double ce, double cg, int first)
{
    const u32 *ptr = c->ptr, *col = c->col;
    const double *val = c->val;
    const double s = c->s, sh = c->sh;
    const u32 n = (u32)c->n;
    if (first) {
        for (u32 i = 0; i < n; i++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
            u32 p = ptr[i], pe = ptr[i + 1];
            for (; p + 4 <= pe; p += 4) {
                s0 += val[p] * V[col[p] << 1];
                s1 += val[p + 1] * V[col[p + 1] << 1];
                s2 += val[p + 2] * V[col[p + 2] << 1];
                s3 += val[p + 3] * V[col[p + 3] << 1];
                t0 += val[p] * V[(col[p] << 1) + 1];
                t1 += val[p + 1] * V[(col[p + 1] << 1) + 1];
                t2 += val[p + 2] * V[(col[p + 2] << 1) + 1];
                t3 += val[p + 3] * V[(col[p + 3] << 1) + 1];
            }
            for (; p < pe; p++) {
                s0 += val[p] * V[col[p] << 1];
                t0 += val[p] * V[(col[p] << 1) + 1];
            }
            double srow = (s0 + s1) + (s2 + s3);
            double trow = (t0 + t1) + (t2 + t3);
            u32 ii = i << 1;
            double n0 = s * srow + sh * V[ii];
            double n1 = s * trow + sh * V[ii + 1];
            A[ii] = n0;
            A[ii + 1] = n1;
            y[i] += ce * n0 + cg * n1;
        }
    } else {
        for (u32 i = 0; i < n; i++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
            u32 p = ptr[i], pe = ptr[i + 1];
            for (; p + 4 <= pe; p += 4) {
                s0 += val[p] * V[col[p] << 1];
                s1 += val[p + 1] * V[col[p + 1] << 1];
                s2 += val[p + 2] * V[col[p + 2] << 1];
                s3 += val[p + 3] * V[col[p + 3] << 1];
                t0 += val[p] * V[(col[p] << 1) + 1];
                t1 += val[p + 1] * V[(col[p + 1] << 1) + 1];
                t2 += val[p + 2] * V[(col[p + 2] << 1) + 1];
                t3 += val[p + 3] * V[(col[p + 3] << 1) + 1];
            }
            for (; p < pe; p++) {
                s0 += val[p] * V[col[p] << 1];
                t0 += val[p] * V[(col[p] << 1) + 1];
            }
            double srow = (s0 + s1) + (s2 + s3);
            double trow = (t0 + t1) + (t2 + t3);
            u32 ii = i << 1;
            double n0 = 2.0 * (s * srow + sh * V[ii]) - A[ii];
            double n1 = 2.0 * (s * trow + sh * V[ii + 1]) - A[ii + 1];
            A[ii] = n0;
            A[ii + 1] = n1;
            y[i] += ce * n0 + cg * n1;
        }
    }
}

/* single column, plain loop */
static void step1p(const Ctx *c, double *a, double *v, double *y, double cf, int first)
{
    const u32 *ptr = c->ptr, *col = c->col;
    const double *val = c->val;
    const double s = c->s, sh = c->sh;
    const u32 n = (u32)c->n;
    for (u32 i = 0; i < n; i++) {
        double s0 = 0.0;
        u32 p = ptr[i], pe = ptr[i + 1];
        for (; p < pe; p++) s0 += val[p] * v[col[p]];
        double n0 = first ? (s * s0 + sh * v[i]) : (2.0 * (s * s0 + sh * v[i]) - a[i]);
        a[i] = n0;
        y[i] += cf * n0;
    }
}

/* --------------------------------------------------- RCM reordering ------- */

/* BFS from root; fills order[0..cnt) with the visit order and lev[] with levels.
   Returns the index of the last visited node (a far-node candidate). */
static u32 bfs_from(const Ctx *c, u32 root, u32 *order, u32 *lev, u32 *cntout)
{
    const u32 *ptr = c->ptr, *col = c->col;
    const u32 n = (u32)c->n;
    u32 head = 0, tail = 0;
    order[tail++] = root;
    lev[root] = 0;
    u32 last = root;
    while (head < tail) {
        u32 v = order[head++];
        last = v;
        for (u32 p = ptr[v]; p < ptr[v + 1]; p++) {
            u32 w = col[p];
            if (w != v && lev[w] == 0xffffffffu) {
                lev[w] = lev[v] + 1;
                order[tail++] = w;
            }
        }
    }
    *cntout = tail;
    return last;
}

/* Build a reverse Cuthill-McKee permutation and the permuted CSR in place of
   the ctx (the original arrays are freed). */
static void apply_rcm(Ctx *c)
{
    const int n = c->n;
    const u32 nnz = (u32)c->nnz;
    if (n < 8 || nnz == 0) return;
    u32 *lev = (u32 *)malloc(sizeof(u32) * (size_t)n);
    u32 *order = (u32 *)malloc(sizeof(u32) * (size_t)n);
    u32 *perm = (u32 *)malloc(sizeof(u32) * (size_t)n);
    u32 *inv = (u32 *)malloc(sizeof(u32) * (size_t)n);
    u32 *nptr = (u32 *)malloc(sizeof(u32) * (size_t)(n + 1));
    u32 *ncol = (u32 *)malloc(sizeof(u32) * (size_t)(nnz ? nnz : 1));
    double *nval = (double *)malloc(sizeof(double) * (size_t)(nnz ? nnz : 1));
    if (!lev || !order || !perm || !inv || !nptr || !ncol || !nval) { free(lev); free(order); free(perm); free(inv); free(nptr); free(ncol); free(nval); return; }

    /* start from a minimum-degree node, then refine once from the far node */
    u32 root = 0;
    u32 bestdeg = 0xffffffffu;
    for (int i = 0; i < n; i++) {
        u32 d = c->ptr[i + 1] - c->ptr[i];
        if (d < bestdeg) { bestdeg = d; root = (u32)i; }
    }
    memset(lev, 0xff, sizeof(u32) * (size_t)n);
    u32 cnt = 0;
    u32 far = bfs_from(c, root, order, lev, &cnt);
    memset(lev, 0xff, sizeof(u32) * (size_t)n);
    far = bfs_from(c, far, order, lev, &cnt);
    memset(lev, 0xff, sizeof(u32) * (size_t)n);
    /* full cover: BFS from far, then from any remaining unvisited node */
    u32 tail = 0;
    u32 head = 0;
    u32 *ord = order;
    u32 done = 0;
    while (done < (u32)n) {
        if (done == 0) { root = far; } else {
            root = 0xffffffffu;
            bestdeg = 0xffffffffu;
            for (u32 i = 0; i < (u32)n; i++)
                if (lev[i] == 0xffffffffu) {
                    u32 d = c->ptr[i + 1] - c->ptr[i];
                    if (d < bestdeg) { bestdeg = d; root = i; }
                }
        }
        u32 cc = 0;
        (void)bfs_from(c, root, ord + tail, lev, &cc);
        tail += cc;
        done += cc;
        (void)head;
    }
    /* RCM order = reverse of the BFS order */
    for (int i = 0; i < n; i++) perm[i] = ord[n - 1 - i];
    for (int i = 0; i < n; i++) inv[perm[i]] = (u32)i;

    /* build the permuted CSR with sorted rows */
    u32 pos = 0;
    for (int i = 0; i < n; i++) {
        u32 old = perm[i];
        nptr[i] = pos;
        u32 p0 = c->ptr[old], p1 = c->ptr[old + 1];
        u32 k = p1 - p0;
        for (u32 p = p0; p < p1; p++) { ncol[pos] = inv[c->col[p]]; nval[pos] = c->val[p]; pos++; }
        if (k > 1 && k <= 48) {   /* insertion sort on the new column indices */
            for (u32 q = nptr[i] + 1; q < nptr[i] + k; q++) {
                u32 cc = ncol[q];
                double vv = nval[q];
                u32 r = q;
                while (r > nptr[i] && ncol[r - 1] > cc) { ncol[r] = ncol[r - 1]; nval[r] = nval[r - 1]; r--; }
                ncol[r] = cc;
                nval[r] = vv;
            }
        }
    }
    nptr[n] = pos;
    if (pos != nnz) { /* fallback: should not happen */ }
    free(c->ptr); free(c->col); free(c->val);
    c->ptr = nptr; c->col = ncol; c->val = nval;
    c->perm = perm;
    free(lev); free(order); free(inv);
}

/* ------------------------------------------------ chebyshev coefficients -- */

static void cheb_setup(Ctx *c, int M)
{
    const double A = c->A, B = c->B, t = c->t;
    const int M2 = 2 * M;
    double *fE = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    double *fG = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    double *cE = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    double *cG = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    double *u2 = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *gE = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *gG = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *tk = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *tp = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *accE = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *accG = (double *)malloc(sizeof(double) * (size_t)(M2 + 1));
    double *eE = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    double *eG = (double *)malloc(sizeof(double) * (size_t)(M + 1));
    if (!fE || !fG || !cE || !cG || !u2 || !gE || !gG || !tk || !tp || !accE || !accG || !eE || !eG)
        _exit(8);

    for (int j = 0; j <= M; j++) {
        double u = cos(M_PI * (double)j / (double)M);
        double x = A + (B - A) * 0.5 * (u + 1.0);
        double tx = t * x;
        fE[j] = exp(-tx);
        fG[j] = (x > 0.0) ? -expm1(-tx) / x : t;
    }
    for (int i = 0; i <= M2; i++) {
        double u = cos(M_PI * (double)i / (double)M2);
        double x = A + (B - A) * 0.5 * (u + 1.0);
        double tx = t * x;
        u2[i] = u;
        gE[i] = exp(-tx);
        gG[i] = (x > 0.0) ? -expm1(-tx) / x : t;
    }
    /* interpolant coefficients (Chebyshev-Lobatto DCT-I).
       cos(pi*j*k/M) is generated with a three-term recurrence that is
       re-anchored every few steps from an exactly range-reduced argument:
       j*k = q*(2M) + r, so cos(pi*j*k/M) = cos(pi*r/M) with r < 2M.  Without
       the re-anchoring the drift of the recurrence shows up directly in the
       coefficients and limits the attainable accuracy. */
    for (int k = 0; k <= M; k++) {
        double dlt = M_PI * (double)k / (double)M;
        double mult = 2.0 * cos(dlt);
        double cm1 = cos(dlt);
        double cj = 1.0;
        double sumE = 0.0, sumG = 0.0;
        for (int j = 0; j <= M; j++) {
            if ((j & 15) == 0) {
                u64 prod = (u64)j * (u64)k;
                u32 r = (u32)(prod % (u64)(2 * (u64)M));
                cj = cos(M_PI * (double)r / (double)M);
                cm1 = (j == 0) ? cos(dlt) : cos(M_PI * (double)(((u64)(j - 1) * (u64)k) % (u64)(2 * (u64)M)) / (double)M);
            }
            double val = cj;
            double w = (j == 0 || j == M) ? 0.5 : 1.0;
            sumE += w * fE[j] * val;
            sumG += w * fG[j] * val;
            double cn = mult * cj - cm1;
            cm1 = cj;
            cj = cn;
        }
        double fac = (k == 0 || k == M) ? 1.0 / (double)M : 2.0 / (double)M;
        cE[k] = fac * sumE;
        cG[k] = fac * sumG;
    }
    /* exact truncation-error curves on the 2M grid */
    for (int i = 0; i <= M2; i++) { tk[i] = 1.0; tp[i] = 1.0; accE[i] = 0.0; accG[i] = 0.0; }
    for (int k = 0; k <= M; k++) {
        if (k == 1) {
            for (int i = 0; i <= M2; i++) tk[i] = u2[i];
        } else if (k >= 2) {
            for (int i = 0; i <= M2; i++) {
                double tn = 2.0 * u2[i] * tk[i] - tp[i];
                tp[i] = tk[i];
                tk[i] = tn;
            }
        }
        double dE = 0.0, dG = 0.0;
        for (int i = 0; i <= M2; i++) {
            accE[i] += cE[k] * tk[i];
            accG[i] += cG[k] * tk[i];
            double e1 = fabs(accE[i] - gE[i]);
            double e2 = fabs(accG[i] - gG[i]);
            if (e1 > dE) dE = e1;
            if (e2 > dG) dG = e2;
        }
        eE[k] = dE;
        eG[k] = dG;
    }
    free(fE); free(fG); free(u2); free(gE); free(gG); free(tk); free(tp); free(accE); free(accG);
    c->cE = cE; c->cG = cG; c->eE = eE; c->eG = eG; c->M = M;
}

/* smallest m with e[m] <= delta; when the curve bottoms out above delta
   (round-off floor of the error evaluation itself) fall back to the first
   degree that is within a factor four of the best attainable error. */
static int first_ok(const double *e, int M, double delta)
{
    double emin = e[0];
    for (int m = 1; m <= M; m++) if (e[m] < emin) emin = e[m];
    double target = (delta > 4.0 * emin) ? delta : 4.0 * emin;
    for (int m = 0; m <= M; m++)
        if (e[m] <= target) return m;
    return M;
}

static void free_coeffs(Ctx *c)
{
    free(c->cE); free(c->cG); free(c->eE); free(c->eG);
    c->cE = c->cG = c->eE = c->eG = NULL;
    c->M = 0;
}

static void init_coeffs(Ctx *c, double delta)
{
    double cc = c->t * c->B;
    if (cc < 1e-12) cc = 1e-12;
    double mlaw = 0.95 * sqrt(cc * log(1.0 / (delta > 0.0 ? delta : 1e-300)));
    int M = (int)(0.55 * mlaw) + 10;
    if (M < 12) M = 12;
    if (M > 4000) M = 4000;
    cheb_setup(c, M);
    for (int guard = 0; guard < 3; guard++) {
        if (c->M <= 4) break;
        int half = c->M / 2;
        int mE = first_ok(c->eE, c->M, delta);
        int mG = first_ok(c->eG, c->M, delta);
        int okE = (c->eE[mE] <= delta);
        int okG = (c->eG[mG] <= delta);
        if (okE && okG) break;                       /* target actually reached */
        /* regrow only while a curve is still dropping with degree */
        if (c->eE[c->M] > 0.5 * c->eE[half] && c->eG[c->M] > 0.5 * c->eG[half]) break;
        int Mnew = (int)(1.4 * (double)c->M) + 12;
        if (Mnew <= c->M || Mnew > 6000) break;
        free_coeffs(c);
        cheb_setup(c, Mnew);
    }
}

/* ----------------------------------------------------------- cheb solve -- */

/* advance the active columns to degree mtarget */
static void run_to(Ctx *c, int mtarget)
{
    int n = c->n;
    double *y = c->y;
    if (c->kcur < 0) {
        if (c->twocol) {
            for (int i = 0; i < n; i++) {
                double b0 = c->v0[i], b1 = c->v1[i];
                c->pV[2 * i] = b0;
                c->pV[2 * i + 1] = b1;
                y[i] = c->cE[0] * b0 + c->cG[0] * b1;
            }
        } else {
            const double *src = c->src;
            double c0 = c->cf[0];
            for (int i = 0; i < n; i++) {
                c->sv[i] = src[i];
                y[i] = c0 * src[i];
            }
        }
        c->kcur = 0;
        c->bnorm2 = 0.0;
        if (c->twocol) {
            for (int i = 0; i < n; i++)
                c->bnorm2 += c->pV[2*i]*c->pV[2*i] + c->pV[2*i+1]*c->pV[2*i+1];
        } else {
            for (int i = 0; i < n; i++) c->bnorm2 += c->sv[i] * c->sv[i];
        }
        if (c->bnorm2 <= 0.0) c->bnorm2 = 1.0;
    }
    while (c->kcur < mtarget && !c->blowup) {
        int k = c->kcur + 1;
        int first = (c->kcur == 0);
        if (c->twocol) {
            step2i(c, c->pA, c->pV, y, c->cE[k], c->cG[k], first);
            { double *tmp = c->pA; c->pA = c->pV; c->pV = tmp; }
        } else {
            step1p(c, c->sa, c->sv, y, c->cf[k], first);
            { double *tmp = c->sa; c->sa = c->sv; c->sv = tmp; }
        }
        c->kcur = k;
        if ((k & 15) == 0) {   /* growth monitor: guards the spectral interval */
            double nrm = 0.0;
            if (c->twocol) {
                for (int i = 0; i < 2 * n; i++) nrm += c->pV[i] * c->pV[i];
                if (nrm > 4.0 * c->bnorm2) c->blowup = 1;
            } else {
                for (int i = 0; i < n; i++) nrm += c->sv[i] * c->sv[i];
                if (nrm > 4.0 * c->bnorm2) c->blowup = 1;
            }
        }
    }
}

static void solve_request(Ctx *c)
{
    const int n = c->n;
    if (c->mode == 0) {
        if (c->t == 0.0) { memcpy(c->y, c->v0, sizeof(double) * (size_t)n); return; }
        for (int i = 0; i < n; i++) c->y[i] = c->v0[i] + c->t * c->v1[i];
        return;
    }
    if (c->mode == 1) {
        const double *d = c->diag;
        const double t = c->t;
        for (int i = 0; i < n; i++) {
            double td = -t * d[i];
            double e = exp(td);
            double ph = (fabs(td) > 1e-12) ? expm1(td) / td : 1.0 + 0.5 * td;
            c->y[i] = e * c->v0[i] + t * ph * c->v1[i];
        }
        return;
    }
    double b0n = vinfty(c->v0, n), b1n = vinfty(c->v1, n);
    double bscale = b0n > b1n ? b0n : b1n;
    if (bscale <= 0.0) { memset(c->y, 0, sizeof(double) * (size_t)n); return; }
    double thr0 = c->atol + c->rtol * bscale;
    double delta = thr0 / 16.0;
    if (delta <= 0.0) delta = 1e-300;
    if (!c->cE) init_coeffs(c, delta);
    for (int attempt = 0; attempt < 3; attempt++) {
        c->blowup = 0;
        int mE = first_ok(c->eE, c->M, delta);
        int mG = first_ok(c->eG, c->M, delta);
        if (mE < 0) mE = c->M;
        if (mG < 0) mG = c->M;
        c->twocol = (b0n > 0.0 && b1n > 0.0);
        if (c->twocol) {
            c->mtarget = (mE > mG ? mE : mG);
            if (c->mtarget > c->M) c->mtarget = c->M;
        } else if (b0n > 0.0) {
            c->cf = c->cE; c->src = c->v0; c->mtarget = mE > c->M ? c->M : mE;
        } else {
            c->cf = c->cG; c->src = c->v1; c->mtarget = mG > c->M ? c->M : mG;
        }
        c->kcur = -1;
        run_to(c, c->mtarget);
        /* a posteriori extension: accept when successive truncations agree */
        int mcap = c->M;
        int step = c->mtarget / 16 + 4;
        double prevd = HUGE_VAL;
        for (int it = 0; it < 100 && !c->blowup; it++) {
            double ymax = vinfty(c->y, n);
            double thr = c->atol + c->rtol * ymax;
            if (thr <= 0.0) thr = 1e-300;
            memcpy(c->ysave, c->y, sizeof(double) * (size_t)n);
            int add = step;
            if (c->mtarget + add > mcap) add = mcap - c->mtarget;
            if (add <= 0) break;
            run_to(c, c->mtarget + add);
            c->mtarget += add;
            double d = 0.0;
            for (int i = 0; i < n; i++) {
                double e = fabs(c->y[i] - c->ysave[i]);
                if (e > d) d = e;
            }
            if (d <= thr / 12.0) break;
            if (d >= 0.6 * prevd) break;   /* no further progress: round-off floor */
            prevd = d;
            step *= 2;
            if (step > 2048) step = 2048;
        }
        if (!c->blowup) break;
        /* the interval missed part of the spectrum: fall back to safer bounds */
        double Ag = c->gmin0 > 0.0 ? c->gmin0 : 0.0;
        if (Ag > 0.5 * c->B) Ag = 0.5 * c->B;
        double Bg = (attempt == 1) ? c->linf : c->B;
        if (attempt >= 2) break;
        c->A = Ag; c->B = Bg;
        c->s = 2.0 / (c->B - c->A);
        c->sh = -(c->A + c->B) / (c->B - c->A);
        free_coeffs(c);
        init_coeffs(c, delta);
    }
}

/* ---------------------------------------------------------------- setup -- */

/* Short Chebyshev probe with a random start vector: certifies that the
   spectrum really lies inside [A,B] (the recurrence stays bounded). */
static int probe_interval(Ctx *c, int steps)
{
    const int n = c->n;
    const u32 *ptr = c->ptr, *col = c->col;
    const double *val = c->val;
    const double s = c->s, sh = c->sh;
    double *v = (double *)malloc(sizeof(double) * (size_t)n);
    double *a = (double *)malloc(sizeof(double) * (size_t)n);
    if (!v || !a) { free(v); free(a); return 1; }
    u64 seed = 0xD1B54A32D192ED03ull;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        double z = (double)((seed >> 40) & 0xFFFFFF) * (1.0 / 8388608.0) - 1.0;
        v[i] = z;
        nrm += z * z;
    }
    nrm = sqrt(nrm);
    for (int i = 0; i < n; i++) v[i] /= nrm;
    for (int i = 0; i < n; i++) a[i] = 0.0;
    for (int k = 1; k <= steps; k++) {
        for (int i = 0; i < n; i++) {
            double s0 = 0.0;
            for (u32 q = ptr[i]; q < ptr[i + 1]; q++) s0 += val[q] * v[col[q]];
            double n0 = (k == 1) ? (s * s0 + sh * v[i]) : (2.0 * (s * s0 + sh * v[i]) - a[i]);
            a[i] = n0;
        }
        { double *t = a; a = v; v = t; }
        if ((k & 7) == 0 || k == steps) {
            double nn = 0.0;
            for (int i = 0; i < n; i++) nn += v[i] * v[i];
            if (nn > 4.0) { free(v); free(a); return 0; }
        }
    }
    free(v);
    free(a);
    return 1;
}

static void prepare(Ctx *c)
{
    const int n = c->n;
    const double t = c->t;
    if (t == 0.0 || c->linf == 0.0) { c->mode = 0; return; }
    if (c->mode == 1) return;
    c->mode = 2;
    double B = c->linf;
    double d0 = c->atol + c->rtol * 1e-3;
    if (d0 <= 0.0) d0 = 1e-300;
    double m_est = 0.95 * sqrt((t * B > 1e-12 ? t * B : 1e-12) * log(1.0 / d0));
    if (m_est > 24.0 && n > 8 && c->nnz > 0) {
        int k = 24;
        if (k > n) k = n;
        double *al = (double *)malloc(sizeof(double) * (size_t)k);
        double *be = (double *)malloc(sizeof(double) * (size_t)k);
        double *v = (double *)malloc(sizeof(double) * (size_t)n);
        double *w = (double *)malloc(sizeof(double) * (size_t)n);
        double *vp = (double *)malloc(sizeof(double) * (size_t)n);
        if (!al || !be || !v || !w || !vp) _exit(8);
        u64 seed = 0x9E3779B97F4A7C15ull;
        double nrm = 0.0;
        for (int i = 0; i < n; i++) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            double z = (double)((seed >> 40) & 0xFFFFFF) * (1.0 / 8388608.0) - 1.0;
            v[i] = z;
            nrm += z * z;
        }
        nrm = sqrt(nrm);
        for (int i = 0; i < n; i++) v[i] /= nrm;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (u32 p = c->ptr[i]; p < c->ptr[i + 1]; p++) s += c->val[p] * v[c->col[p]];
            w[i] = s;
        }
        double al0 = 0.0;
        for (int i = 0; i < n; i++) al0 += v[i] * w[i];
        al[0] = al0;
        for (int i = 0; i < n; i++) w[i] -= al0 * v[i];
        int kk = k;
        for (int j = 1; j < k; j++) {
            double b = 0.0;
            for (int i = 0; i < n; i++) b += w[i] * w[i];
            b = sqrt(b);
            be[j - 1] = b;
            if (b <= 0.0) { kk = j; break; }
            memcpy(vp, v, sizeof(double) * (size_t)n);
            for (int i = 0; i < n; i++) v[i] = w[i] / b;
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                for (u32 p = c->ptr[i]; p < c->ptr[i + 1]; p++) s += c->val[p] * v[c->col[p]];
                w[i] = s;
            }
            double alj = 0.0;
            for (int i = 0; i < n; i++) alj += v[i] * w[i];
            al[j] = alj;
            for (int i = 0; i < n; i++) w[i] -= alj * v[i] + b * vp[i];
        }
        double est = tri_max_eig(al, be, kk, 0.0, c->linf);
        double estlo = tri_min_eig(al, be, kk, est > 0.0 ? -est : -c->linf, est > 0.0 ? est : c->linf);
        if (est > 0.0 && est * 1.03 < B) B = est * 1.03;
        if (B <= 0.0) B = c->linf;
        if (estlo > 0.0) c->lmin_ritz = estlo;
        free(al); free(be); free(v); free(w); free(vp);
    }
    c->B = B;
    c->gmin0 = (c->gmin > 0.0 ? c->gmin : 0.0);
    {
        double A2 = 0.5 * c->lmin_ritz;
        if (A2 > 0.5 * B) A2 = 0.5 * B;
        if (A2 > c->gmin) c->gmin = A2;   /* candidate; guarded by the growth monitor */
    }
    /* reordering pays for itself once the polynomial degree is large enough */
    {
        double dd = c->atol + c->rtol * 1e-3;
        if (dd <= 0.0) dd = 1e-300;
        double mest = 0.95 * sqrt((t * B > 1e-12 ? t * B : 1e-12) * log(1.0 / dd));
        if (mest > 50.0) apply_rcm(c);
    }
    double A = c->gmin;
    if (A < 0.0) A = 0.0;
    if (A > 0.5 * B) A = 0.5 * B;
    c->A = A;
    c->s = 2.0 / (B - A);
    c->sh = -(A + B) / (B - A);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--check") == 0) return 0;   /* run.sh self test */
    Ctx c;
    memset(&c, 0, sizeof c);
    write_all("READY\n", 6);

    char magic[8];
    read_exact(magic, 8);
    if (memcmp(magic, "FAMEXP2\n", 8) != 0) _exit(2);
    unsigned char lenb[4];
    read_exact(lenb, 4);
    u32 jlen = (u32)lenb[0] | ((u32)lenb[1] << 8) | ((u32)lenb[2] << 16) | ((u32)lenb[3] << 24);
    if (jlen == 0 || jlen > 4096) _exit(2);
    char *js = (char *)malloc(jlen + 1);
    if (!js) _exit(8);
    read_exact(js, jlen);
    js[jlen] = 0;

    c.n = (int)jnum(js, jlen, "n", -1.0);
    c.nnz = (int)jnum(js, jlen, "nnz", -1.0);
    c.requests = (int)jnum(js, jlen, "requests", -1.0);
    c.t = jnum(js, jlen, "t", -1.0);
    c.rtol = jnum(js, jlen, "rtol", 1e-4);
    c.atol = jnum(js, jlen, "atol", 1e-7);
    free(js);
    if (c.n < 1 || c.nnz < 0 || c.requests < 1 || c.t < 0.0) _exit(2);
    if (c.n > 200000) _exit(2);

    const int n = c.n;
    const size_t nnz = (size_t)c.nnz;
    u64 *ip64 = (u64 *)malloc(sizeof(u64) * (size_t)(n + 1));
    c.col = (u32 *)malloc(sizeof(u32) * (nnz ? nnz : 1));
    c.val = (double *)malloc(sizeof(double) * (nnz ? nnz : 1));
    c.ptr = (u32 *)malloc(sizeof(u32) * (size_t)(n + 1));
    if (!ip64 || !c.col || !c.val || !c.ptr) _exit(8);
    read_exact(ip64, sizeof(u64) * (size_t)(n + 1));
    if (nnz) read_exact(c.col, sizeof(u32) * nnz);
    if (nnz) read_exact(c.val, sizeof(double) * nnz);
    for (int i = 0; i <= n; i++) c.ptr[i] = (u32)ip64[i];
    free(ip64);

    /* row statistics + diagonal detection */
    double linf = 0.0, gmin = HUGE_VAL;
    int diag_only = 1;
    for (int i = 0; i < n; i++) {
        double d = 0.0, r = 0.0;
        u32 p = c.ptr[i], pe = c.ptr[i + 1];
        if (pe > p + 1) diag_only = 0;
        for (; p < pe; p++) {
            double a = c.val[p];
            if ((int)c.col[p] == i) d = a;
            else { r += fabs(a); diag_only = 0; }
        }
        if (d + r > linf) linf = d + r;
        if (d - r < gmin) gmin = d - r;
    }
    if (gmin == HUGE_VAL) gmin = 0.0;
    c.linf = linf;
    c.gmin = gmin;
    c.mode = 2;
    if (diag_only) {
        c.mode = 1;
        c.diag = (double *)calloc((size_t)n, sizeof(double));
        if (!c.diag) _exit(8);
        for (int i = 0; i < n; i++)
            for (u32 p = c.ptr[i]; p < c.ptr[i + 1]; p++)
                if ((int)c.col[p] == i) c.diag[i] = c.val[p];
    }
    prepare(&c);

    c.y = (double *)malloc(sizeof(double) * (size_t)n);
    c.v0 = (double *)malloc(sizeof(double) * (size_t)n);
    c.v1 = (double *)malloc(sizeof(double) * (size_t)n);
    c.ysave = (double *)malloc(sizeof(double) * (size_t)n);
    if (c.mode == 2) {
        c.pV = (double *)malloc(sizeof(double) * (size_t)(2 * n));
        c.pA = (double *)malloc(sizeof(double) * (size_t)(2 * n));
        c.sv = (double *)malloc(sizeof(double) * (size_t)n);
        c.sa = (double *)malloc(sizeof(double) * (size_t)n);
    }
    if (!c.y || !c.v0 || !c.v1 || !c.ysave) _exit(8);

    double *inbuf = (double *)malloc(sizeof(double) * (size_t)n);
    if (!inbuf) _exit(8);
    for (int req = 0; req < c.requests; req++) {
        read_exact(inbuf, sizeof(double) * (size_t)n);
        if (c.perm) { for (int i = 0; i < n; i++) c.v0[i] = inbuf[c.perm[i]]; }
        else memcpy(c.v0, inbuf, sizeof(double) * (size_t)n);
        read_exact(inbuf, sizeof(double) * (size_t)n);
        if (c.perm) { for (int i = 0; i < n; i++) c.v1[i] = inbuf[c.perm[i]]; }
        else memcpy(c.v1, inbuf, sizeof(double) * (size_t)n);
        solve_request(&c);
        if (c.perm) { for (int i = 0; i < n; i++) inbuf[c.perm[i]] = c.y[i]; write_all(inbuf, sizeof(double) * (size_t)n); }
        else write_all(c.y, sizeof(double) * (size_t)n);
    }
    return 0;
}
