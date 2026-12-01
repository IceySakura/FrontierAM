/* conic.c -- convex conic QP solver.
 *
 *   minimize  (1/2) x'Px + q'x + c0
 *   subject to  Ax + s = b,  s in K
 *
 * solved with a primal-dual interior point method applied to the homogeneous
 * self-dual embedding:
 *   P x + A'z + q tau  = 0
 *   A x + s  - b tau   = 0
 *   q'x + b'z + kappa  = 0
 *   s in K, z in K*, tau,kappa >= 0,  <s,z> = tau*kappa = 0
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#include "npz.h"
#include "ldl.h"

#define MAXNN 200000000

double g_xbias = 1;
double g_gam = 1.0;
static int g_verbose_only = 1;
double g_sigmin = 1e-8;
double g_regx = 1e-10, g_regz = 1e-10, g_minpiv = 1e-8, g_eta = 0.99;

double g_minstep = 1e300; int g_minj = -1; double g_minv = 0, g_mindv = 0;

static double nowsec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void *xmem(size_t n)
{
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "conic: out of memory (%zu)\n", n); exit(2); }
    return p;
}

/* ------------------------------------------------------------------ problem */

enum { CONE_ZERO, CONE_NONNEG, CONE_SOC, CONE_PSD, CONE_EXP };

typedef struct {
    int type, dim, start, width;
    double nu;
} Cone;

typedef struct {
    int n, m, ncone;
    int *Pp, *Pi; double *Pv; int nnzP;      /* upper triangle of P, CSC */
    int *Ap, *Ai; double *Av;                /* A, CSC (m x n) */
    double *q, *b;
    double c0;
    Cone *cones;
    char name[128];
} Prob;

/* ------------------------------------------------------------ tiny dense LA */

static void dsymm_mul(int d, const double *A, const double *B, double *C)
{
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int k = 0; k < d; k++) s += A[i * d + k] * B[k * d + j];
            C[i * d + j] = s;
        }
    }
}

/* C = A A' (row-major) */
static void dmmulAT(int d, const double *A, double *C)
{
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double t = 0.0;
            for (int k = 0; k < d; k++) t += A[i * d + k] * A[j * d + k];
            C[i * d + j] = t;
        }
    }
}

/* C = A' B (row-major) */
static void dmmulT(int d, const double *A, const double *B, double *C)
{
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double t = 0.0;
            for (int k = 0; k < d; k++) t += A[k * d + i] * B[k * d + j];
            C[i * d + j] = t;
        }
    }
}

/* Cholesky A = L L' (A stored row-major, lower triangle of L returned). 0=ok */
static int dchol(int d, const double *A, double *L)
{
    memset(L, 0, sizeof(double) * (size_t)d * (size_t)d);
    for (int i = 0; i < d; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * d + j];
            for (int k = 0; k < j; k++) s -= L[i * d + k] * L[j * d + k];
            if (i == j) {
                if (!(s > 1e-300)) return -1;
                L[i * d + i] = sqrt(s);
            } else {
                L[i * d + j] = s / L[j * d + j];
            }
        }
    }
    return 0;
}

/* solve L y = b with L lower triangular (row-major) */
static void dlow_solve(int d, const double *L, double *b)
{
    for (int i = 0; i < d; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * d + k] * b[k];
        b[i] = s / L[i * d + i];
    }
}

/* solve L' y = b */
static void dlow_solveT(int d, const double *L, double *b)
{
    for (int i = d - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < d; k++) s -= L[k * d + i] * b[k];
        b[i] = s / L[i * d + i];
    }
}

/* Jacobi eigenvalue decomposition of a symmetric d x d matrix (row-major).
 * Returns eigenvectors (columns) in V and eigenvalues in w.  0 = ok. */
static int djacobi_eig(int d, double *A, double *V, double *w)
{
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) V[i * d + j] = (i == j) ? 1.0 : 0.0;
        w[i] = A[i * d + i];
    }
    double *B = (double *)xmem(sizeof(double) * (size_t)d * (size_t)d);
    memcpy(B, A, sizeof(double) * (size_t)d * (size_t)d);
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int i = 0; i < d; i++)
            for (int j = i + 1; j < d; j++) off += B[i * d + j] * B[i * d + j];
        if (off <= 1e-30) break;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = B[p * d + q];
                if (fabs(apq) < 1e-300) continue;
                double app = B[p * d + p], aqq = B[q * d + q];
                double theta = (aqq - app) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) /
                           (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0);
                double s = t * c;
                for (int k = 0; k < d; k++) {
                    double bpk = B[p * d + k], bqk = B[q * d + k];
                    B[p * d + k] = c * bpk - s * bqk;
                    B[q * d + k] = s * bpk + c * bqk;
                }
                for (int k = 0; k < d; k++) {
                    double bkp = B[k * d + p], bkq = B[k * d + q];
                    B[k * d + p] = c * bkp - s * bkq;
                    B[k * d + q] = s * bkp + c * bkq;
                }
                for (int k = 0; k < d; k++) {
                    double vkp = V[k * d + p], vkq = V[k * d + q];
                    V[k * d + p] = c * vkp - s * vkq;
                    V[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    for (int i = 0; i < d; i++) w[i] = B[i * d + i];
    free(B);
    return 0;
}

/* ------------------------------------------------------------ svec helpers */
/* svec: upper triangle column by column, off-diagonals scaled by sqrt(2). */

static void smat(int d, const double *v, double *X)
{
    memset(X, 0, sizeof(double) * (size_t)d * (size_t)d);
    int p = 0;
    for (int col = 0; col < d; col++) {
        for (int row = 0; row <= col; row++) {
            double val = v[p++];
            if (row != col) val /= sqrt(2.0);
            X[row * d + col] = val;
            X[col * d + row] = val;
        }
    }
}

static void svec(int d, const double *X, double *v)
{
    int p = 0;
    for (int col = 0; col < d; col++) {
        for (int row = 0; row <= col; row++) {
            double val = X[row * d + col];
            if (row != col) val *= sqrt(2.0);
            v[p++] = val;
        }
    }
}

/* ------------------------------------------------------------------ loader */

static int getint(const NpyArr *a, size_t idx)
{
    if (a->dtype == NPY_I32) return (int)((int32_t *)a->data)[idx];
    if (a->dtype == NPY_I64) return (int)((int64_t *)a->data)[idx];
    if (a->dtype == NPY_I16) return (int)((int16_t *)a->data)[idx];
    return 0;
}

static NpyArr *findarr(NpyArr *a, int n, const char *name)
{
    for (int i = 0; i < n; i++) if (!strcmp(a[i].name, name)) return &a[i];
    return NULL;
}

static void json_skip(const char **p) { while (**p == ' ') (*p)++; }

/* read a JSON number; *p advanced */
static double json_num(const char **p)
{
    json_skip(p);
    char *e;
    double v = strtod(*p, &e);
    *p = e;
    return v;
}

/* find "key" at the top level of a flat JSON object */
static const char *json_find(const char *s, const char *key)
{
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (!p) return NULL;
    p += strlen(pat);
    json_skip(&p);
    if (*p != ':') return NULL;
    p++;
    json_skip(&p);
    return p;
}

static int load_problem(const char *path, Prob *pb, int *err)
{
    *err = 0;
    NpyArr *arr; int na;
    if (npz_read(path, &arr, &na) != 0) { *err = 1; return -1; }
    NpyArr *hq = findarr(arr, na, "q"), *hb = findarr(arr, na, "b");
    NpyArr *Pd = findarr(arr, na, "P_data"), *Pi_ = findarr(arr, na, "P_indices"),
           *Pp_ = findarr(arr, na, "P_indptr"), *Ps = findarr(arr, na, "P_shape");
    NpyArr *Ad = findarr(arr, na, "A_data"), *Ai_ = findarr(arr, na, "A_indices"),
           *Ap_ = findarr(arr, na, "A_indptr"), *As = findarr(arr, na, "A_shape");
    NpyArr *mj = findarr(arr, na, "metadata_json");
    if (!hq || !hb || !Ad || !Ai_ || !Ap_ || !As || !mj) { *err = 1; return -1; }
    pb->n = (int)hq->count;
    pb->m = (int)hb->count;
    int pn = (int)Ps->count >= 1 ? getint(Ps, 0) : pb->n;
    int pm = (int)Ps->count >= 2 ? getint(Ps, 1) : pb->n;
    int an = getint(As, 1), am = getint(As, 0);   /* A_shape = (m, n) */
    if (pn != pb->n || pm != pb->n || an != pb->n || am != pb->m) { *err = 1; return -1; }

    /* metadata */
    if (mj->dtype != NPY_U32) { *err = 1; return -1; }
    {
        const uint32_t *u = (const uint32_t *)mj->data;
        size_t len = mj->count * mj->strlen;
        char *s = (char *)xmem(len + 1);
        for (size_t i = 0; i < len; i++) s[i] = (char)(u[i] < 128 ? u[i] : '?');
        s[len] = 0;
        /* trim trailing NULs/spaces */
        while (len > 0 && (s[len - 1] == 0 || s[len - 1] == ' ')) { s[--len] = 0; }
        const char *p = json_find(s, "cones");
        pb->cones = NULL; pb->ncone = 0;
        if (p && *p == '[') {
            p++;
            int cap = 8;
            pb->cones = (Cone *)xmem(sizeof(Cone) * (size_t)cap);
            json_skip(&p);
            while (*p == '{') {
                p++;
                const char *ct = json_find(p, "type");
                const char *cd = json_find(p, "dim");
                if (!ct || !cd) break;
                json_skip(&ct);
                char tname[32];
                int ti = 0;
                if (*ct == '"') {
                    ct++;
                    while (*ct && *ct != '"' && ti < 31) tname[ti++] = *ct++;
                    tname[ti] = 0;
                } else tname[0] = 0;
                int dim = (int)json_num(&cd);
                int type = -1;
                if (!strcmp(tname, "zero")) type = CONE_ZERO;
                else if (!strcmp(tname, "nonnegative")) type = CONE_NONNEG;
                else if (!strcmp(tname, "soc")) type = CONE_SOC;
                else if (!strcmp(tname, "psd")) type = CONE_PSD;
                else if (!strcmp(tname, "exponential")) type = CONE_EXP;
                if (type < 0 || dim <= 0) break;
                if (pb->ncone >= cap) {
                    cap *= 2;
                    pb->cones = (Cone *)realloc(pb->cones, sizeof(Cone) * (size_t)cap);
                    if (!pb->cones) { *err = 1; return -1; }
                }
                Cone *c = &pb->cones[pb->ncone++];
                c->type = type; c->dim = dim;
                c->width = (type == CONE_PSD) ? dim * (dim + 1) / 2 : dim;
                c->start = 0;
                c->nu = (type == CONE_PSD) ? (double)c->width
                      : (type == CONE_SOC) ? 1.0
                      : (type == CONE_EXP) ? 1.0
                      : (type == CONE_NONNEG) ? (double)c->width : 0.0;
                if (type == CONE_EXP && dim != 3) { *err = 1; return -1; }
                if (type == CONE_SOC && dim < 2) { *err = 1; return -1; }
                while (*p && *p != '}') p++;
                if (*p == '}') p++;
                json_skip(&p);
                if (*p == ',') { p++; json_skip(&p); }
            }
        }
        /* objective_offset */
        const char *co = json_find(s, "objective_offset");
        pb->c0 = co ? json_num(&co) : 0.0;
        if (!isfinite(pb->c0)) pb->c0 = 0.0;
        const char *nm = json_find(s, "name");
        if (nm && *nm == '"') {
            nm++;
            int ti = 0;
            while (*nm && *nm != '"' && ti < 126) pb->name[ti++] = *nm++;
            pb->name[ti] = 0;
        }
        free(s);
    }
    if (pb->ncone == 0) { *err = 1; return -1; }
    {
        int tot = 0;
        for (int i = 0; i < pb->ncone; i++) { pb->cones[i].start = tot; tot += pb->cones[i].width; }
        if (tot != pb->m) { *err = 1; return -1; }
    }

    pb->q = (double *)xmem(sizeof(double) * (size_t)pb->n);
    pb->b = (double *)xmem(sizeof(double) * (size_t)pb->m);
    for (int i = 0; i < pb->n; i++) pb->q[i] = ((double *)hq->data)[i];
    for (int i = 0; i < pb->m; i++) pb->b[i] = ((double *)hb->data)[i];

    /* A: CSC with duplicate handling */
    {
        int nnz = (int)Ad->count;
        pb->Ap = (int *)xmem(sizeof(int) * (size_t)(pb->n + 1));
        pb->Ai = (int *)xmem(sizeof(int) * (size_t)(nnz > 0 ? nnz : 1));
        pb->Av = (double *)xmem(sizeof(double) * (size_t)(nnz > 0 ? nnz : 1));
        for (int j = 0; j <= pb->n; j++) pb->Ap[j] = getint(Ap_, j);
        if (pb->Ap[0] != 0 || pb->Ap[pb->n] != nnz) { *err = 1; return -1; }
        int t = 0;
        for (int p = 0; p < nnz; p++) {
            int r = getint(Ai_, p);
            double v = ((double *)Ad->data)[p];
            if (r < 0 || r >= pb->m) { *err = 1; return -1; }
            pb->Ai[t] = r; pb->Av[t] = v; t++;
        }
        pb->nnzP = 0;
        (void)t;
    }
    /* P (optional) */
    {
        int nnz = Pd ? (int)Pd->count : 0;
        int *pp = (int *)xmem(sizeof(int) * (size_t)(pb->n + 1));
        int *pi = (int *)xmem(sizeof(int) * (size_t)(nnz > 0 ? nnz : 1));
        double *pv = (double *)xmem(sizeof(double) * (size_t)(nnz > 0 ? nnz : 1));
        if (Pd) {
            for (int j = 0; j <= pb->n; j++) pp[j] = getint(Pp_, j);
            if (pp[0] != 0 || pp[pb->n] != nnz) { *err = 1; return -1; }
            for (int p = 0; p < nnz; p++) {
                int r = getint(Pi_, p);
                if (r < 0 || r >= pb->n) { *err = 1; return -1; }
                pi[p] = r; pv[p] = ((double *)Pd->data)[p];
            }
        } else {
            for (int j = 0; j <= pb->n; j++) pp[j] = 0;
        }
        /* extract the upper triangle with duplicate summing, column-major */
        int cap = nnz > 0 ? nnz : 1;
        pb->Pp = (int *)xmem(sizeof(int) * (size_t)(pb->n + 1));
        pb->Pi = (int *)xmem(sizeof(int) * (size_t)cap);
        pb->Pv = (double *)xmem(sizeof(double) * (size_t)cap);
        int t = 0;
        pb->Pp[0] = 0;
        for (int j = 0; j < pb->n; j++) {
            for (int p = pp[j]; p < pp[j + 1]; p++) {
                int i = pi[p];
                if (i > j) continue;
                if (t >= cap) { cap = cap * 2 + 8; pb->Pi = realloc(pb->Pi, sizeof(int) * (size_t)cap);
                                pb->Pv = realloc(pb->Pv, sizeof(double) * (size_t)cap); }
                pb->Pi[t] = i; pb->Pv[t] = pv[p]; t++;
            }
            /* sort rows within the column, merging duplicates */
            int s = pb->Pp[j], e = t;
            for (int a = s + 1; a < e; a++) {
                int v = pb->Pi[a]; double vv = pb->Pv[a];
                int b = a - 1;
                while (b >= s && pb->Pi[b] > v) { pb->Pi[b + 1] = pb->Pi[b]; pb->Pv[b + 1] = pb->Pv[b]; b--; }
                pb->Pi[b + 1] = v; pb->Pv[b + 1] = vv;
            }
            int u = s;
            for (int a = s; a < e; a++) {
                if (u > a && pb->Pi[u - 1] == pb->Pi[a]) pb->Pv[u - 1] += pb->Pv[a];
                else { pb->Pi[u] = pb->Pi[a]; pb->Pv[u] = pb->Pv[a]; u++; }
            }
            t = u;
            pb->Pp[j + 1] = t;
        }
        pb->nnzP = t;
        free(pp); free(pi); free(pv);
    }
    npz_free(arr, na);
    return 0;
}

static void free_problem(Prob *pb)
{
    free(pb->Pp); free(pb->Pi); free(pb->Pv);
    free(pb->Ap); free(pb->Ai); free(pb->Av);
    free(pb->q); free(pb->b); free(pb->cones);
}


/* ------------------------------------------------------------------- KKT */

typedef struct {
    Prob *pb;
    int N;                    /* n + m */
    int *Kp, *Ki;             /* upper triangle CSC of the KKT (original order) */
    int nnzK;
    double *Kv, *Kr;          /* true values and regularized values */
    Ldl *F;
    int *xdiag, *zdiag;       /* entry index of the diagonal entries */
    /* dense cone blocks */
    int ndense;
    int *dblk, *doff;
    double *hs;
    double *rhs, *dsol, *dwrk, *r2, *r3;
} Kkt;

static int kkt_setup(Prob *pb, Kkt *K)
{
    int n = pb->n, m = pb->m;
    int N = n + m;
    K->pb = pb;
    K->N = N;
    int nnzA = pb->Ap[n];
    /* row structure of A (CSR): columns and values per row */
    int *rp = (int *)xmem(sizeof(int) * (size_t)(m + 1));
    int *rc = (int *)xmem(sizeof(int) * (size_t)(nnzA > 0 ? nnzA : 1));
    int *rvi = (int *)xmem(sizeof(int) * (size_t)(nnzA > 0 ? nnzA : 1));  /* CSC index */
    for (int p = 0; p < nnzA; p++) rp[pb->Ai[p] + 1]++;
    for (int i = 0; i < m; i++) rp[i + 1] += rp[i];
    {
        int *f = (int *)xmem(sizeof(int) * (size_t)m);
        memcpy(f, rp, sizeof(int) * (size_t)m);
        for (int j = 0; j < n; j++)
            for (int p = pb->Ap[j]; p < pb->Ap[j + 1]; p++) {
                int i = pb->Ai[p];
                rc[f[i]] = j;
                rvi[f[i]] = p;
                f[i]++;
            }
        free(f);
    }

    long long nnz = 0;
    for (int j = 0; j < n; j++) nnz += pb->Pp[j + 1] - pb->Pp[j];
    nnz += n;   /* diagonals (always present) */
    nnz += nnzA;
    K->ndense = 0;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        if (cn->type == CONE_ZERO || cn->type == CONE_NONNEG) nnz += cn->width;
        else { nnz += (long long)cn->width * (cn->width + 1) / 2; K->ndense++; }
    }
    if (nnz > MAXNN) return -1;
    K->nnzK = (int)nnz;
    K->Kp = (int *)xmem(sizeof(int) * (size_t)(N + 1));
    K->Ki = (int *)xmem(sizeof(int) * (size_t)nnz);
    K->Kv = (double *)xmem(sizeof(double) * (size_t)nnz);
    K->Kr = (double *)xmem(sizeof(double) * (size_t)nnz);
    K->xdiag = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    K->zdiag = (int *)xmem(sizeof(int) * (size_t)(m + 1));
    int t = 0;
    K->Kp[0] = 0;
    /* x columns: upper triangle of P (rows <= j); diagonal always present */
    for (int j = 0; j < n; j++) {
        int a = pb->Pp[j], ae = pb->Pp[j + 1];
        int found = 0;
        for (int q = a; q < ae; q++) if (pb->Pi[q] == j) { found = 1; break; }
        for (int q = a; q < ae; q++) {
            int i = pb->Pi[q];
            if (i > j) break;
            K->Ki[t] = i; K->Kv[t] = pb->Pv[q];
            if (i == j) K->xdiag[j] = t;
            t++;
        }
        if (!found) { K->Ki[t] = j; K->Kv[t] = 0.0; K->xdiag[j] = t; t++; }
        K->Kp[j + 1] = t;
    }
    /* z columns: A^T entries (rows < n, sorted) then the (2,2) block part */
    K->doff = NULL; K->dblk = NULL; K->hs = NULL;
    if (K->ndense > 0) {
        K->dblk = (int *)xmem(sizeof(int) * (size_t)K->ndense);
        K->doff = (int *)xmem(sizeof(int) * (size_t)(K->ndense + 1));
        long long tot = 0;
        int di = 0;
        for (int c = 0; c < pb->ncone; c++) {
            Cone *cn = &pb->cones[c];
            if (cn->type == CONE_ZERO || cn->type == CONE_NONNEG) continue;
            K->dblk[di] = c;
            K->doff[di] = (int)tot;
            tot += (long long)cn->width * cn->width;
            di++;
        }
        K->doff[di] = (int)tot;
        if (tot > MAXNN) return -1;
        K->hs = (double *)xmem(sizeof(double) * (size_t)tot);
    }
    int di = 0;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        for (int j = 0; j < w; j++) {
            int row = st + j;
            int col = n + st + j;
            for (int q = rp[row]; q < rp[row + 1]; q++) {
                K->Ki[t] = rc[q];
                K->Kv[t] = pb->Av[rvi[q]];
                t++;
            }
            if (cn->type == CONE_ZERO || cn->type == CONE_NONNEG) {
                K->Ki[t] = col; K->Kv[t] = 0.0;
                K->zdiag[row] = t;
                t++;
            } else {
                for (int i = 0; i <= j; i++) {
                    K->Ki[t] = n + st + i;
                    K->Kv[t] = 0.0;
                    if (i == j) K->zdiag[row] = t;
                    t++;
                }
            }
            K->Kp[col + 1] = t;
        }
        if (cn->type != CONE_ZERO && cn->type != CONE_NONNEG) di++;
    }
    K->nnzK = t;

    /* adjacency for the ordering */
    int *acnt = (int *)xmem(sizeof(int) * (size_t)(N + 1));
    for (int j = 0; j < N; j++) {
        for (int p = K->Kp[j]; p < K->Kp[j + 1]; p++) {
            int i = K->Ki[p];
            if (i == j) continue;
            acnt[i]++;
            acnt[j]++;
        }
    }
    int *ap = (int *)xmem(sizeof(int) * (size_t)(N + 1));
    ap[0] = 0;
    for (int i = 0; i < N; i++) ap[i + 1] = ap[i] + acnt[i];
    free(acnt);
    int *ai = (int *)xmem(sizeof(int) * (size_t)(2 * (size_t)t + 2));
    int *filla = (int *)xmem(sizeof(int) * (size_t)N);
    memcpy(filla, ap, sizeof(int) * (size_t)N);
    for (int j = 0; j < N; j++) {
        for (int p = K->Kp[j]; p < K->Kp[j + 1]; p++) {
            int i = K->Ki[p];
            if (i == j) continue;
            ai[filla[i]++] = j;
            ai[filla[j]++] = i;
        }
    }
    free(filla);
    int *ordbias = (int *)xmem(sizeof(int) * (size_t)N);
    for (int i = 0; i < N; i++) ordbias[i] = (i < n) ? g_xbias : 0;
    for (int c = 0; c < pb->ncone; c++)
        if (pb->cones[c].type == CONE_ZERO)
            for (int j = 0; j < pb->cones[c].width; j++)
                ordbias[n + pb->cones[c].start + j] = 1000000;
    int *perm = ldl_mindegree(N, ap, ai, ordbias);
    free(ordbias);
    free(ap); free(ai); free(rp); free(rc); free(rvi);
    K->F = ldl_init(N, K->Kp, K->Ki, perm);
    if (!K->F) { free(perm); return -1; }
    K->rhs = (double *)xmem(sizeof(double) * (size_t)N);
    K->dsol = (double *)xmem(sizeof(double) * (size_t)N);
    K->dwrk = (double *)xmem(sizeof(double) * (size_t)N);
    K->r2 = (double *)xmem(sizeof(double) * (size_t)N);
    K->r3 = (double *)xmem(sizeof(double) * (size_t)N);
    return 0;
}

static void kkt_free(Kkt *K)
{
    free(K->Kp); free(K->Ki); free(K->Kv); free(K->Kr);
    free(K->xdiag); free(K->zdiag);
    free(K->dblk); free(K->doff); free(K->hs);
    ldl_free(K->F);
    free(K->rhs); free(K->dsol); free(K->dwrk); free(K->r2); free(K->r3);
}

/* fill the dynamic values: cone scalings + regularization */
double g_regz0 = 0.0;

static void kkt_fill(Kkt *K, const double *s, const double *z, double regx, double regz)
{
    Prob *pb = K->pb;
    double aAscale = 0.0;
    for (int p = 0; p < pb->Ap[pb->n]; p++) if (fabs(pb->Av[p]) > aAscale) aAscale = fabs(pb->Av[p]);
    int n = pb->n;
    int di = 0;
    (void)n;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        if (cn->type == CONE_ZERO) {
            for (int j = 0; j < w; j++) K->Kv[K->zdiag[st + j]] = -g_regz0 * (1.0 + aAscale);
        } else if (cn->type == CONE_NONNEG) {
            for (int j = 0; j < w; j++)
                K->Kv[K->zdiag[st + j]] = -s[st + j] / z[st + j];
        } else {
            const double *B = K->hs + K->doff[di];
            for (int j = 0; j < w; j++) {
                int t = K->zdiag[st + j] - j;   /* block part starts here */
                for (int i = 0; i <= j; i++)
                    K->Kv[t++] = -B[i * w + j];
            }
            di++;
        }
    }
    memcpy(K->Kr, K->Kv, sizeof(double) * (size_t)K->nnzK);
    for (int j = 0; j < n; j++) K->Kr[K->xdiag[j]] += regx;
    for (int i = 0; i < pb->m; i++) K->Kr[K->zdiag[i]] -= regz;
}

/* y = K x using the true values */
static void kkt_mult(Kkt *K, const double *x, double *y)
{
    int N = K->N;
    for (int i = 0; i < N; i++) y[i] = 0.0;
    for (int j = 0; j < N; j++) {
        double xj = x[j];
        for (int p = K->Kp[j]; p < K->Kp[j + 1]; p++) {
            int i = K->Ki[p];
            double v = K->Kv[p];
            if (i == j) y[j] += v * xj;
            else { y[i] += v * xj; y[j] += v * x[i]; }
        }
    }
}

/* solve K d = r (in the original ordering), with iterative refinement */
static int kkt_solve(Kkt *K, double *r, double *d)
{
    int N = K->N;
    const Ldl *F = K->F;
    const int *kperm = F->kperm;
    for (int i = 0; i < N; i++) d[i] = 0.0;
    /* d = Kreg^-1 r */
    for (int k = 0; k < N; k++) K->dwrk[k] = r[kperm[k]];
    ldl_solve(F, K->dwrk);
    for (int k = 0; k < N; k++) d[kperm[k]] = K->dwrk[k];
    double rn = 0.0;
    for (int i = 0; i < N; i++) rn = fmax(rn, fabs(r[i]));
    if (rn == 0.0) return 0;
    for (int it = 0; it < 3; it++) {
        kkt_mult(K, d, K->r2);
        double en = 0.0;
        for (int i = 0; i < N; i++) {
            double e = r[i] - K->r2[i];
            K->r3[i] = e;
            en = fmax(en, fabs(e));
        }
        if (en <= 1e-14 * rn) break;
        for (int k = 0; k < N; k++) K->dwrk[k] = K->r3[kperm[k]];
        ldl_solve(F, K->dwrk);
        for (int k = 0; k < N; k++) d[kperm[k]] += K->dwrk[k];
        if (en <= 1e-9 * rn) break;
    }
    for (int i = 0; i < N; i++) if (!isfinite(d[i])) return -1;
    return 0;
}

/* ------------------------------------------------------------------ cones */

#define NWS 9
typedef struct {
    double *w[NWS];      /* dense scratch, each d*d */
    double *ev, *ew;     /* eigenvectors / eigenvalues, length d */
    double *colv;        /* column scratch, length d */
    int cap;
} ConeWs;

static ConeWs *cws_new(int maxd)
{
    ConeWs *W = (ConeWs *)xmem(sizeof(ConeWs));
    size_t k = (size_t)maxd * (size_t)maxd;
    for (int i = 0; i < NWS; i++) W->w[i] = (double *)xmem(sizeof(double) * k);
    W->ev = (double *)xmem(sizeof(double) * (size_t)maxd);
    W->ew = (double *)xmem(sizeof(double) * (size_t)maxd);
    W->colv = (double *)xmem(sizeof(double) * (size_t)maxd);
    W->cap = maxd;
    return W;
}
static void cws_free(ConeWs *W)
{
    for (int i = 0; i < NWS; i++) free(W->w[i]);
    free(W->ev); free(W->ew); free(W->colv); free(W);
}

/* ------------- SOC ------------- */
/* y = Q(a) b for the SOC block of dim k */
static void soc_q(int k, const double *a, const double *b, double *y)
{
    double a0 = a[0];
    const double *ab = a + 1, *bb = b + 1;
    double an2 = 0.0, abb = 0.0;
    for (int i = 0; i < k - 1; i++) { an2 += ab[i] * ab[i]; abb += ab[i] * bb[i]; }
    y[0] = (a0 * a0 + an2) * b[0] + 2.0 * a0 * abb;
    double c = a0 * a0 - an2;
    for (int i = 0; i < k - 1; i++) y[1 + i] = 2.0 * a0 * b[0] * ab[i] + c * bb[i] + 2.0 * abb * ab[i];
}

/* spectral sqrt of an SOC element */
static void soc_sqrt(int k, const double *x, double *y, double *tmp)
{
    double x0 = x[0];
    double n2 = 0.0;
    for (int i = 1; i < k; i++) n2 += x[i] * x[i];
    double u = sqrt(n2);
    if (u <= 0.0) { y[0] = sqrt(x0); for (int i = 1; i < k; i++) y[i] = 0.0; return; }
    double l1 = x0 + u, l2 = x0 - u;
    if (l1 < 0.0) l1 = 0.0;
    if (l2 < 0.0) l2 = 0.0;
    double r1 = sqrt(l1), r2 = sqrt(l2);
    for (int i = 1; i < k; i++) tmp[i] = x[i] / u;
    y[0] = 0.5 * (r1 + r2);
    for (int i = 1; i < k; i++) y[i] = 0.5 * (r1 - r2) * tmp[i];
}

/* spectral inverse sqrt */
static void soc_invsqrt(int k, const double *x, double *y, double *tmp)
{
    double x0 = x[0];
    double n2 = 0.0;
    for (int i = 1; i < k; i++) n2 += x[i] * x[i];
    double u = sqrt(n2);
    if (u <= 0.0) { double r = 1.0 / sqrt(x0); y[0] = r; for (int i = 1; i < k; i++) y[i] = 0.0; return; }
    double l1 = x0 + u, l2 = x0 - u;
    double r1 = (l1 > 0.0) ? 1.0 / sqrt(l1) : 0.0;
    double r2 = (l2 > 0.0) ? 1.0 / sqrt(l2) : 0.0;
    for (int i = 1; i < k; i++) tmp[i] = x[i] / u;
    y[0] = 0.5 * (r1 + r2);
    for (int i = 1; i < k; i++) y[i] = 0.5 * (r1 - r2) * tmp[i];
}

/* Jordan inverse */
static void soc_inv(int k, const double *x, double *y)
{
    double x0 = x[0];
    double n2 = 0.0;
    for (int i = 1; i < k; i++) n2 += x[i] * x[i];
    double den = x0 * x0 - n2;
    if (!(den > 0.0)) den = 1e-300;
    y[0] = x0 / den;
    for (int i = 1; i < k; i++) y[i] = -x[i] / den;
}

static double soc_step(int k, const double *s, const double *ds)
{
    double d0 = ds[0], s0 = s[0];
    double A = d0 * d0, B = s0 * d0, C = s0 * s0;
    for (int i = 1; i < k; i++) {
        A -= ds[i] * ds[i];
        B -= s[i] * ds[i];
        C -= s[i] * s[i];
    }
    if (C <= 0.0) return 0.0;
    if (fabs(A) < 1e-300) {
        if (B < 0.0) return -C / (2.0 * B);
        return 1e300;
    }
    double disc = B * B - A * C;
    if (disc < 0.0) return 1e300;
    double r = (-B - sqrt(disc)) / A;
    if (r <= 0.0) return 1e300;
    return r;
}

/* ------------- exp cone barriers ------------- */
/* F(x,y,z) = -log(y) - log(z - y*exp(x/y))  on int K_exp.
 * gradient and Hessian via the decomposition (guaranteed PSD). */
static int exp_barrier(int which, const double *v, double *grad, double *hess)
{
    double xx, yy, zz;
    if (which == 0) { xx = v[0]; yy = v[1]; zz = v[2]; }
    else { xx = -v[1]; yy = -v[0]; zz = exp(1.0) * v[2]; }
    if (!(yy > 0.0)) return -1;
    double E = exp(xx / yy);
    double h = zz - yy * E;
    if (!(h > 0.0)) return -1;
    double hx = -E;
    double hy = -E + xx * E / yy;
    double hz = 1.0;
    double hxx = -E / yy;
    double hxy = xx * E / (yy * yy);
    double hyy = -xx * xx * E / (yy * yy * yy);
    double g0[3], H0[9];
    g0[0] = E / h;
    g0[1] = -1.0 / yy + E * (1.0 - xx / yy) / h;
    g0[2] = -1.0 / h;
    H0[0] = -hxx / h + hx * hx / (h * h);
    H0[1] = -hxy / h + hx * hy / (h * h);
    H0[2] = hx * hz / (h * h);
    H0[3] = H0[1];
    H0[4] = 1.0 / (yy * yy) - hyy / h + hy * hy / (h * h);
    H0[5] = hy * hz / (h * h);
    H0[6] = H0[2];
    H0[7] = H0[5];
    H0[8] = hz * hz / (h * h);
    if (which == 0) {
        if (grad) memcpy(grad, g0, sizeof(double) * 3);
        if (hess) memcpy(hess, H0, sizeof(double) * 9);
        return 0;
    }
    /* map (a,b,c) -> (x',y',z') = (-b,-a,e c):  J^T g, J^T H J */
    if (grad) {
        grad[0] = -g0[1];
        grad[1] = -g0[0];
        grad[2] = exp(1.0) * g0[2];
    }
    if (hess) {
        double J[9] = { 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, exp(1.0) };
        /* H J */
        double HJ[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double t = 0.0;
                for (int k = 0; k < 3; k++) t += H0[i * 3 + k] * J[k * 3 + j];
                HJ[i * 3 + j] = t;
            }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double t = 0.0;
                for (int k = 0; k < 3; k++) t += J[k * 3 + i] * HJ[k * 3 + j];
                hess[i * 3 + j] = t;
            }
    }
    return 0;
}

/* geometric mean of 3x3 SPD matrices: X#Y = X^(-1/2)(X^(1/2) Y X^(1/2))^(1/2) X^(-1/2) */
static int gmean3(const double *A, const double *B, double *G, double *t1, double *t2,
                  double *V, double *ew)
{
    /* eig(A) */
    memcpy(t1, A, sizeof(double) * 9);
    if (djacobi_eig(3, t1, V, ew) != 0) return -1;
    double sq[9], isq[9];
    for (int i = 0; i < 3; i++) if (!(ew[i] > 1e-300)) ew[i] = 1e-300;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        double vi = 0.0, vj = 0.0;
        for (int k = 0; k < 3; k++) { vi += V[k * 3 + i] * V[k * 3 + j] * sqrt(ew[i]); vj += V[k * 3 + i] * V[k * 3 + j] / sqrt(ew[i]); }
        sq[i * 3 + j] = vi;
        isq[i * 3 + j] = vj;
    }
    /* C = sq * B * sq */
    dsymm_mul(3, B, sq, t2);
    dsymm_mul(3, sq, t2, t1);
    memcpy(t2, t1, sizeof(double) * 9);
    if (djacobi_eig(3, t2, V, ew) != 0) return -1;
    double csq[9];
    for (int i = 0; i < 3; i++) if (!(ew[i] > 1e-300)) ew[i] = 1e-300;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        double v = 0.0;
        for (int k = 0; k < 3; k++) v += V[k * 3 + i] * V[k * 3 + j] * sqrt(ew[i]);
        csq[i * 3 + j] = v;
    }
    /* G = isq * csq * isq */
    dsymm_mul(3, csq, isq, t1);
    dsymm_mul(3, isq, t1, G);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        if (!isfinite(G[i * 3 + j])) return -1;
    return 0;
}

static int matinv3(double *A)
{
    double a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5], g = A[6], h = A[7], i = A[8];
    double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!(fabs(det) > 1e-300)) return -1;
    double id = 1.0 / det;
    A[0] = (e * i - f * h) * id; A[1] = (c * h - b * i) * id; A[2] = (b * f - c * e) * id;
    A[3] = (f * g - d * i) * id; A[4] = (a * i - c * g) * id; A[5] = (c * d - a * f) * id;
    A[6] = (d * h - e * g) * id; A[7] = (b * g - a * h) * id; A[8] = (a * e - b * d) * id;
    return 0;
}

/* ------------------------------------------------ cone scaling and steps */

/* fill K->hs (dense blocks), rho, and the nonneg diagonals are handled in kkt_fill */
static int cone_scale(Prob *pb, Kkt *K, ConeWs *W, const double *s, const double *z,
                      double mu, double *rho, double *rhoA, double *rhoB)
{
    int rc = 0;
    int di = 0;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        const double *sb = s + st, *zb = z + st;
        double *rb = rho + st;
        if (cn->type == CONE_ZERO) {
            for (int j = 0; j < w; j++) { rb[j] = -sb[j]; rhoA[st + j] = 0.0; rhoB[st + j] = -sb[j]; }
        } else if (cn->type == CONE_NONNEG) {
            for (int j = 0; j < w; j++) {
                if (!(sb[j] > 0.0) || !(zb[j] > 0.0)) return -1;
                rb[j] = mu / zb[j] - sb[j];
                rhoA[st + j] = 1.0 / zb[j];
                rhoB[st + j] = -sb[j];
            }
        } else if (cn->type == CONE_SOC) {
            double *rt = W->w[0], *rt2 = W->w[1], *rt3 = W->w[2];
            /* w = Q(sqrt(s)) (Q(sqrt(s)) z)^{-1/2} */
            soc_sqrt(w, sb, rt, rt2);
            soc_q(w, rt, zb, rt2);            /* y = Q(sqrt(s)) z */
            soc_invsqrt(w, rt2, rt3, W->w[3]);
            soc_q(w, rt, rt3, rt2);           /* w */
            /* Hs = Q(w) = (w0^2-|wbar|^2) J' + 2 w w' */
            double *B = K->hs + K->doff[di];
            double n2 = 0.0;
            for (int i = 1; i < w; i++) n2 += rt2[i] * rt2[i];
            double dd = rt2[0] * rt2[0] - n2;
            for (int i = 0; i < w; i++)
                for (int j = 0; j < w; j++)
                    B[i * w + j] = 2.0 * rt2[i] * rt2[j] + ((i == 0) ? -dd : (i == j ? dd : 0.0));
            /* rho = mu * z^{-1} - s   (Jordan product complementarity) */
            soc_inv(w, zb, rt);
            for (int j = 0; j < w; j++) {
                rhoA[st + j] = rt[j];
                rhoB[st + j] = -sb[j];
                rb[j] = mu * rt[j] - sb[j];
            }
            di++;
        } else if (cn->type == CONE_EXP) {
            double hsA[9], hsB[9], G[9];
            if (exp_barrier(0, sb, NULL, hsA) != 0) return -1;
            if (exp_barrier(1, zb, NULL, hsB) != 0) return -1;
            if (gmean3(hsB, hsA, G, W->w[0], W->w[1], W->w[2], W->ew) != 0) return -1;
            /* Hs = G^{-1} */
            double *B = K->hs + K->doff[di];
            memcpy(B, G, sizeof(double) * 9);
            if (matinv3(B) != 0) return -1;
            /* rho = Hs*(-mu grad F*(z) - s) */
            double gr[3];
            if (exp_barrier(1, zb, gr, NULL) != 0) return -1;
            double ta[3], tb[3];
            for (int i = 0; i < 3; i++) {
                double a1 = 0.0, b1 = 0.0;
                for (int j = 0; j < 3; j++) {
                    a1 += G[i * 3 + j] * (-gr[j]);
                    b1 += G[i * 3 + j] * (-sb[j]);
                }
                ta[i] = a1; tb[i] = b1;
            }
            for (int j = 0; j < 3; j++) {
                rb[j] = mu * ta[j] + tb[j];
                rhoA[st + j] = ta[j];
                rhoB[st + j] = tb[j];
            }
            di++;
        } else {   /* PSD */
            int d = cn->dim;
            double *S = W->w[0], *Z = W->w[1], *L = W->w[2], *T1 = W->w[3], *M = W->w[4];
            double *V = W->w[5], *ew = W->ew, *T2 = W->w[6], *T3 = W->w[7];
            smat(d, sb, S);
            smat(d, zb, Z);
            if (dchol(d, S, L) != 0) return -1;
            dsymm_mul(d, Z, L, T1);          /* T1 = Z L */
            dmmulT(d, L, T1, M);             /* M = L' Z L */
            if (djacobi_eig(d, M, V, ew) != 0) return -1;
            for (int i = 0; i < d; i++) if (!(ew[i] > 1e-300)) return -1;
            dsymm_mul(d, L, V, T2);          /* T2 = L V */
            for (int j = 0; j < d; j++) {
                double sc = pow(ew[j], -0.25);
                for (int i = 0; i < d; i++) T2[i * d + j] *= sc;
            }
            dmmulAT(d, T2, M);                /* M = W = T2 T2' */
            /* Hs[a][b] = svec(W E_a W) for the svec basis index a */
            double *B = K->hs + K->doff[di];
            int p = 0;
            for (int col = 0; col < d; col++) {
                for (int row = 0; row <= col; row++) {
                    double sc = (row == col) ? 1.0 : 1.0 / sqrt(2.0);
                    for (int i = 0; i < d; i++) {
                        double a1 = M[i * d + row], a2 = M[i * d + col];
                        for (int j = 0; j < d; j++)
                            T1[i * d + j] = sc * (a1 * M[j * d + col] +
                                                  (row == col ? 0.0 : a2 * M[j * d + row]));
                    }
                    svec(d, T1, B + (size_t)p * w);
                    p++;
                }
            }
            if (getenv("DBG_NT")) {
                /* check Hs*z == s */
                double mx = 0.0;
                for (int i = 0; i < w; i++) {
                    double t = 0.0;
                    for (int j = 0; j < w; j++) t += B[i * w + j] * zb[j];
                    if (fabs(t - sb[i]) > mx) mx = fabs(t - sb[i]);
                }
                double wzw = 0.0;
                {
                    double *tA = W->w[8];
                    dsymm_mul(d, M, Z, tA);
                    dsymm_mul(d, tA, M, tA);
                    for (int i = 0; i < d * d; i++) if (fabs(tA[i] - S[i]) > wzw) wzw = fabs(tA[i] - S[i]);
                }
                fprintf(stderr, "   [cone] NTerr=%g WZWerr=%g  ew=[%g %g] L=[%g %g]\n",
                        mx, wzw, ew[0], ew[d > 1 ? 1 : 0], L[0], L[d * d - 1]);
            }
            /* Z^{-1} = W S^{-1} W = (W L^{-T})(W L^{-T})' */
            for (int j = 0; j < d; j++) {
                for (int i = 0; i < d; i++) W->colv[i] = (i == j) ? 1.0 : 0.0;
                dlow_solveT(d, L, W->colv);
                for (int i = 0; i < d; i++) T1[i * d + j] = W->colv[i];
            }
            dsymm_mul(d, M, T1, T3);         /* T3 = W L^{-T} */
            dmmulAT(d, T3, T1);                /* T1 = Z^{-1} */
            svec(d, T1, rhoA + st);
            for (int i = 0; i < d * d; i++) T1[i] = mu * T1[i] - S[i];
            svec(d, T1, rb);
            svec(d, S, rhoB + st);
            di++;
        }
    }
    (void)rc;
    return 0;
}

/* max step keeping s+alpha*ds in the cone (and z+alpha*dz) */
static double cone_step(Prob *pb, ConeWs *W, const double *s, const double *z,
                        const double *ds, const double *dz)
{
    double amax = 1e300;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        const double *sb = s + st, *zb = z + st, *dsb = ds + st, *dzb = dz + st;
        if (cn->type == CONE_ZERO) continue;
        if (cn->type == CONE_NONNEG) {
            for (int j = 0; j < w; j++) {
                if (dsb[j] < 0.0) { double a = -sb[j] / dsb[j]; if (a < amax) amax = a; }
                if (dzb[j] < 0.0) { double a = -zb[j] / dzb[j]; if (a < amax) amax = a; }
            }
        } else if (cn->type == CONE_SOC) {
            double a = soc_step(w, sb, dsb);
            if (a < amax) amax = a;
            a = soc_step(w, zb, dzb);
            if (a < amax) amax = a;
        } else if (cn->type == CONE_EXP) {
            for (int side = 0; side < 2; side++) {
                const double *v = side ? zb : sb, *dv = side ? dzb : dsb;
                double u0 = v[0], y0 = v[1], w0 = v[2];
                double du = dv[0], dy = dv[1], dw = dv[2];
                if (side) {
                    u0 = -v[1]; y0 = -v[0]; w0 = exp(1.0) * v[2];
                    du = -dv[1]; dy = -dv[0]; dw = exp(1.0) * dv[2];
                }
                /* interior test at alpha = 1 */
                double y = y0 + dy, u = u0 + du, wv = w0 + dw;
                if (y > 0.0 && wv > y * exp(u / y)) continue;   /* no bound */
                /* bisect for the boundary in (0,1) */
                double lo = 0.0, hi = 1.0;
                for (int k = 0; k < 60; k++) {
                    double mid = 0.5 * (lo + hi);
                    double yy = y0 + mid * dy, uu = u0 + mid * du, ww = w0 + mid * dw;
                    if (yy > 0.0 && ww > yy * exp(uu / yy)) lo = mid;
                    else hi = mid;
                }
                if (lo < amax) amax = lo;
            }
        } else {   /* PSD */
            int d = cn->dim;
            for (int side = 0; side < 2; side++) {
                const double *v = side ? zb : sb, *dv = side ? dzb : dsb;
                double *X = W->w[0], *L = W->w[2], *T = W->w[3], *E = W->w[4];
                smat(d, v, X);
                if (dchol(d, X, L) != 0) { amax = 0.0; continue; }
                smat(d, dv, X);
                for (int j = 0; j < d; j++) {
                    for (int i = 0; i < d; i++) W->colv[i] = X[i * d + j];
                    dlow_solve(d, L, W->colv);
                    for (int i = 0; i < d; i++) T[i * d + j] = W->colv[i];
                }
                for (int j = 0; j < d; j++) {
                    for (int i = 0; i < d; i++) W->colv[i] = T[i * d + j];
                    dlow_solveT(d, L, W->colv);
                    for (int i = 0; i < d; i++) T[i * d + j] = W->colv[i];
                }
                memcpy(E, T, sizeof(double) * (size_t)d * (size_t)d);
                if (djacobi_eig(d, E, W->w[5], W->ew) != 0) continue;
                double lmin = W->ew[0];
                for (int i = 1; i < d; i++) if (W->ew[i] < lmin) lmin = W->ew[i];
                if (lmin < 0.0) {
                    double a = -1.0 / lmin;
                    if (a < amax) amax = a;
                }
            }
        }
    }
    return amax;
}

static void cone_init(Prob *pb, double scale, double *s, double *z)
{
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        double *sb = s + st, *zb = z + st;
        if (cn->type == CONE_ZERO) {
            for (int j = 0; j < w; j++) { sb[j] = 0.0; zb[j] = 0.0; }
        } else if (cn->type == CONE_NONNEG) {
            for (int j = 0; j < w; j++) { sb[j] = scale; zb[j] = scale; }
        } else if (cn->type == CONE_SOC) {
            sb[0] = scale; zb[0] = scale;
            for (int j = 1; j < w; j++) { sb[j] = 0.0; zb[j] = 0.0; }
        } else if (cn->type == CONE_EXP) {
            sb[0] = -scale; sb[1] = scale; sb[2] = 2.0 * exp(1.0) * scale;
            zb[0] = -scale; zb[1] = scale; zb[2] = 2.0 * exp(1.0) * scale;
        } else {
            int d = cn->dim;
            for (int j = 0; j < w; j++) { sb[j] = 0.0; zb[j] = 0.0; }
            int p = 0;
            for (int col = 0; col < d; col++) {
                for (int row = 0; row <= col; row++) {
                    if (row == col) { sb[p] = scale; zb[p] = scale; }
                    p++;
                }
            }
        }
    }
}

/* ------------------------------------------------------------- residuals */

static void amul(Prob *pb, const double *x, double *y)
{
    for (int i = 0; i < pb->m; i++) y[i] = 0.0;
    for (int j = 0; j < pb->n; j++) {
        double xj = x[j];
        if (xj == 0.0) continue;
        for (int p = pb->Ap[j]; p < pb->Ap[j + 1]; p++) y[pb->Ai[p]] += pb->Av[p] * xj;
    }
}

static void atmul(Prob *pb, const double *z, double *y)
{
    for (int j = 0; j < pb->n; j++) {
        double s = 0.0;
        for (int p = pb->Ap[j]; p < pb->Ap[j + 1]; p++) s += pb->Av[p] * z[pb->Ai[p]];
        y[j] = s;
    }
}

static void pmul(Prob *pb, const double *x, double *y)
{
    for (int i = 0; i < pb->n; i++) y[i] = 0.0;
    for (int j = 0; j < pb->n; j++) {
        for (int p = pb->Pp[j]; p < pb->Pp[j + 1]; p++) {
            int i = pb->Pi[p];
            double v = pb->Pv[p];
            y[i] += v * x[j];
            if (i != j) y[j] += v * x[i];
        }
    }
}

static double ninf(const double *v, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) if (fabs(v[i]) > m) m = fabs(v[i]);
    return m;
}

/* cone defect following the checker's rules (block-normalized) */
static double cone_defect(Prob *pb, const double *v, int dual)
{
    double worst = 0.0;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int st = cn->start, w = cn->width;
        const double *u0 = v + st;
        double nrm = ninf(u0, w);
        double sc = 1.0 / (nrm > 1.0 ? nrm : 1.0);
        double viol = 0.0;
        if (cn->type == CONE_ZERO) {
            if (!dual) { double mx = 0.0; for (int j = 0; j < w; j++) if (fabs(u0[j] * sc) > mx) mx = fabs(u0[j] * sc); viol = mx; }
        } else if (cn->type == CONE_NONNEG) {
            for (int j = 0; j < w; j++) if (-u0[j] * sc > viol) viol = -u0[j] * sc;
        } else if (cn->type == CONE_SOC) {
            double t = u0[0] * sc, n2 = 0.0;
            for (int j = 1; j < w; j++) n2 += (u0[j] * sc) * (u0[j] * sc);
            double d = sqrt(n2) - t;
            if (d > viol) viol = d;
        } else if (cn->type == CONE_EXP) {
            double a, b, cc;
            if (dual) { a = -u0[1] * sc; b = -u0[0] * sc; cc = exp(1.0) * u0[2] * sc; }
            else { a = u0[0] * sc; b = u0[1] * sc; cc = u0[2] * sc; }
            double boundary = fabs(b);
            if (a > boundary) boundary = a;
            if (-cc > boundary) boundary = -cc;
            double viol2 = boundary;
            if (b > 0.0 && cc > 0.0) {
                double inter = a - b * (log(cc) - log(b));
                if (inter < 0.0) inter = 0.0;
                if (inter < viol2) viol2 = inter;
            }
            viol = viol2;
        } else {
            int d = cn->dim;
            double *X = (double *)xmem(sizeof(double) * (size_t)d * (size_t)d);
            int p = 0;
            for (int col = 0; col < d; col++) {
                for (int row = 0; row <= col; row++) {
                    double val = u0[p++] * sc;
                    if (row != col) val /= sqrt(2.0);
                    X[row * d + col] = val;
                    X[col * d + row] = val;
                }
            }
            double *V = (double *)xmem(sizeof(double) * (size_t)d * (size_t)d);
            double *ew = (double *)xmem(sizeof(double) * (size_t)d);
            double *B = (double *)xmem(sizeof(double) * (size_t)d * (size_t)d);
            memcpy(B, X, sizeof(double) * (size_t)d * (size_t)d);
            djacobi_eig(d, B, V, ew);
            double lmin = ew[0];
            for (int i = 1; i < d; i++) if (ew[i] < lmin) lmin = ew[i];
            viol = (lmin < 0.0) ? -lmin : 0.0;
            free(X); free(V); free(ew); free(B);
        }
        if (viol > worst) worst = viol;
    }
    return worst;
}

/* ------------------------------------------------------------------ solve */

#define ST_SOLVED 0
#define ST_PINF 1
#define ST_DINF 2
#define ST_UNRES 3

typedef struct {
    int status;
    double *x, *s, *z;
    int n, m;
} Result;

static void res_free(Result *r) { free(r->x); free(r->s); free(r->z); }

static int solve(Prob *pb, double tlimit, double tstart, Result *res, int verbose)
{
    int n = pb->n, m = pb->m;
    res->status = ST_UNRES;
    res->n = n; res->m = m;
    res->x = (double *)xmem(sizeof(double) * (size_t)n);
    res->s = (double *)xmem(sizeof(double) * (size_t)m);
    res->z = (double *)xmem(sizeof(double) * (size_t)m);

    Kkt K;
    if (kkt_setup(pb, &K) != 0) return -1;
    int maxd = 0;
    for (int c = 0; c < pb->ncone; c++) {
        Cone *cn = &pb->cones[c];
        int d = (cn->type == CONE_PSD) ? cn->dim : cn->width;
        if (d > maxd) maxd = d;
    }
    if (maxd < 3) maxd = 3;
    ConeWs *W = cws_new(maxd);

    double *x = (double *)xmem(sizeof(double) * (size_t)n);
    double *s = (double *)xmem(sizeof(double) * (size_t)m);
    double *z = (double *)xmem(sizeof(double) * (size_t)m);
    double *dx = (double *)xmem(sizeof(double) * (size_t)n);
    double *dz = (double *)xmem(sizeof(double) * (size_t)m);
    double *ds = (double *)xmem(sizeof(double) * (size_t)m);
    double *rd = (double *)xmem(sizeof(double) * (size_t)n);
    double *rp = (double *)xmem(sizeof(double) * (size_t)m);
    double *rho = (double *)xmem(sizeof(double) * (size_t)m);
    double *rhoA = (double *)xmem(sizeof(double) * (size_t)m);
    double *rhoB = (double *)xmem(sizeof(double) * (size_t)m);
    double *tmpn = (double *)xmem(sizeof(double) * (size_t)(n + 2));
    double *tmpm = (double *)xmem(sizeof(double) * (size_t)(m + 2));
    double *Axv = (double *)xmem(sizeof(double) * (size_t)m);
    double *Pxv = (double *)xmem(sizeof(double) * (size_t)n);
    double *Atz = (double *)xmem(sizeof(double) * (size_t)n);
    double *bestx = (double *)xmem(sizeof(double) * (size_t)n);
    double *bests = (double *)xmem(sizeof(double) * (size_t)m);
    double *bestz = (double *)xmem(sizeof(double) * (size_t)m);
    int havebest = 0;
    double bestres = 1e300;

    double nu = 0.0;
    for (int c = 0; c < pb->ncone; c++) nu += pb->cones[c].nu;
    if (nu <= 0.0) nu = 1.0;

    double bn = ninf(pb->b, m), qn = ninf(pb->q, n);
    double scale = bn > qn ? bn : qn;
    if (scale < 1.0) scale = 1.0;
    double aA = 0.0;
    for (int p = 0; p < pb->Ap[pb->n]; p++) if (fabs(pb->Av[p]) > aA) aA = fabs(pb->Av[p]);
    if (aA <= 0.0) aA = 1.0;
    double aP = 0.0;
    for (int p = 0; p < pb->nnzP; p++) if (fabs(pb->Pv[p]) > aP) aP = fabs(pb->Pv[p]);
    if (aP <= 0.0) aP = 1.0;

    for (int i = 0; i < n; i++) x[i] = 0.0;
    cone_init(pb, scale, s, z);

    const double tol = 1e-9;
    int it;
    int fail = 0;
    int stall = 0;
    for (it = 0; it < 120; it++) {
        amul(pb, x, Axv);
        pmul(pb, x, Pxv);
        atmul(pb, z, Atz);
        for (int i = 0; i < n; i++) rd[i] = Pxv[i] + pb->q[i] + Atz[i];
        for (int i = 0; i < m; i++) rp[i] = Axv[i] + s[i] - pb->b[i];
        double nAx = ninf(Axv, m), nS = ninf(s, m), nB = ninf(pb->b, m);
        double nPx = ninf(Pxv, n), nQ = ninf(pb->q, n), nAtz = ninf(Atz, n);
        double rp_n = ninf(rp, m) / (1.0 + (nAx > nS ? (nAx > nB ? nAx : nB) : (nS > nB ? nS : nB)));
        double rd_n = ninf(rd, n) / (1.0 + (nPx > nQ ? (nPx > nAtz ? nPx : nAtz) : (nQ > nAtz ? nQ : nAtz)));
        double gap = 0.0;
        {
            double xPx = 0.0;
            for (int i = 0; i < n; i++) xPx += x[i] * Pxv[i];
            double qx = 0.0, bz = 0.0;
            for (int i = 0; i < n; i++) qx += pb->q[i] * x[i];
            for (int i = 0; i < m; i++) bz += pb->b[i] * z[i];
            double p0 = 0.5 * xPx + qx, d0 = -0.5 * xPx - bz;
            gap = fabs(p0 - d0) / (fabs(p0) > fabs(d0) ? (fabs(p0) > 1e-30 ? fabs(p0) : 1e-30) : (fabs(d0) > 1e-30 ? fabs(d0) : 1e-30));
            if (fabs(p0 - d0) < 1e-30) gap = 0.0;
        }
        double cd_s = cone_defect(pb, s, 0);
        double cd_z = cone_defect(pb, z, 1);
        double worst = rp_n > rd_n ? rp_n : rd_n;
        if (cd_s > worst) worst = cd_s;
        if (cd_z > worst) worst = cd_z;
        if (gap > worst) worst = gap;
        if (verbose) { for (int c = 0; c < pb->ncone && c < 3; c++) { Cone *cn=&pb->cones[c]; fprintf(stderr,"   c%d t%d s=[%g %g %g] z=[%g %g %g]\n", c, cn->type, s[cn->start],s[cn->start+1],s[cn->start+2],z[cn->start],z[cn->start+1],z[cn->start+2]); } }
        if (verbose) fprintf(stderr, "it %3d rp=%.2e rd=%.2e gap=%.2e cds=%.1e cdz=%.1e\n",
                             it, rp_n, rd_n, gap, cd_s, cd_z);
        if (worst < bestres * 0.999) { stall = 0; } else if (it > 15) { stall++; }
        if (worst < bestres) {
            bestres = worst;
            memcpy(bestx, x, sizeof(double) * (size_t)n);
            memcpy(bests, s, sizeof(double) * (size_t)m);
            memcpy(bestz, z, sizeof(double) * (size_t)m);
        }
        if (rp_n <= tol && rd_n <= tol && cd_s <= tol && cd_z <= tol && gap <= tol) {
            res->status = ST_SOLVED;
            memcpy(res->x, x, sizeof(double) * (size_t)n);
            memcpy(res->s, s, sizeof(double) * (size_t)m);
            memcpy(res->z, z, sizeof(double) * (size_t)m);
            break;
        }
        /* infeasibility certificates */
        {
            double zn = ninf(z, m);
            if (zn > 0.0 && bn > 0.0 && it > 2) {
                double beta = 0.0;
                for (int i = 0; i < m; i++) beta -= (pb->b[i] / bn) * (z[i] / zn);
                if (beta > 1e-6) {
                    for (int i = 0; i < m; i++) tmpm[i] = z[i] / zn;
                    double lin = 0.0;
                    atmul(pb, tmpm, tmpn);
                    for (int i = 0; i < n; i++) if (fabs(tmpn[i]) > lin) lin = fabs(tmpn[i]);
                    lin /= aA;
                    double cz = cone_defect(pb, tmpm, 1);
                    if (lin / beta <= 1e-9 && cz / beta <= 1e-9) {
                        res->status = ST_PINF;
                        memcpy(res->z, z, sizeof(double) * (size_t)m);
                        break;
                    }
                }
            }
            double xn = ninf(x, n);
            if (xn > 0.0 && qn > 0.0 && it > 2) {
                double alpha = 0.0;
                for (int i = 0; i < n; i++) alpha -= (pb->q[i] / qn) * (x[i] / xn);
                if (alpha > 1e-6) {
                    pmul(pb, x, Pxv);
                    for (int i = 0; i < n; i++) tmpn[i] = x[i] / xn;
                    double pq = 0.0;
                    for (int i = 0; i < n; i++) if (fabs(Pxv[i] / xn / aP) > pq) pq = fabs(Pxv[i] / xn / aP);
                    amul(pb, tmpn, Axv);
                    for (int i = 0; i < m; i++) tmpm[i] = Axv[i] / aA + s[i] / xn / aA;
                    double lin = ninf(tmpm, m);
                    double cs = cone_defect(pb, tmpm, 0);
                    if (pq / alpha <= 1e-9 && lin / alpha <= 1e-9 && cs / alpha <= 1e-9) {
                        res->status = ST_DINF;
                        memcpy(res->x, x, sizeof(double) * (size_t)n);
                        memcpy(res->s, s, sizeof(double) * (size_t)m);
                        break;
                    }
                }
            }
        }
        if (nowsec() - tstart > tlimit) { fail = 1; break; }
        if (stall > 12) { fail = 1; break; }

        double mu = 0.0;
        for (int i = 0; i < m; i++) mu += s[i] * z[i];
        mu /= (nu * g_gam);
        if (mu <= 0.0) mu = 1e-300;
        if (verbose) fprintf(stderr, "   mu=%.4g (sz=%.4g nu=%g)\n", mu, mu*nu, nu);

        if (cone_scale(pb, &K, W, s, z, mu, rho, rhoA, rhoB) != 0) { fail = 1; break; }
        double regx = g_regx * (1.0 + aP), regz = g_regz * (1.0 + aA);
        kkt_fill(&K, s, z, regx, regz);
        if (ldl_factor(K.F, K.Kr, 0.0, g_minpiv * (1.0 + aA + aP)) != 0) { fail = 1; break; }

        /* affine direction */
        for (int i = 0; i < n; i++) K.rhs[i] = -rd[i];
        for (int i = 0; i < m; i++) K.rhs[n + i] = -rp[i] - rhoB[i];
        if (verbose) {
            kkt_mult(&K, K.dsol, K.r2);
            double dn = 0; for (int i = 0; i < K.N; i++) if (fabs(K.dsol[i]) > dn) dn = fabs(K.dsol[i]);
            double dmx = 0, dmn = 1e300;
            for (int i = 0; i < K.N; i++) { if (fabs(K.F->D[i]) > dmx) dmx = fabs(K.F->D[i]); if (fabs(K.F->D[i]) < dmn) dmn = fabs(K.F->D[i]); }
            double hsx = 0; for (int c = 0; c < K.ndense; c++) { int w = pb->cones[K.dblk[c]].width; for (int p = 0; p < w*w; p++) if (fabs(K.hs[K.doff[c]+p]) > hsx) hsx = fabs(K.hs[K.doff[c]+p]); }
            { int imin = 0; for (int i = 0; i < K.N; i++) if (fabs(K.F->D[i]) < fabs(K.F->D[imin])) imin = i;
              int imax = 0; for (int i = 0; i < K.N; i++) if (fabs(K.F->D[i]) > fabs(K.F->D[imax])) imax = i;
              fprintf(stderr, "   Dmax=%g(k=%d,orig=%d) Dmin=%g(k=%d,orig=%d) Hsmax=%g dsol=%g\n",
                dmx, imax, K.F->kperm[imax], dmn, imin, K.F->kperm[imin], hsx, dn); }
        }
        if (kkt_solve(&K, K.rhs, K.dsol) != 0) { if (verbose) fprintf(stderr,"fail solve1\n"); fail = 1; break; }
        if (verbose) { kkt_mult(&K, K.dsol, K.r2); double e=0,rn=0;
            for(int i=0;i<K.N;i++){ if(fabs(K.r2[i]-K.rhs[i])>e)e=fabs(K.r2[i]-K.rhs[i]); if(fabs(K.rhs[i])>rn)rn=fabs(K.rhs[i]); }
            fprintf(stderr,"   solveres=%.3e (rhs=%g)\n", e, rn); }
        for (int i = 0; i < n; i++) dx[i] = K.dsol[i];
        for (int i = 0; i < m; i++) dz[i] = K.dsol[n + i];
        for (int i = 0; i < m; i++) ds[i] = -rp[i] - Axv[i] * 0.0;
        amul(pb, dx, tmpm);
        for (int i = 0; i < m; i++) ds[i] = -rp[i] - tmpm[i];

        if (verbose) { double nx=0,ns_=0,nz_=0; for(int i=0;i<n;i++)if(fabs(dx[i])>nx)nx=fabs(dx[i]);
            for(int i=0;i<m;i++){if(fabs(ds[i])>ns_)ns_=fabs(ds[i]);if(fabs(dz[i])>nz_)nz_=fabs(dz[i]);}
            fprintf(stderr,"  dir nx=%g ns=%g nz=%g  rhs=(%g,%g,%g,%g)\n",nx,ns_,nz_,K.rhs[0],K.rhs[1],K.rhs[2],K.rhs[3]); }
        if (verbose) {
            double mx = 0.0, sc = 0.0;
            int dj = 0;
            for (int c = 0; c < pb->ncone; c++) {
                Cone *cn = &pb->cones[c];
                int st = cn->start, w2 = cn->width;
                if (cn->type == CONE_ZERO || cn->type == CONE_NONNEG) continue;
                const double *B = K.hs + K.doff[dj];
                for (int i = 0; i < w2; i++) {
                    double t = 0.0;
                    for (int j = 0; j < w2; j++) t += B[i * w2 + j] * z[st + j];
                    if (fabs(t - s[st + i]) > mx) mx = fabs(t - s[st + i]);
                    if (fabs(s[st + i]) > sc) sc = fabs(s[st + i]);
                }
                dj++;
            }
            fprintf(stderr, "   NTerr=%.3e (smax=%g)\n", mx, sc);
        }
        if (verbose) {
            double mx = 0.0, sc2 = 0.0;
            for (int c = 0; c < pb->ncone; c++) {
                Cone *cn = &pb->cones[c];
                if (cn->type != CONE_NONNEG) continue;
                int st = cn->start;
                for (int j = 0; j < cn->width; j++) {
                    double lhs = z[st+j]*ds[st+j] + s[st+j]*dz[st+j];
                    double rhs = -s[st+j]*z[st+j];
                    if (fabs(lhs-rhs) > mx) mx = fabs(lhs-rhs);
                    if (fabs(rhs) > sc2) sc2 = fabs(rhs);
                }
            }
            fprintf(stderr, "   affine compl err=%.3e (scale=%g)\n", mx, sc2);
        }
        double a_aff = cone_step(pb, W, s, z, ds, dz);
        if (a_aff > 1.0) a_aff = 1.0;
        if (a_aff < 1e-12) { if (verbose) fprintf(stderr,"fail a_aff=%g\n", a_aff); fail = 1; break; }
        double mu_aff = 0.0;
        for (int i = 0; i < m; i++)
            mu_aff += (s[i] + a_aff * ds[i]) * (z[i] + a_aff * dz[i]);
        mu_aff /= nu;
        double sigma = mu_aff / mu;
        sigma = sigma * sigma * sigma;
        if (sigma < g_sigmin) sigma = g_sigmin;
        if (sigma > 0.9) sigma = 0.9;

        /* combined direction */
        double mus = sigma * mu;
        for (int i = 0; i < m; i++) tmpm[i] = mus * rhoA[i] + rhoB[i];
        /* Mehrotra second-order correction for the nonnegative blocks */
        for (int c = 0; c < pb->ncone; c++) {
            Cone *cn = &pb->cones[c];
            if (cn->type != CONE_NONNEG) continue;
            int st = cn->start, w2 = cn->width;
            for (int j = 0; j < w2; j++) {
                double pz = z[st + j];
                if (pz > 0.0) tmpm[st + j] -= ds[st + j] * dz[st + j] / pz;
            }
        }
        for (int i = 0; i < n; i++) K.rhs[i] = -rd[i];
        for (int i = 0; i < m; i++) K.rhs[n + i] = -rp[i] - tmpm[i];
        if (kkt_solve(&K, K.rhs, K.dsol) != 0) { if (verbose) fprintf(stderr,"fail solve2\n"); fail = 1; break; }
        if (verbose) { kkt_mult(&K, K.dsol, K.r2); double e=0,rn=0;
            for(int i=0;i<K.N;i++){ if(fabs(K.r2[i]-K.rhs[i])>e)e=fabs(K.r2[i]-K.rhs[i]); if(fabs(K.rhs[i])>rn)rn=fabs(K.rhs[i]); }
            fprintf(stderr,"   solveres2=%.3e (rhs=%g)\n", e, rn); }
        for (int i = 0; i < n; i++) dx[i] = K.dsol[i];
        for (int i = 0; i < m; i++) dz[i] = K.dsol[n + i];
        amul(pb, dx, tmpm);
        for (int i = 0; i < m; i++) ds[i] = -rp[i] - tmpm[i];

        if (verbose) {
            double mx = 0.0, sc2 = 0.0;
            for (int c = 0; c < pb->ncone; c++) {
                Cone *cn = &pb->cones[c];
                if (cn->type != CONE_NONNEG) continue;
                int st = cn->start;
                for (int j = 0; j < cn->width; j++) {
                    double lhs = z[st+j]*ds[st+j] + s[st+j]*dz[st+j];
                    double rhs = sigma*mu - s[st+j]*z[st+j] - ds[st+j]*dz[st+j];
                    double d = fabs(lhs - rhs);
                    if (d > mx) mx = d;
                    if (fabs(rhs) > sc2) sc2 = fabs(rhs);
                }
            }
            fprintf(stderr, "   complerr=%.3e (scale=%g mu=%g sigma=%g)\n", mx, sc2, mu, sigma);
            if (mx > 1e-3 * sc2) {
                for (int c = 0; c < pb->ncone; c++) {
                    Cone *cn = &pb->cones[c];
                    if (cn->type != CONE_NONNEG) continue;
                    int st = cn->start;
                    for (int j = 0; j < cn->width; j++) {
                        double lhs = z[st+j]*ds[st+j] + s[st+j]*dz[st+j];
                        double rhs = sigma*mu - s[st+j]*z[st+j] - ds[st+j]*dz[st+j];
                        if (fabs(lhs-rhs) > 1e-3*sc2) {
                            fprintf(stderr, "     j=%d s=%g z=%g ds=%g dz=%g lhs=%g rhs=%g  Arow=%g rp=%g rho=%g\n",
                                st+j, s[st+j], z[st+j], ds[st+j], dz[st+j], lhs, rhs,
                                0.0, rp[st+j], tmpm[st+j]);
                            c = pb->ncone; break;
                        }
                    }
                }
            }
        }
        double amax = cone_step(pb, W, s, z, ds, dz);
        if (verbose) {
            /* which cone blocks? */
            for (int c = 0; c < pb->ncone && c < 6; c++) {
                Cone *cn = &pb->cones[c];
                int st = cn->start, w2 = cn->width;
                double a2 = 1e300;
                const double *sb = s + st, *zb = z + st, *dsb = ds + st, *dzb = dz + st;
                if (cn->type == CONE_NONNEG) {
                    for (int j = 0; j < w2; j++) {
                        if (dsb[j] < 0) { double a = -sb[j]/dsb[j]; if (a < a2) a2 = a; }
                        if (dzb[j] < 0) { double a = -zb[j]/dzb[j]; if (a < a2) a2 = a; }
                    }
                } else if (cn->type == CONE_SOC) {
                    a2 = fmin(soc_step(w2, sb, dsb), soc_step(w2, zb, dzb));
                }
                fprintf(stderr, "    cone%d t%d w%d a=%.3g s0=%g z0=%g ds0=%g dz0=%g\n",
                        c, cn->type, w2, a2, sb[0], zb[0], dsb[0], dz[st]);
            }
        }
        double eta = 0.99;
        double a = amax * eta;
        if (a > 1.0) a = 1.0;
        if (a < 1e-13) { if (verbose) fprintf(stderr,"fail a=%g\n", a); fail = 1; break; }
        for (int i = 0; i < n; i++) x[i] += a * dx[i];
        for (int i = 0; i < m; i++) { s[i] += a * ds[i]; z[i] += a * dz[i]; }
        if (verbose) fprintf(stderr, "  step a=%g amax=%g sigma=%g minstep(j=%d v=%g dv=%g)\n", a, amax, sigma, g_minj, g_minv, g_mindv);
        g_minstep = 1e300;
        /* keep strictly inside */
        for (int c = 0; c < pb->ncone; c++) {
            Cone *cn = &pb->cones[c];
            int st = cn->start, w = cn->width;
            if (cn->type == CONE_NONNEG) {
                for (int j = 0; j < w; j++) {
                    if (s[st + j] < 1e-300) s[st + j] = 1e-300;
                    if (z[st + j] < 1e-300) z[st + j] = 1e-300;
                }
            }
        }
    }
    if (res->status == ST_UNRES && !fail && havebest == 0) { }
    if (res->status == ST_UNRES) {
        /* accept the best iterate if it satisfies the loose tolerance */
        if (bestres <= 2e-9) {
            res->status = ST_SOLVED;
            memcpy(res->x, bestx, sizeof(double) * (size_t)n);
            memcpy(res->s, bests, sizeof(double) * (size_t)m);
            memcpy(res->z, bestz, sizeof(double) * (size_t)m);
        }
    }
    (void)havebest;
    kkt_free(&K);
    cws_free(W);
    free(x); free(s); free(z); free(dx); free(dz); free(ds);
    free(rd); free(rp); free(rho); free(rhoA); free(rhoB); free(tmpn); free(tmpm);
    free(Axv); free(Pxv); free(Atz); free(bestx); free(bests); free(bestz);
    return 0;
}

/* ------------------------------------------------------------------ main */

static void write_result(const char *path, Result *res)
{
    char meta[128];
    const char *st = res->status == ST_SOLVED ? "solved"
                    : res->status == ST_PINF ? "primal_infeasible"
                    : res->status == ST_DINF ? "dual_infeasible" : "unresolved";
    snprintf(meta, sizeof(meta), "{\"schema_version\":1,\"status\":\"%s\"}", st);
    size_t sl = strlen(meta);
    uint32_t *ustr = (uint32_t *)xmem(sizeof(uint32_t) * (sl + 1));
    for (size_t i = 0; i < sl; i++) ustr[i] = (uint32_t)(unsigned char)meta[i];
    NpyOut arr[4];
    int na = 0;
    arr[na].name = "metadata_json"; arr[na].dtype = NPY_U32; arr[na].count = 1;
    arr[na].data = ustr; arr[na].strlen = sl; na++;
    if (res->status == ST_SOLVED) {
        arr[na].name = "x"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->n;
        arr[na].data = res->x; arr[na].strlen = 0; na++;
        arr[na].name = "s"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->m;
        arr[na].data = res->s; arr[na].strlen = 0; na++;
        arr[na].name = "z"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->m;
        arr[na].data = res->z; arr[na].strlen = 0; na++;
    } else if (res->status == ST_PINF) {
        arr[na].name = "z"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->m;
        arr[na].data = res->z; arr[na].strlen = 0; na++;
    } else if (res->status == ST_DINF) {
        arr[na].name = "x"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->n;
        arr[na].data = res->x; arr[na].strlen = 0; na++;
        arr[na].name = "s"; arr[na].dtype = NPY_F64; arr[na].count = (size_t)res->m;
        arr[na].data = res->s; arr[na].strlen = 0; na++;
    }
    npz_write(path, arr, na);
    free(ustr);
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL;
    int verbose = 0;
    double tlimit = 200.0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--input") && i + 1 < argc) inpath = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else if (!strcmp(argv[i], "--time") && i + 1 < argc) tlimit = atof(argv[++i]);
    }
    if (!inpath || !outpath) {
        fprintf(stderr, "usage: conic --input IN.npz --output OUT.npz [-v]\n");
        return 1;
    }
    double t0 = nowsec();
    Prob pb;
    int err = 0;
    if (load_problem(inpath, &pb, &err) != 0) {
        Result r; r.status = ST_UNRES; r.x = r.s = r.z = NULL; r.n = 1; r.m = 1;
        write_result(outpath, &r);
        return 0;
    }
    if (tlimit > 250.0) tlimit = 250.0;
    Result res;
    memset(&res, 0, sizeof(res));
    solve(&pb, tlimit - (nowsec() - t0), t0, &res, verbose);
    write_result(outpath, &res);
    if (verbose) fprintf(stderr, "status %d time %.3f\n", res.status, nowsec() - t0);
    res_free(&res);
    free_problem(&pb);
    return 0;
}
