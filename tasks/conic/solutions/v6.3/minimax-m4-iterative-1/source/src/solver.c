/* solver.c -- primal-dual conic interior point solver */
#include "common.h"
#include "cones.h"
#include <time.h>

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */
static double nrminf(const double *v, int n)
{
    double r = 0.0;
    int i;
    for (i = 0; i < n; i++) { double a = fabs(v[i]); if (a > r) r = a; }
    return r;
}
static double dot(const double *a, const double *b, int n)
{
    double s = 0.0;
    int i;
    for (i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
static void spmv(const csc *A, const double *x, double *y)   /* y = A x, length A->n (rows) */
{
    int j, p, i;
    for (i = 0; i < A->n; i++) y[i] = 0.0;
    for (j = 0; j < A->m; j++) {
        double xj = x[j];
        if (xj == 0.0) continue;
        for (p = A->p[j]; p < A->p[j + 1]; p++) y[A->i[p]] += A->x[p] * xj;
    }
}
static void spmv_t(const csc *A, const double *x, double *y)  /* y = A' x, length A->m (cols) */
{
    int j, p;
    for (j = 0; j < A->m; j++) {
        double s = 0.0;
        for (p = A->p[j]; p < A->p[j + 1]; p++) s += A->x[p] * x[A->i[p]];
        y[j] = s;
    }
}

/* ------------------------------------------------------------------ */
/* solver state                                                        */
/* ------------------------------------------------------------------ */
typedef struct {
    problem *pr;
    int n, m, dof;
    int neq;                    /* number of zero cone rows */
    int *rowcone;               /* cone index of each row */
    int *eqrow;                 /* index into the eq block, or -1 */
    int *eqsrc;                 /* eq block index -> original row */
    csc A, P;                   /* scaled copies */
    csc At;                     /* transpose (CSR of A) */
    double *q, *b;
    double *dr, *dc;
    double gam;
    double *x, *s, *z;
    double *rp, *rd, *nrc, *dx, *ds, *dz, *dsaff, *dzaff, *rhs;
    double *w1, *w2, *w3, *acc, *av, *ay;
    int *blkmark, *blktouch;
    /* linear system */
    int nk;
    int *Mp, *Mi;
    double *Mx;
    int *perm, *ipos;
    int *Qm, *Qi;
    double *Qx;
    int *map;
    int *Lp, *Li, *parent, *lnz;
    double *Lx, *D, *Dinv;
    signed char *dgsign;
    conedata K;
    int verbose;
    int use_kkt;
    int need_kkt;
    int hasexp;
    int *off22;          /* KKT: start of the (2,2) block entries of column n+i */
    int *blk22;          /* KKT: block width per cone */
    double *Hblk;        /* scratch for a dense block */
    int hblk_cap;
} solver;

static double wallclock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void csc_transpose(const csc *A, csc *T)
{
    int i, j, p, q;
    T->n = A->m; T->m = A->n; T->nnz = A->nnz;
    T->p = (int *)xcalloc((size_t)(A->n + 1), sizeof(int));
    T->i = (int *)xmalloc(sizeof(int) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    T->x = (double *)xmalloc(sizeof(double) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    for (p = 0; p < A->nnz; p++) T->p[A->i[p] + 1]++;
    for (i = 0; i < A->n; i++) T->p[i + 1] += T->p[i];
    for (j = 0; j < A->m; j++) {
        for (p = A->p[j]; p < A->p[j + 1]; p++) {
            q = T->p[A->i[p]]++;
            T->i[q] = j;
            T->x[q] = A->x[p];
        }
    }
    for (i = A->n; i > 0; i--) T->p[i] = T->p[i - 1];
    T->p[0] = 0;
}

static csc csc_dup(const csc *A)
{
    csc B;
    B.n = A->n; B.m = A->m; B.nnz = A->nnz;
    B.p = (int *)xmalloc(sizeof(int) * (size_t)(A->m + 1));
    B.i = (int *)xmalloc(sizeof(int) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    B.x = (double *)xmalloc(sizeof(double) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    memcpy(B.p, A->p, sizeof(int) * (size_t)(A->m + 1));
    memcpy(B.i, A->i, sizeof(int) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    memcpy(B.x, A->x, sizeof(double) * (size_t)(A->nnz > 0 ? A->nnz : 1));
    return B;
}

static void csc_sort_sum(csc *M)
{
    int j, p, q, nnz = 0;
    int *newi;
    double *newx;
    int *cnt;
    for (j = 0; j < M->m; j++) {
        for (p = M->p[j] + 1; p < M->p[j + 1]; p++) {
            int ri = M->i[p];
            double rx = M->x[p];
            q = p - 1;
            while (q >= M->p[j] && M->i[q] > ri) { M->i[q + 1] = M->i[q]; M->x[q + 1] = M->x[q]; q--; }
            M->i[q + 1] = ri;
            M->x[q + 1] = rx;
        }
    }
    newi = (int *)xmalloc(sizeof(int) * (size_t)(M->nnz > 0 ? M->nnz : 1));
    newx = (double *)xmalloc(sizeof(double) * (size_t)(M->nnz > 0 ? M->nnz : 1));
    cnt = (int *)xmalloc(sizeof(int) * (size_t)(M->m + 1));
    for (j = 0; j < M->m; j++) {
        int start = nnz;
        for (p = M->p[j]; p < M->p[j + 1]; p++) {
            if (nnz > start && newi[nnz - 1] == M->i[p]) newx[nnz - 1] += M->x[p];
            else { newi[nnz] = M->i[p]; newx[nnz] = M->x[p]; nnz++; }
        }
        cnt[j] = nnz - start;
    }
    M->p[0] = 0;
    for (j = 0; j < M->m; j++) M->p[j + 1] = M->p[j] + cnt[j];
    memcpy(M->i, newi, sizeof(int) * (size_t)nnz);
    memcpy(M->x, newx, sizeof(double) * (size_t)nnz);
    M->nnz = nnz;
    free(newi); free(newx); free(cnt);
}

/* ------------------------------------------------------------------ */
/* equilibration                                                       */
/* ------------------------------------------------------------------ */
static void equilibrate(solver *S, int iters)
{
    int n = S->n, m = S->m, it, i, j, p, c;
    double *cn = (double *)xcalloc((size_t)n, sizeof(double));
    double *rn = (double *)xcalloc((size_t)m, sizeof(double));
    double *dcol = (double *)xmalloc(sizeof(double) * (size_t)n);
    double *drow = (double *)xmalloc(sizeof(double) * (size_t)m);
    csc *A = &S->A, *P = &S->P;
    for (j = 0; j < n; j++) { S->dc[j] = 1.0; }
    for (i = 0; i < m; i++) S->dr[i] = 1.0;
    for (it = 0; it < iters; it++) {
        for (j = 0; j < n; j++) cn[j] = 0.0;
        for (i = 0; i < m; i++) rn[i] = 0.0;
        for (j = 0; j < n; j++) {
            for (p = A->p[j]; p < A->p[j + 1]; p++) {
                double a = fabs(A->x[p]);
                if (a > cn[j]) cn[j] = a;
                if (a > rn[A->i[p]]) rn[A->i[p]] = a;
            }
            for (p = P->p[j]; p < P->p[j + 1]; p++) {
                double a = fabs(P->x[p]);
                if (a > cn[j]) cn[j] = a;
            }
        }
        for (j = 0; j < n; j++) dcol[j] = (cn[j] > 1e-300) ? 1.0 / sqrt(cn[j]) : 1.0;
        for (c = 0; c < S->K.ncones; c++) {
            int st = S->K.start[c], w = S->K.start[c + 1] - st;
            double mx = 0.0, d;
            for (i = 0; i < w; i++) if (rn[st + i] > mx) mx = rn[st + i];
            d = (mx > 1e-300) ? 1.0 / sqrt(mx) : 1.0;
            for (i = 0; i < w; i++) drow[st + i] = d;
        }
        for (j = 0; j < n; j++) {
            double dcj = dcol[j];
            for (p = A->p[j]; p < A->p[j + 1]; p++) A->x[p] *= drow[A->i[p]] * dcj;
            for (p = P->p[j]; p < P->p[j + 1]; p++) P->x[p] *= dcj * dcol[P->i[p]];
            S->q[j] *= dcj;
            S->dc[j] *= dcj;
        }
        for (i = 0; i < m; i++) { S->b[i] *= drow[i]; S->dr[i] *= drow[i]; }
    }
    free(cn); free(rn); free(dcol); free(drow);
}

/* ------------------------------------------------------------------ */
/* linear system: hybrid normal equations with equality block           */
/*   [[ M , Aeq' ],                                                    */
/*    [ Aeq, -d  ]]   M = P + Acone' H Acone                           */
/* ------------------------------------------------------------------ */
static void build_system(solver *S)
{
    int n = S->n, m = S->m, neq = S->neq, nk = n + neq;
    csc *A = &S->A, *P = &S->P, *At = &S->At;
    int j, p, q, k, r, cnt, pos;
    int *mark = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
    int *colstart;
    S->nk = nk;
    S->Mp = (int *)xcalloc((size_t)(nk + 1), sizeof(int));
    S->Mi = NULL;
    for (j = 0; j < nk; j++) mark[j] = -1;

    /* pass 1: counts */
    for (j = 0; j < n; j++) {
        cnt = 1;
        mark[j] = j;
        for (p = A->p[j]; p < A->p[j + 1]; p++) {
            r = A->i[p];
            if (S->K.type[S->rowcone[r]] == 0) continue;
            for (q = At->p[r]; q < At->p[r + 1]; q++) {
                k = At->i[q];
                if (k > j && mark[k] != j) { mark[k] = j; cnt++; }
            }
        }
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            r = P->i[p];
            if (r <= j && mark[r] != j) { mark[r] = j; cnt++; }
        }
        S->Mp[j + 1] = S->Mp[j] + cnt;
    }
    for (k = 0; k < neq; k++) {
        int row = S->eqsrc[k];
        cnt = 1;   /* the (2,2) diagonal */
        for (p = At->p[row]; p < At->p[row + 1]; p++) cnt++;
        S->Mp[n + k + 1] = S->Mp[n + k] + cnt;
    }
    S->Mi = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    S->Mx = (double *)xcalloc((size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1), sizeof(double));
    colstart = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));

    /* pass 2: fill and sort */
    for (j = 0; j < n; j++) {
        pos = S->Mp[j];
        mark[j] = j;
        S->Mi[pos++] = j;
        for (p = A->p[j]; p < A->p[j + 1]; p++) {
            r = A->i[p];
            if (S->K.type[S->rowcone[r]] == 0) continue;
            for (q = At->p[r]; q < At->p[r + 1]; q++) {
                k = At->i[q];
                if (k > j && mark[k] != j) { mark[k] = j; S->Mi[pos++] = k; }
            }
        }
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            r = P->i[p];
            if (r <= j && mark[r] != j) { mark[r] = j; S->Mi[pos++] = r; }
        }
        /* sort */
        {
            int a, b2, lo = S->Mp[j], hi = pos;
            for (a = lo + 1; a < hi; a++) {
                int v = S->Mi[a];
                b2 = a - 1;
                while (b2 >= lo && S->Mi[b2] > v) { S->Mi[b2 + 1] = S->Mi[b2]; b2--; }
                S->Mi[b2 + 1] = v;
            }
        }
        colstart[j] = S->Mp[j];
    }
    for (k = 0; k < neq; k++) {
        int row = S->eqsrc[k];
        pos = S->Mp[n + k];
        for (p = At->p[row]; p < At->p[row + 1]; p++) S->Mi[pos++] = At->i[p];
        S->Mi[pos++] = n + k;
        {
            int a, b2, lo = S->Mp[n + k], hi = pos;
            for (a = lo + 1; a < hi; a++) {
                int v = S->Mi[a];
                b2 = a - 1;
                while (b2 >= lo && S->Mi[b2] > v) { S->Mi[b2 + 1] = S->Mi[b2]; b2--; }
                S->Mi[b2 + 1] = v;
            }
        }
    }
    free(colstart);
    free(mark);

    /* ordering */
    S->perm = (int *)xmalloc(sizeof(int) * (size_t)nk);
    S->ipos = (int *)xmalloc(sizeof(int) * (size_t)nk);
    {
        signed char *dfr = (signed char *)xcalloc((size_t)nk, 1);
        int lastmode = (neq <= 600) ? 2 : 1;
        for (k = 0; k < neq; k++) dfr[n + k] = (signed char)lastmode;
        amd_order(nk, S->Mp, S->Mi, S->perm, dfr);
        free(dfr);
    }
    for (j = 0; j < nk; j++) S->ipos[S->perm[j]] = j;

    /* permuted pattern (upper triangle) */
    S->Qm = (int *)xcalloc((size_t)(nk + 1), sizeof(int));
    S->map = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    for (j = 0; j < nk; j++) {
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
            int row = S->Mi[p], a = S->ipos[row], b2 = S->ipos[j];
            int col = a > b2 ? a : b2;
            S->Qm[col + 1]++;
        }
    }
    for (j = 0; j < nk; j++) S->Qm[j + 1] += S->Qm[j];
    S->Qi = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    S->Qx = (double *)xmalloc(sizeof(double) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    {
        int *fill = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
        memcpy(fill, S->Qm, sizeof(int) * (size_t)(nk + 1));
        for (j = 0; j < nk; j++) {
            for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
                int row = S->Mi[p], a = S->ipos[row], b2 = S->ipos[j];
                int col = a > b2 ? a : b2, rw = a > b2 ? b2 : a;
                int dst = fill[col]++;
                S->Qi[dst] = rw;
                S->map[p] = dst;
            }
        }
        free(fill);
    }
    /* symbolic */
    S->Lp = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
    S->Li = NULL;
    S->parent = (int *)xmalloc(sizeof(int) * (size_t)nk);
    S->lnz = (int *)xmalloc(sizeof(int) * (size_t)nk);
    ldl_symbolic(nk, S->Qm, S->Qi, S->Lp, NULL, S->parent, S->lnz);
    S->Li = (int *)xmalloc(sizeof(int) * (size_t)(S->Lp[nk] > 0 ? S->Lp[nk] : 1));
    S->Lx = (double *)xmalloc(sizeof(double) * (size_t)(S->Lp[nk] > 0 ? S->Lp[nk] : 1));
    S->D = (double *)xmalloc(sizeof(double) * (size_t)nk);
    S->Dinv = (double *)xmalloc(sizeof(double) * (size_t)nk);
    S->dgsign = (signed char *)xmalloc((size_t)nk);
}

/* ------------------------------------------------------------------ */
/* assembly of the numeric values                                       */
/* ------------------------------------------------------------------ */
static void assemble(solver *S)
{
    int n = S->n, neq = S->neq, j, p, q, r, k, b;
    csc *A = &S->A, *P = &S->P, *At = &S->At;
    int *blkmark = S->blkmark, *blktouch = S->blktouch;
    double *v = S->av, *y = S->ay, *acc = S->acc;
    int nblk;

    for (j = 0; j < S->K.ncones; j++) blkmark[j] = -1;
    /* M = P + Acone' H Acone, column by column */
    for (j = 0; j < n; j++) {
        int nb = 0;
        for (p = A->p[j]; p < A->p[j + 1]; p++) {
            r = A->i[p];
            if (S->K.type[S->rowcone[r]] == 0) continue;
            v[r] = A->x[p];
            if (blkmark[S->rowcone[r]] != j) {
                blkmark[S->rowcone[r]] = j;
                blktouch[nb++] = S->rowcone[r];
            }
        }
        if (S->verbose && S->nk <= 12 && j < 2) {
            int a2;
            fprintf(stderr, "col %d nb=%d:", j, nb);
            for (a2 = 0; a2 < nb; a2++) fprintf(stderr, " c%d", blktouch[a2]);
            fprintf(stderr, " v:");
            for (a2 = 0; a2 < S->m; a2++) if (v[a2] != 0.0) fprintf(stderr, " [%d]=%g", a2, v[a2]);
            fprintf(stderr, "\n");
        }
        for (b = 0; b < nb; b++) cone_h_block(&S->K, blktouch[b], S->s, S->z, v, y);
        if (S->verbose && S->nk <= 12 && j < 2) {
            int a2;
            fprintf(stderr, "   y:");
            for (a2 = 0; a2 < S->m; a2++) if (y[a2] != 0.0) fprintf(stderr, " [%d]=%g", a2, y[a2]);
            fprintf(stderr, "  Atp:");
            for (a2 = 0; a2 < S->m; a2++) fprintf(stderr, " %d", S->At.p[a2]);
            fprintf(stderr, "\n");
        }
        for (b = 0; b < nb; b++) {
            int c = blktouch[b];
            int st = S->K.start[c], w = S->K.start[c + 1] - st;
            for (r = st; r < st + w; r++) {
                double yr = y[r];
                y[r] = 0.0;
                if (yr == 0.0) continue;
                for (q = At->p[r]; q < At->p[r + 1]; q++) acc[At->i[q]] += yr * At->x[q];
            }
        }
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
            int row = S->Mi[p];
            S->Mx[p] = acc[row];
            acc[row] = 0.0;
        }
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            r = P->i[p];
            if (r <= j) {
                int lo = S->Mp[j], hi = S->Mp[j + 1] - 1, mid;
                while (lo <= hi) {
                    mid = (lo + hi) / 2;
                    if (S->Mi[mid] == r) { S->Mx[mid] += P->x[p]; break; }
                    else if (S->Mi[mid] < r) lo = mid + 1;
                    else hi = mid - 1;
                }
            }
        }
        for (p = A->p[j]; p < A->p[j + 1]; p++) v[A->i[p]] = 0.0;
    }
    /* equality block */
    for (k = 0; k < neq; k++) {
        int row = S->eqsrc[k];
        for (p = S->Mp[n + k]; p < S->Mp[n + k + 1]; p++) {
            int r2 = S->Mi[p];
            if (r2 == n + k) S->Mx[p] = -1e-14;
            else {
                double val = 0.0;
                /* find the entry A(row, r2) */
                int lo = A->p[r2], hi = A->p[r2 + 1] - 1, mid;
                while (lo <= hi) {
                    mid = (lo + hi) / 2;
                    if (A->i[mid] == row) { val = A->x[mid]; break; }
                    else if (A->i[mid] < row) lo = mid + 1;
                    else hi = mid - 1;
                }
                S->Mx[p] = val;
            }
        }
    }
    /* expected pivot signs and permutation of the values */
    for (j = 0; j < S->nk; j++) S->dgsign[j] = 1;
    for (k = 0; k < neq; k++) S->dgsign[n + k] = -1;
    {
        int nk = S->nk;
        for (j = 0; j < nk; j++) {
            for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
                if (S->Mi[p] == j && j >= n) S->dgsign[j] = -1;
            }
        }
    }
    /* dgsign must be in the permuted order */
    {
        int nk = S->nk;
        signed char *tmp = (signed char *)xmalloc((size_t)nk);
        for (j = 0; j < nk; j++) tmp[S->ipos[j]] = S->dgsign[j];
        memcpy(S->dgsign, tmp, (size_t)nk);
        free(tmp);
    }
    for (j = 0; j < S->nk; j++) {
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) S->Qx[S->map[p]] = S->Mx[p];
    }
    (void)nblk;
}


/* ------------------------------------------------------------------ */
/* full KKT system:  [[P, A'],[A, -Hinv]]                              */
/* ------------------------------------------------------------------ */
static double t_amd = 0.0, t_sym = 0.0, t_pat = 0.0;
static double wallclock2(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void build_kkt_system(solver *S)
{
    int n = S->n, m = S->m, nk = n + m;
    csc *A = &S->A, *P = &S->P, *At = &S->At;
    int i, j, p, q, k, cnt, pos, c;
    int *mark;
    S->nk = nk;
    S->Mp = (int *)xcalloc((size_t)(nk + 1), sizeof(int));
    mark = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
    for (i = 0; i < nk; i++) mark[i] = -1;
    /* column j < n : P upper triangle (always include the diagonal) */
    for (j = 0; j < n; j++) {
        cnt = 1;
        mark[j] = j;
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            int r = P->i[p];
            if (r <= j && mark[r] != j) { mark[r] = j; cnt++; }
        }
        S->Mp[j + 1] = S->Mp[j] + cnt;
    }
    /* column n+i : A row i, then the (2,2) block of the cone of row i */
    for (i = 0; i < m; i++) {
        c = S->rowcone[i];
        int w = S->K.start[c + 1] - S->K.start[c];
        int t = S->K.type[c];
        cnt = At->p[i + 1] - At->p[i];
        if (t == 2 || t == 3 || t == 4) {
            int off = i - S->K.start[c];
            cnt += off + 1;                 /* upper triangle within the block */
        } else cnt += 1;
        S->Mp[n + i + 1] = S->Mp[n + i] + cnt;
    }
    S->Mi = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    S->Mx = (double *)xcalloc((size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1), sizeof(double));
    S->off22 = (int *)xmalloc(sizeof(int) * (size_t)(m + 1));
    for (j = 0; j < n; j++) {
        pos = S->Mp[j];
        mark[j] = j;
        S->Mi[pos++] = j;
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            int r = P->i[p];
            if (r <= j && mark[r] != j) { mark[r] = j; S->Mi[pos++] = r; }
        }
        {
            int a, b2, lo = S->Mp[j], hi = pos;
            for (a = lo + 1; a < hi; a++) {
                int val = S->Mi[a];
                b2 = a - 1;
                while (b2 >= lo && S->Mi[b2] > val) { S->Mi[b2 + 1] = S->Mi[b2]; b2--; }
                S->Mi[b2 + 1] = val;
            }
        }
    }
    for (i = 0; i < m; i++) {
        c = S->rowcone[i];
        int st = S->K.start[c], w = S->K.start[c + 1] - st, t = S->K.type[c];
        int off = i - st;
        pos = S->Mp[n + i];
        for (p = At->p[i]; p < At->p[i + 1]; p++) S->Mi[pos++] = At->i[p];
        S->off22[i] = pos;
        if (t == 2 || t == 3 || t == 4) {
            int r;
            for (r = 0; r <= off; r++) S->Mi[pos++] = n + st + r;
        } else S->Mi[pos++] = n + i;
        {
            int a, b2, lo = S->Mp[n + i], hi = pos;
            for (a = lo + 1; a < hi; a++) {
                int val = S->Mi[a];
                b2 = a - 1;
                while (b2 >= lo && S->Mi[b2] > val) { S->Mi[b2 + 1] = S->Mi[b2]; b2--; }
                S->Mi[b2 + 1] = val;
            }
        }
        (void)w;
    }
    free(mark);
    /* ordering with deferral of zero-diagonal x nodes and zero cone rows */
    double t0 = wallclock2();
    t_pat = t0;
    S->perm = (int *)xmalloc(sizeof(int) * (size_t)nk);
    S->ipos = (int *)xmalloc(sizeof(int) * (size_t)nk);
    {
        signed char *dfr = (signed char *)xcalloc((size_t)nk, 1);
        for (j = 0; j < n; j++) {
            double dg = 0.0;
            for (p = P->p[j]; p < P->p[j + 1]; p++) if (P->i[p] == j) dg = P->x[p];
            if (dg <= 1e-13) dfr[j] = 1;
        }
        for (i = 0; i < m; i++) if (S->K.type[S->rowcone[i]] == 0) dfr[n + i] = 2;
        amd_order(nk, S->Mp, S->Mi, S->perm, dfr);
        free(dfr);
    }
    {
        char *seen = (char *)xcalloc((size_t)nk, 1);
        int bad = 0;
        for (j = 0; j < nk; j++) {
            int o = S->perm[j];
            if (o < 0 || o >= nk || seen[o]) { bad = 1; break; }
            seen[o] = 1;
        }
        if (bad) { for (j = 0; j < nk; j++) S->perm[j] = j; }
        free(seen);
    }
    for (j = 0; j < nk; j++) S->ipos[S->perm[j]] = j;
    t_amd = wallclock2();
    S->Qm = (int *)xcalloc((size_t)(nk + 1), sizeof(int));
    S->map = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    for (j = 0; j < nk; j++) {
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
            int row = S->Mi[p], a = S->ipos[row], b2 = S->ipos[j];
            int col = a > b2 ? a : b2;
            S->Qm[col + 1]++;
        }
    }
    for (j = 0; j < nk; j++) S->Qm[j + 1] += S->Qm[j];
    S->Qi = (int *)xmalloc(sizeof(int) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    S->Qx = (double *)xmalloc(sizeof(double) * (size_t)(S->Mp[nk] > 0 ? S->Mp[nk] : 1));
    {
        int *fill = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
        memcpy(fill, S->Qm, sizeof(int) * (size_t)(nk + 1));
        for (j = 0; j < nk; j++) {
            for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) {
                int row = S->Mi[p], a = S->ipos[row], b2 = S->ipos[j];
                int col = a > b2 ? a : b2, rw = a > b2 ? b2 : a;
                int dst = fill[col]++;
                S->Qi[dst] = rw;
                S->map[p] = dst;
            }
        }
        free(fill);
    }
    S->Lp = (int *)xmalloc(sizeof(int) * (size_t)(nk + 1));
    S->parent = (int *)xmalloc(sizeof(int) * (size_t)nk);
    S->lnz = (int *)xmalloc(sizeof(int) * (size_t)nk);
    ldl_symbolic(nk, S->Qm, S->Qi, S->Lp, NULL, S->parent, S->lnz);
    t_sym = wallclock2();
    if (S->verbose) fprintf(stderr, "kkt setup: amd=%.3fs symbolic=%.3fs nnzL=%d\n", t_amd - t_pat, t_sym - t_amd, S->Lp[nk]);
    S->Li = (int *)xmalloc(sizeof(int) * (size_t)(S->Lp[nk] > 0 ? S->Lp[nk] : 1));
    S->Lx = (double *)xmalloc(sizeof(double) * (size_t)(S->Lp[nk] > 0 ? S->Lp[nk] : 1));
    S->D = (double *)xmalloc(sizeof(double) * (size_t)nk);
    S->Dinv = (double *)xmalloc(sizeof(double) * (size_t)nk);
    S->dgsign = (signed char *)xmalloc((size_t)nk);
    for (j = 0; j < nk; j++) S->dgsign[j] = (j < n) ? 1 : -1;
    {
        signed char *tmp = (signed char *)xmalloc((size_t)nk);
        for (j = 0; j < nk; j++) tmp[S->ipos[j]] = S->dgsign[j];
        memcpy(S->dgsign, tmp, (size_t)nk);
        free(tmp);
    }
    /* scratch for the largest dense block */
    S->hblk_cap = 0;
    for (c = 0; c < S->K.ncones; c++) {
        int w = S->K.start[c + 1] - S->K.start[c];
        if (S->K.type[c] == 2 || S->K.type[c] == 3 || S->K.type[c] == 4)
            if (w * w > S->hblk_cap) S->hblk_cap = w * w;
    }
    S->Hblk = (double *)xmalloc(sizeof(double) * (size_t)(S->hblk_cap > 0 ? S->hblk_cap : 1));
}

static void assemble_kkt(solver *S)
{
    int n = S->n, m = S->m, i, j, p, c;
    csc *A = &S->A, *P = &S->P, *At = &S->At;
    int *fill;
    /* (1,1): P */
    for (j = 0; j < n; j++) {
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) S->Mx[p] = 0.0;
        S->Mx[S->Mp[j + 1] - 1] = 1e-13;  /* the diagonal is the last entry */
        for (p = P->p[j]; p < P->p[j + 1]; p++) {
            int r = P->i[p];
            if (r <= j) {
                int lo = S->Mp[j], hi = S->Mp[j + 1] - 1, mid;
                while (lo <= hi) {
                    mid = (lo + hi) / 2;
                    if (S->Mi[mid] == r) { S->Mx[mid] += P->x[p]; break; }
                    else if (S->Mi[mid] < r) lo = mid + 1;
                    else hi = mid - 1;
                }
            }
        }
    }
    /* (1,2) and (2,2) */
    for (i = 0; i < m; i++) {
        c = S->rowcone[i];
        int st = S->K.start[c], w = S->K.start[c + 1] - st, t = S->K.type[c];
        int off = i - st, r;
        for (p = S->Mp[n + i]; p < S->Mp[n + i + 1]; p++) S->Mx[p] = 0.0;
        for (p = At->p[i]; p < At->p[i + 1]; p++) {
            int col = At->i[p];
            double val = At->x[p];
            int lo = S->Mp[n + i], hi = S->Mp[n + i + 1] - 1, mid;
            while (lo <= hi) {
                mid = (lo + hi) / 2;
                if (S->Mi[mid] == col) { S->Mx[mid] = val; break; }
                else if (S->Mi[mid] < col) lo = mid + 1;
                else hi = mid - 1;
            }
        }
        if (t == 2 || t == 3 || t == 4) {
            double *H = S->Hblk;
            int done = -1;
            /* the dense block is recomputed once per cone (when i is its first row) */
            if (off == 0) cone_hinv_dense(&S->K, c, S->s, S->z, H);
            else {
                /* reuse the stored block */
                H = S->Hblk;
            }
            (void)done;
            for (r = 0; r <= off; r++) {
                int pos = S->Mp[n + i + 1] - 1 - (off - r);
                S->Mx[pos] = -H[r * w + off];
            }
        } else {
            S->Mx[S->Mp[n + i + 1] - 1] = (t == 0) ? -1e-14 : -(S->s[i] / S->z[i]);
        }
    }
    fill = NULL;
    if (getenv("KKTDBG")) {
        int t = 95 + n;
        fprintf(stderr, "col %d:", t);
        for (p = S->Mp[t]; p < S->Mp[t + 1]; p++) fprintf(stderr, " (%d)=%g", S->Mi[p], S->Mx[p]);
        fprintf(stderr, "\n");
    }
    for (j = 0; j < S->nk; j++) {
        for (p = S->Mp[j]; p < S->Mp[j + 1]; p++) S->Qx[S->map[p]] = S->Mx[p];
    }
    (void)fill; (void)A;
}

/* ------------------------------------------------------------------ */
/* checks on the original problem data                                  */
/* ------------------------------------------------------------------ */
static int check_solved(const problem *pr, conedata *K, const double *x,
                        const double *z, double tol, double *res)
{
    int n = pr->n, m = pr->m, i;
    double *Ax = (double *)xmalloc(sizeof(double) * (size_t)m);
    double *Px = (double *)xmalloc(sizeof(double) * (size_t)n);
    double *Atz = (double *)xmalloc(sizeof(double) * (size_t)n);
    double *s = (double *)xmalloc(sizeof(double) * (size_t)m);
    double rp = 0.0, rd = 0.0, xPx, qx, bz, p0, d0, gap, scale, nAx, ns, nb, nPx, nq, nAtz;
    double cvp, cvd;
    int ok = 0;
    spmv(&pr->A, x, Ax);
    for (i = 0; i < m; i++) s[i] = pr->b[i] - Ax[i];
    spmv(&pr->P, x, Px);
    spmv_t(&pr->A, z, Atz);
    nAx = nrminf(Ax, m); ns = nrminf(s, m); nb = nrminf(pr->b, m);
    {
        double mx = nAx > ns ? nAx : ns;
        if (nb > mx) mx = nb;
        rp = 0.0;
        for (i = 0; i < m; i++) { double a = fabs(Ax[i] + s[i] - pr->b[i]); if (a > rp) rp = a; }
        rp /= (1.0 + mx);
    }
    nPx = nrminf(Px, n); nq = nrminf(pr->q, n); nAtz = nrminf(Atz, n);
    {
        double mx = nPx > nq ? nPx : nq;
        if (nAtz > mx) mx = nAtz;
        rd = 0.0;
        for (i = 0; i < n; i++) { double a = fabs(Px[i] + pr->q[i] + Atz[i]); if (a > rd) rd = a; }
        rd /= (1.0 + mx);
    }
    xPx = dot(x, Px, n);
    qx = dot(pr->q, x, n);
    bz = dot(pr->b, z, m);
    p0 = 0.5 * xPx + qx;
    d0 = -0.5 * xPx - bz;
    gap = fabs(p0 - d0);
    scale = fabs(p0) > fabs(d0) ? fabs(p0) : fabs(d0);
    cvp = cone_violation(K, s, 0, 1.0);
    cvd = cone_violation(K, z, 1, 1.0);
    if (res) {
        res[0] = rp; res[1] = rd; res[2] = cvp; res[3] = cvd;
        res[4] = gap; res[5] = scale > 0 ? gap / scale : 0.0;
    }
    if (rp <= tol && rd <= tol && cvp <= tol && cvd <= tol &&
        (gap <= tol || (scale > 0.0 && gap / scale <= tol))) ok = 1;
    free(Ax); free(Px); free(Atz); free(s);
    return ok;
}

static double maxabs_data(const csc *M)
{
    int p;
    double r = 0.0;
    for (p = 0; p < M->nnz; p++) { double a = fabs(M->x[p]); if (a > r) r = a; }
    return r;
}

static int check_pinf(const problem *pr, conedata *K, const double *z, double tol, double *res)
{
    int m = pr->m, i;
    double nz = nrminf(z, m), nb = nrminf(pr->b, m);
    double a = maxabs_data(&pr->A);
    double *zh = (double *)xmalloc(sizeof(double) * (size_t)m);
    double *tmp = (double *)xmalloc(sizeof(double) * (size_t)pr->n);
    double margin, lin, cone;
    int ok = 0;
    if (!(nz > 0.0) || !(nb > 0.0)) { free(zh); free(tmp); return 0; }
    if (!(a > 0.0)) a = 1.0;
    for (i = 0; i < m; i++) zh[i] = z[i] / nz;
    margin = -dot(pr->b, zh, m) / nb;
    if (margin > tol) {
        spmv_t(&pr->A, zh, tmp);
        lin = nrminf(tmp, pr->n) / (a * margin);
        if (lin <= tol) {
            cone = cone_violation(K, zh, 1, 1.0) / margin;
            if (cone <= tol) ok = 1;
            if (res) { res[0] = margin; res[1] = lin; res[2] = cone; }
        } else if (res) { res[0] = margin; res[1] = lin; res[2] = 1e30; }
    } else if (res) { res[0] = margin; res[1] = 1e30; res[2] = 1e30; }
    free(zh); free(tmp);
    return ok;
}

static int check_dinf(const problem *pr, conedata *K, const double *x, double tol, double *res)
{
    int n = pr->n, m = pr->m, i;
    double nx = nrminf(x, n), nq = nrminf(pr->q, n);
    double a = maxabs_data(&pr->A), h = maxabs_data(&pr->P);
    double *xh = (double *)xmalloc(sizeof(double) * (size_t)n);
    double *tmp = (double *)xmalloc(sizeof(double) * (size_t)m);
    double *sh = (double *)xmalloc(sizeof(double) * (size_t)m);
    double margin, quad, lin, cone;
    int ok = 0;
    if (!(nx > 0.0) || !(nq > 0.0)) { free(xh); free(tmp); free(sh); return 0; }
    if (!(a > 0.0)) a = 1.0;
    if (!(h > 0.0)) h = 1.0;
    for (i = 0; i < n; i++) xh[i] = x[i] / nx;
    margin = -dot(pr->q, xh, n) / nq;
    if (margin > tol) {
        spmv(&pr->P, xh, tmp);
        quad = nrminf(tmp, n) / (h * margin);
        if (quad <= tol) {
            spmv(&pr->A, xh, tmp);
            for (i = 0; i < m; i++) sh[i] = -tmp[i] / a;
            lin = 0.0;
            for (i = 0; i < m; i++) {
                double v = fabs(tmp[i] / a + sh[i] / a);
                if (v > lin) lin = v;
            }
            lin /= margin;
            cone = cone_violation(K, sh, 0, 1.0) / margin;
            if (lin <= tol && cone <= tol) ok = 1;
            if (res) { res[0] = margin; res[1] = quad; res[2] = lin; res[3] = cone; }
        } else if (res) { res[0] = margin; res[1] = quad; res[2] = 1e30; res[3] = 1e30; }
    } else if (res) { res[0] = margin; res[1] = 1e30; res[2] = 1e30; res[3] = 1e30; }
    free(xh); free(tmp); free(sh);
    return ok;
}


/* one Newton solve for the given complementarity right hand side */
static void newton_step(solver *S, double *nrc, double *dx, double *ds, double *dz)
{
    int n = S->n, m = S->m, i, j;
    double *rp = S->rp, *rd = S->rd, *rhs = S->rhs, *w1 = S->w1, *w2 = S->w2, *w3 = S->w3;
    if (S->use_kkt) {
        /* rhs = [-rd ; -rp + Hinv nrc] */
        for (j = 0; j < n; j++) rhs[j] = -rd[j];
        /* w1 = Hinv nrc  (Hinv = W^-2; blockwise via the dense-free operator) */
        cone_hinv_apply_op(&S->K, S->s, S->z, nrc, w1);
        for (i = 0; i < m; i++) rhs[n + i] = -rp[i] - w1[i];
    } else {
        cone_h_apply(&S->K, S->s, S->z, rp, w1);
        for (i = 0; i < m; i++) if (S->K.type[S->rowcone[i]] == 0) w1[i] = 0.0;
        for (i = 0; i < m; i++) w1[i] += nrc[i];
        spmv_t(&S->A, w1, w2);
        for (j = 0; j < n; j++) rhs[j] = -rd[j] - w2[j];
        for (i = 0; i < S->neq; i++) rhs[n + i] = -rp[S->eqsrc[i]];
    }
    for (j = 0; j < S->nk; j++) dx[j] = rhs[S->perm[j]];
    ldl_solve(S->nk, S->Lp, S->Li, S->Lx, S->Dinv, dx);
    /* one step of iterative refinement in the unpermuted ordering */
    if (!getenv("NOREFINE")) {
        double *sol = (double *)xmalloc(sizeof(double) * (size_t)S->nk);
        double *res = (double *)xmalloc(sizeof(double) * (size_t)S->nk);
        double *cor = (double *)xmalloc(sizeof(double) * (size_t)S->nk);
        int a, b3, pp, it2;
        for (j = 0; j < S->nk; j++) sol[S->perm[j]] = dx[j];
        for (it2 = 0; it2 < 2; it2++) {
            double rn = 0.0, bn = 0.0;
            for (a = 0; a < S->nk; a++) res[a] = rhs[a];
            for (b3 = 0; b3 < S->nk; b3++) {
                for (pp = S->Mp[b3]; pp < S->Mp[b3 + 1]; pp++) {
                    int rw = S->Mi[pp];
                    double val = S->Mx[pp];
                    res[rw] -= val * sol[b3];
                    if (rw != b3) res[b3] -= val * sol[rw];
                }
            }
            for (a = 0; a < S->nk; a++) { double t = fabs(res[a]); if (t > rn) rn = t; t = fabs(rhs[a]); if (t > bn) bn = t; }
            if (!(rn > 1e-13 * (bn + 1e-300))) break;
            for (j = 0; j < S->nk; j++) cor[j] = res[S->perm[j]];
            ldl_solve(S->nk, S->Lp, S->Li, S->Lx, S->Dinv, cor);
            for (j = 0; j < S->nk; j++) sol[S->perm[j]] += cor[j];
        }
        for (j = 0; j < S->nk; j++) dx[j] = sol[S->perm[j]];
        free(sol); free(res); free(cor);
    }
    for (j = 0; j < S->nk; j++) w3[S->perm[j]] = dx[j];
    for (j = 0; j < n; j++) dx[j] = w3[j];
    if (S->use_kkt) {
        for (i = 0; i < m; i++) dz[i] = w3[n + i];
    } else {
        for (i = 0; i < S->neq; i++) dz[S->eqsrc[i]] = w3[n + i];
    }
    if (S->use_kkt && S->verbose && getenv("KKTDBG")) {
        /* verify the assembled matrix: K * sol = rhs */
        {
            int a, b3, pp;
            double *sol = (double *)xmalloc(sizeof(double) * (size_t)S->nk);
            double *out = (double *)xcalloc((size_t)S->nk, sizeof(double));
            double err = 0.0;
            for (a = 0; a < n; a++) sol[a] = dx[a];
            for (a = 0; a < m; a++) sol[n + a] = dz[a];
            for (b3 = 0; b3 < S->nk; b3++) {
                for (pp = S->Mp[b3]; pp < S->Mp[b3 + 1]; pp++) {
                    int rw = S->Mi[pp];
                    double val = S->Mx[pp];
                    out[rw] += val * sol[b3];
                    if (rw != b3) out[b3] += val * sol[rw];
                }
            }
            for (a = 0; a < S->nk; a++) { double t = fabs(out[a] - rhs[a]); if (t > err) err = t; }
            fprintf(stderr, "   assembled matvec err=%.3e (rhs[0]=%g out[0]=%g)\n", err, rhs[0], out[0]);
            free(sol); free(out);
        }
        /* verify  P dx + A' dz = -rd  and  A dx - Hinv dz = rhs2 */
        double e1 = 0.0, e2 = 0.0;
        int a;
        double *t1 = (double *)xmalloc(sizeof(double) * (size_t)(n > m ? n : m));
        spmv(&S->P, dx, t1);
        for (a = 0; a < n; a++) {
            double t = t1[a];
            for (i = 0; i < m; i++) t += S->A.x[0] * 0.0;
            e1 = e1;
        }
        spmv_t(&S->A, dz, t1);
        for (a = 0; a < n; a++) {
            double acc = 0.0;
            for (i = S->P.p[a]; i < S->P.p[a + 1]; i++) acc += S->P.x[i] * dx[S->P.i[i]];
            { double t = fabs(acc + t1[a] + rd[a]); if (t > e1) e1 = t; }
        }
        spmv(&S->A, dx, t1);
        cone_hinv_apply_op(&S->K, S->s, S->z, dz, w2);
        for (a = 0; a < m; a++) {
            double t = fabs(t1[a] - w2[a] - rhs[n + a]);
            if (t > e2) e2 = t;
        }
        fprintf(stderr, "   kkt residuals: eq1=%.3e eq2=%.3e  (rhs2[0]=%g)\n", e1, e2, rhs[n]);
        free(t1);
    }
    spmv(&S->A, dx, w1);
    for (i = 0; i < m; i++) ds[i] = -rp[i] - w1[i];
    for (i = 0; i < m; i++) if (S->K.type[S->rowcone[i]] == 0) ds[i] = 0.0;
    if (S->use_kkt) {
        /* dz already set; nothing else */
    } else {
        cone_h_apply(&S->K, S->s, S->z, ds, w1);
        for (i = 0; i < m; i++) if (S->K.type[S->rowcone[i]] != 0) dz[i] = nrc[i] - w1[i];
    }
    if (S->verbose && getenv("NRES")) {
        if (getenv("DUMP")) {
            int a;
            fprintf(stderr, "   dx:"); for (a = 0; a < n && a < 10; a++) fprintf(stderr, " %g", dx[a]);
            fprintf(stderr, "\n   ds:"); for (a = 0; a < m && a < 10; a++) fprintf(stderr, " %g", ds[a]);
            fprintf(stderr, "\n   dz:"); for (a = 0; a < m && a < 10; a++) fprintf(stderr, " %g", dz[a]);
            fprintf(stderr, "\n   nrc:"); for (a = 0; a < m && a < 10; a++) fprintf(stderr, " %g", nrc[a]);
            fprintf(stderr, "\n");
        }
        double e1 = 0.0, e2 = 0.0, e3 = 0.0;
        double *t1 = (double *)xmalloc(sizeof(double) * (size_t)(n > m ? n : m));
        int a;
        spmv(&S->P, dx, t1);
        spmv_t(&S->A, dz, w1);
        for (a = 0; a < n; a++) { double t = fabs(t1[a] + w1[a] + rd[a]); if (t > e1) e1 = t; }
        spmv(&S->A, dx, t1);
        for (a = 0; a < m; a++) { double t = fabs(t1[a] + ds[a] + rp[a]); if (t > e2) e2 = t; }
        cone_h_apply(&S->K, S->s, S->z, ds, w1);
        for (a = 0; a < m; a++) if (S->K.type[S->rowcone[a]] != 0) {
            double t = fabs(w1[a] + dz[a] - nrc[a]); if (t > e3) e3 = t;
        }
        fprintf(stderr, "   newton res: dual=%.2e primal=%.2e comp=%.2e\n", e1, e2, e3);
        free(t1);
    }
}

/* ------------------------------------------------------------------ */
/* the interior point iteration                                        */
/* ------------------------------------------------------------------ */
typedef struct {
    int status;             /* 0 solved, 1 primal infeasible, 2 dual infeasible, 3 unresolved */
    double *x, *s, *z;      /* original coordinates */
    double obj_p, obj_d;
} result;

static void unscale(solver *S, double *xo, double *zo)
{
    int i;
    for (i = 0; i < S->n; i++) xo[i] = S->dc[i] * S->x[i];
    for (i = 0; i < S->m; i++) zo[i] = S->dr[i] * S->z[i] / S->gam;
}

static int iterate(solver *S, double tlimit, result *R)
{
    int n = S->n, m = S->m, it, i, j;
    double *x = S->x, *s = S->s, *z = S->z;
    double *rp = S->rp, *rd = S->rd, *nrc = S->nrc, *dx = S->dx, *ds = S->ds, *dz = S->dz;
    double *dsaff = S->dsaff, *dzaff = S->dzaff, *rhs = S->rhs;
    double *w1 = S->w1, *w2 = S->w2, *w3 = S->w3;
    double *xo = R->x, *zo = R->z;
    int maxit = 200;
    { const char *mi = getenv("MAXIT"); if (mi) maxit = atoi(mi); }
    int stalled = 0;
    double t0 = wallclock();
    double best_gap = 1e300;
    (void)w3;

    for (it = 0; it < maxit; it++) {
        double mu, alpha_aff_p, alpha_aff_d, mu_aff, sigma, alpha_p, alpha_d;
        double tau = 0.99;
        { const char *ts = getenv("TAU"); if (ts) tau = atof(ts); }
        int nfail;

        /* residuals */
        spmv(&S->A, x, w1);                      /* w1 = A x */
        for (i = 0; i < m; i++) rp[i] = w1[i] + s[i] - S->b[i];
        spmv(&S->P, x, w2);                      /* w2 = P x */
        spmv_t(&S->A, z, w3);                    /* w3 = A' z */
        for (j = 0; j < n; j++) rd[j] = w2[j] + S->q[j] + w3[j];
        mu = 0.0;
        for (i = 0; i < m; i++) mu += s[i] * z[i];
        mu /= (double)S->dof;

        /* termination / certificate checks in original coordinates */
        unscale(S, xo, zo);
        {
            double res[8];
            if (check_solved(S->pr, &S->K, xo, zo, 5e-9, res)) { R->status = 0; return it; }
            if (it > 0 && res[1] <= 1e-7 && (res[4] <= 1e-7 || res[5] <= 1e-7)) {
                if (check_solved(S->pr, &S->K, xo, zo, 9.5e-9, res)) { R->status = 0; return it; }
            }
            if (it % 2 == 0 || it > 20) {
                if (check_pinf(S->pr, &S->K, zo, 5e-9, res)) { R->status = 1; return it; }
                if (check_dinf(S->pr, &S->K, xo, 5e-9, res)) { R->status = 2; return it; }
            }
        }
        if (wallclock() - t0 > tlimit) break;

        /* scaling */
        cone_scaling(&S->K, s, z, mu);

        if (S->verbose && (S->nk <= 12 || getenv("DUMP")) && it < 4) {
            int a, b2;
            fprintf(stderr, "x:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", x[a]);
            fprintf(stderr, "\ns:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", s[a]);
            fprintf(stderr, "\nz:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", z[a]);
            fprintf(stderr, "\nrp:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", rp[a]);
            fprintf(stderr, "\nrd:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", rd[a]);
            fprintf(stderr, "\nb:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", S->b[a]);
            fprintf(stderr, "\nq:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", S->q[a]);
            fprintf(stderr, "\n");
        }
        if (S->verbose && S->nk <= 12 && it < 4) {
            int a, b2;
            fprintf(stderr, "x:"); for (a = 0; a < n; a++) fprintf(stderr, " %g", x[a]);
            fprintf(stderr, "\ns:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", s[a]);
            fprintf(stderr, "\nz:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", z[a]);
            fprintf(stderr, "\n");
            fprintf(stderr, "perm:"); for (a = 0; a < S->nk; a++) fprintf(stderr, " %d", S->perm[a]);
            fprintf(stderr, "\nM (unpermuted, upper):\n");
            for (a = 0; a < S->nk; a++) {
                for (b2 = S->Mp[a]; b2 < S->Mp[a+1]; b2++) fprintf(stderr, " (%d,%d)=%g", S->Mi[b2], a, S->Mx[b2]);
                fprintf(stderr, "\n");
                {
                    int pp;
                    fprintf(stderr, "perm[0]=%d ipos[45]=%d perm[32]=%d n=%d\n", S->perm[0], S->ipos[45], S->perm[32], S->n);
                    fprintf(stderr, "orig col of perm[0]:");
                    for (pp = S->Mp[S->perm[0]]; pp < S->Mp[S->perm[0] + 1]; pp++) fprintf(stderr, " (%d)=%g", S->Mi[pp], S->Mx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 32:");
                    for (pp = S->Qm[32]; pp < S->Qm[33]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 31:");
                    for (pp = S->Qm[31]; pp < S->Qm[32]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                }
            }
            fprintf(stderr, "x:"); for (a = 0; a < n; a++) fprintf(stderr, " %g", x[a]);
            fprintf(stderr, "\ns:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", s[a]);
            fprintf(stderr, "\nz:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", z[a]);
            fprintf(stderr, "\nrhs:"); for (a = 0; a < S->nk; a++) fprintf(stderr, " %g", rhs[a]);
            fprintf(stderr, "\nrp:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", rp[a]);
            fprintf(stderr, "\nrd:"); for (a = 0; a < n; a++) fprintf(stderr, " %g", rd[a]);
            fprintf(stderr, "\n");
        }
        /* assemble and factorise */
        if (S->use_kkt) assemble_kkt(S); else assemble(S);
        if (S->verbose && (S->nk <= 12 || getenv("DUMP")) && it < 4) {
            int a, b2;
            fprintf(stderr, "x:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", x[a]);
            fprintf(stderr, "\ns:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", s[a]);
            fprintf(stderr, "\nz:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", z[a]);
            fprintf(stderr, "\nrp:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", rp[a]);
            fprintf(stderr, "\nrd:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", rd[a]);
            fprintf(stderr, "\nb:"); for (a = 0; a < m && a < 12; a++) fprintf(stderr, " %g", S->b[a]);
            fprintf(stderr, "\nq:"); for (a = 0; a < n && a < 12; a++) fprintf(stderr, " %g", S->q[a]);
            fprintf(stderr, "\n");
        }
        if (S->verbose && S->nk <= 12 && it < 4) {
            int a, b2;
            fprintf(stderr, "x:"); for (a = 0; a < n; a++) fprintf(stderr, " %g", x[a]);
            fprintf(stderr, "\ns:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", s[a]);
            fprintf(stderr, "\nz:"); for (a = 0; a < m; a++) fprintf(stderr, " %g", z[a]);
            fprintf(stderr, "\n");
            fprintf(stderr, "Qx (permuted pattern):\n");
            for (a = 0; a < S->nk; a++) {
                for (b2 = S->Qm[a]; b2 < S->Qm[a+1]; b2++) fprintf(stderr, " (%d,%d)=%g", S->Qi[b2], a, S->Qx[b2]);
                fprintf(stderr, "\n");
                {
                    int pp;
                    fprintf(stderr, "perm[0]=%d ipos[45]=%d perm[32]=%d n=%d\n", S->perm[0], S->ipos[45], S->perm[32], S->n);
                    fprintf(stderr, "orig col of perm[0]:");
                    for (pp = S->Mp[S->perm[0]]; pp < S->Mp[S->perm[0] + 1]; pp++) fprintf(stderr, " (%d)=%g", S->Mi[pp], S->Mx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 32:");
                    for (pp = S->Qm[32]; pp < S->Qm[33]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 31:");
                    for (pp = S->Qm[31]; pp < S->Qm[32]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                }
            }
        }
        nfail = ldl_numeric(S->nk, S->Qm, S->Qi, S->Qx, S->Lp, S->Li, S->parent,
                            S->Lx, S->D, S->Dinv, S->lnz, S->dgsign, 1e-13);
        if (nfail > 0 && S->verbose) fprintf(stderr, "ldl: %d bad entries\n", nfail);
        if (S->verbose && it == 0 && getenv("PIVDBG")) {
            int k2;
            if (getenv("PIVALL")) {
                for (k2 = 0; k2 < S->nk; k2++) {
                    int o = S->perm[k2];
                    fprintf(stderr, "%d:%s:%g ", k2, (o < S->n) ? "x" : ((S->K.type[S->rowcone[o - S->n]] == 0) ? "E" : "c"), S->D[k2]);
                    if (k2 % 8 == 7) fprintf(stderr, "\n");
                }
                fprintf(stderr, "\n");
                {
                    int pp;
                    fprintf(stderr, "perm[0]=%d ipos[45]=%d perm[32]=%d n=%d\n", S->perm[0], S->ipos[45], S->perm[32], S->n);
                    fprintf(stderr, "orig col of perm[0]:");
                    for (pp = S->Mp[S->perm[0]]; pp < S->Mp[S->perm[0] + 1]; pp++) fprintf(stderr, " (%d)=%g", S->Mi[pp], S->Mx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 32:");
                    for (pp = S->Qm[32]; pp < S->Qm[33]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                    fprintf(stderr, "permuted col 31:");
                    for (pp = S->Qm[31]; pp < S->Qm[32]; pp++) fprintf(stderr, " (%d)=%g", S->Qi[pp], S->Qx[pp]);
                    fprintf(stderr, "\n");
                }
            }
            for (k2 = 0; k2 < S->nk; k2++) {
                int o = S->perm[k2];
                if (fabs(S->D[k2]) > 1e-11) continue;
                fprintf(stderr, "  small pivot k=%d node=%d (%s) D=%g\n", k2, o,
                        (o < S->n) ? "x" : ((S->K.type[S->rowcone[o - S->n]] == 0) ? "eq" : "cone"), S->D[k2]);
            }
        }
        if (nfail > 0 && !S->use_kkt && it == 0 && !getenv("NOHYB")) { S->need_kkt = 1; return -1; }

        /* ---- affine scaling direction ---- */
        for (i = 0; i < m; i++) nrc[i] = -z[i];
        newton_step(S, nrc, dx, ds, dz);

        alpha_aff_p = cone_maxstep(&S->K, s, ds, 0);
        alpha_aff_d = cone_maxstep(&S->K, z, dz, 1);
        if (alpha_aff_p > 1.0) alpha_aff_p = 1.0;
        if (alpha_aff_d > 1.0) alpha_aff_d = 1.0;
        if (alpha_aff_p < 0.0) alpha_aff_p = 0.0;
        if (alpha_aff_d < 0.0) alpha_aff_d = 0.0;
        {
            double sa = 0.0;
            for (i = 0; i < m; i++) sa += (s[i] + alpha_aff_p * ds[i]) * (z[i] + alpha_aff_d * dz[i]);
            mu_aff = sa / (double)S->dof;
        }
        if (S->verbose && S->nk <= 12 && it < 3)
            fprintf(stderr, "   aff: ap=%.4g ad=%.4g mu=%.4g mu_aff=%.4g\n", alpha_aff_p, alpha_aff_d, mu, mu_aff);
        sigma = mu_aff / (mu > 1e-300 ? mu : 1e-300);
        sigma = sigma * sigma * sigma;
        if (sigma > 1.0) sigma = 1.0;
        if (sigma < 0.0) sigma = 0.0;
        {
            const char *sm = getenv("SIGMIN");
            double smin = sm ? atof(sm) : 0.0;
            if (sigma < smin) sigma = smin;
        }

        /* ---- corrector ---- */
        for (i = 0; i < m; i++) { dsaff[i] = ds[i]; dzaff[i] = dz[i]; }
        if (getenv("NOCORR")) {
            for (i = 0; i < m; i++) { dsaff[i] = 0.0; dzaff[i] = 0.0; }
        }
        cone_nrc(&S->K, s, z, sigma * mu, dsaff, dzaff, nrc);
        newton_step(S, nrc, dx, ds, dz);

        alpha_p = cone_maxstep(&S->K, s, ds, 0);
        alpha_d = cone_maxstep(&S->K, z, dz, 1);
        if (S->verbose && getenv("STEP"))
            fprintf(stderr, "   raw maxstep: ap=%.4e ad=%.4e  ds0=%g dz0=%g s0=%g z0=%g\n",
                    alpha_p, alpha_d, ds[0], dz[0], s[0], z[0]);
        if ((!S->hasexp && !getenv("COMMONSTEP")) || getenv("SPLITSTEP")) {
            alpha_p *= tau; alpha_d *= tau;
            if (alpha_p > 1.0) alpha_p = 1.0;
            if (alpha_d > 1.0) alpha_d = 1.0;
            if (alpha_p < 0.0) alpha_p = 0.0;
            if (alpha_d < 0.0) alpha_d = 0.0;
        } else {
            double a = alpha_p < alpha_d ? alpha_p : alpha_d;
            a *= tau;
            if (a > 1.0) a = 1.0;
            if (a < 0.0) a = 0.0;
            alpha_p = a; alpha_d = a;
        }

        if (S->verbose) {
            double dmin = 1e300, dmax = 0.0, lmax = 0.0;
            int k2, p2;
            for (k2 = 0; k2 < S->nk; k2++) {
                double a2 = fabs(S->D[k2]);
                if (a2 < dmin) dmin = a2;
                if (a2 > dmax) dmax = a2;
            }
            for (p2 = 0; p2 < S->Lp[S->nk]; p2++) { double a2 = fabs(S->Lx[p2]); if (a2 > lmax) lmax = a2; }
            fprintf(stderr, "   ldl: |D| in [%.2e,%.2e] max|L|=%.2e nnzL=%d\n", dmin, dmax, lmax, S->Lp[S->nk]);
            for (k2 = 0; k2 < m && k2 < 200; k2++) {
                if (!(s[k2] == s[k2]) || !(z[k2] == z[k2]) || fabs(s[k2]) > 1e12 || fabs(z[k2]) > 1e12) {
                    fprintf(stderr, "   BAD row %d (cone %d): s=%g z=%g\n", k2, S->rowcone[k2], s[k2], z[k2]);
                    break;
                }
            }
        }
        if (S->verbose && getenv("RDCHK")) {
            double b4 = 0.0, af = 0.0;
            int a;
            double *t1 = (double *)xmalloc(sizeof(double) * (size_t)(n > m ? n : m));
            spmv(&S->P, dx, t1); spmv_t(&S->A, dz, t1 + (n > m ? n : m));
            for (a = 0; a < n; a++) { double t = fabs(rd[a]); if (t > b4) b4 = t; }
            for (a = 0; a < n; a++) {
                double v2 = rd[a] + alpha_p * 0.0;
                (void)v2;
            }
            {
                double *Pdx = (double *)xmalloc(sizeof(double) * (size_t)n);
                double *Atdz = (double *)xmalloc(sizeof(double) * (size_t)n);
                spmv(&S->P, dx, Pdx); spmv_t(&S->A, dz, Atdz);
                for (a = 0; a < n; a++) { double t = fabs(rd[a] + alpha_p * Pdx[a] + alpha_d * Atdz[a]); if (t > af) af = t; }
                free(Pdx); free(Atdz);
            }
            fprintf(stderr, "   rd max before=%.3e predicted after=%.3e (alpha=%.4f)\n", b4, af, alpha_p);
            free(t1);
        }
        for (j = 0; j < n; j++) x[j] += alpha_p * dx[j];
        for (i = 0; i < m; i++) {
            s[i] += alpha_p * ds[i];
            z[i] += alpha_d * dz[i];
        }
        for (i = 0; i < m; i++) if (S->K.type[S->rowcone[i]] == 0) s[i] = 0.0;

        if (S->verbose) {
            double res[8];
            check_solved(S->pr, &S->K, xo, zo, 1e-8, res);
            fprintf(stderr, "it %3d mu=%.3e ap=%.4f ad=%.4f sig=%.3f |rp|=%.2e |rd|=%.2e chk: rp=%.2e rd=%.2e cvp=%.2e cvd=%.2e gap=%.2e\n",
                    it, mu, alpha_p, alpha_d, sigma, nrminf(rp, m), nrminf(rd, n),
                    res[0], res[1], res[2], res[3], res[4]);
        }
        if (S->verbose && getenv("CONECHK")) {
            double vs = cone_violation(&S->K, s, 0, 1.0);
            double vz = cone_violation(&S->K, z, 1, 1.0);
            fprintf(stderr, "   cone viol: s=%.3e z=%.3e\n", vs, vz);
        }
        if (alpha_p < 1e-8 && alpha_d < 1e-8) stalled++;
        else stalled = 0;
        if (stalled > 40) break;
        if (mu < best_gap) best_gap = mu;
    }
    /* final check with the nominal tolerance */
    unscale(S, xo, zo);
    {
        double res[8];
        if (check_solved(S->pr, &S->K, xo, zo, 9.5e-9, res)) { R->status = 0; return it; }
        if (check_pinf(S->pr, &S->K, zo, 9.5e-9, res)) { R->status = 1; return it; }
        if (check_dinf(S->pr, &S->K, xo, 9.5e-9, res)) { R->status = 2; return it; }
    }
    R->status = 3;
    return it;
}

/* ------------------------------------------------------------------ */
/* setup                                                               */
/* ------------------------------------------------------------------ */
static int setup(solver *S, problem *pr, int verbose)
{
    int n = pr->n, m = pr->m, i, c;
    S->pr = pr;
    S->n = n; S->m = m;
    S->verbose = verbose;
    csc_sort_sum(&pr->A);
    csc_sort_sum(&pr->P);
    S->dof = 0;
    S->hasexp = 0;
    for (c = 0; c < pr->ncones; c++) { S->dof += pr->cdof[c]; if (pr->ctype[c] == 3) S->hasexp = 1; }
    if (S->dof == 0) S->dof = 1;
    S->rowcone = (int *)xmalloc(sizeof(int) * (size_t)m);
    S->eqsrc = NULL;
    S->neq = 0;
    for (c = 0; c < pr->ncones; c++) {
        int st = pr->cstart[c], w = pr->cstart[c + 1] - st;
        for (i = 0; i < w; i++) S->rowcone[st + i] = c;
        if (pr->ctype[c] == 0) S->neq += w;
    }
    S->eqsrc = (int *)xmalloc(sizeof(int) * (size_t)(S->neq > 0 ? S->neq : 1));
    {
        int k = 0;
        for (c = 0; c < pr->ncones; c++) {
            int st = pr->cstart[c], w = pr->cstart[c + 1] - st;
            if (pr->ctype[c] != 0) continue;
            for (i = 0; i < w; i++) S->eqsrc[k++] = st + i;
        }
    }
    cone_init(&S->K, pr);
    {
        /* choose the linear system form: the hybrid normal equations need the
           pattern of A'A, which can be much denser than A itself */
        int p2, i2;
        double costB = 0.0;
        int *rc = (int *)xcalloc((size_t)(m + 1), sizeof(int));
        for (p2 = 0; p2 < pr->A.nnz; p2++) rc[pr->A.i[p2]]++;
        for (i2 = 0; i2 < m; i2++) costB += (double)rc[i2] * (double)rc[i2];
        free(rc);
        S->use_kkt = (costB > 8.0 * (double)pr->A.nnz + 2.0e5 || n > m) ? 1 : 0;
        if (S->verbose) fprintf(stderr, "form: %s (costB=%.3g nnzA=%d n=%d m=%d)\n",
                                S->use_kkt ? "kkt" : "hybrid", costB, pr->A.nnz, n, m);
    }
    S->A = csc_dup(&pr->A);
    S->P = csc_dup(&pr->P);
    S->q = (double *)xmalloc(sizeof(double) * (size_t)n);
    S->b = (double *)xmalloc(sizeof(double) * (size_t)m);
    memcpy(S->q, pr->q, sizeof(double) * (size_t)n);
    memcpy(S->b, pr->b, sizeof(double) * (size_t)m);
    S->gam = 1.0;
    S->dr = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->dc = (double *)xmalloc(sizeof(double) * (size_t)n);
    equilibrate(S, 8);
    {
        /* cost scaling: bring q and P to O(1) */
        double qn = nrminf(S->q, n), pn = 0.0;
        int p;
        for (p = 0; p < S->P.nnz; p++) { double a = fabs(S->P.x[p]); if (a > pn) pn = a; }
        if (qn < pn) qn = pn;
        S->gam = (qn > 1.0) ? 1.0 / qn : 1.0;
        for (p = 0; p < n; p++) S->q[p] *= S->gam;
        for (p = 0; p < S->P.nnz; p++) S->P.x[p] *= S->gam;
    }
    csc_transpose(&S->A, &S->At);
    S->x = (double *)xcalloc((size_t)n, sizeof(double));
    S->s = (double *)xcalloc((size_t)m, sizeof(double));
    S->z = (double *)xcalloc((size_t)m, sizeof(double));
    S->rp = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->rd = (double *)xmalloc(sizeof(double) * (size_t)n);
    S->nrc = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->dx = (double *)xmalloc(sizeof(double) * (size_t)(n + m + 1));
    S->ds = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->dz = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->dsaff = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->dzaff = (double *)xmalloc(sizeof(double) * (size_t)m);
    S->rhs = (double *)xmalloc(sizeof(double) * (size_t)(n + m + 1));
    S->w1 = (double *)xcalloc((size_t)(m > n ? m : n) + 1, sizeof(double));
    S->w2 = (double *)xcalloc((size_t)(m > n ? m : n) + 1, sizeof(double));
    S->w3 = (double *)xcalloc((size_t)(n + m + 1), sizeof(double));
    S->acc = (double *)xcalloc((size_t)n + 1, sizeof(double));
    S->av = (double *)xcalloc((size_t)m + 1, sizeof(double));
    S->ay = (double *)xcalloc((size_t)m + 1, sizeof(double));
    S->blkmark = (int *)xmalloc(sizeof(int) * (size_t)pr->ncones);
    S->blktouch = (int *)xmalloc(sizeof(int) * (size_t)pr->ncones);
    for (i = 0; i < pr->ncones; i++) S->blkmark[i] = -1;
    if (S->use_kkt) build_kkt_system(S); else build_system(S);
    {
        double qn = nrminf(S->q, n);
        const char *ini = getenv("CONICINIT");
        int mode = ini ? atoi(ini) : 1;
        {
            const char *sc = getenv("INISCALE");
            double f = sc ? atof(sc) : 1.0;
            if (mode == 0) { cone_set_unit(&S->K, S->s, S->z, NULL, 1.0); }
            else if (mode == 0) { }
            if (f != 1.0) { int k2; for (k2 = 0; k2 < m; k2++) { if (S->s[k2] != 0.0) S->s[k2] *= f; if (S->z[k2] != 0.0) S->z[k2] *= f; } }
        }
        if (mode == 0) { }
        else if (mode == 2) cone_set_unit(&S->K, S->s, S->z, NULL, (qn > 1.0) ? qn : 1.0);
        else cone_set_unit(&S->K, S->s, S->z, S->b, (qn > 1.0) ? qn : 1.0);
        if (S->verbose) fprintf(stderr, "init: ||b||=%g ||q||=%g\n", nrminf(S->b, m), qn);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* entry point                                                         */
/* ------------------------------------------------------------------ */
int solve_problem(problem *pr, const char *outpath, double tlimit, int verbose)
{
    solver S;
    result R;
    int it;
    double *sorig;
    int i;
    double objp = 0.0, objd = 0.0;
    memset(&S, 0, sizeof(S));
    R.x = (double *)xmalloc(sizeof(double) * (size_t)(pr->n > 0 ? pr->n : 1));
    R.z = (double *)xmalloc(sizeof(double) * (size_t)(pr->m > 0 ? pr->m : 1));
    R.s = (double *)xmalloc(sizeof(double) * (size_t)(pr->m > 0 ? pr->m : 1));
    R.status = 3;
    R.obj_p = R.obj_d = 0.0;
    setup(&S, pr, verbose);
    if (getenv("FORCEKKT")) { S.use_kkt = 1; build_kkt_system(&S); }
    else if (getenv("FORCEHYB")) { S.use_kkt = 0; build_system(&S); }
    it = iterate(&S, tlimit, &R);
    if (it < 0 && S.need_kkt) {
        int k;
        if (verbose) fprintf(stderr, "switching to the KKT form\n");
        S.use_kkt = 1;
        build_kkt_system(&S);
        for (k = 0; k < S.n; k++) S.x[k] = 0.0;
        for (k = 0; k < S.m; k++) { S.s[k] = 0.0; S.z[k] = 0.0; }
        cone_set_unit(&S.K, S.s, S.z, S.b, (nrminf(S.q, S.n) > 1.0) ? nrminf(S.q, S.n) : 1.0);
        S.need_kkt = 0;
        it = iterate(&S, tlimit, &R);
    }
    if (verbose) fprintf(stderr, "iterations=%d status=%d\n", it, R.status);
    /* s = b - A x in the original coordinates */
    sorig = (double *)xmalloc(sizeof(double) * (size_t)(pr->m > 0 ? pr->m : 1));
    spmv(&pr->A, R.x, sorig);
    for (i = 0; i < pr->m; i++) sorig[i] = pr->b[i] - sorig[i];
    if (R.status == 0) {
        double *Px = (double *)xmalloc(sizeof(double) * (size_t)(pr->n > 0 ? pr->n : 1));
        double xPx, qx, bz;
        spmv(&pr->P, R.x, Px);
        xPx = dot(R.x, Px, pr->n);
        qx = dot(pr->q, R.x, pr->n);
        bz = dot(pr->b, R.z, pr->m);
        objp = 0.5 * xPx + qx + pr->obj_offset;
        objd = -0.5 * xPx - bz + pr->obj_offset;
        free(Px);
        write_result(outpath, "solved", R.x, pr->n, sorig, pr->m, R.z, 1, objp, objd);
    } else if (R.status == 1) {
        write_result(outpath, "primal_infeasible", NULL, 0, NULL, pr->m, R.z, 0, 0.0, 0.0);
    } else if (R.status == 2) {
        double *sdir = (double *)xmalloc(sizeof(double) * (size_t)(pr->m > 0 ? pr->m : 1));
        spmv(&pr->A, R.x, sdir);
        for (i = 0; i < pr->m; i++) sdir[i] = -sdir[i];
        write_result(outpath, "dual_infeasible", R.x, pr->n, sdir, pr->m, NULL, 0, 0.0, 0.0);
        free(sdir);
    } else {
        write_result(outpath, "unresolved", NULL, 0, NULL, 0, NULL, 0, 0.0, 0.0);
    }
    free(sorig);
    free(R.x); free(R.z); free(R.s);
    return R.status;
}
