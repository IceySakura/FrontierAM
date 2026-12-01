/* Sparse quasi-definite LDL^T factorization helpers for the conic IPM.
 * - md_order: minimum degree ordering on an explicit elimination graph
 *   (dense nodes deferred to the end).
 * - ldl_symbolic / ldl_numeric / ldl_solve: up-looking LDL^T (QDLDL style)
 *   with sign-aware dynamic regularization of pivots.
 * - sym_matvec: y = K x for K stored as upper triangle CSC.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef long long i64;
#ifndef AMD_DENSE
#define AMD_DENSE 10.0
#endif
#ifndef SN_MAXCOL
#define SN_MAXCOL 64
#endif

/* ---------------------------------------------------------------- ordering */
static void bucket_remove(int u, int *head, int *nxt, int *prv, const int *deg) {
    if (prv[u] >= 0) nxt[prv[u]] = nxt[u]; else head[deg[u]] = nxt[u];
    if (nxt[u] >= 0) prv[nxt[u]] = prv[u];
    nxt[u] = prv[u] = -1;
}
static void bucket_insert(int u, int *head, int *nxt, int *prv, const int *deg) {
    int d = deg[u];
    nxt[u] = head[d]; prv[u] = -1;
    if (head[d] >= 0) prv[head[d]] = u;
    head[d] = u;
}

/* Ap, Ai: CSC pattern of a symmetric matrix (upper, lower, or both triangles;
 * duplicates allowed). perm[k] = original index of k-th pivot. Returns 0 on success. */
int md_order(int n, const int *Ap, const int *Ai, int *perm) {
    int i, j, p, k;
    if (n <= 0) return 0;
    int *cnt = (int *)calloc(n, sizeof(int));
    int *ptr = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!cnt || !ptr) return -1;
    for (j = 0; j < n; j++)
        for (p = Ap[j]; p < Ap[j + 1]; p++) {
            i = Ai[p];
            if (i != j) { cnt[i]++; cnt[j]++; }
        }
    /* build full adjacency (with duplicates) in a flat array */
    ptr[0] = 0;
    for (i = 0; i < n; i++) ptr[i + 1] = ptr[i] + cnt[i];
    int *flat = (int *)malloc((size_t)(ptr[n] > 0 ? ptr[n] : 1) * sizeof(int));
    int *fill = (int *)malloc((size_t)n * sizeof(int));
    if (!flat || !fill) return -1;
    for (i = 0; i < n; i++) fill[i] = ptr[i];
    for (j = 0; j < n; j++)
        for (p = Ap[j]; p < Ap[j + 1]; p++) {
            i = Ai[p];
            if (i != j) { flat[fill[i]++] = j; flat[fill[j]++] = i; }
        }
    /* dedupe and compute degrees */
    int *mark = (int *)malloc((size_t)n * sizeof(int));
    int *deg = (int *)malloc((size_t)n * sizeof(int));
    if (!mark || !deg) return -1;
    for (i = 0; i < n; i++) mark[i] = -1;
    for (i = 0; i < n; i++) {
        int q = ptr[i];
        for (p = ptr[i]; p < fill[i]; p++) {
            j = flat[p];
            if (mark[j] != i) { mark[j] = i; flat[q++] = j; }
        }
        deg[i] = q - ptr[i];
    }
    int dense = (int)(10.0 * sqrt((double)n));
    if (dense < 16) dense = 16;
    if (dense > n - 2) dense = n - 2;
    if (dense < 1) dense = 1;
    char *isdense = (char *)calloc(n, 1);
    char *elim = (char *)calloc(n, 1);
    int ndense = 0;
    for (i = 0; i < n; i++) if (deg[i] > dense) { isdense[i] = 1; ndense++; }
    /* per-node adjacency arrays without dense nodes */
    int **adj = (int **)malloc((size_t)n * sizeof(int *));
    int *len = (int *)malloc((size_t)n * sizeof(int));
    int *cap = (int *)malloc((size_t)n * sizeof(int));
    if (!isdense || !elim || !adj || !len || !cap) return -1;
    for (i = 0; i < n; i++) {
        adj[i] = NULL; len[i] = 0; cap[i] = 0;
        if (isdense[i]) continue;
        int c = 0;
        for (p = ptr[i]; p < ptr[i] + deg[i]; p++) if (!isdense[flat[p]]) c++;
        cap[i] = c > 4 ? c : 4;
        adj[i] = (int *)malloc((size_t)cap[i] * sizeof(int));
        if (!adj[i]) return -1;
        for (p = ptr[i]; p < ptr[i] + deg[i]; p++) if (!isdense[flat[p]]) adj[i][len[i]++] = flat[p];
    }
    free(flat); free(fill); free(ptr); free(cnt);
    int *head = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *nxt = (int *)malloc((size_t)n * sizeof(int));
    int *prv = (int *)malloc((size_t)n * sizeof(int));
    if (!head || !nxt || !prv) return -1;
    for (i = 0; i <= n; i++) head[i] = -1;
    for (i = 0; i < n; i++) { nxt[i] = prv[i] = -1; mark[i] = -1; }
    for (i = n - 1; i >= 0; i--) if (!isdense[i]) { deg[i] = len[i]; bucket_insert(i, head, nxt, prv, deg); }
    int *mark2 = (int *)malloc((size_t)n * sizeof(int));
    if (!mark2) return -1;
    for (i = 0; i < n; i++) mark2[i] = -1;
    int stamp = 0;
    int mindeg = 0;
    int nelim = 0, nsparse = n - ndense;
    for (k = 0; k < nsparse; k++) {
        while (mindeg <= n && head[mindeg] < 0) mindeg++;
        if (mindeg > n) break;
        int piv = head[mindeg];
        bucket_remove(piv, head, nxt, prv, deg);
        elim[piv] = 1;
        perm[nelim++] = piv;
        int *N = adj[piv];
        int L = len[piv];
        for (p = 0; p < L; p++) {
            int u = N[p];
            bucket_remove(u, head, nxt, prv, deg);
            /* new adj[u] = (adj[u] \ {piv}) U (N \ {u}) */
            if (stamp == 0x7ffffff0) { for (i = 0; i < n; i++) mark2[i] = -1; stamp = 0; }
            stamp++;
            int *a = adj[u];
            int q = 0;
            for (j = 0; j < len[u]; j++) {
                int v = a[j];
                if (v == piv) continue;
                mark2[v] = stamp;
                a[q++] = v;
            }
            int need = q + L;
            if (need > cap[u]) {
                int nc = cap[u] * 2;
                if (nc < need) nc = need;
                a = (int *)realloc(a, (size_t)nc * sizeof(int));
                if (!a) return -1;
                adj[u] = a; cap[u] = nc;
            }
            for (j = 0; j < L; j++) {
                int v = N[j];
                if (v == u || mark2[v] == stamp) continue;
                a[q++] = v;
            }
            len[u] = q;
            deg[u] = q;
            bucket_insert(u, head, nxt, prv, deg);
            if (q < mindeg) mindeg = q;
        }
        free(adj[piv]); adj[piv] = NULL; len[piv] = 0;
    }
    /* append dense nodes in increasing original degree */
    for (i = 0; i < n; i++) if (isdense[i]) perm[nelim++] = i;
    for (i = 0; i < n; i++) if (adj[i]) free(adj[i]);
    free(adj); free(len); free(cap); free(head); free(nxt); free(prv);
    free(mark); free(mark2); free(deg); free(isdense); free(elim);
    return nelim == n ? 0 : -2;
}

/* ------------------------------------------------------------- factorization */
/* Ap, Ai: permuted upper triangular CSC (diagonal included, sorted not required).
 * Outputs etree (n), Lnz (n). Returns nnz(L) or -1 if not upper triangular. */
i64 ldl_symbolic(int n, const int *Ap, const int *Ai, int *etree, int *Lnz, int *work) {
    int i, j, p;
    for (i = 0; i < n; i++) { work[i] = 0; Lnz[i] = 0; etree[i] = -1; }
    for (j = 0; j < n; j++) {
        work[j] = j;
        for (p = Ap[j]; p < Ap[j + 1]; p++) {
            i = Ai[p];
            if (i > j) return -1;
            while (work[i] != j) {
                if (etree[i] == -1) etree[i] = j;
                Lnz[i]++;
                work[i] = j;
                i = etree[i];
            }
        }
    }
    i64 s = 0;
    for (i = 0; i < n; i++) s += Lnz[i];
    return s;
}

/* Numeric factorization. signs[k] = +1 / -1 expected pivot sign.
 * Pivots with wrong sign or |d| < eps are replaced by sign*delta.
 * iwork: 3n ints, fwork: n doubles. Returns number of regularized pivots, or -1. */
int ldl_numeric(int n, const int *Ap, const int *Ai, const double *Ax,
                const i64 *Lp, int *Li, double *Lx, double *D, double *Dinv,
                const int *Lnz, const int *etree, const signed char *signs,
                double eps, double delta, int *iwork, double *fwork) {
    int i, j, k;
    i64 p;
    int *yMark = iwork, *yIdx = iwork + n, *elimBuf = iwork + 2 * n;
    double *yVals = fwork;
    i64 *nextSpace = (i64 *)malloc((size_t)(n > 0 ? n : 1) * sizeof(i64));
    if (!nextSpace) return -1;
    int nreg = 0;
    for (i = 0; i < n; i++) { yMark[i] = 0; yVals[i] = 0.0; D[i] = 0.0; nextSpace[i] = Lp[i]; }
    for (k = 0; k < n; k++) {
        int nnzY = 0;
        double dk = 0.0;
        for (p = Ap[k]; p < Ap[k + 1]; p++) {
            int bidx = Ai[p];
            if (bidx == k) { dk += Ax[p]; continue; }
            yVals[bidx] += Ax[p];
            if (yMark[bidx] == 0) {
                int nnzE = 0;
                int nextIdx = bidx;
                yMark[nextIdx] = 1;
                elimBuf[nnzE++] = nextIdx;
                nextIdx = etree[bidx];
                while (nextIdx != -1 && nextIdx < k) {
                    if (yMark[nextIdx] == 1) break;
                    yMark[nextIdx] = 1;
                    elimBuf[nnzE++] = nextIdx;
                    nextIdx = etree[nextIdx];
                }
                while (nnzE) yIdx[nnzY++] = elimBuf[--nnzE];
            }
        }
        for (i = nnzY - 1; i >= 0; i--) {
            int cidx = yIdx[i];
            i64 tmp = nextSpace[cidx];
            double yc = yVals[cidx];
            for (p = Lp[cidx]; p < tmp; p++) yVals[Li[p]] -= Lx[p] * yc;
            Li[tmp] = k;
            double lv = yc * Dinv[cidx];
            Lx[tmp] = lv;
            dk -= yc * lv;
            nextSpace[cidx] = tmp + 1;
            yVals[cidx] = 0.0;
            yMark[cidx] = 0;
        }
        double sg = (double)signs[k];
        if (!(dk * sg > eps)) { dk = sg * delta; nreg++; }
        D[k] = dk;
        Dinv[k] = 1.0 / dk;
    }
    (void)j; (void)Lnz;
    free(nextSpace);
    return nreg;
}

/* Solve (L D L^T) x = b in place (permuted space). */
static void ldl_solve_inplace(int n, const i64 *Lp, const int *Li, const double *Lx,
                              const double *Dinv, double *x) {
    int i;
    i64 p;
    for (i = 0; i < n; i++) {
        double xi = x[i];
        if (xi != 0.0) for (p = Lp[i]; p < Lp[i + 1]; p++) x[Li[p]] -= Lx[p] * xi;
    }
    for (i = 0; i < n; i++) x[i] *= Dinv[i];
    for (i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (p = Lp[i]; p < Lp[i + 1]; p++) s -= Lx[p] * x[Li[p]];
        x[i] = s;
    }
}

/* y = K x, K symmetric stored as upper triangle CSC. */
void sym_matvec(int n, const int *Ap, const int *Ai, const double *Ax, const double *x, double *y) {
    int j, p;
    for (j = 0; j < n; j++) y[j] = 0.0;
    for (j = 0; j < n; j++) {
        double xj = x[j], s = 0.0;
        for (p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            double a = Ax[p];
            if (i == j) { s += a * xj; continue; }
            y[i] += a * xj;
            s += a * x[i];
        }
        y[j] += s;
    }
}

/* Solve K x = b with iterative refinement against Ktrue (permuted upper CSC).
 * perm[k] = original index of permuted index k. b, x in original ordering.
 * work: 4n doubles. Returns number of refinement steps. */
int ldl_solve_refine(int n, const i64 *Lp, const int *Li, const double *Lx, const double *Dinv,
                     const int *perm, const int *Ap, const int *Ai, const double *Ax,
                     const double *b, double *x, int maxref, double tol, double *work) {
    int i, it;
    double *xp = work, *r = work + n, *bp = work + 2 * n;
    double bnorm = 0.0;
    for (i = 0; i < n; i++) { bp[i] = b[perm[i]]; xp[i] = bp[i]; double a = fabs(bp[i]); if (a > bnorm) bnorm = a; }
    ldl_solve_inplace(n, Lp, Li, Lx, Dinv, xp);
    int steps = 0;
    double prev = INFINITY;
    double *dx = work + 3 * n;
    for (it = 0; it <= maxref; it++) {
        sym_matvec(n, Ap, Ai, Ax, xp, r);
        double rn = 0.0;
        for (i = 0; i < n; i++) { r[i] = bp[i] - r[i]; double a = fabs(r[i]); if (a > rn) rn = a; }
        if (rn > prev) {               /* last correction made things worse: undo */
            for (i = 0; i < n; i++) xp[i] -= dx[i];
            break;
        }
        if (rn <= tol * (1.0 + bnorm) || it == maxref || rn > 0.2 * prev) break;
        prev = rn;
        for (i = 0; i < n; i++) dx[i] = r[i];
        ldl_solve_inplace(n, Lp, Li, Lx, Dinv, dx);
        for (i = 0; i < n; i++) xp[i] += dx[i];
        steps++;
    }
    for (i = 0; i < n; i++) x[perm[i]] = xp[i];
    return steps;
}

/* plain solve without refinement */
void ldl_solve_perm(int n, const i64 *Lp, const int *Li, const double *Lx, const double *Dinv,
                    const int *perm, const double *b, double *x, double *work) {
    int i;
    for (i = 0; i < n; i++) work[i] = b[perm[i]];
    ldl_solve_inplace(n, Lp, Li, Lx, Dinv, work);
    for (i = 0; i < n; i++) x[perm[i]] = work[i];
}

/* ------------------------------------------------------------------ AMD */
/* Approximate minimum degree ordering (after Davis, CSparse cs_amd).
 * Input: CSC pattern of symmetric matrix with BOTH triangles, no diagonal
 * (Cp: n+1, Ci). Output P (n+1 entries; P[0..n-1] is the permutation). */
#define FLIP(i) (-(i)-2)
static int amd_wclear(int mark, int lemax, int *w, int n) {
    int k;
    if (mark < 2 || (mark + lemax < 0)) {
        for (k = 0; k < n; k++) if (w[k] != 0) w[k] = 1;
        mark = 2;
    }
    return mark;
}
static int amd_tdfs(int j, int k, int *head, const int *next, int *post, int *stack) {
    int i, p, top = 0;
    stack[0] = j;
    while (top >= 0) {
        p = stack[top];
        i = head[p];
        if (i == -1) { top--; post[k++] = p; }
        else { head[p] = next[i]; stack[++top] = i; }
    }
    return k;
}

int amd_order(int n, const int *Ap_in, const int *Ai_in, int *P) {
    int *Cp, *Ci, *W, *len, *nv, *next, *head, *elen, *degree, *w, *hhead, *last;
    int d, dk, dext, lemax = 0, e, elenk, eln, i, j, k, k1, k2, k3, jlast, ln, dense, nzmax,
        mindeg = 0, nvi, nvj, nvk, mark, wnvi, ok, cnz, nel = 0, p, p1, p2, p3, p4, pj, pk, pk1, pk2, pn, q;
    long h;
    if (n <= 0) return 0;
    cnz = Ap_in[n];
    nzmax = 2 * cnz + 4 * n + 16;
    Cp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    Ci = (int *)malloc((size_t)nzmax * sizeof(int));
    W = (int *)malloc((size_t)8 * (n + 1) * sizeof(int));
    if (!Cp || !Ci || !W) { free(Cp); free(Ci); free(W); return -1; }
    for (j = 0; j <= n; j++) Cp[j] = Ap_in[j];
    for (p = 0; p < cnz; p++) Ci[p] = Ai_in[p];
    dense = (int)(AMD_DENSE * sqrt((double)n));
    if (dense < 16) dense = 16;
    if (dense > n - 2) dense = n - 2;
    len = W; nv = W + (n + 1); next = W + 2 * (n + 1);
    head = W + 3 * (n + 1); elen = W + 4 * (n + 1); degree = W + 5 * (n + 1);
    w = W + 6 * (n + 1); hhead = W + 7 * (n + 1);
    last = P;
    for (k = 0; k < n; k++) len[k] = Cp[k + 1] - Cp[k];
    len[n] = 0;
    for (i = 0; i <= n; i++) {
        head[i] = -1; last[i] = -1; next[i] = -1; hhead[i] = -1;
        nv[i] = 1; w[i] = 1; elen[i] = 0; degree[i] = len[i];
    }
    mark = amd_wclear(0, 0, w, n);
    elen[n] = -2; Cp[n] = -1; w[n] = 0;
    for (i = 0; i < n; i++) {
        d = degree[i];
        if (d == 0) {
            elen[i] = -2; nel++; Cp[i] = -1; w[i] = 0;
        } else if (d > dense) {
            nv[i] = 0; elen[i] = -1; nel++; Cp[i] = FLIP(n); nv[n]++;
        } else {
            if (head[d] != -1) last[head[d]] = i;
            next[i] = head[d];
            head[d] = i;
        }
    }
    while (nel < n) {
        for (k = -1; mindeg < n && (k = head[mindeg]) == -1; mindeg++);
        if (k < 0) break;
        if (next[k] != -1) last[next[k]] = -1;
        head[mindeg] = next[k];
        elenk = elen[k];
        nvk = nv[k];
        nel += nvk;
        if (elenk > 0 && cnz + mindeg >= nzmax) {
            for (j = 0; j < n; j++) {
                if ((p = Cp[j]) >= 0) { Cp[j] = Ci[p]; Ci[p] = FLIP(j); }
            }
            for (q = 0, p = 0; p < cnz;) {
                if ((j = FLIP(Ci[p++])) >= 0) {
                    Ci[q] = Cp[j];
                    Cp[j] = q++;
                    for (k3 = 0; k3 < len[j] - 1; k3++) Ci[q++] = Ci[p++];
                }
            }
            cnz = q;
        }
        dk = 0;
        nv[k] = -nvk;
        p = Cp[k];
        pk1 = (elenk == 0) ? p : cnz;
        pk2 = pk1;
        for (k1 = 1; k1 <= elenk + 1; k1++) {
            if (k1 > elenk) { e = k; pj = p; ln = len[k] - elenk; }
            else { e = Ci[p++]; pj = Cp[e]; ln = len[e]; }
            for (k2 = 1; k2 <= ln; k2++) {
                i = Ci[pj++];
                if ((nvi = nv[i]) <= 0) continue;
                dk += nvi;
                nv[i] = -nvi;
                Ci[pk2++] = i;
                if (next[i] != -1) last[next[i]] = last[i];
                if (last[i] != -1) next[last[i]] = next[i];
                else head[degree[i]] = next[i];
            }
            if (e != k) { Cp[e] = FLIP(k); w[e] = 0; }
        }
        if (elenk != 0) cnz = pk2;
        degree[k] = dk;
        Cp[k] = pk1;
        len[k] = pk2 - pk1;
        elen[k] = -2;
        mark = amd_wclear(mark, lemax, w, n);
        for (pk = pk1; pk < pk2; pk++) {
            i = Ci[pk];
            if ((eln = elen[i]) <= 0) continue;
            nvi = -nv[i];
            wnvi = mark - nvi;
            for (p = Cp[i]; p <= Cp[i] + eln - 1; p++) {
                e = Ci[p];
                if (w[e] >= mark) w[e] -= nvi;
                else if (w[e] != 0) w[e] = degree[e] + wnvi;
            }
        }
        for (pk = pk1; pk < pk2; pk++) {
            i = Ci[pk];
            p1 = Cp[i];
            p2 = p1 + elen[i] - 1;
            pn = p1;
            for (h = 0, d = 0, p = p1; p <= p2; p++) {
                e = Ci[p];
                if (w[e] != 0) {
                    dext = w[e] - mark;
                    if (dext > 0) { d += dext; Ci[pn++] = e; h += e; }
                    else { Cp[e] = FLIP(k); w[e] = 0; }
                }
            }
            elen[i] = pn - p1 + 1;
            p3 = pn;
            p4 = p1 + len[i];
            for (p = p2 + 1; p < p4; p++) {
                j = Ci[p];
                if ((nvj = nv[j]) <= 0) continue;
                d += nvj;
                Ci[pn++] = j;
                h += j;
            }
            if (d == 0) {
                Cp[i] = FLIP(k);
                nvi = -nv[i];
                dk -= nvi;
                nvk += nvi;
                nel += nvi;
                nv[i] = 0;
                elen[i] = -1;
            } else {
                degree[i] = degree[i] < d ? degree[i] : d;
                Ci[pn] = Ci[p3];
                Ci[p3] = Ci[p1];
                Ci[p1] = k;
                len[i] = pn - p1 + 1;
                h = ((h < 0) ? (-h) : h) % n;
                next[i] = hhead[h];
                hhead[h] = i;
                last[i] = (int)h;
            }
        }
        degree[k] = dk;
        lemax = lemax > dk ? lemax : dk;
        mark = amd_wclear(mark + lemax, lemax, w, n);
        for (pk = pk1; pk < pk2; pk++) {
            i = Ci[pk];
            if (nv[i] >= 0) continue;
            h = last[i];
            i = hhead[h];
            hhead[h] = -1;
            for (; i != -1 && next[i] != -1; i = next[i], mark++) {
                ln = len[i];
                eln = elen[i];
                for (p = Cp[i] + 1; p <= Cp[i] + ln - 1; p++) w[Ci[p]] = mark;
                jlast = i;
                for (j = next[i]; j != -1;) {
                    ok = (len[j] == ln) && (elen[j] == eln);
                    for (p = Cp[j] + 1; ok && p <= Cp[j] + ln - 1; p++)
                        if (w[Ci[p]] != mark) ok = 0;
                    if (ok) {
                        Cp[j] = FLIP(i);
                        nv[i] += nv[j];
                        nv[j] = 0;
                        elen[j] = -1;
                        j = next[j];
                        next[jlast] = j;
                    } else {
                        jlast = j;
                        j = next[j];
                    }
                }
            }
        }
        for (p = pk1, pk = pk1; pk < pk2; pk++) {
            i = Ci[pk];
            if ((nvi = -nv[i]) <= 0) continue;
            nv[i] = nvi;
            d = degree[i] + dk - nvi;
            d = d < (n - nel - nvi) ? d : (n - nel - nvi);
            if (head[d] != -1) last[head[d]] = i;
            next[i] = head[d];
            last[i] = -1;
            head[d] = i;
            mindeg = mindeg < d ? mindeg : d;
            degree[i] = d;
            Ci[p++] = i;
        }
        nv[k] = nvk;
        if ((len[k] = p - pk1) == 0) { Cp[k] = -1; w[k] = 0; }
        if (elenk != 0) cnz = p;
    }
    for (i = 0; i < n; i++) Cp[i] = FLIP(Cp[i]);
    for (j = 0; j <= n; j++) head[j] = -1;
    for (j = n; j >= 0; j--) {
        if (nv[j] > 0) continue;
        next[j] = head[Cp[j]];
        head[Cp[j]] = j;
    }
    for (e = n; e >= 0; e--) {
        if (nv[e] <= 0) continue;
        if (Cp[e] != -1) { next[e] = head[Cp[e]]; head[Cp[e]] = e; }
    }
    for (k = 0, i = 0; i <= n; i++) {
        if (Cp[i] == -1) k = amd_tdfs(i, k, head, next, P, w);
    }
    free(Cp); free(Ci); free(W);
    return k == n + 1 ? 0 : -2;
}

/* ------------------------------------------------------------ supernodal LDL^T */
typedef struct {
    int N, ns, nnz;
    int *first;      /* ns+1: first column of each supernode */
    int *nrows;      /* ns */
    i64 *roff;       /* ns+1: offsets into rows */
    i64 *xoff;       /* ns+1: offsets into Lx */
    int *rows;       /* row structure */
    double *Lx;      /* dense column-major blocks */
    double *D, *Dinv;
    int *col2sn;
    i64 *xpos;       /* nnz: target position of each upper entry */
    int *relmap, *head, *next, *nextpos;
    double *W;
    double *B;
    i64 wsize;
} SN;

void sn_free(SN *S) {
    if (!S) return;
    free(S->first); free(S->nrows); free(S->roff); free(S->xoff); free(S->rows); free(S->Lx);
    free(S->D); free(S->Dinv); free(S->col2sn); free(S->xpos); free(S->relmap); free(S->head);
    free(S->next); free(S->nextpos); free(S->W); free(S->B); free(S);
}

/* Build supernodal structure. Ap/Ai: permuted upper CSC; etree, Lnz from ldl_symbolic.
 * relax: max extra zeros ratio for merging (0 = fundamental only).
 * Returns handle or NULL. stats[0] = ns, stats[1] = total Lx size. */
SN *sn_symbolic(int N, const int *Ap, const int *Ai, const int *etree, const int *Lnz, i64 *stats) {
    int j, s, p;
    SN *S = (SN *)calloc(1, sizeof(SN));
    if (!S) return NULL;
    S->N = N;
    S->nnz = Ap[N];
    int *cc = (int *)malloc((size_t)(N + 1) * sizeof(int));
    int *nchild = (int *)calloc((size_t)N + 1, sizeof(int));
    S->first = (int *)malloc((size_t)(N + 1) * sizeof(int));
    S->col2sn = (int *)malloc((size_t)(N + 1) * sizeof(int));
    if (!cc || !nchild || !S->first || !S->col2sn) { free(cc); free(nchild); sn_free(S); return NULL; }
    for (j = 0; j < N; j++) { cc[j] = Lnz[j] + 1; if (etree[j] >= 0) nchild[etree[j]]++; }
    int ns = 0;
    for (j = 0; j < N; j++) {
        if (j > 0 && etree[j - 1] == j && cc[j - 1] == cc[j] + 1 && nchild[j] == 1 &&
            (j - S->first[ns - 1]) < SN_MAXCOL) {
            /* extend current supernode */
        } else {
            S->first[ns++] = j;
        }
        S->col2sn[j] = ns - 1;
    }
    S->first[ns] = N;
    S->ns = ns;
    S->nrows = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    S->roff = (i64 *)malloc((size_t)(ns + 1) * sizeof(i64));
    S->xoff = (i64 *)malloc((size_t)(ns + 1) * sizeof(i64));
    if (!S->nrows || !S->roff || !S->xoff) { free(cc); free(nchild); sn_free(S); return NULL; }
    S->roff[0] = 0; S->xoff[0] = 0;
    i64 maxblk = 1;
    for (s = 0; s < ns; s++) {
        int f = S->first[s], nc = S->first[s + 1] - f;
        S->nrows[s] = cc[f];
        S->roff[s + 1] = S->roff[s] + cc[f];
        S->xoff[s + 1] = S->xoff[s] + (i64)cc[f] * nc;
        i64 blk = (i64)cc[f] * nc;
        if (blk > maxblk) maxblk = blk;
    }
    S->rows = (int *)malloc((size_t)(S->roff[ns] > 0 ? S->roff[ns] : 1) * sizeof(int));
    S->Lx = (double *)malloc((size_t)(S->xoff[ns] > 0 ? S->xoff[ns] : 1) * sizeof(double));
    S->D = (double *)malloc((size_t)(N + 1) * sizeof(double));
    S->Dinv = (double *)malloc((size_t)(N + 1) * sizeof(double));
    S->relmap = (int *)malloc((size_t)(N + 1) * sizeof(int));
    S->head = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    S->next = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    S->nextpos = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    S->W = (double *)malloc((size_t)maxblk * sizeof(double));
    {
        i64 maxc = 1;
        for (s = 0; s < ns; s++) { i64 nc = S->first[s + 1] - S->first[s]; if (nc > maxc) maxc = nc; }
        S->B = (double *)malloc((size_t)(maxc * maxc + 8) * sizeof(double));
    }
    S->wsize = maxblk;
    S->xpos = (i64 *)malloc((size_t)(S->nnz > 0 ? S->nnz : 1) * sizeof(i64));
    /* transpose of upper pattern: lower columns */
    int *tp = (int *)calloc((size_t)N + 1, sizeof(int));
    int *ti = (int *)malloc((size_t)(S->nnz > 0 ? S->nnz : 1) * sizeof(int));
    int *tsrc = (int *)malloc((size_t)(S->nnz > 0 ? S->nnz : 1) * sizeof(int));
    int *mark = (int *)malloc((size_t)(N + 1) * sizeof(int));
    if (!S->rows || !S->Lx || !S->D || !S->Dinv || !S->relmap || !S->head || !S->next || !S->nextpos ||
        !S->W || !S->xpos || !tp || !ti || !tsrc || !mark) {
        free(cc); free(nchild); free(tp); free(ti); free(tsrc); free(mark); sn_free(S); return NULL;
    }
    for (j = 0; j < N; j++)
        for (p = Ap[j]; p < Ap[j + 1]; p++) tp[Ai[p] + 1]++;
    for (j = 0; j < N; j++) tp[j + 1] += tp[j];
    {
        int *fillp = (int *)malloc((size_t)(N + 1) * sizeof(int));
        if (!fillp) { free(cc); free(nchild); free(tp); free(ti); free(tsrc); free(mark); sn_free(S); return NULL; }
        for (j = 0; j < N; j++) fillp[j] = tp[j];
        for (j = 0; j < N; j++)
            for (p = Ap[j]; p < Ap[j + 1]; p++) { int i = Ai[p]; ti[fillp[i]] = j; tsrc[fillp[i]] = p; fillp[i]++; }
        free(fillp);
    }
    /* row structures, in increasing supernode order (children first) */
    for (j = 0; j < N; j++) mark[j] = -1;
    /* children lists of supernodes */
    int *chead = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    int *cnext = (int *)malloc((size_t)(ns + 1) * sizeof(int));
    if (!chead || !cnext) { free(cc); free(nchild); free(tp); free(ti); free(tsrc); free(mark); free(chead); free(cnext); sn_free(S); return NULL; }
    for (s = 0; s < ns; s++) chead[s] = -1;
    for (s = 0; s < ns; s++) {
        int l = S->first[s + 1] - 1;
        int par = etree[l];
        if (par >= 0) { int ps = S->col2sn[par]; cnext[s] = chead[ps]; chead[ps] = s; }
    }
    int ok = 1;
    for (s = 0; s < ns && ok; s++) {
        int f = S->first[s], l = S->first[s + 1] - 1;
        int *R = S->rows + S->roff[s];
        int cnt = 0;
        for (j = f; j <= l; j++) { R[cnt++] = j; mark[j] = s; }
        for (j = f; j <= l; j++)
            for (p = tp[j]; p < tp[j + 1]; p++) {
                int i = ti[p];
                if (i > l && mark[i] != s) { mark[i] = s; if (cnt >= S->nrows[s]) { ok = 0; break; } R[cnt++] = i; }
            }
        for (int c = chead[s]; c != -1 && ok; c = cnext[c]) {
            int *Rc = S->rows + S->roff[c];
            for (int r = 0; r < S->nrows[c]; r++) {
                int i = Rc[r];
                if (i > l && mark[i] != s) { mark[i] = s; if (cnt >= S->nrows[s]) { ok = 0; break; } R[cnt++] = i; }
            }
        }
        if (cnt != S->nrows[s]) ok = 0;
        if (!ok) break;
        /* sort rows beyond the supernode columns (insertion sort for small, else simple qsort) */
        int nc = l - f + 1;
        int m2 = cnt - nc;
        int *T = R + nc;
        if (m2 > 1) {
            /* shell sort */
            int gap;
            for (gap = m2 / 2; gap > 0; gap /= 2)
                for (int a = gap; a < m2; a++) {
                    int v = T[a], b;
                    for (b = a; b >= gap && T[b - gap] > v; b -= gap) T[b] = T[b - gap];
                    T[b] = v;
                }
        }
    }
    free(chead); free(cnext);
    if (ok) {
        /* positions of the original entries */
        for (s = 0; s < ns; s++) {
            int f = S->first[s], l = S->first[s + 1] - 1, nr = S->nrows[s];
            int *R = S->rows + S->roff[s];
            for (int r = 0; r < nr; r++) S->relmap[R[r]] = r;
            for (j = f; j <= l; j++)
                for (p = tp[j]; p < tp[j + 1]; p++) {
                    int i = ti[p];   /* lower entry (i, j), i >= j */
                    S->xpos[tsrc[p]] = S->xoff[s] + (i64)(j - f) * nr + S->relmap[i];
                }
        }
    }
    free(cc); free(nchild); free(tp); free(ti); free(tsrc); free(mark);
    if (!ok) { sn_free(S); return NULL; }
    stats[0] = ns;
    stats[1] = S->xoff[ns];
    return S;
}

typedef double v4d __attribute__((vector_size(32), aligned(8)));

/* W(k2 x k1, col-major, lower part r >= jj needed) = A * diag(D) * A1^T where
 * A = rows 0..k2-1 of panel (ld = nrd), A1 = rows 0..k1-1 of panel. B: workspace ncd*k1. */
__attribute__((target_clones("arch=haswell", "default")))
static void sn_update_kernel(const double *A, int nrd, const double *D, int ncd, int k1, int k2,
                             double *W, double *B) {
    int c, jj, r;
    for (c = 0; c < ncd; c++) {
        const double *Ac = A + (i64)c * nrd;
        double dc = D[c];
        for (jj = 0; jj < k1; jj++) B[(i64)c * k1 + jj] = Ac[jj] * dc;
    }
    int jb;
    for (jb = 0; jb + 4 <= k1; jb += 4) {
        int r0 = jb & ~7;
        for (r = r0; r + 8 <= k2; r += 8) {
            v4d a00 = {0, 0, 0, 0}, a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
            for (c = 0; c < ncd; c++) {
                const double *Ac = A + (i64)c * nrd + r;
                v4d x0 = *(const v4d *)Ac;
                v4d x1 = *(const v4d *)(Ac + 4);
                const double *Bc = B + (i64)c * k1 + jb;
                v4d b0 = {Bc[0], Bc[0], Bc[0], Bc[0]};
                v4d b1 = {Bc[1], Bc[1], Bc[1], Bc[1]};
                v4d b2 = {Bc[2], Bc[2], Bc[2], Bc[2]};
                v4d b3 = {Bc[3], Bc[3], Bc[3], Bc[3]};
                a00 += x0 * b0; a01 += x1 * b0;
                a10 += x0 * b1; a11 += x1 * b1;
                a20 += x0 * b2; a21 += x1 * b2;
                a30 += x0 * b3; a31 += x1 * b3;
            }
            double *W0 = W + (i64)(jb + 0) * k2 + r;
            double *W1 = W + (i64)(jb + 1) * k2 + r;
            double *W2 = W + (i64)(jb + 2) * k2 + r;
            double *W3 = W + (i64)(jb + 3) * k2 + r;
            *(v4d *)W0 = a00; *(v4d *)(W0 + 4) = a01;
            *(v4d *)W1 = a10; *(v4d *)(W1 + 4) = a11;
            *(v4d *)W2 = a20; *(v4d *)(W2 + 4) = a21;
            *(v4d *)W3 = a30; *(v4d *)(W3 + 4) = a31;
        }
        /* remaining rows */
        for (; r < k2; r++) {
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (c = 0; c < ncd; c++) {
                double a = A[(i64)c * nrd + r];
                const double *Bc = B + (i64)c * k1 + jb;
                s0 += a * Bc[0]; s1 += a * Bc[1]; s2 += a * Bc[2]; s3 += a * Bc[3];
            }
            W[(i64)(jb + 0) * k2 + r] = s0; W[(i64)(jb + 1) * k2 + r] = s1;
            W[(i64)(jb + 2) * k2 + r] = s2; W[(i64)(jb + 3) * k2 + r] = s3;
        }
    }
    for (; jb < k1; jb++) {
        double *Wc = W + (i64)jb * k2;
        for (r = jb; r < k2; r++) Wc[r] = 0.0;
        for (c = 0; c < ncd; c++) {
            const double *Ac = A + (i64)c * nrd;
            double t = B[(i64)c * k1 + jb];
            if (t == 0.0) continue;
            for (r = jb; r < k2; r++) Wc[r] += Ac[r] * t;
        }
    }
}

__attribute__((target_clones("arch=haswell", "default")))
int sn_numeric(SN *S, const double *Ax, const signed char *signs, double eps, double delta) {
    int N = S->N, ns = S->ns, s, nreg = 0;
    i64 p;
    double *Lx = S->Lx;
    for (p = 0; p < S->xoff[ns]; p++) Lx[p] = 0.0;
    for (p = 0; p < S->nnz; p++) Lx[S->xpos[p]] += Ax[p];
    for (s = 0; s < ns; s++) S->head[s] = -1;
    int *relmap = S->relmap;
    for (s = 0; s < ns; s++) {
        int f = S->first[s], l = S->first[s + 1] - 1, ncol = l - f + 1, nrow = S->nrows[s];
        int *R = S->rows + S->roff[s];
        double *F = Lx + S->xoff[s];
        for (int r = 0; r < nrow; r++) relmap[R[r]] = r;
        int d = S->head[s];
        while (d != -1) {
            int dnext = S->next[d];
            int ncd = S->first[d + 1] - S->first[d], nrd = S->nrows[d];
            int *Rd = S->rows + S->roff[d];
            double *Ld = Lx + S->xoff[d];
            double *Dd = S->D + S->first[d];
            int p1 = S->nextpos[d], p2 = p1;
            while (p2 < nrd && Rd[p2] <= l) p2++;
            int k1 = p2 - p1, k2 = nrd - p1;
            double *W = S->W;
            sn_update_kernel(Ld + p1, nrd, Dd, ncd, k1, k2, W, S->B);
            for (int jj = 0; jj < k1; jj++) {
                double *Wc = W + (i64)jj * k2;
                int col = Rd[p1 + jj] - f;
                double *Fc = F + (i64)col * nrow;
                for (int r = jj; r < k2; r++) Fc[relmap[Rd[p1 + r]]] -= Wc[r];
            }
            if (p2 < nrd) {
                S->nextpos[d] = p2;
                int t = S->col2sn[Rd[p2]];
                S->next[d] = S->head[t];
                S->head[t] = d;
            }
            d = dnext;
        }
        /* dense LDL^T of the panel */
        for (int c = 0; c < ncol; c++) {
            double *Fc = F + (i64)c * nrow;
            double dv = Fc[c];
            double sg = (double)signs[f + c];
            if (!(dv * sg > eps)) { dv = sg * delta; nreg++; }
            S->D[f + c] = dv;
            S->Dinv[f + c] = 1.0 / dv;
            double inv = 1.0 / dv;
            for (int r = c + 1; r < nrow; r++) Fc[r] *= inv;
            for (int c2 = c + 1; c2 < ncol; c2++) {
                double t = Fc[c2] * dv;
                if (t == 0.0) continue;
                double *F2 = F + (i64)c2 * nrow;
                for (int r = c2; r < nrow; r++) F2[r] -= Fc[r] * t;
            }
        }
        if (nrow > ncol) {
            S->nextpos[s] = ncol;
            int t = S->col2sn[R[ncol]];
            S->next[s] = S->head[t];
            S->head[t] = s;
        }
    }
    (void)N;
    return nreg;
}

static void sn_solve_inplace(SN *S, double *x) {
    int ns = S->ns, s;
    for (s = 0; s < ns; s++) {
        int f = S->first[s], ncol = S->first[s + 1] - f, nrow = S->nrows[s];
        int *R = S->rows + S->roff[s];
        double *F = S->Lx + S->xoff[s];
        for (int c = 0; c < ncol; c++) {
            double xj = x[f + c];
            if (xj == 0.0) continue;
            const double *Fc = F + (i64)c * nrow;
            for (int r = c + 1; r < nrow; r++) x[R[r]] -= Fc[r] * xj;
        }
    }
    for (int j = 0; j < S->N; j++) x[j] *= S->Dinv[j];
    for (s = ns - 1; s >= 0; s--) {
        int f = S->first[s], ncol = S->first[s + 1] - f, nrow = S->nrows[s];
        int *R = S->rows + S->roff[s];
        double *F = S->Lx + S->xoff[s];
        for (int c = ncol - 1; c >= 0; c--) {
            const double *Fc = F + (i64)c * nrow;
            double sum = x[f + c];
            for (int r = c + 1; r < nrow; r++) sum -= Fc[r] * x[R[r]];
            x[f + c] = sum;
        }
    }
}

int sn_solve_refine(SN *S, const int *perm, const int *Ap, const int *Ai, const double *Ax,
                    const double *b, double *x, int maxref, double tol, double *work) {
    int n = S->N, i, it;
    double *xp = work, *r = work + n, *bp = work + 2 * n, *dx = work + 3 * n;
    double bnorm = 0.0;
    for (i = 0; i < n; i++) { bp[i] = b[perm[i]]; xp[i] = bp[i]; double a = fabs(bp[i]); if (a > bnorm) bnorm = a; }
    sn_solve_inplace(S, xp);
    int steps = 0;
    double prev = INFINITY;
    for (it = 0; it <= maxref; it++) {
        sym_matvec(n, Ap, Ai, Ax, xp, r);
        double rn = 0.0;
        for (i = 0; i < n; i++) { r[i] = bp[i] - r[i]; double a = fabs(r[i]); if (a > rn) rn = a; }
        if (rn > prev) { for (i = 0; i < n; i++) xp[i] -= dx[i]; break; }
        if (rn <= tol * (1.0 + bnorm) || it == maxref || rn > 0.2 * prev) break;
        prev = rn;
        for (i = 0; i < n; i++) dx[i] = r[i];
        sn_solve_inplace(S, dx);
        for (i = 0; i < n; i++) xp[i] += dx[i];
        steps++;
    }
    for (i = 0; i < n; i++) x[perm[i]] = xp[i];
    return steps;
}
