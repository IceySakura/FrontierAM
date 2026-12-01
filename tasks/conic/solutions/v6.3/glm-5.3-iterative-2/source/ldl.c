/* ldl.c -- sparse LDL^T factorization for quasi-definite systems,
 *          with a greedy minimum-degree ordering. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ldl.h"

static void *xmem(size_t n)
{
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "ldl: out of memory (%zu)\n", n); exit(2); }
    return p;
}

/* ---------------------------------------------------------------- ordering */

/* Greedy minimum degree on a symmetric graph given in CSR form (no self loops).
 * Returns perm (the elimination order). */
int *ldl_mindegree(int n, const int *ap, const int *ai, const int *bias)
{
    int *deg = (int *)xmem(sizeof(int) * (size_t)n);
    int *alen = (int *)xmem(sizeof(int) * (size_t)n);
    int *acap = (int *)xmem(sizeof(int) * (size_t)n);
    int **adj = (int **)xmem(sizeof(int *) * (size_t)n);
    int *alive = (int *)xmem(sizeof(int) * (size_t)n);
    int *perm = (int *)xmem(sizeof(int) * (size_t)n);
    int *hkey = (int *)xmem(sizeof(int) * (size_t)n);
    int *hpos = (int *)xmem(sizeof(int) * (size_t)n);
    int *heap = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    int hn = 0;

    for (int i = 0; i < n; i++) {
        int d = ap[i + 1] - ap[i];
        alen[i] = d;
        deg[i] = d;
        adj[i] = (int *)xmem(sizeof(int) * (size_t)(d + 4));
        acap[i] = d + 4;
        memcpy(adj[i], ai + ap[i], sizeof(int) * (size_t)(d > 0 ? d : 0));
        alive[i] = 1;
        hpos[i] = -1;
    }
    for (int i = 0; i < n; i++) {
        heap[hn] = i; hpos[i] = hn; hkey[i] = deg[i] + (bias ? bias[i] : 0); hn++;
    }
    #define HSWAP(a,b) do { int t=heap[a]; heap[a]=heap[b]; heap[b]=t; \
                           hpos[heap[a]]=a; hpos[heap[b]]=b; } while (0)
    #define HUP(i) do { int _i=(i); while (_i > 0) { int par=(_i-1)/2; if (hkey[heap[par]]<=hkey[heap[_i]]) break; \
                       HSWAP(_i,par); _i=par; } } while (0)
    #define HDOWN(i) do { int _i=(i); for(;;){ int l=2*_i+1,r=l+1,m=_i; if(l<hn&&hkey[heap[l]]<hkey[heap[m]])m=l; \
                       if(r<hn&&hkey[heap[r]]<hkey[heap[m]])m=r; if(m==_i)break; HSWAP(_i,m); _i=m; } } while (0)
    for (int i = hn / 2 - 1; i >= 0; i--) HDOWN(i);

    long long work = 0;
    long long cap = 2000LL * (long long)(ap[n]) + 200000000LL;
    int *tmp = (int *)xmem(sizeof(int) * (size_t)(n + 4));

    for (int k = 0; k < n; k++) {
        int v = -1;
        for (;;) {
            if (hn == 0) break;
            int cand = heap[0];
            HSWAP(0, hn - 1); hn--; hpos[cand] = -1; HDOWN(0);
            if (!alive[cand]) continue;
            if (hkey[cand] != deg[cand] + (bias ? bias[cand] : 0)) continue;   /* stale entry */
            v = cand;
            break;
        }
        if (v < 0) {
            for (int i = 0; i < n; i++) if (alive[i]) { v = i; break; }
        }
        if (v < 0) break;
        perm[k] = v;
        alive[v] = 0;
        int dv = alen[v];
        const int *nv = adj[v];
        work += (long long)dv * (long long)dv;
        if (work > cap) {
            /* fallback: static minimum degree (single pass, no updates) */
            for (int i = 0; i < n; i++) perm[i] = i;
            for (int a = 1; a < n; a++) {
                int v = perm[a], b = a - 1;
                while (b >= 0 && ap[perm[b] + 1] - ap[perm[b]] > ap[v + 1] - ap[v]) {
                    perm[b + 1] = perm[b]; b--;
                }
                perm[b + 1] = v;
            }
            for (int i = 0; i < n; i++) free(adj[i]);
            free(deg); free(alen); free(acap); free(adj); free(alive); free(hkey); free(hpos); free(heap); free(tmp);
            return perm;
        }
        for (int a = 0; a < dv; a++) {
            int i = nv[a];
            if (!alive[i] || i == v) continue;
            const int *ni = adj[i];
            int li = alen[i];
            int p = 0, q = 0, t = 0;
            while (p < dv && q < li) {
                int xx = nv[p], yy = ni[q];
                if (xx == v) { p++; continue; }
                if (yy == v) { q++; continue; }
                if (xx == i) { p++; continue; }
                if (yy == i) { q++; continue; }
                if (xx < yy) { tmp[t++] = xx; p++; }
                else if (yy < xx) { tmp[t++] = yy; q++; }
                else { tmp[t++] = xx; p++; q++; }
            }
            while (p < dv) { int xx = nv[p]; if (xx != v && xx != i) tmp[t++] = xx; p++; }
            while (q < li) { int yy = ni[q]; if (yy != v && yy != i) tmp[t++] = yy; q++; }
            if (t + 1 > acap[i]) {
                int nc = t + 4;
                int *nb = (int *)xmem(sizeof(int) * (size_t)nc);
                memcpy(nb, tmp, sizeof(int) * (size_t)t);
                free(adj[i]);
                adj[i] = nb;
                acap[i] = nc;
            } else {
                memcpy(adj[i], tmp, sizeof(int) * (size_t)t);
            }
            alen[i] = t;
            if (t != deg[i]) {
                deg[i] = t;
                hkey[i] = t + (bias ? bias[i] : 0);
                if (hpos[i] < 0) { heap[hn] = i; hpos[i] = hn; hn++; HUP(hn - 1); }
                else { HUP(hpos[i]); HDOWN(hpos[i]); }
            }
        }
        alen[v] = 0;
    }
    for (int i = 0; i < n; i++) free(adj[i]);
    free(deg); free(alen); free(acap); free(adj); free(alive); free(hkey); free(hpos); free(heap); free(tmp);
    return perm;
}

/* ------------------------------------------------------- symbolic analysis */

/* elimination tree from the upper triangle (CSC, rows <= col, sorted) */
static int *etree_build(int n, const int *ap, const int *ai)
{
    int *parent = (int *)xmem(sizeof(int) * (size_t)n);
    int *ancestor = (int *)xmem(sizeof(int) * (size_t)n);
    for (int k = 0; k < n; k++) { parent[k] = -1; ancestor[k] = -1; }
    for (int k = 0; k < n; k++) {
        for (int p = ap[k]; p < ap[k + 1]; p++) {
            int i = ai[p];
            if (i >= k) continue;
            for (int a = i; a != -1 && a < k; ) {
                int inext = ancestor[a];
                ancestor[a] = k;
                if (inext == -1) parent[a] = k;
                a = inext;
            }
        }
    }
    free(ancestor);
    return parent;
}

/* pattern of row k of L (indices < k) in topological order, at s[top..n-1] */
static int ereach(int n, const int *ap, const int *ai, int k, const int *parent,
                  int *s, int *path, int *w)
{
    int top = n;
    w[k] = k;
    for (int p = ap[k]; p < ap[k + 1]; p++) {
        int i = ai[p];
        if (i > k) continue;
        int len = 0;
        for (int a = i; a != -1 && w[a] != k; a = parent[a]) {
            path[len++] = a;
            w[a] = k;
        }
        while (len > 0) s[--top] = path[--len];
    }
    return top;
}

/* ------------------------------------------------------------------ setup */

/* ap/ai: upper triangle of the ORIGINAL symmetric matrix in CSC.
 * kperm: elimination order (permutation).  Sets up the permuted pattern,
 * etree, L's structure and the value-slot mapping. */
Ldl *ldl_init(int n, const int *ap, const int *ai, const int *kperm)
{
    Ldl *F = (Ldl *)xmem(sizeof(Ldl));
    F->n = n;
    int *kinv = (int *)xmem(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) kinv[kperm[i]] = i;
    F->kinv = kinv;
    F->kperm = kperm;

    long long nnz = 0;
    for (int j = 0; j < n; j++) nnz += ap[j + 1] - ap[j];
    int *ri = (int *)xmem(sizeof(int) * (size_t)nnz);
    int *rj = (int *)xmem(sizeof(int) * (size_t)nnz);
    int *rs = (int *)xmem(sizeof(int) * (size_t)nnz);
    long long t = 0;
    for (int j = 0; j < n; j++) {
        for (int p = ap[j]; p < ap[j + 1]; p++) {
            int i = ai[p];
            if (i > j) continue;
            int a = kinv[i], b = kinv[j];
            if (a > b) { int q = a; a = b; b = q; }
            ri[t] = a; rj[t] = b; rs[t] = p;
            t++;
        }
    }
    nnz = t;
    int *cnt = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    for (long long p = 0; p < nnz; p++) cnt[rj[p]]++;
    int *Pp = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    Pp[0] = 0;
    for (int j = 0; j < n; j++) Pp[j + 1] = Pp[j] + cnt[j];
    int *Pi = (int *)xmem(sizeof(int) * (size_t)nnz);
    int *slot = (int *)xmem(sizeof(int) * (size_t)nnz);
    memcpy(cnt, Pp, sizeof(int) * (size_t)n);
    for (long long p = 0; p < nnz; p++) {
        int q = cnt[rj[p]]++;
        Pi[q] = ri[p];
        slot[q] = rs[p];
    }
    for (int j = 0; j < n; j++) {
        int s = Pp[j], e = Pp[j + 1];
        for (int a = s + 1; a < e; a++) {
            int v = Pi[a], sv = slot[a], b = a - 1;
            while (b >= s && Pi[b] > v) { Pi[b + 1] = Pi[b]; slot[b + 1] = slot[b]; b--; }
            Pi[b + 1] = v; slot[b + 1] = sv;
        }
    }
    free(ri); free(rj); free(rs); free(cnt);
    F->Pp = Pp; F->Pi = Pi; F->slot = slot;

    F->parent = etree_build(n, Pp, Pi);

    int *ccnt = (int *)xmem(sizeof(int) * (size_t)n);
    int *sbuf = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    int *path = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    int *w = (int *)xmem(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) w[i] = -1;
    for (int k = 0; k < n; k++) {
        int top = ereach(n, Pp, Pi, k, F->parent, sbuf, path, w);
        for (int p = top; p < n; p++) ccnt[sbuf[p]]++;
    }
    long long lnnz = 0;
    for (int j = 0; j < n; j++) lnnz += ccnt[j];
    if (lnnz > 120000000LL) { free(ccnt); ldl_free(F); return NULL; }
    F->lnnz = lnnz;
    F->Lp = (int *)xmem(sizeof(int) * (size_t)(n + 1));
    F->Lp[0] = 0;
    for (int j = 0; j < n; j++) F->Lp[j + 1] = F->Lp[j] + ccnt[j];
    F->Li = (int *)xmem(sizeof(int) * (size_t)lnnz);
    F->Lx = (double *)xmem(sizeof(double) * (size_t)lnnz);
    F->D = (double *)xmem(sizeof(double) * (size_t)n);
    F->sbuf = sbuf; F->path = path; F->w = w;
    F->x = (double *)xmem(sizeof(double) * (size_t)(n + 2));
    F->y = (double *)xmem(sizeof(double) * (size_t)(n + 2));
    F->fill = (int *)xmem(sizeof(int) * (size_t)n);
    free(ccnt);
    return F;
}

void ldl_free(Ldl *F)
{
    if (!F) return;
    free((void *)F->kinv);
    free((void *)F->Pp); free((void *)F->Pi); free((void *)F->slot);
    free((void *)F->parent);
    free((void *)F->Lp); free((void *)F->Li); free((void *)F->Lx); free((void *)F->D);
    free((void *)F->sbuf); free((void *)F->path); free((void *)F->w);
    free((void *)F->x); free((void *)F->y); free((void *)F->fill);
    free(F);
}

/* Numeric factorization.  av: values in the original CSC order.
 * reg: added to every diagonal of the permuted matrix. */
int ldl_factor(Ldl *F, const double *av, double reg, double minpivot)
{
    int n = F->n;
    const int *Pp = F->Pp, *Pi = F->Pi;
    const int *Lp = F->Lp;
    int *Li = F->Li, *fill = F->fill;
    double *Lx = F->Lx, *D = F->D, *x = F->x;
    memcpy(fill, Lp, sizeof(int) * (size_t)n);
    for (int k = 0; k < n; k++) {
        int top = ereach(n, Pp, Pi, k, F->parent, F->sbuf, F->path, F->w);
        double d = 0.0;
        for (int p = Pp[k]; p < Pp[k + 1]; p++) {
            int i = Pi[p];
            if (i < k) x[i] = av[F->slot[p]];
            else if (i == k) d = av[F->slot[p]];
        }
        d += reg;
        for (int p = top; p < n; p++) {
            int t = F->sbuf[p];
            double u = x[t];
            x[t] = 0.0;
            double dt = D[t];
            if (!(fabs(dt) > minpivot)) dt = (dt >= 0.0 ? minpivot : -minpivot);
            double lkt = u / dt;
            int pos = fill[t];
            Li[pos] = k;
            Lx[pos] = lkt;
            fill[t] = pos + 1;
            d -= lkt * u;
            for (int q = Lp[t]; q < Lp[t + 1]; q++) {
                int j = Li[q];
                if (j < k) x[j] -= Lx[q] * u;
            }
        }
        if (!(fabs(d) > minpivot)) d = (d >= 0.0 ? minpivot : -minpivot);
        if (!isfinite(d)) return -1;
        D[k] = d;
        x[k] = 0.0;
    }
    return 0;
}

/* solve L D L^T y = b, b in permuted order (overwritten) */
void ldl_solve(const Ldl *F, double *b)
{
    int n = F->n;
    const int *Lp = F->Lp, *Li = F->Li;
    const double *Lx = F->Lx, *D = F->D;
    double *y = F->y;
    for (int i = 0; i < n; i++) y[i] = b[i];
    for (int i = 0; i < n; i++) {
        double yi = y[i];
        if (yi != 0.0) {
            for (int p = Lp[i]; p < Lp[i + 1]; p++) y[Li[p]] -= Lx[p] * yi;
        }
    }
    for (int i = 0; i < n; i++) y[i] /= D[i];
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int p = Lp[i]; p < Lp[i + 1]; p++) s -= Lx[p] * y[Li[p]];
        y[i] = s;
    }
    memcpy(b, y, sizeof(double) * (size_t)n);
}
