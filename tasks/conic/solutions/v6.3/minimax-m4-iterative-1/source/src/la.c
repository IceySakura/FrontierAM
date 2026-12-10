/* la.c -- dense symmetric eigen solver, approximate minimum degree ordering
 * and an up-looking sparse LDL' factorization (Davis' LDL algorithm) with
 * dynamic regularization. */
#include "common.h"

/* ------------------------------------------------------------------ */
/* dense symmetric eigen decomposition (Householder tridiagonalisation  */
/* followed by implicit QL).  a: n*n row-major symmetric, destroyed.    */
/* w: eigenvalues (ascending), z: eigenvectors as columns, z[i*n+j].    */
/* ------------------------------------------------------------------ */
static void tred2(int n, double *V, double *d, double *e)
{
    int i, j, k;
    for (j = 0; j < n; j++) d[j] = V[(n - 1) * n + j];
    for (i = n - 1; i > 0; i--) {
        double scale = 0.0, h = 0.0;
        for (k = 0; k < i; k++) scale += fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (j = 0; j < i; j++) { d[j] = V[(i - 1) * n + j]; V[i * n + j] = 0.0; V[j * n + i] = 0.0; }
        } else {
            double f, g, hh;
            for (k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
            f = d[i - 1];
            g = sqrt(h);
            if (f > 0) g = -g;
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for (j = 0; j < i; j++) e[j] = 0.0;
            for (j = 0; j < i; j++) {
                f = d[j];
                V[j * n + i] = f;
                g = e[j] + V[j * n + j] * f;
                for (k = j + 1; k <= i - 1; k++) { g += V[k * n + j] * d[k]; e[k] += V[k * n + j] * f; }
                e[j] = g;
            }
            f = 0.0;
            for (j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
            hh = f / (h + h);
            for (j = 0; j < i; j++) e[j] -= hh * d[j];
            for (j = 0; j < i; j++) {
                f = d[j]; g = e[j];
                for (k = j; k <= i - 1; k++) V[k * n + j] -= (f * e[k] + g * d[k]);
                d[j] = V[(i - 1) * n + j];
                V[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    for (i = 0; i < n - 1; i++) {
        double h;
        V[(n - 1) * n + i] = V[i * n + i];
        V[i * n + i] = 1.0;
        h = d[i + 1];
        if (h != 0.0) {
            double g;
            for (k = 0; k <= i; k++) d[k] = V[k * n + (i + 1)] / h;
            for (j = 0; j <= i; j++) {
                g = 0.0;
                for (k = 0; k <= i; k++) g += V[k * n + (i + 1)] * V[k * n + j];
                for (k = 0; k <= i; k++) V[k * n + j] -= g * d[k];
            }
        }
        for (k = 0; k <= i; k++) V[k * n + (i + 1)] = 0.0;
    }
    for (j = 0; j < n; j++) { d[j] = V[(n - 1) * n + j]; V[(n - 1) * n + j] = 0.0; }
    V[(n - 1) * n + (n - 1)] = 1.0;
    e[0] = 0.0;
}

static void tql2(int n, double *V, double *d, double *e)
{
    int i, j, k, l, m;
    double f = 0.0, tst1 = 0.0, p;
    const double eps = 2.220446049250313e-16;
    for (i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (l = 0; l < n; l++) {
        double v = fabs(d[l]) + fabs(e[l]);
        if (v > tst1) tst1 = v;
        m = l;
        while (m < n) { if (fabs(e[m]) <= eps * tst1) break; m++; }
        if (m > l) {
            int iter = 0;
            do {
                double g, p, r, dl1, h, el1, c, c2, c3, s, s2;
                if (++iter > 200) break;
                g = d[l];
                p = (d[l + 1] - g) / (2.0 * e[l]);
                r = sqrt(p * p + 1.0);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                dl1 = d[l + 1];
                h = g - d[l];
                for (i = l + 2; i < n; i++) d[i] -= h;
                f += h;
                p = d[m];
                c = 1.0; c2 = 1.0; c3 = 1.0;
                el1 = e[l + 1];
                s = 0.0; s2 = 0.0;
                for (i = m - 1; i >= l; i--) {
                    c3 = c2; c2 = c; s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = sqrt(p * p + e[i] * e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for (k = 0; k < n; k++) {
                        h = V[k * n + (i + 1)];
                        V[k * n + (i + 1)] = s * V[k * n + i] + c * h;
                        V[k * n + i] = c * V[k * n + i] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (fabs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }
    /* sort ascending */
    for (i = 0; i < n - 1; i++) {
        k = i;
        p = d[i];
        for (j = i + 1; j < n; j++) if (d[j] < p) { k = j; p = d[j]; }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            for (j = 0; j < n; j++) {
                double t = V[j * n + i];
                V[j * n + i] = V[j * n + k];
                V[j * n + k] = t;
            }
        }
    }
}

void dense_symeig(int n, double *a, double *w, double *z)
{
    double *e;
    if (n == 0) return;
    e = (double *)xmalloc(sizeof(double) * (size_t)n);
    memcpy(z, a, sizeof(double) * (size_t)n * (size_t)n);
    tred2(n, z, w, e);
    tql2(n, z, w, e);
    free(e);
}

/* ------------------------------------------------------------------ */
/* minimum degree ordering on the quotient graph                        */
/* ------------------------------------------------------------------ */
typedef struct { int *a; int n, cap; } ivec;

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void iv_push(ivec *v, int x)
{
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->a = (int *)xrealloc(v->a, sizeof(int) * (size_t)v->cap);
    }
    v->a[v->n++] = x;
}

/* Ap/Ai: CSC pattern of the (full or triangular) symmetric matrix of order n.
 * perm: output elimination order, perm[k] = original index eliminated k-th. */
int amd_order(int n, const int *Ap, const int *Ai, int *perm, const signed char *defer)
{
    ivec *nbr, *elm, *enod;
    int *deg, *mark, *emark, *head, *nxt, *prv, *deg0;
    signed char *elig;
    int i, j, k, p, e, idx, stamp = 0, estamp = 0, mindeg = 0;
    ivec nl;

    if (n <= 0) return 0;
    nbr = (ivec *)xcalloc((size_t)n, sizeof(ivec));
    elm = (ivec *)xcalloc((size_t)n, sizeof(ivec));
    enod = (ivec *)xcalloc((size_t)n, sizeof(ivec));
    deg = (int *)xmalloc(sizeof(int) * (size_t)n);
    mark = (int *)xmalloc(sizeof(int) * (size_t)n);
    emark = (int *)xmalloc(sizeof(int) * (size_t)n);
    head = (int *)xmalloc(sizeof(int) * (size_t)(n + 2));
    nxt = (int *)xmalloc(sizeof(int) * (size_t)n);
    prv = (int *)xmalloc(sizeof(int) * (size_t)n);
    for (i = 0; i < n; i++) { mark[i] = -1; emark[i] = -1; nxt[i] = -1; prv[i] = -1; }
    for (i = 0; i <= n + 1; i++) head[i] = -1;
    deg0 = (int *)xmalloc(sizeof(int) * (size_t)n);
    elig = (signed char *)xmalloc((size_t)n);
    int nlast = 0, remaining = 0;

    /* adjacency (with duplicates), then sort and deduplicate each list */
    for (j = 0; j < n; j++) {
        for (idx = Ap[j]; idx < Ap[j + 1]; idx++) {
            i = Ai[idx];
            if (i == j) continue;
            iv_push(&nbr[i], j);
            iv_push(&nbr[j], i);
        }
    }
    for (i = 0; i < n; i++) {
        int cnt = nbr[i].n, w = 0, s2;
        int *a = nbr[i].a;
        if (cnt > 1) qsort(a, (size_t)cnt, sizeof(int), cmp_int);
        for (s2 = 0; s2 < cnt; s2++) if (w == 0 || a[s2] != a[w - 1]) a[w++] = a[s2];
        nbr[i].n = w;
    }
    for (i = 0; i < n; i++) mark[i] = -1;

    /* bucket by degree; deferred nodes wait until a neighbour is eliminated */
    for (i = 0; i < n; i++) {
        int d = nbr[i].n;
        if (d > n) d = n;
        deg[i] = d;
        deg0[i] = nbr[i].n;
        nxt[i] = -1; prv[i] = -1;
        if (defer && defer[i] == 2) { elig[i] = 0; nlast++; }
        else elig[i] = (defer && defer[i] && nbr[i].n > 0) ? 0 : 1;
        if (elig[i]) remaining++;
    }
    for (i = 0; i < n; i++) {
        int d = deg[i];
        if (!elig[i]) continue;
        nxt[i] = head[d];
        if (head[d] >= 0) prv[head[d]] = i;
        head[d] = i;
        prv[i] = -1;
    }
    mindeg = 0;

    nl.a = NULL; nl.n = 0; nl.cap = 0;

    for (k = 0; k < n; k++) {
        if (remaining == 0 && nlast > 0) {
            /* release the nodes that must be eliminated last */
            for (i = 0; i < n; i++) {
                if (defer && defer[i] == 2 && !elig[i]) {
                    int d2 = deg[i];
                    elig[i] = 1;
                    nxt[i] = head[d2];
                    if (head[d2] >= 0) prv[head[d2]] = i;
                    head[d2] = i;
                    prv[i] = -1;
                    if (d2 < mindeg) mindeg = d2;
                    nlast--;
                }
            }
        }
        while (mindeg <= n && head[mindeg] < 0) mindeg++;
        if (mindeg > n) { p = -1; }
        else p = head[mindeg];
        if (p < 0) { for (i = 0; i < n; i++) if (deg[i] >= 0) { p = i; break; } }
        if (p < 0) { p = k; }
        /* make deferred neighbours of p eligible */
        for (idx = 0; idx < nbr[p].n; idx++) {
            int q2 = nbr[p].a[idx];
            if (!elig[q2] && !(defer && defer[q2] == 2)) {
                elig[q2] = 1;
                {
                    int d2 = deg[q2];
                    nxt[q2] = head[d2];
                    if (head[d2] >= 0) prv[head[d2]] = q2;
                    head[d2] = q2;
                    prv[q2] = -1;
                    if (d2 < mindeg) mindeg = d2;
                }
            }
        }
        /* remove p from its bucket */
        if (nxt[p] >= 0) prv[nxt[p]] = prv[p];
        if (prv[p] >= 0) nxt[prv[p]] = nxt[p];
        else head[mindeg] = nxt[p];

        /* form the new element */
        stamp++;
        mark[p] = stamp;
        nl.n = 0;
        for (idx = 0; idx < nbr[p].n; idx++) {
            j = nbr[p].a[idx];
            if (mark[j] != stamp) { mark[j] = stamp; iv_push(&nl, j); }
        }
        for (idx = 0; idx < elm[p].n; idx++) {
            e = elm[p].a[idx];
            for (j = 0; j < enod[e].n; j++) {
                int q = enod[e].a[j];
                if (mark[q] != stamp) { mark[q] = stamp; iv_push(&nl, q); }
            }
        }
        /* p is removed from every element it belongs to */
        estamp++;
        for (idx = 0; idx < elm[p].n; idx++) {
            e = elm[p].a[idx];
            emark[e] = estamp;
            for (j = 0; j < enod[e].n; j++) {
                if (enod[e].a[j] == p) { enod[e].a[j] = enod[e].a[enod[e].n - 1]; enod[e].n--; break; }
            }
        }
        /* swap the new node list into enod[p] */
        {
            ivec t = enod[p];
            enod[p] = nl;
            nl = t;
        }
        /* update the nodes of the new element */
        for (idx = 0; idx < enod[p].n; idx++) {
            int d, s;
            j = enod[p].a[idx];
            for (s = 0; s < nbr[j].n; s++) {
                if (nbr[j].a[s] == p) { nbr[j].a[s] = nbr[j].a[nbr[j].n - 1]; nbr[j].n--; break; }
            }
            /* drop absorbed elements, add the new one */
            {
                int w = 0;
                for (s = 0; s < elm[j].n; s++) {
                    int ee = elm[j].a[s];
                    if (emark[ee] != estamp) elm[j].a[w++] = ee;
                }
                elm[j].n = w;
            }
            iv_push(&elm[j], p);
            d = nbr[j].n;
            for (s = 0; s < elm[j].n; s++) {
                int ee = elm[j].a[s];
                d += enod[ee].n - 1;
                if (enod[ee].n == 0) d++;
            }
            if (d > n) d = n;
            if (d < 0) d = 0;
            /* re-bucket j */
            if (elig[j]) {
                if (nxt[j] >= 0) prv[nxt[j]] = prv[j];
                if (prv[j] >= 0) nxt[prv[j]] = nxt[j];
                else if (deg[j] >= 0 && deg[j] <= n) head[deg[j]] = nxt[j];
                deg[j] = d;
                nxt[j] = head[d];
                if (head[d] >= 0) prv[head[d]] = j;
                head[d] = j;
                prv[j] = -1;
                if (d < mindeg) mindeg = d;
            } else {
                deg[j] = d;
                if (defer && defer[j] == 2) {
                    /* stays ineligible until the last block */
                } else if (nbr[j].n < deg0[j]) {
                    elig[j] = 1;
                    nxt[j] = head[d];
                    if (head[d] >= 0) prv[head[d]] = j;
                    head[d] = j;
                    prv[j] = -1;
                    if (d < mindeg) mindeg = d;
                }
            }
        }
        nbr[p].n = 0;
        elm[p].n = 0;
        deg[p] = -1;
        if (!(defer && defer[p] == 2)) remaining--;
        perm[k] = p;
    }

    for (i = 0; i < n; i++) { free(nbr[i].a); free(elm[i].a); free(enod[i].a); }
    free(nbr); free(elm); free(enod);
    free(deg); free(mark); free(emark); free(head); free(nxt); free(prv); free(deg0); free(elig);
    free(nl.a);
    return 0;
}

/* ------------------------------------------------------------------ */
/* sparse LDL'                                                          */
/* ------------------------------------------------------------------ */
void ldl_symbolic(int n, const int *Ap, const int *Ai, int *Lp, int *Li, int *parent, int *lnz)
{
    int *flag;
    int i, j, k, p;
    (void)Li;
    flag = (int *)xmalloc(sizeof(int) * (size_t)n);
    for (k = 0; k < n; k++) { parent[k] = -1; flag[k] = k; lnz[k] = 0; }
    for (k = 0; k < n; k++) {
        for (p = Ap[k]; p < Ap[k + 1]; p++) {
            j = Ai[p];
            if (j >= k) continue;
            for (; flag[j] != k; j = parent[j]) {
                if (parent[j] == -1) parent[j] = k;
                lnz[j]++;
                flag[j] = k;
            }
        }
    }
    Lp[0] = 0;
    for (k = 0; k < n; k++) Lp[k + 1] = Lp[k] + lnz[k];
    free(flag);
}

int ldl_numeric(int n, const int *Ap, const int *Ai, const double *Ax,
                const int *Lp, int *Li, const int *parent,
                double *Lx, double *D, double *Dinv, const int *lnz,
                const signed char *dgsign, double reg_dyn)
{
    int *pattern, *mark, *lcur;
    double *Y;
    int k, i, j, p, top, len, nfail = 0;
    pattern = (int *)xmalloc(sizeof(int) * (size_t)n);
    mark = (int *)xmalloc(sizeof(int) * (size_t)n);
    lcur = (int *)xmalloc(sizeof(int) * (size_t)n);
    Y = (double *)xcalloc((size_t)n, sizeof(double));
    for (k = 0; k < n; k++) { mark[k] = -1; lcur[k] = 0; }

    for (k = 0; k < n; k++) {
        double dk = 0.0;
        top = n;
        mark[k] = k;
        for (p = Ap[k]; p < Ap[k + 1]; p++) {
            j = Ai[p];
            if (j == k) { dk = Ax[p]; continue; }
            if (j > k) continue;
            Y[j] = Ax[p];
            for (len = 0; mark[j] != k; j = parent[j]) { pattern[len++] = j; mark[j] = k; }
            while (len > 0) pattern[--top] = pattern[--len];
        }
        for (i = top; i < n; i++) {
            int q = pattern[i];
            double yi = Y[q], lkq;
            int pp;
            for (pp = Lp[q]; pp < Lp[q] + lcur[q]; pp++) Y[Li[pp]] -= Lx[pp] * yi;
            lkq = yi * Dinv[q];
            Y[q] = lkq;
            Li[Lp[q] + lcur[q]] = k;
            Lx[Lp[q] + lcur[q]] = lkq;
            lcur[q]++;
            dk -= yi * lkq;
            if (!(fabs(lkq) < 1e14)) nfail++;
        }
        if (!(dk == dk) && getenv("NANDBG")) {
            int pp;
            fprintf(stderr, "NaN pivot at k=%d (diag input:", k);
            for (pp = Ap[k]; pp < Ap[k + 1]; pp++) fprintf(stderr, " %d:%g", Ai[pp], Ax[pp]);
            fprintf(stderr, ") pattern:");
            for (i = top; i < n; i++) fprintf(stderr, " %d", pattern[i]);
            fprintf(stderr, "\n");
        }
        if (!(fabs(dk) > reg_dyn)) {
            dk = (dk < 0.0 ? -1.0 : 1.0) * reg_dyn;
            if (dk == 0.0) dk = (double)dgsign[k] * reg_dyn;
            nfail++;
        }
        D[k] = dk;
        Dinv[k] = 1.0 / dk;
        for (i = top; i < n; i++) Y[pattern[i]] = 0.0;
    }
    free(pattern); free(mark); free(lcur); free(Y);
    (void)lnz;
    return nfail;
}

void ldl_solve(int n, const int *Lp, const int *Li, const double *Lx,
               const double *Dinv, double *b)
{
    int j, p, c;
    for (j = 0; j < n; j++) {
        double bj = b[j];
        for (p = Lp[j]; p < Lp[j + 1]; p++) b[Li[p]] -= Lx[p] * bj;
    }
    for (j = 0; j < n; j++) b[j] *= Dinv[j];
    for (j = n - 1; j >= 0; j--) {
        double xj = b[j];
        for (p = Lp[j]; p < Lp[j + 1]; p++) {
            c = Li[p];
            xj -= Lx[p] * b[c];
        }
        b[j] = xj;
    }
}
