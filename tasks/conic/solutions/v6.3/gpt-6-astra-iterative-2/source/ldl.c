/*
 * Simplicial sparse LDL^T for symmetric quasi-definite KKT systems.
 * Elimination-tree traversal follows the standard left-looking LDL algorithm.
 * The caller supplies a fill-reducing permutation and upper-triangular CSC.
 */
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>

typedef struct {
    int n, nnz;
    int *parent, *flag, *count, *pattern, *lp, *li;
    double *lx, *d, *y;
} Factor;

void ldl_destroy(void *ptr) {
    Factor *f = (Factor *)ptr;
    if (!f) return;
    free(f->parent); free(f->flag); free(f->count); free(f->pattern);
    free(f->lp); free(f->li); free(f->lx); free(f->d); free(f->y);
    free(f);
}

void *ldl_create(int n, const int *ap, const int *ai) {
    Factor *f = (Factor *)calloc(1, sizeof(Factor));
    if (!f) return NULL;
    f->n = n;
    f->parent = (int *)malloc((size_t)n * sizeof(int));
    f->flag = (int *)malloc((size_t)n * sizeof(int));
    f->count = (int *)malloc((size_t)n * sizeof(int));
    f->pattern = (int *)malloc((size_t)n * sizeof(int));
    f->lp = (int *)malloc(((size_t)n + 1) * sizeof(int));
    f->d = (double *)malloc((size_t)n * sizeof(double));
    f->y = (double *)calloc((size_t)n, sizeof(double));
    if (!f->parent || !f->flag || !f->count || !f->pattern || !f->lp ||
        !f->d || !f->y) {
        ldl_destroy(f); return NULL;
    }
    for (int k = 0; k < n; ++k) {
        f->parent[k] = -1;
        f->flag[k] = k;
        f->count[k] = 0;
        for (int p = ap[k]; p < ap[k+1]; ++p) {
            int i = ai[p];
            if (i >= k) continue;
            while (f->flag[i] != k) {
                if (f->parent[i] == -1) f->parent[i] = k;
                ++f->count[i];
                f->flag[i] = k;
                i = f->parent[i];
            }
        }
    }
    int64_t nz = 0;
    f->lp[0] = 0;
    for (int i = 0; i < n; ++i) {
        nz += f->count[i];
        if (nz > 40000000) { ldl_destroy(f); return NULL; }
        f->lp[i+1] = (int)nz;
    }
    f->nnz = (int)nz;
    f->li = (int *)malloc((size_t)(nz+1) * sizeof(int));
    f->lx = (double *)malloc((size_t)(nz+1) * sizeof(double));
    if (!f->li || !f->lx) { ldl_destroy(f); return NULL; }
    return f;
}

int ldl_numeric(void *ptr, const int *ap, const int *ai, const double *ax,
                const double *sign, double threshold, double regularizer) {
    Factor *f = (Factor *)ptr;
    int n = f->n, corrections = 0;
    for (int i = 0; i < n; ++i) {
        f->flag[i] = -1;
        f->count[i] = 0;
        f->y[i] = 0.;
    }
    for (int k = 0; k < n; ++k) {
        int top = n;
        f->flag[k] = k;
        for (int p = ap[k]; p < ap[k+1]; ++p) {
            int i = ai[p];
            if (i > k) continue;
            f->y[i] += ax[p];
            int len = 0;
            while (f->flag[i] != k) {
                f->pattern[len++] = i;
                f->flag[i] = k;
                i = f->parent[i];
            }
            while (len) f->pattern[--top] = f->pattern[--len];
        }
        double dk = f->y[k];
        f->y[k] = 0.;
        for (; top < n; ++top) {
            int i = f->pattern[top];
            double yi = f->y[i];
            f->y[i] = 0.;
            int end = f->lp[i] + f->count[i];
            for (int p = f->lp[i]; p < end; ++p)
                f->y[f->li[p]] -= f->lx[p] * yi;
            double lki = yi / f->d[i];
            dk -= lki * yi;
            f->li[end] = k;
            f->lx[end] = lki;
            ++f->count[i];
        }
        if (!isfinite(dk)) return -1;
        if (fabs(dk) < threshold) {
            dk = sign[k] * regularizer;
            ++corrections;
        }
        f->d[k] = dk;
    }
    return corrections;
}

void ldl_solve(void *ptr, double *x) {
    Factor *f = (Factor *)ptr;
    int n = f->n;
    for (int j = 0; j < n; ++j)
        for (int p = f->lp[j]; p < f->lp[j+1]; ++p)
            x[f->li[p]] -= f->lx[p] * x[j];
    for (int j = 0; j < n; ++j) x[j] /= f->d[j];
    for (int j = n-1; j >= 0; --j)
        for (int p = f->lp[j]; p < f->lp[j+1]; ++p)
            x[j] -= f->lx[p] * x[f->li[p]];
}

int ldl_nonzeros(void *ptr) { return ((Factor *)ptr)->nnz; }

static int affine_find(int i, int *parent, double *w, double *t) {
    if (parent[i] != i) {
        int p = parent[i];
        int r = affine_find(p, parent, w, t);
        t[i] += w[i] * t[p];
        w[i] *= w[p];
        parent[i] = r;
    }
    return parent[i];
}

int affine_reduce(int n, int m, const int *ap, const int *ai, const double *ax,
                  const double *b, const uint8_t *equality, int *roots,
                  double *weights, double *offsets, uint8_t *used) {
    int *parent = (int *)malloc(((size_t)n+1)*sizeof(int));
    int *size = (int *)malloc(((size_t)n+1)*sizeof(int));
    double *w = (double *)malloc(((size_t)n+1)*sizeof(double));
    double *t = (double *)malloc(((size_t)n+1)*sizeof(double));
    if (!parent || !size || !w || !t) {
        free(parent); free(size); free(w); free(t); return -1;
    }
    for (int i=0; i<=n; ++i) { parent[i]=i; size[i]=1; w[i]=1.; t[i]=0.; }
    int eliminated = 0;
    for (int row=0; row<m; ++row) {
        used[row] = 0;
        int len = ap[row+1]-ap[row];
        if (!equality[row] || len<1 || len>2) continue;
        int p=ap[row], i=ai[p], j=len==2 ? ai[p+1] : n;
        double a=ax[p], c=len==2 ? ax[p+1] : 0.;
        int ri=affine_find(i,parent,w,t), rj=affine_find(j,parent,w,t);
        if (ri==rj) continue;
        double aa=a*w[i], cc=c*w[j], rhs=b[row]-a*t[i]-c*t[j];
        int child, par;
        double mult, shift;
        if (rj==n) {
            if (aa==0.) continue;
            child=ri; par=n; mult=0.; shift=rhs/aa;
        } else if (ri==n) {
            if (cc==0.) continue;
            child=rj; par=n; mult=0.; shift=rhs/cc;
        } else if (size[ri]<=size[rj]) {
            if (aa==0.) continue;
            child=ri; par=rj; mult=-cc/aa; shift=rhs/aa;
        } else {
            if (cc==0.) continue;
            child=rj; par=ri; mult=-aa/cc; shift=rhs/cc;
        }
        if (!isfinite(mult) || !isfinite(shift) || fabs(mult)>1e12 ||
            (mult!=0. && fabs(mult)<1e-12)) continue;
        parent[child]=par; w[child]=mult; t[child]=shift;
        size[par]+=size[child]; used[row]=1; ++eliminated;
    }
    for (int i=0; i<n; ++i) {
        roots[i]=affine_find(i,parent,w,t);
        weights[i]=w[i]; offsets[i]=t[i];
    }
    free(parent); free(size); free(w); free(t);
    return eliminated;
}

int affine_recover(int n, int m, const int *ap, const int *ai, const double *ax,
                   const uint8_t *used, double *gradient, double *z) {
    int *degree=(int *)calloc((size_t)n+1,sizeof(int));
    int *ptr=(int *)calloc((size_t)n+2,sizeof(int));
    int *queue=(int *)malloc(((size_t)n+1)*sizeof(int));
    uint8_t *active=(uint8_t *)malloc((size_t)m);
    if (!degree || !ptr || !queue || !active) {
        free(degree); free(ptr); free(queue); free(active); return -1;
    }
    for (int r=0; r<m; ++r) {
        active[r]=used[r];
        if (!used[r]) continue;
        int p=ap[r], j=ap[r+1]-p==2 ? ai[p+1] : n;
        ++degree[ai[p]]; ++degree[j];
    }
    for (int i=0;i<=n;++i) ptr[i+1]=ptr[i]+degree[i];
    int *edges=(int *)malloc(((size_t)ptr[n+1]+1)*sizeof(int));
    int *cursor=(int *)malloc(((size_t)n+1)*sizeof(int));
    if (!edges || !cursor) {
        free(degree); free(ptr); free(queue); free(active); free(edges); free(cursor); return -1;
    }
    for (int i=0;i<=n;++i) cursor[i]=ptr[i];
    for (int r=0;r<m;++r) {
        if (!used[r]) continue;
        int p=ap[r], j=ap[r+1]-p==2 ? ai[p+1] : n;
        edges[cursor[ai[p]]++]=r; edges[cursor[j]++]=r;
    }
    for (int i=0;i<=n;++i) cursor[i]=ptr[i];
    int head=0, tail=0;
    for (int i=0;i<n;++i) if (degree[i]==1) queue[tail++]=i;
    while (head<tail) {
        int i=queue[head++];
        if (degree[i]!=1) continue;
        while (cursor[i]<ptr[i+1] && !active[edges[cursor[i]]]) ++cursor[i];
        if (cursor[i]==ptr[i+1]) continue;
        int r=edges[cursor[i]], p=ap[r], first=ai[p];
        int second=ap[r+1]-p==2 ? ai[p+1] : n;
        int j=i==first ? second : first;
        double av=i==first ? ax[p] : ax[p+1];
        double bv=j==n ? 0. : (j==first ? ax[p] : ax[p+1]);
        double multiplier=-gradient[i]/av;
        z[r]=multiplier; gradient[j]+=bv*multiplier;
        active[r]=0; --degree[i]; --degree[j];
        if (j<n && degree[j]==1) queue[tail++]=j;
    }
    free(degree); free(ptr); free(queue); free(active); free(edges); free(cursor);
    return 0;
}

void csc_multiply(int n, int m, const int *ap, const int *ai, const double *av,
                  const double *x, double *y, int transpose) {
    int length=transpose ? n : m;
    for (int i=0;i<length;++i) y[i]=0.;
    if (transpose) {
        for (int j=0;j<n;++j) {
            double sum=0.;
            for (int k=ap[j];k<ap[j+1];++k) sum+=av[k]*x[ai[k]];
            y[j]=sum;
        }
    } else {
        for (int j=0;j<n;++j) {
            double v=x[j];
            for (int k=ap[j];k<ap[j+1];++k) y[ai[k]]+=av[k]*v;
        }
    }
}

void csc_rows(int n, int m, const int *ap, const int *ai, const double *av,
              int *count, int *column, double *value) {
    for (int i=0;i<m;++i) { count[i]=0; column[i]=-1; value[i]=0.; }
    for (int j=0;j<n;++j) {
        for (int k=ap[j];k<ap[j+1];++k) {
            if (av[k]==0.) continue;
            int i=ai[k];
            ++count[i]; column[i]=j; value[i]=av[k];
        }
    }
}

int csc_filter(int n, const int *ap, const int *ai, const double *av,
               const int *map, int *bp, int *bi, double *bv) {
    int nz=0;
    for (int j=0;j<n;++j) {
        bp[j]=nz;
        for (int k=ap[j];k<ap[j+1];++k) {
            int i=map[ai[k]];
            if (i>=0 && av[k]!=0.) { bi[nz]=i; bv[nz++]=av[k]; }
        }
    }
    bp[n]=nz;
    return nz;
}

int csc_transpose(int n, int m, const int *ap, const int *ai, const double *av,
                  int *bp, int *bi, double *bv) {
    int *next=(int *)calloc((size_t)m+1,sizeof(int));
    if (!next) return -1;
    for (int k=0;k<ap[n];++k) ++next[ai[k]];
    bp[0]=0;
    for (int i=0;i<m;++i) { bp[i+1]=bp[i]+next[i]; next[i]=bp[i]; }
    for (int j=0;j<n;++j) {
        for (int k=ap[j];k<ap[j+1];++k) {
            int p=next[ai[k]]++;
            bi[p]=j; bv[p]=av[k];
        }
    }
    free(next);
    return 0;
}
