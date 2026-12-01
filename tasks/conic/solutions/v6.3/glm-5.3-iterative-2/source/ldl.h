#ifndef LDL_H
#define LDL_H

typedef struct {
    int n;
    int *kperm;      /* elimination order: kperm[k] = original index */
    const int *kinv;       /* inverse permutation */
    /* permuted upper triangle (CSC) */
    int *Pp, *Pi;
    int *slot;       /* permuted entry -> original entry index */
    int *parent;     /* elimination tree of the permuted matrix */
    /* factor */
    long long lnnz;
    int *Lp, *Li;
    double *Lx, *D;
    /* workspaces */
    int *sbuf, *path, *w, *fill;
    double *x, *y;
} Ldl;

int *ldl_mindegree(int n, const int *ap, const int *ai, const int *bias);
Ldl *ldl_init(int n, const int *ap, const int *ai, const int *kperm);
void ldl_free(Ldl *F);
int ldl_factor(Ldl *F, const double *av, double reg, double minpivot);
void ldl_solve(const Ldl *F, double *b);

#endif
