/* common.h -- shared declarations for the conic solver */
#ifndef CONIC_COMMON_H
#define CONIC_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef long long i64;

/* ---------- dynamic array helpers ---------- */
void *xmalloc(size_t n);
void *xcalloc(size_t n, size_t sz);
void *xrealloc(void *p, size_t n);
void die(const char *fmt, ...);

/* ---------- sparse matrix (CSC, full or triangular) ---------- */
typedef struct {
    int n, m;            /* shape: n rows, m cols */
    int nnz;
    int *p;              /* col pointers, length m+1 */
    int *i;              /* row indices, length nnz */
    double *x;           /* values, length nnz */
} csc;

/* ---------- problem ---------- */
typedef struct {
    char name[256];
    int n, m;
    csc P, A;            /* P n x n, A m x n */
    double *q, *b;
    double obj_offset;
    /* cones */
    int ncones;
    int *ctype;          /* 0 zero,1 nonneg,2 soc,3 exp,4 psd */
    int *cdim;           /* dim field as given */
    int *cstart;         /* offset into s/z (length ncones+1) */
    int *cdof;           /* degrees of freedom (rank) used for mu */
} problem;

/* io.c */
problem *read_problem(const char *path);
int write_result(const char *path, const char *status,
                 const double *x, int n, const double *s, int m,
                 const double *z, int has_obj, double obj_p, double obj_d);

/* la.c */
int csc_sym_pattern(const csc *A, int **pp, int **ii);   /* not used directly */
void dense_symeig(int n, double *a, double *w, double *z);  /* a: n*n row-major, z: eigenvectors */
void dense_chol(int n, double *a);                       /* in-place lower Cholesky, returns 0 ok */
int amd_order(int n, const int *Ap, const int *Ai, int *perm, const signed char *defer);
void ldl_symbolic(int n, const int *Ap, const int *Ai, int *Lp, int *Li, int *parent, int *lnz);
int ldl_numeric(int n, const int *Ap, const int *Ai, const double *Ax,
                const int *Lp, int *Li, const int *parent,
                double *Lx, double *D, double *Dinv, const int *lnz,
                const signed char *dgsign, double reg_dyn);
void ldl_solve(int n, const int *Lp, const int *Li, const double *Lx,
               const double *Dinv, double *b);

#endif
