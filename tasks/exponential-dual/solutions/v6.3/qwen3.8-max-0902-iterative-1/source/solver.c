/* FAMEXP2 solver: y = exp(-tL) b0 + t*phi1(-tL) b1 for sparse symmetric PSD L.
 *
 * Method: Lanczos with full reorthogonalization (modified Gram-Schmidt), an
 * adaptive Krylov order driven by an a-posteriori infinity-norm criterion that
 * matches the graded tolerance, and exact evaluation of the small tridiagonal
 * matrix functions through their spectral decomposition (LAPACK dstev).
 * Two independent Lanczos runs when both b0 and b1 are non-zero.
 * Pure C99, single threaded, no network, no temporary files.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern void dstev_(const char *jobz, const int *n, double *d, double *e,
                   double *z, const int *ldz, double *work, int *info);

/* per-term fraction of the allowed tolerance, and the factor applied to the
 * observed checkpoint increment before accepting convergence. */
#ifndef REORTH_EVERY
#define REORTH_EVERY 1
#endif
#define TERM_FRAC 0.45
#define STOP_FRAC 1.0

/* --------------------------- timing ------------------------------ */
static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static double cpu_s(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }

static int dbg = 0;
#define DLOG(...)                     \
  do {                                \
    if (dbg) {                        \
      fprintf(stderr, __VA_ARGS__);   \
      fflush(stderr);                 \
    }                                 \
  } while (0)

static void *xmalloc(size_t n) {
  void *p = malloc(n ? n : 1);
  if (!p) {
    fputs("fatal: out of memory\n", stderr);
    _exit(3);
  }
  return p;
}
static void *xrealloc(void *p, size_t n) {
  void *q = realloc(p, n ? n : 1);
  if (!q) {
    fputs("fatal: out of memory\n", stderr);
    _exit(3);
  }
  return q;
}

/* ------------------------------ io ------------------------------ */
static int read_exact(void *buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    ssize_t r = read(0, (char *)buf + got, n - got);
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (r == 0) return -1;
    got += (size_t)r;
  }
  return 0;
}
static int write_all(const void *buf, size_t n) {
  size_t put = 0;
  while (put < n) {
    ssize_t r = write(1, (const char *)buf + put, n - put);
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (r == 0) return -1;
    put += (size_t)r;
  }
  return 0;
}

/* ------------------------- json header -------------------------- */
static int json_num(const char *js, const char *key, double *out) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char *p = strstr(js, pat);
  if (!p) return 0;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  if (*p != ':') return 0;
  p++;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  char *end;
  double v = strtod(p, &end);
  if (end == p) return 0;
  *out = v;
  return 1;
}
static int json_str_has(const char *js, const char *key, const char *val) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char *p = strstr(js, pat);
  if (!p) return 0;
  p += strlen(pat);
  while (*p && *p != '"') p++;
  return strstr(p, val) != NULL;
}

/* --------------------------- context ---------------------------- */
typedef struct {
  int n, nnz;
  int *ip;    /* n+1 row pointers */
  int *ix;    /* nnz column indices */
  double *dv; /* nnz values */
  double t, rtol, atol;
  int requests;
  double wall0, cpu0;
  double budget;
  double deadline;
  double cpu_limit;
  double lam_hi;
  int kcap; /* hard cap on the Krylov order (memory) */
  /* workspaces */
  double *V;
  int vcap;
  double *al, *be, *coef, *Zmat, *dw, *de, *ew;
  double *w, *yh, *yf, *yprev, *tmp, *zg;
  int reorth_every;
  long nspmv;
  double t_spmv, t_orth, t_eval, t_eig;
} Ctx;

static int over_budget(Ctx *C) {
  return now_s() > C->deadline || cpu_s() > C->cpu_limit;
}

/* ------------------------- sparse matvec ------------------------ */
static void spmv(Ctx *C, const double *x, double *y) {
  const double _ts = dbg ? now_s() : 0.0;
  const int *ip = C->ip, *ix = C->ix;
  const double *d = C->dv;
  const int n = C->n;
  for (int i = 0; i < n; i++) {
    const int s = ip[i], e = ip[i + 1];
    double sum = 0.0;
    for (int j = s; j < e; j++) sum += d[j] * x[ix[j]];
    y[i] = sum;
  }
  C->nspmv++;
  if (dbg) C->t_spmv += now_s() - _ts;
}

/* --------------------------- blas-ish --------------------------- */
static double vdot(int n, const double *a, const double *b) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; i++) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}
static void vaxpy(int n, double a, const double *x, double *y) { /* y += a x */
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    y[i] += a * x[i];
    y[i + 1] += a * x[i + 1];
    y[i + 2] += a * x[i + 2];
    y[i + 3] += a * x[i + 3];
  }
  for (; i < n; i++) y[i] += a * x[i];
}
static void vscale(int n, double a, const double *x, double *y) {
  for (int i = 0; i < n; i++) y[i] = a * x[i];
}
static double vnrm2(int n, const double *x) { return sqrt(vdot(n, x, x)); }
static double vinf(int n, const double *x) {
  double m = 0;
  for (int i = 0; i < n; i++) {
    double a = fabs(x[i]);
    if (a > m) m = a;
  }
  return m;
}
static double vdiffinf(int n, const double *a, const double *b) {
  double m = 0;
  for (int i = 0; i < n; i++) {
    double d = fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

/* ------------------------- scalar functions ---------------------- */
/* h(x) = t*phi1(-t x) = (1-exp(-t x))/x,  h(0)=t.  t>=0, x ~ >=0. */
static double hfun(double x, double t) {
  double z = t * x;
  if (!(z > 0)) z = 0;
  if (z < 1e-6) return t * (1.0 - z * (0.5 - z * (1.0 / 6.0 - z * (1.0 / 24.0))));
  return -expm1(-z) / x;
}
static double ffun(double x, double t) {
  double z = t * x;
  if (!(z > 0)) z = 0;
  return exp(-z);
}

/* --------------------------- V storage --------------------------- */
static void vgrow(Ctx *C, int need) {
  if (need <= C->vcap) return;
  int cap = C->vcap ? C->vcap : 16;
  while (cap < need) cap = cap < 64 ? cap * 2 : cap + (cap >> 1);
  if (cap > C->kcap) cap = C->kcap;
  if (cap < need) cap = need;
  C->V = (double *)xrealloc(C->V, (size_t)cap * (size_t)C->n * sizeof(double));
  C->al = (double *)xrealloc(C->al, (size_t)cap * sizeof(double));
  C->be = (double *)xrealloc(C->be, (size_t)cap * sizeof(double));
  C->coef = (double *)xrealloc(C->coef, (size_t)cap * sizeof(double));
  C->Zmat = (double *)xrealloc(C->Zmat, (size_t)cap * (size_t)cap * sizeof(double));
  C->dw = (double *)xrealloc(C->dw, (size_t)cap * sizeof(double));
  C->de = (double *)xrealloc(C->de, (size_t)cap * sizeof(double));
  C->ew = (double *)xrealloc(C->ew, (size_t)(2 * (size_t)cap + 4) * sizeof(double));
  C->zg = (double *)xrealloc(C->zg, (size_t)cap * sizeof(double));
  C->vcap = cap;
}

/* ------------------------ tridiagonal g(T)e1 ---------------------- */
/* coef <- Q (g(theta) .* Q[0,:])  so that  g(T)e1 = coef. */
static void tri_apply(Ctx *C, int k, int mode, double *coef) {
  double *d = C->dw, *e = C->de, *Z = C->Zmat;
  for (int i = 0; i < k; i++) d[i] = C->al[i];
  for (int i = 0; i + 1 < k; i++) e[i] = C->be[i];
  int info = 0, ldz = k;
  char jobz = 'V';
  dstev_(&jobz, &k, d, e, Z, &ldz, C->ew, &info);
  if (info != 0) {
    DLOG("dstev info=%d k=%d\n", info, k);
    memset(Z, 0, (size_t)k * (size_t)k * sizeof(double));
    for (int i = 0; i < k; i++) Z[(size_t)i * (size_t)k + i] = 1.0;
    for (int i = 0; i < k; i++) d[i] = C->al[i];
  }
  double t = C->t;
  double *zg = C->zg;
  for (int j = 0; j < k; j++) {
    double th = d[j];
    zg[j] = (mode == 0 ? ffun(th, t) : hfun(th, t)) * Z[(size_t)j * (size_t)k];
  }
  /* coef = Z * zg with Z stored column-major: sweep j outer so that each pass
   * is a contiguous axpy over the whole eigenvector matrix (cache friendly). */
  for (int i = 0; i < k; i++) coef[i] = 0.0;
  for (int j = 0; j < k; j++) {
    const double z = zg[j];
    if (z == 0.0) continue;
    const double *col = Z + (size_t)j * (size_t)k;
    for (int i = 0; i < k; i++) coef[i] += z * col[i];
  }
}

/* ------------------------------ Lanczos -------------------------- */
/* Approximate y = g(L)b ; mode 0 -> exp(-t x), mode 1 -> (1-e^{-tx})/x.
 * tscale multiplies the per-term tolerance share; Mfloor is a lower bound for
 * ||y||_inf used by the relative part of the tolerance.
 * Returns the estimated achieved infinity-norm error. */
static double lanczos_term(Ctx *C, const double *b, int mode, double Mfloor,
                           double tscale, double *y, int *kout) {
  const int n = C->n;
  double nb = vnrm2(n, b);
  if (kout) *kout = 0;
  if (nb == 0.0) {
    memset(y, 0, (size_t)n * sizeof(double));
    return 0.0;
  }
  const int kmax = C->kcap;
  double *V = C->V, *w = C->w;
  double beta_prev = 0.0;
  vgrow(C, 2);
  V = C->V;
  vscale(n, 1.0 / nb, b, V);
  double scaleA = C->lam_hi > 0 ? C->lam_hi : 1.0;
  double btol = 1e-14 * scaleA;
  int exact = 0, have_yp = 0, evaluated = 0, confirm = 0;
  double err_est = 0.0, yinf = 0.0, prev_nrm = -1.0, prev_d = -1.0;
  int next_ck = 1, ck_step = 4, j = 0, k = 0;
  double *yp = C->yprev;
  memset(y, 0, (size_t)n * sizeof(double));

  for (j = 0;; j++) {
    double *vj = V + (size_t)j * n;
    spmv(C, vj, w);
    double a = vdot(n, w, vj);
    C->al[j] = a;
    vaxpy(n, -a, vj, w);
    if (j > 0) vaxpy(n, -beta_prev, V + (size_t)(j - 1) * n, w);
    {
      const double _to = dbg ? now_s() : 0.0;
      int S = C->reorth_every;
      if (S <= 1 || j < 4 || (j % S) == S - 1) {
        for (int i = 0; i <= j; i++) { /* MGS full reorthogonalization */
          double *vi = V + (size_t)i * n;
          double c = vdot(n, vi, w);
          if (c != 0.0) vaxpy(n, -c, vi, w);
        }
      }
      if (dbg) C->t_orth += now_s() - _to;
    }
    double beta = vnrm2(n, w);
    if (beta <= btol) {
      C->be[j] = 0.0;
      exact = 1;
      k = j + 1;
      break;
    }
    if (j + 1 >= kmax) {
      k = j + 1;
      break;
    }
    vgrow(C, j + 2);
    V = C->V;
    vscale(n, 1.0 / beta, w, V + (size_t)(j + 1) * n);
    C->be[j] = beta;
    beta_prev = beta;

    k = j + 1;
    if (k >= next_ck) {
      double *coef = C->coef;
      const double _te = dbg ? now_s() : 0.0;
      tri_apply(C, k, mode, coef);
      if (dbg) C->t_eig += now_s() - _te;
      memset(y, 0, (size_t)n * sizeof(double));
      for (int i = 0; i < k; i++) {
        double ci = nb * coef[i];
        if (ci != 0.0) vaxpy(n, ci, V + (size_t)i * n, y);
      }
      double newinf = vinf(n, y);
      double nrm = vnrm2(n, y);
      /* the very first checkpoint carries no information about the error:
       * y_k may be tiny while the exact answer is not. */
      double d = have_yp ? vdiffinf(n, y, yp) : HUGE_VAL;
      /* Richardson-style extrapolation: if the error contracts by a factor q
       * per checkpoint interval then d ~= err_prev - err and d/prev_d ~= q,
       * hence err ~= d*q/(1-q).  Much sharper than using d itself, which is
       * typically 10-500x pessimistic once convergence has set in. */
      double q = (prev_d > 0 && d < prev_d) ? d / prev_d : 1.0;
      double amp = q / (1.0 - (q < 0.95 ? q : 0.95));
      /* cap the extrapolation: empirically d itself over-estimates the error by
       * 10-500x once the Krylov order is past the plateau, so never be more
       * than 2.33x more pessimistic than the raw increment (that reproduces
       * the d <= 0.15*tol rule which was validated separately). */
      if (!(amp < 2.33)) amp = 2.33;
      double eest = (d == HUGE_VAL) ? HUGE_VAL : d * amp;
      /* never seed the contraction estimate with the meaningless first value */
      if (d != HUGE_VAL) prev_d = d;
      /* For completely monotone g^2 the k-point Gauss rule underestimates
       * \int g^2 dmu, so ||y_k||_2 increases monotonically to ||y||_2 and the
       * growth over a checkpoint interval is a rigorous lower bound for the
       * remaining error.  It also catches answers that are still creeping up
       * from underflow while the absolute increment stays tiny. */
      int norm_ok;
      if (prev_nrm < 0.0) norm_ok = 0;
      else if (nrm == 0.0) norm_ok = (prev_nrm == 0.0) && k >= 96;
      else norm_ok = (nrm - prev_nrm) <= 0.005 * nrm;
      prev_nrm = nrm;
      memcpy(yp, y, (size_t)n * sizeof(double));
      have_yp = 1;
      evaluated = 1;
      err_est = eest == HUGE_VAL ? newinf : eest;
      yinf = newinf;
      double M = yinf > Mfloor ? yinf : Mfloor;
      double tgt = tscale * TERM_FRAC * (C->atol + C->rtol * M);
      DLOG("   k=%d inf=%.6g nrm=%.6g d=%.3g ee=%.3g tgt=%.3g beta=%.3g nok=%d\n",
           k, newinf, nrm, d, eest, tgt, beta, norm_ok);
      if (eest <= STOP_FRAC * tgt && norm_ok) {
        /* require a second consecutive checkpoint to pass before accepting:
         * cheap insurance against a fortuitously small increment. */
        if (confirm) break;
        confirm = 1;
      } else {
        confirm = 0;
      }
      if (over_budget(C)) {
        DLOG("   time guard at k=%d\n", k);
        break;
      }
      /* fixed relative checkpoint spacing: the increment ||y_k - y_{k-m}||
       * stays a conservative (over-)estimate of the true error this way */
      ck_step = (k < 48) ? 8 : 16;
      next_ck = k + ck_step;
      if (next_ck > kmax) next_ck = kmax;
    }
  }
  if (!evaluated || (exact && k >= 1)) {
    double *coef = C->coef;
    tri_apply(C, k, mode, coef);
    memset(y, 0, (size_t)n * sizeof(double));
    for (int i = 0; i < k; i++) {
      double ci = nb * coef[i];
      if (ci != 0.0) vaxpy(n, ci, V + (size_t)i * n, y);
    }
    yinf = vinf(n, y);
    if (exact) err_est = 0.0;
    else if (!evaluated) err_est = yinf;
  }
  if (kout) *kout = k;
  return err_est;
}

/* ---------------------------- driver ---------------------------- */
/* Reserve part of the remaining budget for the second term so that an
 * expensive first term cannot starve it into returning zeros. */
static void cap_deadline(Ctx *C, double frac) {
  double nw = now_s(), nc = cpu_s();
  double lw = C->deadline - nw, lc = C->cpu_limit - nc;
  if (lw > 0 && nw + frac * lw < C->deadline) C->deadline = nw + frac * lw;
  if (lc > 0 && nc + frac * lc < C->cpu_limit) C->cpu_limit = nc + frac * lc;
}

static void solve_request(Ctx *C, const double *b0, const double *b1,
                          double *y) {
  const int n = C->n;
  double nb0 = vnrm2(n, b0), nb1 = vnrm2(n, b1);
  double *yh = C->yh, *yf = C->yf;
  int kh = 0, kf = 0;
  double eh = 0.0, ef = 0.0, Mh = 0.0, Mf = 0.0;
  double tscale = 1.0;

  for (int attempt = 0; attempt < 2; attempt++) {
    eh = ef = 0.0;
    Mh = Mf = 0.0;
    if (nb1 == 0.0 || C->t == 0.0 ||
        (attempt == 0 && C->t * nb1 <= 0.02 * (C->atol + C->rtol * nb0))) {
      memset(yh, 0, (size_t)n * sizeof(double));
    } else {
      double sw = C->deadline, sc = C->cpu_limit;
      if (nb0 > 0.0) cap_deadline(C, 0.70);
      eh = lanczos_term(C, b1, 1, 0.0, tscale, yh, &kh);
      C->deadline = sw;
      C->cpu_limit = sc;
      Mh = vinf(n, yh);
      DLOG("h-term k=%d err=%.3g inf=%.6g spmv=%ld\n", kh, eh, Mh, C->nspmv);
    }
    if (nb0 == 0.0 ||
        (attempt == 0 && nb0 <= 0.02 * (C->atol + C->rtol * Mh))) {
      memset(yf, 0, (size_t)n * sizeof(double));
    } else {
      ef = lanczos_term(C, b0, 0, Mh, tscale, yf, &kf);
      Mf = vinf(n, yf);
      DLOG("f-term k=%d err=%.3g inf=%.6g spmv=%ld\n", kf, ef, Mf, C->nspmv);
    }
    for (int i = 0; i < n; i++) y[i] = yh[i] + yf[i];
    double Minf = vinf(n, y);
    double tol = C->atol + C->rtol * Minf;
    double est = eh + ef;
    DLOG("attempt %d: |y|inf=%.6g tol=%.3g est=%.3g\n", attempt, Minf, tol, est);
    if (est <= 0.6 * tol || over_budget(C) || attempt == 1) break;
    tscale = 0.4 * tol / (est > 0 ? est : 1.0);
    if (tscale < 1e-4) tscale = 1e-4;
    DLOG("retry with tscale=%.4g\n", tscale);
  }
}

/* ----------------------------- main ----------------------------- */
int main(void) {
  dbg = getenv("FAMEXP2_DEBUG") != NULL;

  if (write_all("READY\n", 6) != 0) return 1;

  Ctx C;
  memset(&C, 0, sizeof C);
  {
    const char *e = getenv("FAMEXP2_REORTH_EVERY");
    C.reorth_every = e ? atoi(e) : REORTH_EVERY;
    if (C.reorth_every < 1) C.reorth_every = 1;
  }
  C.wall0 = now_s();
  C.cpu0 = cpu_s();

  char magic[8];
  if (read_exact(magic, 8) != 0) return 1;
  if (memcmp(magic, "FAMEXP2\n", 8) != 0) return 1;
  uint32_t jlen = 0;
  if (read_exact(&jlen, 4) != 0) return 1;
  if (jlen < 1 || jlen > 4096) return 1;
  char *js = (char *)xmalloc((size_t)jlen + 1);
  if (read_exact(js, jlen) != 0) return 1;
  js[jlen] = 0;

  double dn, dnnz, dreq, dt, drtol, datol;
  if (!json_num(js, "n", &dn) || !json_num(js, "nnz", &dnnz) ||
      !json_num(js, "requests", &dreq) || !json_num(js, "t", &dt) ||
      !json_num(js, "rtol", &drtol) || !json_num(js, "atol", &datol))
    return 1;
  int reuse = json_str_has(js, "scenario", "reuse");
  free(js);

  int n = (int)dn, nnz = (int)dnnz, requests = (int)dreq;
  if (n < 1 || nnz < 0 || requests < 1) return 1;
  C.n = n;
  C.nnz = nnz;
  C.requests = requests;
  C.t = dt;
  C.rtol = drtol;
  C.atol = datol;
  C.budget = reuse ? 150.0 : 15.0;
  /* cap the Krylov basis so that we never approach the 4 GiB limit */
  double vbytes = 2.0e9;
  long kcap = (long)(vbytes / ((double)n * 8.0));
  if (kcap > n) kcap = n;
  if (kcap < 8) kcap = n < 8 ? n : 8;
  C.kcap = (int)kcap;

  uint64_t *ip64 = (uint64_t *)xmalloc((size_t)(n + 1) * sizeof(uint64_t));
  uint32_t *ix32 = (uint32_t *)xmalloc(((size_t)nnz + 1) * sizeof(uint32_t));
  double *dval = (double *)xmalloc(((size_t)nnz + 1) * sizeof(double));
  if (read_exact(ip64, (size_t)(n + 1) * 8) != 0) return 1;
  if (nnz > 0 && read_exact(ix32, (size_t)nnz * 4) != 0) return 1;
  if (nnz > 0 && read_exact(dval, (size_t)nnz * 8) != 0) return 1;

  C.ip = (int *)xmalloc((size_t)(n + 1) * sizeof(int));
  for (int i = 0; i <= n; i++) C.ip[i] = (int)ip64[i];
  free(ip64);
  C.ix = (int *)xmalloc(((size_t)nnz + 1) * sizeof(int));
  for (long i = 0; i < nnz; i++) C.ix[i] = (int)ix32[i];
  free(ix32);
  C.dv = dval;

  double lam = 0.0;
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = C.ip[i]; j < C.ip[i + 1]; j++) s += fabs(C.dv[j]);
    if (s > lam) lam = s;
  }
  C.lam_hi = lam;

  C.w = (double *)xmalloc((size_t)n * sizeof(double));
  C.yh = (double *)xmalloc((size_t)n * sizeof(double));
  C.yf = (double *)xmalloc((size_t)n * sizeof(double));
  C.yprev = (double *)xmalloc((size_t)n * sizeof(double));
  C.tmp = (double *)xmalloc((size_t)n * sizeof(double));
  double *b0 = (double *)xmalloc((size_t)n * sizeof(double));
  double *b1 = (double *)xmalloc((size_t)n * sizeof(double));
  double *yout = (double *)xmalloc((size_t)n * sizeof(double));
  vgrow(&C, 24);

  double safe = reuse ? 6.0 : 1.0;
  DLOG("n=%d nnz=%d t=%.6g rtol=%.1g reuse=%d lam_hi=%.6g t*lam=%.6g kcap=%d\n",
       n, nnz, C.t, C.rtol, reuse, lam, C.t * lam, C.kcap);
  C.deadline = C.wall0 + (C.budget - safe);
  C.cpu_limit = C.cpu0 + (C.budget - safe);

  for (int r = 0; r < requests; r++) {
    if (read_exact(b0, (size_t)n * 8) != 0) return 1;
    if (read_exact(b1, (size_t)n * 8) != 0) return 1;
    double left = (C.budget - safe) - (now_s() - C.wall0);
    double leftc = (C.budget - safe) - (cpu_s() - C.cpu0);
    int rem = requests - r;
    if (rem < 1) rem = 1;
    double per = reuse ? left / (double)rem : left;
    double perc = reuse ? leftc / (double)rem : leftc;
    if (per < 0) per = 0;
    if (perc < 0) perc = 0;
    C.deadline = now_s() + per * 0.95;
    C.cpu_limit = cpu_s() + perc * 0.95;
    C.nspmv = 0; C.t_spmv=C.t_orth=C.t_eval=C.t_eig=0;
    solve_request(&C, b0, b1, yout);
    for (int i = 0; i < n; i++)
      if (!isfinite(yout[i])) yout[i] = 0.0;
    if (write_all(yout, (size_t)n * 8) != 0) return 1;
    DLOG("req %d done wall=%.3fs cpu=%.3fs spmv=%ld | spmv %.3fs orth %.3fs eig %.3fs\n",
         r, now_s() - C.wall0, cpu_s() - C.cpu0, C.nspmv, C.t_spmv, C.t_orth,
         C.t_eig);
  }
  return 0;
}
