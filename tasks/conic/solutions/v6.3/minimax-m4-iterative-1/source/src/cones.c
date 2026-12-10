/* cones.c -- Nesterov-Todd scaling and Newton system pieces for the
 * zero, nonnegative, second order, exponential and PSD cones. */
#include "common.h"
#include "cones.h"

#define SQRT2 1.41421356237309504880

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */
static void mmul(int n, const double *A, const double *B, double *C)
{
    int i, j, k;
    for (i = 0; i < n; i++) {
        double *ci = C + (size_t)i * n;
        const double *ai = A + (size_t)i * n;
        for (j = 0; j < n; j++) ci[j] = 0.0;
        for (k = 0; k < n; k++) {
            double aik = ai[k];
            const double *bk = B + (size_t)k * n;
            if (aik == 0.0) continue;
            for (j = 0; j < n; j++) ci[j] += aik * bk[j];
        }
    }
}

/* C = A * B * A^T with A, B square; result symmetric */
static void mmul_sym2(int n, const double *A, const double *B, double *C)
{
    double *T = (double *)xmalloc(sizeof(double) * (size_t)n * (size_t)n);
    double *AT = (double *)xmalloc(sizeof(double) * (size_t)n * (size_t)n);
    int i, j;
    mmul(n, A, B, T);
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) AT[i * n + j] = A[j * n + i];
    mmul(n, T, AT, C);
    free(T); free(AT);
}

/* C = Q diag(v) Q^T */
static void msym(int n, const double *Q, const double *v, double *C)
{
    double *T = (double *)xmalloc(sizeof(double) * (size_t)n * (size_t)n);
    int i, j, k;
    for (i = 0; i < n; i++) {
        const double *qi = Q + (size_t)i * n;
        double *ti = T + (size_t)i * n;
        for (j = 0; j < n; j++) ti[j] = qi[j] * v[j];
    }
    for (i = 0; i < n; i++) {
        for (j = i; j < n; j++) {
            double s = 0.0;
            for (k = 0; k < n; k++) s += T[i * n + k] * Q[j * n + k];
            C[i * n + j] = s;
            C[j * n + i] = s;
        }
    }
    free(T);
}

static void psd_dense_hinv(psdblk *P, int d);
static void psd_dense_h(psdblk *P, int d);

static void smat(const double *v, double *S, int d)
{
    int pos = 0, col, row;
    for (col = 0; col < d; col++) {
        for (row = 0; row < col; row++) {
            double t = v[pos++] / SQRT2;
            S[row * d + col] = t;
            S[col * d + row] = t;
        }
        S[col * d + col] = v[pos++];
    }
}

static void svec(const double *S, double *v, int d)
{
    int pos = 0, col, row;
    for (col = 0; col < d; col++) {
        for (row = 0; row < col; row++) v[pos++] = S[row * d + col] * SQRT2;
        v[pos++] = S[col * d + col];
    }
}

/* ------------------------------------------------------------------ */
/* allocation                                                          */
/* ------------------------------------------------------------------ */
void cone_init(conedata *K, const problem *pr)
{
    int c, i;
    size_t total = 0;
    K->ncones = pr->ncones;
    K->m = pr->m;
    K->type = pr->ctype;
    K->dim = pr->cdim;
    K->start = pr->cstart;
    K->off = (int *)xmalloc(sizeof(int) * (size_t)(K->ncones + 1));
    for (c = 0; c < K->ncones; c++) {
        K->off[c] = (int)total;
        switch (K->type[c]) {
        case 2: total += (size_t)K->dim[c] + 6; break;      /* rho2,c,sh,ch,sh2,n(dim-1) */
        case 4: total += (size_t)12 * K->dim[c] * K->dim[c]; break;
        case 3: total += 64; break;
        default: break;
        }
    }
    K->off[K->ncones] = (int)total;
    K->work = (double *)xcalloc(total ? total : 1, sizeof(double));
    /* extra per-cone scratch for the PSD blocks */
    K->pd = (int *)xmalloc(sizeof(int) * (size_t)K->ncones);
    K->psd = (psdblk *)xcalloc((size_t)K->ncones, sizeof(psdblk));
    for (c = 0; c < K->ncones; c++) {
        if (K->type[c] == 4) {
            int d = K->dim[c];
            K->pd[c] = 1;
            K->psd[c].S = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Z = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Sinv = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Sinvhalf = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Zinvhalf = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Ginv = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].G = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Km = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Kinv = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].D = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].Dinv = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].tmp1 = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].tmp2 = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].tmp3 = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            K->psd[c].ev = (double *)xmalloc(sizeof(double) * (size_t)d);
            {
                int ww = d * (d + 1) / 2;
                if ((double)ww * (double)ww <= 6.0e6) {
                    K->psd[c].Hd = (double *)xmalloc(sizeof(double) * (size_t)ww * (size_t)ww);
                    memset(K->psd[c].Hd, 0, sizeof(double) * (size_t)ww * (size_t)ww);
                } else K->psd[c].Hd = NULL;
            }
        } else K->pd[c] = 0;
    }
    (void)i;
}

void cone_free(conedata *K)
{
    int c;
    for (c = 0; c < K->ncones; c++) {
        if (K->pd[c]) {
            free(K->psd[c].S); free(K->psd[c].Z); free(K->psd[c].Sinv);
            free(K->psd[c].Sinvhalf); free(K->psd[c].Zinvhalf); free(K->psd[c].Ginv);
            free(K->psd[c].Km); free(K->psd[c].Kinv); free(K->psd[c].D);
            free(K->psd[c].Dinv); free(K->psd[c].tmp1); free(K->psd[c].tmp2);
            free(K->psd[c].tmp3); free(K->psd[c].ev);
            if (K->psd[c].Hd) free(K->psd[c].Hd);
        }
    }
    free(K->pd);
    free(K->psd);
    free(K->off);
    free(K->work);
}

/* ------------------------------------------------------------------ */
/* unit elements for initialisation                                    */
/* ------------------------------------------------------------------ */
void cone_set_unit(conedata *K, double *s, double *z, const double *b, double sz)
{
    int c, i;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        double ss = 1.0;
        if (b) {
            double mx = 0.0;
            for (i = 0; i < w; i++) { double a = fabs(b[st + i]); if (a > mx) mx = a; }
            ss = (mx > 1.0) ? mx : 1.0;
        }
        switch (K->type[c]) {
        case 0:
            for (i = 0; i < w; i++) { s[st + i] = 0.0; z[st + i] = 0.0; }
            break;
        case 1:
            for (i = 0; i < w; i++) {
                double v = (b && fabs(b[st + i]) > 1.0) ? fabs(b[st + i]) : 1.0;
                s[st + i] = v;
                z[st + i] = sz;
            }
            break;
        case 2:
            s[st] = ss; z[st] = sz;
            for (i = 1; i < w; i++) { s[st + i] = 0.0; z[st + i] = 0.0; }
            break;
        case 3:
            s[st] = 0.0; s[st + 1] = ss; s[st + 2] = 2.718281828459045 * ss;
            z[st] = -sz; z[st + 1] = 0.0; z[st + 2] = sz;
            break;
        case 4: {
            int d = K->dim[c], pos = st, col, row;
            for (col = 0; col < d; col++) {
                for (row = 0; row < col; row++) { s[pos] = 0.0; z[pos] = 0.0; pos++; }
                s[pos] = ss; z[pos] = sz; pos++;
            }
            break;
        }
        }
    }
}

/* ------------------------------------------------------------------ */
/* exponential cone barrier                                            */
/* ------------------------------------------------------------------ */
static double exp_g(double u, double v, double w) { return v * log(w / v) - u; }

/* gradient and hessian of the barrier phi = -log g - log v - log w */
static void exp_barrier(double u, double v, double w, double *grad, double *hess)
{
    double g = exp_g(u, v, w);
    double gg[3], hg[9];
    int i, j;
    double l = log(w / v);
    gg[0] = -1.0; gg[1] = l - 1.0; gg[2] = v / w;
    memset(hg, 0, sizeof(hg));
    hg[1 * 3 + 1] = -1.0 / v;
    hg[1 * 3 + 2] = 1.0 / w;
    hg[2 * 3 + 1] = 1.0 / w;
    hg[2 * 3 + 2] = -v / (w * w);
    grad[0] = -gg[0] / g;
    grad[1] = -gg[1] / g - 1.0 / v;
    grad[2] = -gg[2] / g - 1.0 / w;
    for (i = 0; i < 3; i++)
        for (j = 0; j < 3; j++)
            hess[i * 3 + j] = -hg[i * 3 + j] / g + gg[i] * gg[j] / (g * g);
    hess[1 * 3 + 1] += 1.0 / (v * v);
    hess[2 * 3 + 2] += 1.0 / (w * w);
}

/* interior slack of the exponential cone and of its dual (>= 0 inside) */
static double exp_slack(double u, double v, double w)
{
    if (v <= 0.0 || w <= 0.0) return -1.0;
    if (u / v > 700.0) return -1.0;
    if (u / v < -700.0) return w;
    return w - v * exp(u / v);
}

static double exp_slack_dual(double u, double v, double w)
{
    double lw;
    if (u >= 0.0 || w <= 0.0) return -1.0;
    if (v / u > 700.0) return -1.0;
    lw = 2.718281828459045 * w / (-u);
    if (lw <= 0.0) return -1.0;
    if (v / u < -700.0) return 2.718281828459045 * w;
    return 2.718281828459045 * w - (-u) * exp(v / u);
}

static int exp_in_cone(double u, double v, double w)
{
    if (v > 0.0) {
        if (w <= 0.0) return 0;
        if (u / v > 700.0) return 0;
        return (v * exp(u / v) <= w);
    } else if (v == 0.0) {
        return (u <= 0.0 && w >= 0.0);
    }
    return 0;
}

static int exp_in_dual(double u, double v, double w)
{
    if (u < 0.0) {
        if (w < 0.0) return 0;
        if (v / u > 700.0) return 0;
        return (-u * exp(v / u) <= 2.718281828459045 * w);
    } else if (u == 0.0) {
        return (v >= 0.0 && w >= 0.0);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* scaling update                                                      */
/* ------------------------------------------------------------------ */
void cone_scaling(conedata *K, const double *s, const double *z, double mu)
{
    int c, i;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c];
        switch (K->type[c]) {
        case 1: break;                      /* handled on the fly */
        case 2: {
            int d = K->dim[c];
            double *ab = K->work + K->off[c];
            double s0 = s[st], z0 = z[st];
            double ns = 0.0, nz = 0.0, s1z1 = 0.0;
            double dets, detz, rho2, v2 = 0.0, sig, zet, den, cc, shh, ch, sh2;
            for (i = 1; i < d; i++) {
                ns += s[st + i] * s[st + i];
                nz += z[st + i] * z[st + i];
                s1z1 += s[st + i] * z[st + i];
            }
            dets = s0 * s0 - ns;
            detz = z0 * z0 - nz;
            if (dets <= 0.0) dets = 1e-300;
            if (detz <= 0.0) detz = 1e-300;
            rho2 = sqrt(detz / dets);
            /* v = z1 - rho2 * s1 */
            for (i = 1; i < d; i++) { double t = z[st + i] - rho2 * s[st + i]; v2 += t * t; }
            ab[0] = rho2;
            if (v2 > 1e-280) {
                double nv = sqrt(v2);
                for (i = 1; i < d; i++) ab[4 + i] = (z[st + i] - rho2 * s[st + i]) / nv;
                sig = 0.0; zet = 0.0;
                for (i = 1; i < d; i++) { sig += ab[4 + i] * s[st + i]; zet += ab[4 + i] * z[st + i]; }
                den = rho2 * (s0 * s0 - sig * sig);
                if (den < 1e-300) den = 1e-300;
                cc = (s0 * z0 - sig * zet) / den;
                shh = (s0 * zet - sig * z0) / den;
                if (cc < 1.0) cc = 1.0;
            } else {
                for (i = 1; i < d; i++) ab[4 + i] = 0.0;
                cc = 1.0; shh = 0.0;
            }
            ab[1] = cc;
            ab[2] = shh;
            ch = sqrt(0.5 * (cc + 1.0));
            sh2 = (ch > 1e-150) ? shh / (2.0 * ch) : 0.0;
            ab[3] = ch;
            ab[4] = sh2;
            break;
        }
        case 3: {
            /* dual scaling: H = mu * hessian of the barrier at s, rhs uses the gradient */
            double *W = K->work + K->off[c];
            double *B = W + 9;
            double *Binv = W + 18;
            double *lam = W + 27;
            double grad[3], hess[9];
            int k, j;
            exp_barrier(s[st], s[st + 1], s[st + 2], grad, hess);
            for (k = 0; k < 9; k++) B[k] = mu * hess[k];
            {
                /* BFGS correction so that B s = z (uses the dual information) */
                double sb[3], zb[3], bs[3], t = 0.0, tt = 0.0;
                int k2, j2;
                for (k2 = 0; k2 < 3; k2++) { sb[k2] = s[st + k2]; zb[k2] = z[st + k2]; }
                for (k2 = 0; k2 < 3; k2++) { bs[k2] = 0.0; for (j2 = 0; j2 < 3; j2++) bs[k2] += B[k2 * 3 + j2] * sb[j2]; }
                for (k2 = 0; k2 < 3; k2++) { t += sb[k2] * bs[k2]; tt += sb[k2] * zb[k2]; }
                if (t > 1e-300 && tt > 1e-300) {
                    for (k2 = 0; k2 < 3; k2++)
                        for (j2 = 0; j2 < 3; j2++)
                            B[k2 * 3 + j2] += -bs[k2] * bs[j2] / t + zb[k2] * zb[j2] / tt;
                }
                for (k2 = 0; k2 < 3; k2++)
                    for (j2 = k2 + 1; j2 < 3; j2++) {
                        double av = 0.5 * (B[k2 * 3 + j2] + B[j2 * 3 + k2]);
                        B[k2 * 3 + j2] = av; B[j2 * 3 + k2] = av;
                    }
            }
            for (k = 0; k < 3; k++) {
                Binv[k * 3 + k] = 1.0;
                for (j = 0; j < 3; j++) lam[k * 3 + j] = (k == j) ? 1.0 : 0.0;
            }
            /* invert the 3x3 B by Gauss-Jordan */
            {
                double a[3][6];
                int r2, c2, piv;
                for (r2 = 0; r2 < 3; r2++) {
                    for (c2 = 0; c2 < 3; c2++) a[r2][c2] = B[r2 * 3 + c2];
                    for (c2 = 0; c2 < 3; c2++) a[r2][3 + c2] = (r2 == c2) ? 1.0 : 0.0;
                }
                for (piv = 0; piv < 3; piv++) {
                    int best = piv;
                    double bv = fabs(a[piv][piv]);
                    for (r2 = piv + 1; r2 < 3; r2++) if (fabs(a[r2][piv]) > bv) { bv = fabs(a[r2][piv]); best = r2; }
                    if (best != piv) {
                        double tmp;
                        for (c2 = 0; c2 < 6; c2++) { tmp = a[piv][c2]; a[piv][c2] = a[best][c2]; a[best][c2] = tmp; }
                    }
                    if (fabs(a[piv][piv]) < 1e-300) a[piv][piv] = 1e-300;
                    {
                        double d0 = a[piv][piv];
                        for (c2 = 0; c2 < 6; c2++) a[piv][c2] /= d0;
                    }
                    for (r2 = 0; r2 < 3; r2++) {
                        double f;
                        if (r2 == piv) continue;
                        f = a[r2][piv];
                        if (f == 0.0) continue;
                        for (c2 = 0; c2 < 6; c2++) a[r2][c2] -= f * a[piv][c2];
                    }
                }
                for (r2 = 0; r2 < 3; r2++)
                    for (c2 = 0; c2 < 3; c2++) Binv[r2 * 3 + c2] = a[r2][3 + c2];
            }
            /* the barrier gradient is stored at W+27 (reusing the lam slot) */
            for (k = 0; k < 3; k++) lam[k] = grad[k];
            break;
        }
        case 4: {
            int d = K->dim[c];
            psdblk *P = &K->psd[c];
            double *Q = P->tmp1, *Qv = P->tmp2, *M = P->tmp3;
            double *ev = P->ev;
            double *Shalf, *Minvhalf, *Mhalf, *G, *T1, *T2;
            int k;
            Shalf = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            Minvhalf = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            Mhalf = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            G = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            T1 = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            T2 = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            smat(s + st, P->S, d);
            smat(z + st, P->Z, d);
            /* S = Q ev Q' */
            for (k = 0; k < d * d; k++) Qv[k] = P->S[k];
            dense_symeig(d, Qv, ev, Q);
            if (getenv("EIGDBG")) fprintf(stderr, "   S eig in [%.3e, %.3e]\n", ev[0], ev[d - 1]);
            for (k = 0; k < d; k++) if (ev[k] < 1e-13) ev[k] = 1e-13;
            {
                double *t = T1;
                for (k = 0; k < d; k++) t[k] = sqrt(ev[k]);
                msym(d, Q, t, Shalf);
                for (k = 0; k < d; k++) t[k] = 1.0 / sqrt(ev[k]);
                msym(d, Q, t, P->Sinvhalf);
                for (k = 0; k < d; k++) t[k] = 1.0 / ev[k];
                msym(d, Q, t, P->Sinv);
            }
            /* M = Shalf Z Shalf */
            mmul_sym2(d, Shalf, P->Z, M);
            for (k = 0; k < d * d; k++) Qv[k] = M[k];
            dense_symeig(d, Qv, ev, Q);
            for (k = 0; k < d; k++) if (ev[k] < 1e-13) ev[k] = 1e-13;
            {
                double *t = T1;
                for (k = 0; k < d; k++) t[k] = sqrt(ev[k]);
                msym(d, Q, t, Mhalf);
                for (k = 0; k < d; k++) t[k] = 1.0 / sqrt(ev[k]);
                msym(d, Q, t, Minvhalf);
            }
            /* G = Sinvhalf Mhalf Sinvhalf ; Ginv = Shalf Minvhalf Shalf */
            mmul_sym2(d, P->Sinvhalf, Mhalf, G);
            mmul_sym2(d, Shalf, Minvhalf, P->Ginv);
            memcpy(P->G, G, sizeof(double) * (size_t)d * (size_t)d);
            /* K = G^{1/2}, Kinv = G^{-1/2} */
            for (k = 0; k < d * d; k++) Qv[k] = G[k];
            dense_symeig(d, Qv, ev, Q);
            for (k = 0; k < d; k++) if (ev[k] < 1e-13) ev[k] = 1e-13;
            {
                double *t = T1;
                for (k = 0; k < d; k++) t[k] = sqrt(ev[k]);
                msym(d, Q, t, P->Km);
                for (k = 0; k < d; k++) t[k] = 1.0 / sqrt(ev[k]);
                msym(d, Q, t, P->Kinv);
            }
            /* D = K S K ; Dinv = Kinv Sinv Kinv */
            mmul_sym2(d, P->Km, P->S, P->D);
            mmul_sym2(d, P->Kinv, P->Sinv, P->Dinv);
            /* Z^{-1/2} for the step length */
            for (k = 0; k < d * d; k++) Qv[k] = P->Z[k];
            dense_symeig(d, Qv, ev, Q);
            for (k = 0; k < d; k++) if (ev[k] < 1e-13) ev[k] = 1e-13;
            {
                double *t = T1;
                for (k = 0; k < d; k++) t[k] = 1.0 / sqrt(ev[k]);
                msym(d, Q, t, P->Zinvhalf);
            }
            if (P->Hd) psd_dense_h(P, d);
            if (getenv("HDCHK") && P->Hd) {
                /* compare the dense H matrix with the operator on a random vector */
                int w2 = d * (d + 1) / 2, k;
                double *vv = (double *)xmalloc(sizeof(double) * (size_t)w2);
                double *o1 = (double *)xmalloc(sizeof(double) * (size_t)w2);
                double *o2 = (double *)xmalloc(sizeof(double) * (size_t)w2);
                double err = 0.0, sc = 0.0;
                for (k = 0; k < w2; k++) vv[k] = sin(0.7 * k + 1.0);
                {
                    double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
                    double *Y = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
                    smat(vv, X, d);
                    mmul_sym2(d, P->G, X, Y);
                    svec(Y, o1, d);
                    free(X); free(Y);
                }
                for (k = 0; k < w2; k++) {
                    double acc = 0.0;
                    int q2;
                    for (q2 = 0; q2 < w2; q2++) acc += P->Hd[(size_t)k * w2 + q2] * vv[q2];
                    o2[k] = acc;
                }
                for (k = 0; k < w2; k++) { double t = fabs(o1[k] - o2[k]); if (t > err) err = t; if (fabs(o1[k]) > sc) sc = fabs(o1[k]); }
                fprintf(stderr, "  dense H check: err=%.3e scale=%.3e\n", err, sc);
                free(vv); free(o1); free(o2);
            }
            if (getenv("PSDCHK")) {
                double *T1b = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
                double *T2b = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
                double e1 = 0.0, e2 = 0.0;
                int k;
                mmul_sym2(d, P->Km, P->S, T1b);          /* W s = K S K */
                mmul_sym2(d, P->Kinv, P->Z, T2b);        /* W^-1 z = Kinv Z Kinv */
                for (k = 0; k < d * d; k++) {
                    double t = fabs(T1b[k] - T2b[k]);
                    if (t > e1) e1 = t;
                    t = fabs(T1b[k]); if (t > e2) e2 = t;
                }
                fprintf(stderr, "  psd scaling: |Ws - Winv z| = %.3e (scale %.3e)\n", e1, e2);
                /* also check G S G = Z */
                mmul_sym2(d, P->G, P->S, T1b);
                e1 = 0.0;
                for (k = 0; k < d * d; k++) { double t = fabs(T1b[k] - P->Z[k]); if (t > e1) e1 = t; }
                fprintf(stderr, "  psd: |G S G - Z| = %.3e\n", e1);
                free(T1b); free(T2b);
            }
            free(Shalf); free(Minvhalf); free(Mhalf); free(G); free(T1); free(T2);
            break;
        }
        default: break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* H operator  (= W^2, the scaling that multiplies A in the normal      */
/* equations).  Hinv = H^{-1} = W^{-2} is used by the KKT form.         */
/* ------------------------------------------------------------------ */
void cone_h_apply(conedata *K, const double *s, const double *z, const double *v, double *out)
{
    int c, i;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        switch (K->type[c]) {
        case 0:
            for (i = 0; i < w; i++) out[st + i] = 1e14 * v[st + i];
            break;
        case 1:
            for (i = 0; i < w; i++) out[st + i] = v[st + i] * (z[st + i] / s[st + i]);
            break;
        case 2: {
            int d = K->dim[c];
            const double *ab = K->work + K->off[c];
            double r4 = ab[0] * ab[0], cc = ab[1], shh = ab[2];
            double nt = 0.0;
            for (i = 1; i < d; i++) nt += ab[4 + i] * v[st + i];
            out[st] = r4 * (cc * v[st] + shh * nt);
            for (i = 1; i < d; i++)
                out[st + i] = r4 * (shh * ab[4 + i] * v[st] + v[st + i] + (cc - 1.0) * nt * ab[4 + i]);
            break;
        }
        case 3: {
            const double *B = K->work + K->off[c] + 9;
            int k, j;
            for (k = 0; k < 3; k++) {
                double acc = 0.0;
                for (j = 0; j < 3; j++) acc += B[k * 3 + j] * v[st + j];
                out[st + k] = acc;
            }
            break;
        }
        case 4: {
            int d = K->dim[c];
            psdblk *P = &K->psd[c];
            double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Y = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            smat(v + st, X, d);
            mmul_sym2(d, P->G, X, Y);
            svec(Y, out + st, d);
            free(X); free(Y);
            break;
        }
        }
    }
}

/* dense matrix of the PSD Hinv operator, valid for moderate d */
static void psd_dense_h(psdblk *P, int d)
{
    int w = d * (d + 1) / 2;
    int p, q, cc, rr, t;
    const double *G = P->G;
    double *H = P->Hd;
    int *pi = (int *)xmalloc(sizeof(int) * (size_t)w);
    int *pj = (int *)xmalloc(sizeof(int) * (size_t)w);
    t = 0;
    for (cc = 0; cc < d; cc++)
        for (rr = 0; rr <= cc; rr++) { pi[t] = rr; pj[t] = cc; t++; }
    for (q = 0; q < w; q++) {
        int k = pi[q], l = pj[q];
        double *Hq = H + q;
        for (p = 0; p < w; p++) {
            int i = pi[p], j = pj[p];
            double v;
            if (k == l) {
                double c_ij = G[i * d + k] * G[k * d + j];
                v = (i == j) ? c_ij : (c_ij + G[j * d + k] * G[k * d + i]) / SQRT2;
            } else {
                double c_ij = (G[i * d + k] * G[l * d + j] + G[i * d + l] * G[k * d + j]) / SQRT2;
                double c_ji = (G[j * d + k] * G[l * d + i] + G[j * d + l] * G[k * d + i]) / SQRT2;
                v = (i == j) ? c_ij : (c_ij + c_ji) / SQRT2;
            }
            Hq[(size_t)p * w] = v;
        }
    }
    free(pi); free(pj);
}

/* Hinv = W^{-2} applied to a full vector */
void cone_hinv_apply_op(conedata *K, const double *s, const double *z, const double *v, double *out)
{
    int c, i;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        switch (K->type[c]) {
        case 0:
            for (i = 0; i < w; i++) out[st + i] = 1e-14 * v[st + i];
            break;
        case 1:
            for (i = 0; i < w; i++) out[st + i] = v[st + i] * (s[st + i] / z[st + i]);
            break;
        case 2: {
            const double *ab = K->work + K->off[c];
            double ir4 = 1.0 / (ab[0] * ab[0]), cc = ab[1], shh = ab[2];
            double nt = 0.0;
            for (i = 1; i < w; i++) nt += ab[4 + i] * v[st + i];
            out[st] = ir4 * (cc * v[st] - shh * nt);
            for (i = 1; i < w; i++)
                out[st + i] = ir4 * (-shh * ab[4 + i] * v[st] + v[st + i] + (cc - 1.0) * nt * ab[4 + i]);
            break;
        }
        case 3: {
            const double *Binv = K->work + K->off[c] + 18;
            int k, j;
            for (k = 0; k < 3; k++) {
                double acc = 0.0;
                for (j = 0; j < 3; j++) acc += Binv[k * 3 + j] * v[st + j];
                out[st + k] = acc;
            }
            break;
        }
        case 4: {
            int d = K->dim[c];
            psdblk *P = &K->psd[c];
            double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Y = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            smat(v + st, X, d);
            mmul_sym2(d, P->Ginv, X, Y);
            svec(Y, out + st, d);
            free(X); free(Y);
            break;
        }
        }
    }
}

/* dense matrix of the Hinv (= W^-2) operator of a cone block, row-major w x w */
void cone_hinv_dense(conedata *K, int c, const double *s, const double *z, double *H)
{
    int st = K->start[c], w = K->start[c + 1] - st, i, j;
    switch (K->type[c]) {
    case 0:
        for (i = 0; i < w; i++) for (j = 0; j < w; j++) H[i * w + j] = (i == j) ? 1e-14 : 0.0;
        break;
    case 1:
        for (i = 0; i < w; i++) for (j = 0; j < w; j++) H[i * w + j] = (i == j) ? s[st + i] / z[st + i] : 0.0;
        break;
    case 2: {
        const double *ab = K->work + K->off[c];
        double ir4 = 1.0 / (ab[0] * ab[0]), cc = ab[1], shh = ab[2];
        for (i = 0; i < w; i++) {
            for (j = 0; j < w; j++) {
                double v;
                if (i == 0 && j == 0) v = cc;
                else if (i == 0) v = -shh * ab[4 + j];
                else if (j == 0) v = -shh * ab[4 + i];
                else v = ((i == j) ? 1.0 : 0.0) + (cc - 1.0) * ab[4 + i] * ab[4 + j];
                H[i * w + j] = ir4 * v;
            }
        }
        break;
    }
    case 3: {
        const double *Binv = K->work + K->off[c] + 18;
        for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) H[i * 3 + j] = Binv[i * 3 + j];
        break;
    }
    case 4: {
        int d = K->dim[c];
        psdblk *P = &K->psd[c];
        double *G = P->Ginv;
        int *pi = (int *)xmalloc(sizeof(int) * (size_t)w);
        int *pj = (int *)xmalloc(sizeof(int) * (size_t)w);
        int cc, rr, t = 0;
        for (cc = 0; cc < d; cc++) for (rr = 0; rr <= cc; rr++) { pi[t] = rr; pj[t] = cc; t++; }
        for (j = 0; j < w; j++) {
            int k = pi[j], l = pj[j];
            for (i = 0; i < w; i++) {
                int ii = pi[i], jj = pj[i];
                double v;
                if (k == l) {
                    double c_ij = G[ii * d + k] * G[k * d + jj];
                    v = (ii == jj) ? c_ij : (c_ij + G[jj * d + k] * G[k * d + ii]) / SQRT2;
                } else {
                    double c_ij = (G[ii * d + k] * G[l * d + jj] + G[ii * d + l] * G[k * d + jj]) / SQRT2;
                    double c_ji = (G[jj * d + k] * G[l * d + ii] + G[jj * d + l] * G[k * d + ii]) / SQRT2;
                    v = (ii == jj) ? c_ij : (c_ij + c_ji) / SQRT2;
                }
                H[i * w + j] = v;
            }
        }
        free(pi); free(pj);
        break;
    }
    }
}

/* apply the H operator of a single cone block */
void cone_h_block(conedata *K, int c, const double *s, const double *z,
                  const double *v, double *out)
{
    int st = K->start[c], w = K->start[c + 1] - st, i;
    switch (K->type[c]) {
    case 0:
        for (i = 0; i < w; i++) out[st + i] = 1e14 * v[st + i];
        break;
    case 1:
        for (i = 0; i < w; i++) out[st + i] = v[st + i] * (z[st + i] / s[st + i]);
        break;
    case 2: {
        int d = K->dim[c];
        const double *ab = K->work + K->off[c];
        double r4 = ab[0] * ab[0], cc = ab[1], shh = ab[2];
        double nt = 0.0;
        for (i = 1; i < d; i++) nt += ab[4 + i] * v[st + i];
        out[st] = r4 * (cc * v[st] + shh * nt);
        for (i = 1; i < d; i++)
            out[st + i] = r4 * (shh * ab[4 + i] * v[st] + v[st + i] + (cc - 1.0) * nt * ab[4 + i]);
        break;
    }
    case 3: {
        const double *B = K->work + K->off[c] + 9;
        int k, j;
        for (k = 0; k < 3; k++) {
            double acc = 0.0;
            for (j = 0; j < 3; j++) acc += B[k * 3 + j] * v[st + j];
            out[st + k] = acc;
        }
        break;
    }
    case 4: {
        int d = K->dim[c];
        psdblk *P = &K->psd[c];
        if (P->Hd) {
            int p, q, nnz = 0;
            const double *H = P->Hd;
            int *nz = (int *)xmalloc(sizeof(int) * (size_t)w);
            double *nv = (double *)xmalloc(sizeof(double) * (size_t)w);
            for (q = 0; q < w; q++) if (v[st + q] != 0.0) { nz[nnz] = q; nv[nnz] = v[st + q]; nnz++; }
            for (p = 0; p < w; p++) {
                const double *Hp = H + (size_t)p * w;
                double acc = 0.0;
                for (q = 0; q < nnz; q++) acc += Hp[nz[q]] * nv[q];
                out[st + p] = acc;
            }
            free(nz); free(nv);
        } else {
            double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Y = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            smat(v + st, X, d);
            mmul_sym2(d, P->G, X, Y);
            svec(Y, out + st, d);
            free(X); free(Y);
        }
        break;
    }
    }
}

/* ------------------------------------------------------------------ */
/* complementarity right hand side:  nrc = W ( lambda^-1 o rho )        */
/* ------------------------------------------------------------------ */
void cone_nrc(conedata *K, const double *s, const double *z, double sigma_mu,
              const double *ds, const double *dz, double *out)
{
    int c, i;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        switch (K->type[c]) {
        case 0:
            for (i = 0; i < w; i++) out[st + i] = 0.0;
            break;
        case 1:
            for (i = 0; i < w; i++) {
                double si = s[st + i];
                out[st + i] = (sigma_mu - ds[st + i] * dz[st + i]) / si - z[st + i];
            }
            break;
        case 2: {
            int d = K->dim[c];
            const double *ab = K->work + K->off[c];
            double rho2 = ab[0], ch = ab[3], sh2 = ab[4];
            double *lam = (double *)xmalloc(sizeof(double) * (size_t)d);
            double *rho = (double *)xmalloc(sizeof(double) * (size_t)d);
            double *vs = (double *)xmalloc(sizeof(double) * (size_t)d);
            double *vz = (double *)xmalloc(sizeof(double) * (size_t)d);
            double *vv = (double *)xmalloc(sizeof(double) * (size_t)d);
            double nt, detl, l0;
            /* lambda = W s = rho2 * Lambda(theta) s */
            nt = 0.0;
            for (i = 1; i < d; i++) nt += ab[4 + i] * s[st + i];
            lam[0] = rho2 * (ch * s[st] + sh2 * nt);
            for (i = 1; i < d; i++)
                lam[i] = rho2 * (sh2 * ab[4 + i] * s[st] + s[st + i] + (ch - 1.0) * nt * ab[4 + i]);
            /* ds_hat = W ds ; dz_hat = W^{-1} dz */
            nt = 0.0;
            for (i = 1; i < d; i++) nt += ab[4 + i] * ds[st + i];
            vs[0] = rho2 * (ch * ds[st] + sh2 * nt);
            for (i = 1; i < d; i++)
                vs[i] = rho2 * (sh2 * ab[4 + i] * ds[st] + ds[st + i] + (ch - 1.0) * nt * ab[4 + i]);
            nt = 0.0;
            for (i = 1; i < d; i++) nt += ab[4 + i] * dz[st + i];
            vz[0] = (ch * dz[st] - sh2 * nt) / rho2;
            for (i = 1; i < d; i++)
                vz[i] = (-sh2 * ab[4 + i] * dz[st] + dz[st + i] + (ch - 1.0) * nt * ab[4 + i]) / rho2;
            /* rho = sigma*mu*e - lambda o lambda - vs o vz */
            {
                double l1sq = 0.0, v1v1 = 0.0;
                for (i = 1; i < d; i++) { l1sq += lam[i] * lam[i]; v1v1 += vs[i] * vz[i]; }
                rho[0] = sigma_mu - (lam[0] * lam[0] + l1sq) - (vs[0] * vz[0] + v1v1);
                for (i = 1; i < d; i++)
                    rho[i] = -(2.0 * lam[0] * lam[i]) - (vs[0] * vz[i] + vz[0] * vs[i]);
            }
            /* vv = lambda^{-1} o rho */
            {
                double l1sq = 0.0, r1l1 = 0.0;
                for (i = 1; i < d; i++) { l1sq += lam[i] * lam[i]; r1l1 += rho[i] * lam[i]; }
                detl = lam[0] * lam[0] - l1sq;
                if (detl <= 1e-300) detl = 1e-300;
                l0 = lam[0];
                vv[0] = (rho[0] * l0 - r1l1) / detl;
                for (i = 1; i < d; i++)
                    vv[i] = (l0 * rho[i] - rho[0] * lam[i]) / detl;
            }
            /* out = W vv */
            nt = 0.0;
            for (i = 1; i < d; i++) nt += ab[4 + i] * vv[i];
            out[st] = rho2 * (ch * vv[0] + sh2 * nt);
            for (i = 1; i < d; i++)
                out[st + i] = rho2 * (sh2 * ab[4 + i] * vv[0] + vv[i] + (ch - 1.0) * nt * ab[4 + i]);
            free(lam); free(rho); free(vs); free(vz); free(vv);
            break;
        }
        case 3: {
            const double *grad = K->work + K->off[c] + 27;
            int k;
            for (k = 0; k < 3; k++) out[st + k] = -z[st + k] - sigma_mu * grad[k];
            break;
        }
        case 4: {
            int d = K->dim[c];
            psdblk *P = &K->psd[c];
            double *dS = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *dZ = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Sh = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Zh = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *T = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *U = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *R = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            int k, j;
            smat(ds + st, dS, d);
            smat(dz + st, dZ, d);
            mmul_sym2(d, P->Km, dS, Sh);
            mmul_sym2(d, P->Kinv, dZ, Zh);
            /* T = (Sh Zh + Zh Sh)/2 */
            mmul(d, Sh, Zh, U);
            for (k = 0; k < d * d; k++) T[k] = U[k];
            mmul(d, Zh, Sh, U);
            for (k = 0; k < d * d; k++) T[k] = 0.5 * (T[k] + U[k]);
            /* U = (Dinv T + T Dinv)/2 */
            mmul(d, P->Dinv, T, R);
            for (k = 0; k < d * d; k++) U[k] = R[k];
            mmul(d, T, P->Dinv, R);
            for (k = 0; k < d * d; k++) U[k] = 0.5 * (U[k] + R[k]);
            /* R = K U K */
            mmul_sym2(d, P->Km, U, R);
            /* out = sigma*mu*Sinv - Z - R */
            for (k = 0; k < d * d; k++) T[k] = sigma_mu * P->Sinv[k] - P->Z[k] - R[k];
            svec(T, out + st, d);
            (void)j;
            free(dS); free(dZ); free(Sh); free(Zh); free(T); free(U); free(R);
            break;
        }
        }
    }
}

/* ------------------------------------------------------------------ */
/* maximum step to the boundary                                        */
/* ------------------------------------------------------------------ */
static double soc_step(double s0, const double *s1, const double *u0, const double *u1, int d)
{
    double A = 0.0, B = 0.0, C = 0.0;
    int i;
    double u1sq = 0.0, s1sq = 0.0, su = 0.0;
    for (i = 0; i < d; i++) {
        u1sq += u1[i] * u1[i];
        s1sq += s1[i] * s1[i];
        su += s1[i] * u1[i];
    }
    A = u0[0] * u0[0] - u1sq;
    B = 2.0 * (s0 * u0[0] - su);
    C = s0 * s0 - s1sq;
    if (C <= 0.0) C = 0.0;
    if (A < 0.0) {
        double disc = B * B - 4.0 * A * C;
        if (disc < 0.0) disc = 0.0;
        return (-B - sqrt(disc)) / (2.0 * A);
    } else if (A == 0.0) {
        if (B < 0.0) return -C / B;
        return 1e300;
    } else {
        double disc = B * B - 4.0 * A * C;
        if (disc < 0.0) return 1e300;
        if (B >= 0.0) return 1e300;
        return (-B - sqrt(disc)) / (2.0 * A);
    }
}

double cone_maxstep(conedata *K, const double *v, const double *dv, int dual)
{
    int c, i;
    double alpha = 1e300;
    int blk = -1;
    if (getenv("CONICDBG")) fprintf(stderr, "maxstep dual=%d\n", dual);
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        switch (K->type[c]) {
        case 0: break;
        case 1:
            for (i = 0; i < w; i++) {
                if (dv[st + i] < 0.0) {
                    double a = -v[st + i] / dv[st + i];
                    if (getenv("CONICDBG")) fprintf(stderr, "  nonneg i=%d v=%g dv=%g a=%g\n", i, v[st+i], dv[st+i], a);
                    if (a < alpha) alpha = a;
                }
            }
            break;
        case 2: {
            double a = soc_step(v[st], v + st + 1, dv + st, dv + st + 1, w - 1);
            if (getenv("SOCSTEP") && a < 0.5)
                fprintf(stderr, "     soc cone %d: a=%g v=(%g,%g,..) dv=(%g,%g,..) dual=%d\n",
                        c, a, v[st], v[st + 1], dv[st], dv[st + 1], dual);
            if (a < alpha) alpha = a;
            break;
        }
        case 3: {
            double lo = 0.0, hi = 1.0, a;
            double g0 = dual ? exp_slack_dual(v[st], v[st + 1], v[st + 2])
                             : exp_slack(v[st], v[st + 1], v[st + 2]);
            double need = (g0 > 0.0) ? 0.05 * g0 : 0.0;
            int ok;
            {
                double g1 = dual ? exp_slack_dual(v[st] + dv[st], v[st + 1] + dv[st + 1], v[st + 2] + dv[st + 2])
                                 : exp_slack(v[st] + dv[st], v[st + 1] + dv[st + 1], v[st + 2] + dv[st + 2]);
                ok = (g1 >= need);
            }
            if (ok) { a = 1.0; }
            else {
                int it;
                for (it = 0; it < 60; it++) {
                    double mid = 0.5 * (lo + hi);
                    double gm = dual ? exp_slack_dual(v[st] + mid * dv[st], v[st + 1] + mid * dv[st + 1],
                                                      v[st + 2] + mid * dv[st + 2])
                                     : exp_slack(v[st] + mid * dv[st], v[st + 1] + mid * dv[st + 1],
                                                 v[st + 2] + mid * dv[st + 2]);
                    if (gm >= need) lo = mid; else hi = mid;
                }
                a = lo;
            }
            if (getenv("EXPSTEP")) fprintf(stderr, "     exp cone %d: a=%g v=(%g,%g,%g) dv=(%g,%g,%g)\n",
                    c, a, v[st], v[st+1], v[st+2], dv[st], dv[st+1], dv[st+2]);
            if (a < alpha) alpha = a;
            break;
        }
        case 4: {
            int d = K->dim[c];
            psdblk *P = &K->psd[c];
            double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *E = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *V = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *ev = (double *)xmalloc(sizeof(double) * (size_t)d);
            double lmin;
            smat(dv + st, X, d);
            mmul_sym2(d, dual ? P->Zinvhalf : P->Sinvhalf, X, E);
            dense_symeig(d, E, ev, V);
            lmin = ev[0];
            free(X); free(E); free(V); free(ev);
            if (lmin < 0.0) {
                double a = -1.0 / lmin;
                if (a < alpha) alpha = a;
            }
            break;
        }
        }
    }
    return alpha;
}

/* ------------------------------------------------------------------ */
/* cone violation, mirroring the independent checker                    */
/* ------------------------------------------------------------------ */
static double exp_violation(double x, double y, double z)
{
    double boundary = fabs(y);
    if (x > 0.0 && x > boundary) boundary = x;
    if (-z > boundary) boundary = -z;
    if (y > 0.0 && z > 0.0) {
        double interior = x - y * (log(z) - log(y));
        if (interior < 0.0) interior = 0.0;
        return interior < boundary ? interior : boundary;
    }
    return boundary;
}

double cone_violation(conedata *K, const double *v, int dual, double scale)
{
    int c, i;
    double worst = 0.0;
    for (c = 0; c < K->ncones; c++) {
        int st = K->start[c], w = K->start[c + 1] - st;
        double nrm = 0.0, viol = 0.0, sc;
        for (i = 0; i < w; i++) {
            double a = fabs(v[st + i]);
            if (a > nrm) nrm = a;
        }
        sc = (nrm > 1.0 ? nrm : 1.0) * scale;
        switch (K->type[c]) {
        case 0:
            if (dual) viol = 0.0;
            else { for (i = 0; i < w; i++) { double a = fabs(v[st + i]) / sc; if (a > viol) viol = a; } }
            break;
        case 1: {
            double mn = 0.0;
            for (i = 0; i < w; i++) { double a = v[st + i] / sc; if (a < mn) mn = a; }
            viol = -mn;
            break;
        }
        case 2: {
            double n2 = 0.0;
            for (i = 1; i < w; i++) { double a = v[st + i] / sc; n2 += a * a; }
            n2 = sqrt(n2);
            viol = n2 - v[st] / sc;
            if (viol < 0.0) viol = 0.0;
            break;
        }
        case 3: {
            double u0 = v[st] / sc, u1 = v[st + 1] / sc, u2 = v[st + 2] / sc;
            if (dual) viol = exp_violation(-u1, -u0, 2.718281828459045 * u2);
            else viol = exp_violation(u0, u1, u2);
            break;
        }
        case 4: {
            int d = K->dim[c];
            double *X = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *Y = (double *)xmalloc(sizeof(double) * (size_t)d * (size_t)d);
            double *ev = (double *)xmalloc(sizeof(double) * (size_t)d);
            int k;
            smat(v + st, X, d);
            for (k = 0; k < d * d; k++) Y[k] = X[k] / sc;
            dense_symeig(d, Y, ev, X);
            viol = -ev[0];
            if (viol < 0.0) viol = 0.0;
            free(X); free(Y); free(ev);
            break;
        }
        }
        if (viol > worst) worst = viol;
    }
    return worst;
}
