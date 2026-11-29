/* Gravitational acceleration of a galaxy snapshot (G = 1, softening eps).
 *
 *   a_i = sum_{j != i} m_j (x_j - x_i) / (|x_j - x_i|^2 + eps^2)^{3/2}
 *
 * Barnes-Hut style tree code with Cartesian multipole moments of order P.
 * The far field uses the *softened* Plummer kernel exactly:
 *
 *   Phi_C(s) = sum_{|a|<=P} (-1)^|a| A_a d^a g(s),  A_a = (1/a!) sum_j m_j u_j^a
 *   g(s) = (|s|^2+eps^2)^{-1/2},  d^a g(s) = Q_{|a|}^a(s) rho^{-(|a|+1/2)}
 *   rho = |s|^2+eps^2
 *
 * The polynomials Q obey  Q_0 = 1 and
 *   Q_{n+1}^{a+e_i} = rho d_i Q_n^a - (2n+1) u_i Q_n^a
 * which is generated symbolically once at start-up into a sparse table.
 * Moments translate between levels with the multinomial rule
 *   A_a(parent) = sum_{b<=a} delta^{a-b} A_b(child) / (a-b)! .
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>

#define EPS 0.01
#define EPS2 (EPS * EPS)

#define MAXP 6
#define MAXMI 84            /* C(MAXP+3,3) */
#define MAXT 96             /* max terms of a Q polynomial */

/* ------------------------------------------------------------------ */
/* multi-index tables                                                 */
/* ------------------------------------------------------------------ */
typedef struct { int a, b, c; } MI;

static int P;                       /* multipole order in use           */
static int nmi;                     /* # multi-indices with |a| <= P    */
static MI milist[MAXMI];
static int midx[MAXP + 1][MAXP + 1][MAXP + 1];
static int mip[MAXMI];              /* parent multi-index (degree-1)    */
static int mic[MAXMI];              /* component of the parent link     */
static int miorder[MAXMI];          /* indices sorted by degree         */
static double invfact[MAXP + 4];

typedef struct { int n; int mb[MAXT][3]; double cc[MAXT]; } QP;
static QP qtab[MAXMI];
/* compact CSR copy: the terms of multi-index f are qterm[qstart[f]..qstart[f+1]) */
#define MAXQTERM 2048
static int qstart[MAXMI + 1];
static int qterm_m[MAXQTERM];
static double qterm_c[MAXQTERM];

static int tcount[MAXMI];
static int tbeta[MAXMI][MAXMI];
static double tcoef[MAXMI][MAXMI];

static int qidx[MAXMI][3];          /* Q index for a+e_i                */
static int nmiU;                     /* # multi-indices with degree <= P   */
static int cidx[MAXMI];              /* full -> compact index              */

/* ------------------------------------------------------------------ */
/* symbolic polynomial helpers (start-up only)                        */
/* ------------------------------------------------------------------ */
typedef struct { int n; int b[MAXT][3]; double c[MAXT]; } Poly;

static void poly_add(Poly *p, int a, int b, int c, double v)
{
    for (int i = 0; i < p->n; i++)
        if (p->b[i][0] == a && p->b[i][1] == b && p->b[i][2] == c) { p->c[i] += v; return; }
    if (p->n >= MAXT) { fprintf(stderr, "poly overflow\n"); exit(1); }
    p->b[p->n][0] = a; p->b[p->n][1] = b; p->b[p->n][2] = c; p->c[p->n] = v; p->n++;
}
static void poly_deriv(const Poly *in, int i, Poly *out)
{
    out->n = 0;
    for (int k = 0; k < in->n; k++) {
        int a = in->b[k][0], b = in->b[k][1], c = in->b[k][2];
        int m = (i == 0) ? a : (i == 1 ? b : c);
        if (m <= 0) continue;
        if (i == 0) a--; else if (i == 1) b--; else c--;
        poly_add(out, a, b, c, in->c[k] * m);
    }
}
static void poly_mul_rho(const Poly *in, Poly *out)
{
    out->n = 0;
    for (int k = 0; k < in->n; k++) {
        int a = in->b[k][0], b = in->b[k][1], c = in->b[k][2];
        double v = in->c[k];
        poly_add(out, a, b, c, v * EPS2);
        poly_add(out, a + 2, b, c, v);
        poly_add(out, a, b + 2, c, v);
        poly_add(out, a, b, c + 2, v);
    }
}
static void poly_mul_xi(const Poly *in, int i, double s, Poly *out)
{
    out->n = 0;
    for (int k = 0; k < in->n; k++) {
        int a = in->b[k][0], b = in->b[k][1], c = in->b[k][2];
        if (i == 0) a++; else if (i == 1) b++; else c++;
        poly_add(out, a, b, c, in->c[k] * s);
    }
}
static void poly_addto(Poly *dst, const Poly *src)
{
    for (int k = 0; k < src->n; k++)
        poly_add(dst, src->b[k][0], src->b[k][1], src->b[k][2], src->c[k]);
}

/* ------------------------------------------------------------------ */
static void build_tables(int order)
{
    P = order;
    memset(midx, -1, sizeof(midx));
    nmi = 0;
    for (int a = 0; a <= P; a++)
        for (int b = 0; a + b <= P; b++)
            for (int c = 0; a + b + c <= P; c++) {
                midx[a][b][c] = nmi;
                milist[nmi].a = a; milist[nmi].b = b; milist[nmi].c = c;
                nmi++;
            }
    invfact[0] = 1.0;
    for (int i = 1; i <= MAXP + 3; i++) invfact[i] = invfact[i - 1] / i;

    int n = 0;
    for (int d = 0; d <= P; d++)
        for (int m = 0; m < nmi; m++) {
            int a = milist[m].a, b = milist[m].b, c = milist[m].c;
            if (a + b + c != d) continue;
            miorder[n++] = m;
            if (d == 0) { mip[m] = -1; mic[m] = 0; continue; }
            if (a > 0)      { mip[m] = midx[a - 1][b][c]; mic[m] = 0; }
            else if (b > 0) { mip[m] = midx[a][b - 1][c]; mic[m] = 1; }
            else            { mip[m] = midx[a][b][c - 1]; mic[m] = 2; }
        }

    nmiU = 0;
    for (int m = 0; m < nmi; m++) cidx[m] = -1;
    for (int oi = 0; oi < nmi; oi++) {
        int m = miorder[oi];
        int d = milist[m].a + milist[m].b + milist[m].c;
        if (d > order) break;
        cidx[m] = nmiU++;
    }
    for (int m = 0; m < nmi; m++) {
        int a = milist[m].a, b = milist[m].b, c = milist[m].c;
        tcount[m] = 0;
        for (int x = 0; x <= a; x++)
            for (int y = 0; y <= b; y++)
                for (int z = 0; z <= c; z++) {
                    tbeta[m][tcount[m]] = midx[a - x][b - y][c - z];
                    tcoef[m][tcount[m]] = invfact[x] * invfact[y] * invfact[z];
                    tcount[m]++;
                }
    }

    static Poly cur[MAXMI], nxt[MAXMI];
    for (int m = 0; m < nmi; m++) { cur[m].n = 0; nxt[m].n = 0; qtab[m].n = 0; }
    cur[midx[0][0][0]].n = 1;
    cur[midx[0][0][0]].c[0] = 1.0;
    qtab[midx[0][0][0]].n = 1;
    qtab[midx[0][0][0]].cc[0] = 1.0;

    for (int lv = 0; lv < P; lv++) {
        for (int m = 0; m < nmi; m++) nxt[m].n = 0;
        for (int oi = 0; oi < nmi; oi++) {
            int m = miorder[oi];
            int a = milist[m].a, b = milist[m].b, c = milist[m].c;
            if (a + b + c != lv) continue;
            for (int i = 0; i < 3; i++) {
                Poly d, p1, p2, s;
                poly_deriv(&cur[m], i, &d);
                poly_mul_rho(&d, &p1);
                poly_mul_xi(&cur[m], i, -(2.0 * lv + 1.0), &p2);
                s.n = 0;
                poly_addto(&s, &p1);
                poly_addto(&s, &p2);
                int na = a + (i == 0), nb = b + (i == 1), nc = c + (i == 2);
                nxt[midx[na][nb][nc]] = s;
            }
        }
        for (int m = 0; m < nmi; m++) cur[m] = nxt[m];
        /* store this level's polynomials (order lv+1) */
        for (int oi = 0; oi < nmi; oi++) {
            int m = miorder[oi];
            if (milist[m].a + milist[m].b + milist[m].c != lv + 1) continue;
            qtab[m].n = cur[m].n;
            for (int k = 0; k < cur[m].n; k++) {
                qtab[m].mb[k][0] = cur[m].b[k][0];
                qtab[m].mb[k][1] = cur[m].b[k][1];
                qtab[m].mb[k][2] = cur[m].b[k][2];
                qtab[m].cc[k] = cur[m].c[k];
            }
        }
    }
    {
        int nt = 0;
        for (int m = 0; m < nmi; m++) {
            qstart[m] = nt;
            for (int k = 0; k < qtab[m].n; k++) {
                if (nt >= MAXQTERM) { fprintf(stderr, "qterm overflow\n"); exit(1); }
                qterm_m[nt] = midx[qtab[m].mb[k][0]][qtab[m].mb[k][1]][qtab[m].mb[k][2]];
                qterm_c[nt] = qtab[m].cc[k];
                nt++;
            }
        }
        qstart[nmi] = nt;
    }
    for (int m = 0; m < nmi; m++) {
        int a = milist[m].a, b = milist[m].b, c = milist[m].c;
        if (a + b + c > P - 1) { qidx[m][0] = qidx[m][1] = qidx[m][2] = -1; continue; }
        qidx[m][0] = midx[a + 1][b][c];
        qidx[m][1] = midx[a][b + 1][c];
        qidx[m][2] = midx[a][b][c + 1];
    }
}

/* ------------------------------------------------------------------ */
/* tree                                                               */
/* ------------------------------------------------------------------ */
typedef struct {
    double cx, cy, cz;
    double rad;
    double mass;
    int lch, rch;
    int start, cnt;
    int depth;
} Node;

static Node *nodes;
static int nnodes;
static double *px, *py, *pz, *pmass;
static int *idxs;
static int *orig;
static long lvdbg[40];
static int LEAFMAX = 24;

static double coord_of(int i, int ax)
{
    return ax == 0 ? px[i] : (ax == 1 ? py[i] : pz[i]);
}
static void swap_idx(int i, int j) { int t = idxs[i]; idxs[i] = idxs[j]; idxs[j] = t; }

static void nth_elem(int lo, int hi, int k, int ax)
{
    while (hi - lo > 1) {
        double pivot = coord_of(idxs[(lo + hi) / 2], ax);
        int i = lo, j = hi - 1;
        while (i <= j) {
            while (coord_of(idxs[i], ax) < pivot) i++;
            while (coord_of(idxs[j], ax) > pivot) j--;
            if (i <= j) { swap_idx(i, j); i++; j--; }
        }
        if (k <= j) hi = j + 1;
        else if (k >= i) lo = i;
        else return;
    }
}

static double SPREADK = 3.0;
static double RMAX = 1e30;    /* maximum spatial extent of a leaf cell */
static double RMAXF = 4.0;   /* multiple of the median leaf extent allowed */
static double MEDRAD = 1e30;  /* median leaf extent */

static int build_tree(int start, int end, const double lo[3], const double hi[3], double expected)
{
    int me = nnodes++;
    Node *nd = &nodes[me];
    double dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    nd->cx = 0.5 * (lo[0] + hi[0]);
    nd->cy = 0.5 * (lo[1] + hi[1]);
    nd->cz = 0.5 * (lo[2] + hi[2]);
    nd->rad = 0.5 * sqrt(dx * dx + dy * dy + dz * dz);
    nd->start = start; nd->cnt = end - start;
    nd->depth = 0;
    /* choose the split axis by the actual spread of the particles in the cell */
    int ax = 0; double best = -1.0;
    double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
    for (int i = start; i < end; i++) {
        int j = idxs[i];
        double c[3] = { px[j], py[j], pz[j] };
        for (int k = 0; k < 3; k++) {
            if (c[k] < mn[k]) mn[k] = c[k];
            if (c[k] > mx[k]) mx[k] = c[k];
        }
    }
    /* leaf test: few particles and not far more spread out than expected */
    if (end - start <= LEAFMAX) {
        double sr = 0.0;
        for (int k = 0; k < 3; k++) { double d = mx[k] - mn[k]; sr += d * d; }
        sr = sqrt(sr);
        if (sr <= RMAX) { nd->lch = nd->rch = -1; return me; }
    }
    for (int k = 0; k < 3; k++) {
        double sp = mx[k] - mn[k];
        if (sp > best) { best = sp; ax = k; }
    }
    int mid = start + (end - start) / 2;
    nth_elem(start, end, mid, ax);
    double split = coord_of(idxs[mid], ax);
    double lo2[3], hi2[3];
    memcpy(lo2, lo, sizeof(lo2)); memcpy(hi2, hi, sizeof(hi2));
    hi2[ax] = split;
    double childexp = 0.5 * (mx[ax] - mn[ax]);
    {   /* expected spread of a child cell */
        double e2 = 0.0;
        for (int k = 0; k < 3; k++) { double d = mx[k] - mn[k]; e2 += d * d; }
        childexp = 0.5 * sqrt(e2);
    }
    nd->lch = build_tree(start, mid, lo, hi2, childexp);
    nodes[nd->lch].depth = nodes[me].depth + 1;
    lo2[ax] = split;
    nd->rch = build_tree(mid, end, lo2, hi, childexp);
    nodes[nd->rch].depth = nodes[me].depth + 1;
    return me;
}

/* ------------------------------------------------------------------ */
/* node geometry: mass centroid and tight bounding radius             */
/* ------------------------------------------------------------------ */
static void compute_geometry(int me)
{
    Node *nd = &nodes[me];
    if (nd->lch < 0) {
        double m = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
        for (int j = 0; j < nd->cnt; j++) {
            int p = nd->start + j;
            double w = pmass[p];
            m += w; sx += w * px[p]; sy += w * py[p]; sz += w * pz[p];
        }
        if (m <= 0.0) m = 1.0;
        nd->mass = m;
        nd->cx = sx / m; nd->cy = sy / m; nd->cz = sz / m;
        double r2 = 0.0;
        for (int j = 0; j < nd->cnt; j++) {
            int p = nd->start + j;
            double dx = px[p] - nd->cx, dy = py[p] - nd->cy, dz = pz[p] - nd->cz;
            double d = dx * dx + dy * dy + dz * dz;
            if (d > r2) r2 = d;
        }
        nd->rad = sqrt(r2);
    } else {
        Node *l = &nodes[nd->lch], *r = &nodes[nd->rch];
        double m = l->mass + r->mass;
        if (m <= 0.0) m = 1.0;
        nd->mass = m;
        nd->cx = (l->mass * l->cx + r->mass * r->cx) / m;
        nd->cy = (l->mass * l->cy + r->mass * r->cy) / m;
        nd->cz = (l->mass * l->cz + r->mass * r->cz) / m;
        double dx = l->cx - nd->cx, dy = l->cy - nd->cy, dz = l->cz - nd->cz;
        double rl = sqrt(dx * dx + dy * dy + dz * dz) + l->rad;
        dx = r->cx - nd->cx; dy = r->cy - nd->cy; dz = r->cz - nd->cz;
        double rr = sqrt(dx * dx + dy * dy + dz * dz) + r->rad;
        nd->rad = rl > rr ? rl : rr;
    }
}

/* ------------------------------------------------------------------ */
/* moments                                                            */
/* ------------------------------------------------------------------ */
static double *mom;         /* nnodes * nmi */

static void compute_moments(int me)
{
    Node *nd = &nodes[me];
    double *M = mom + (size_t)me * nmiU;
    if (nd->lch < 0) {
        memset(M, 0, sizeof(double) * nmiU);
        double mon[MAXMI];
        for (int j = 0; j < nd->cnt; j++) {
            int p = nd->start + j;
            double u[3] = { px[p] - nd->cx, py[p] - nd->cy, pz[p] - nd->cz };
            double mj = pmass[p];
            for (int oi = 0; oi < nmi; oi++) {
                int m = miorder[oi];
                if (mip[m] < 0) mon[m] = 1.0;
                else             mon[m] = mon[mip[m]] * u[mic[m]];
                if (mip[m] >= 0 || milist[m].a + milist[m].b + milist[m].c <= P)
                    M[cidx[m]] += mj * mon[m];
            }
        }
        for (int m = 0; m < nmi; m++)
            if (cidx[m] >= 0) M[cidx[m]] *= invfact[milist[m].a] * invfact[milist[m].b] * invfact[milist[m].c];
    } else {
        double *Mc = mom + (size_t)nd->lch * nmiU;
        double *Mr = mom + (size_t)nd->rch * nmiU;
        double pw[2][3][MAXP + 1];
        const int ch[2] = { nd->lch, nd->rch };
        for (int ci = 0; ci < 2; ci++) {
            double ddx = nodes[ch[ci]].cx - nd->cx;
            double ddy = nodes[ch[ci]].cy - nd->cy;
            double ddz = nodes[ch[ci]].cz - nd->cz;
            pw[ci][0][0] = pw[ci][1][0] = pw[ci][2][0] = 1.0;
            for (int k = 1; k <= P; k++) {
                pw[ci][0][k] = pw[ci][0][k - 1] * ddx;
                pw[ci][1][k] = pw[ci][1][k - 1] * ddy;
                pw[ci][2][k] = pw[ci][2][k - 1] * ddz;
            }
        }
        for (int m = 0; m < nmi; m++) {
            int a = milist[m].a, b = milist[m].b, c = milist[m].c;
            double acc = 0.0;
            for (int t = 0; t < tcount[m]; t++) {
                int bm = tbeta[m][t];
                int ex = a - milist[bm].a, ey = b - milist[bm].b, ez = c - milist[bm].c;
                double wgt = tcoef[m][t];
                acc += wgt * (pw[0][0][ex] * pw[0][1][ey] * pw[0][2][ez] * Mc[cidx[bm]]
                            + pw[1][0][ex] * pw[1][1][ey] * pw[1][2][ez] * Mr[cidx[bm]]);
            }
            M[cidx[m]] = acc;
        }
    }
}

/* ------------------------------------------------------------------ */
/* force evaluation for one target                                    */
/* ------------------------------------------------------------------ */
static double gstack[128];
static int gtop;

static inline void add_multipole(const double *M, const double *s, double *F)
{
    double mon[MAXMI], qv[MAXMI];
    /* only the multipole orders that are actually used are needed */
    int nord = 0;
    while (nord < nmi) {
        int m = miorder[nord];
        int d = milist[m].a + milist[m].b + milist[m].c;
        if (d > P) break;
        nord++;
    }
    /* monomials s^beta */
    for (int oi = 0; oi < nord; oi++) {
        int m = miorder[oi];
        if (mip[m] < 0) mon[m] = 1.0;
        else             mon[m] = mon[mip[m]] * s[mic[m]];
    }
    for (int oi = 0; oi < nord; oi++) {
        int m = miorder[oi];
        double a0 = 0.0, a1 = 0.0;
        int k0 = qstart[m], k1 = qstart[m + 1], k = k0;
        for (; k + 2 <= k1; k += 2) {
            a0 += qterm_c[k] * mon[qterm_m[k]];
            a1 += qterm_c[k + 1] * mon[qterm_m[k + 1]];
        }
        for (; k < k1; k++) a0 += qterm_c[k] * mon[qterm_m[k]];
        qv[m] = a0 + a1;
    }
    double rho = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + EPS2;
    double rinv = 1.0 / sqrt(rho);
    double rpow = 1.0 / rho;
    /* factor for degree d: rho^(-(d+3/2)) = rinv^3 * rpow^d */
    double base = rinv * rinv * rinv;
    double fac[MAXP + 1];
    fac[0] = base;
    for (int d = 1; d <= P; d++) fac[d] = fac[d - 1] * rpow;
    for (int m = 0; m < nmi; m++) {
        int a = milist[m].a, b = milist[m].b, c = milist[m].c;
        int d = a + b + c;
        if (d > P - 1) continue;
        double am = M[cidx[m]];
        if (d & 1) am = -am;
        double f = am * fac[d];
        F[0] += f * qv[qidx[m][0]];
        F[1] += f * qv[qidx[m][1]];
        F[2] += f * qv[qidx[m][2]];
    }
}

/* ------------------------------------------------------------------ */
/* self test: compare the multipole expansion against a direct sum      */
/* ------------------------------------------------------------------ */
static int selftest(void)
{
    int ord = 4;
    { const char* e = getenv("GALAXY_ORDER"); if (e && *e) ord = atoi(e); }
    build_tables(ord);
    srand(12345);
    int K = 40;
    double X[64], Y[64], Z[64], W[64];
    for (int i = 0; i < K; i++) {
        X[i] = (rand() / (double)RAND_MAX - 0.5) * 2.0;
        Y[i] = (rand() / (double)RAND_MAX - 0.5) * 2.0;
        Z[i] = (rand() / (double)RAND_MAX - 0.5) * 2.0;
        W[i] = 1.0 / K;
    }
    double cx = 0, cy = 0, cz = 0;
    for (int i = 0; i < K; i++) { cx += X[i]; cy += Y[i]; cz += Z[i]; }
    cx /= K; cy /= K; cz /= K;
    /* moments about (cx,cy,cz) */
    double M[MAXMI];
    memset(M, 0, sizeof(M));
    double mon[MAXMI];
    for (int j = 0; j < K; j++) {
        double u[3] = { X[j] - cx, Y[j] - cy, Z[j] - cz };
        for (int oi = 0; oi < nmi; oi++) {
            int m = miorder[oi];
            if (mip[m] < 0) mon[m] = 1.0;
            else             mon[m] = mon[mip[m]] * u[mic[m]];
            M[m] += W[j] * mon[m];
        }
    }
    for (int m = 0; m < nmi; m++)
        M[m] *= invfact[milist[m].a] * invfact[milist[m].b] * invfact[milist[m].c];
    for (double dist = 6.0; dist < 40.0; dist *= 2.0) {
        for (int trial = 0; trial < 3; trial++) {
            double tx = cx + dist * (trial == 0 ? 1.0 : (trial == 1 ? 0.3 : -0.7));
            double ty = cy + dist * (trial == 1 ? 1.0 : (trial == 2 ? 0.5 : -0.2));
            double tz = cz + dist * (trial == 2 ? 1.0 : (trial == 0 ? -0.9 : 0.4));
            double F[3] = { 0, 0, 0 };
            double sp[3] = { tx - cx, ty - cy, tz - cz };
            add_multipole(M, sp, F);
            double D[3] = { 0, 0, 0 };
            for (int j = 0; j < K; j++) {
                double ux = X[j] - tx, uy = Y[j] - ty, uz = Z[j] - tz;
                double rr = ux * ux + uy * uy + uz * uz + EPS2;
                double inv = W[j] / (rr * sqrt(rr));
                D[0] += ux * inv; D[1] += uy * inv; D[2] += uz * inv;
            }
            double num = 0, den = 0;
            for (int k = 0; k < 3; k++) { num += (F[k] - D[k]) * (F[k] - D[k]); den += D[k] * D[k]; }
            printf("dist=%6.1f  rel_err=%.6e\n", dist, sqrt(num / den));
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
static double cpu_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv)
{
    { const char *st = getenv("GALAXY_SELFTEST"); if (st && *st) return selftest(); }
    if (argc < 3) { fprintf(stderr, "usage: solve INPUT OUTPUT\n"); return 2; }
    { const char* st = getenv("GALAXY_SELFTEST"); if (st && *st) return selftest(); }
    const char *fin = argv[1], *fout = argv[2];

    double t_start = cpu_time();

    /* ---- read input ---- */
    int fd = open(fin, O_RDONLY);
    if (fd < 0) { perror("open input"); return 2; }
    off_t fsz = lseek(fd, 0, SEEK_END);
    size_t N = (size_t)fsz / 32;
    lseek(fd, 0, SEEK_SET);
    double *raw = (double *)malloc((size_t)fsz);
    if (!raw) { fprintf(stderr, "oom\n"); return 2; }
    size_t got = 0;
    while (got < (size_t)fsz) {
        ssize_t r = read(fd, (char *)raw + got, (size_t)fsz - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got != (size_t)fsz) { fprintf(stderr, "short read\n"); return 2; }

    px = (double *)malloc(N * sizeof(double));
    py = (double *)malloc(N * sizeof(double));
    pz = (double *)malloc(N * sizeof(double));
    pmass = (double *)malloc(N * sizeof(double));
    idxs = (int *)malloc(N * sizeof(int));
    for (size_t i = 0; i < N; i++) {
        pmass[i] = raw[4 * i];
        px[i] = raw[4 * i + 1];
        py[i] = raw[4 * i + 2];
        pz[i] = raw[4 * i + 3];
        idxs[i] = (int)i;
    }
    free(raw);

    /* ---- budget ---- */
    double limit = 60.0;
    const char *env = getenv("GALAXY_CPU_LIMIT_S");
    if (env && *env) { double v = atof(env); if (v > 0.05) limit = v; }
    double budget = limit * 0.58;
    if (budget < 0.02) budget = limit * 0.85;

    /* ---- parameters (tuned on public data) ---- */
    int order = 1;
    double theta = 0.5;
    {
        /* rough cost model: t ~ 1.5e-4 * N * theta^-3 */
        double t0m = 4.0e-5 * (double)N / (limit * 0.58);
        theta = pow(t0m, 1.0 / 3.0);
        if (theta < 0.25) theta = 0.25;
        if (theta > 6.0) theta = 6.0;
    }
    const char *envp = getenv("GALAXY_ORDER");
    if (envp && *envp) order = atoi(envp);
    { const char *e = getenv("GALAXY_RMAXF"); if (e && *e) RMAXF = atof(e); }
    const char *envl = getenv("GALAXY_LEAF");
    if (envl && *envl) LEAFMAX = atoi(envl);
    const char *envt = getenv("GALAXY_THETA");
    if (envt && *envt) theta = atof(envt);
    if (order < 1) order = 1;
    if (order > MAXP) order = MAXP;
    if (theta <= 0.02) theta = 0.02;
    build_tables(order);

    /* ---- build tree ---- */
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < N; i++) {
        double c[3] = { px[i], py[i], pz[i] };
        for (int k = 0; k < 3; k++) {
            if (c[k] < lo[k]) lo[k] = c[k];
            if (c[k] > hi[k]) hi[k] = c[k];
        }
    }
    for (int k = 0; k < 3; k++) if (hi[k] <= lo[k]) { hi[k] = lo[k] + 1e-12; }
    nodes = (Node *)malloc((size_t)(64 * N / LEAFMAX + 65536) * sizeof(Node));
    nnodes = 0;
    {
        /* first pass: measure the typical leaf extent */
        build_tree(0, (int)N, lo, hi, 1e30);
        int nl = 0;
        for (int i = 0; i < nnodes; i++) if (nodes[i].lch < 0) nl++;
        double *lr = (double *)malloc((size_t)(nl + 1) * sizeof(double));
        nl = 0;
        for (int i = 0; i < nnodes; i++) {
            if (nodes[i].lch >= 0) continue;
            double mn[3] = { 1e300, 1e300, 1e300 }, mx[3] = { -1e300, -1e300, -1e300 };
            for (int j = nodes[i].start; j < nodes[i].start + nodes[i].cnt; j++) {
                double c[3] = { px[j], py[j], pz[j] };
                for (int k = 0; k < 3; k++) {
                    if (c[k] < mn[k]) mn[k] = c[k];
                    if (c[k] > mx[k]) mx[k] = c[k];
                }
            }
            double sq = 0.0;
            for (int k = 0; k < 3; k++) { double d = mx[k] - mn[k]; sq += d * d; }
            lr[nl++] = sqrt(sq);
        }
        for (int i = 1; i < nl; i++) {          /* median by selection */
            double v = lr[i]; int j = i - 1;
            while (j >= 0 && lr[j] > v) { lr[j + 1] = lr[j]; j--; }
            lr[j + 1] = v;
        }
        double med = nl ? lr[nl / 2] : 1.0;
        free(lr);
        MEDRAD = med;
        RMAX = RMAXF * med;
        if (!(RMAX > 0.0)) RMAX = 1e30;
        /* second pass: rebuild so that no leaf is spatially too large */
        nnodes = 0;
        build_tree(0, (int)N, lo, hi, 1e30);
    }
    int root = 0;

    /* ---- permute particles into tree order (orig[i] = original index) ---- */
    orig = (int *)malloc(N * sizeof(int));
    {
        double *nx = (double *)malloc(N * sizeof(double));
        double *ny = (double *)malloc(N * sizeof(double));
        double *nz = (double *)malloc(N * sizeof(double));
        double *nm = (double *)malloc(N * sizeof(double));
        for (size_t i = 0; i < N; i++) {
            int j = idxs[i];
            nx[i] = px[j]; ny[i] = py[j]; nz[i] = pz[j]; nm[i] = pmass[j];
            orig[i] = j;
        }
        free(px); free(py); free(pz); free(pmass); free(idxs);
        px = nx; py = ny; pz = nz; pmass = nm;
    }

    /* ---- moments ---- */
    mom = (double *)malloc((size_t)nnodes * nmiU * sizeof(double));
    {
        /* iterative post-order */
        int *stack = (int *)malloc((size_t)(nnodes + 8) * sizeof(int));
        int *order_ = (int *)malloc((size_t)(nnodes + 8) * sizeof(int));
        int sp = 0, cnt = 0;
        stack[sp++] = root;
        while (sp) {
            int nd = stack[--sp];
            order_[cnt++] = nd;
            if (nodes[nd].lch >= 0) {
                stack[sp++] = nodes[nd].lch;
                stack[sp++] = nodes[nd].rch;
            }
        }
        for (int i = cnt - 1; i >= 0; i--) compute_geometry(order_[i]);
        for (int i = cnt - 1; i >= 0; i--) compute_moments(order_[i]);
        free(stack); free(order_);
    }

    /* ---- force loop ---- */
    double *out = (double *)malloc(N * 3 * sizeof(double));
    int *stack = (int *)malloc(4096 * sizeof(int));
    double t0 = cpu_time();
    double theta2inv = 1.0 / (theta * theta);
    long long ninter=0, nmp=0, nleaf=0, npair=0, nfall=0;
    size_t checkstep = 512;
    /* Process the targets leaf by leaf: the tree walk is shared by all the
       particles of a leaf (24x fewer walks).  The shared walk uses the leaf
       centre; for every particle the far cells are re-checked and, if one is
       too close, that particle falls back to a full individual walk. */
    int *farcells = (int *)malloc(8192 * sizeof(int));
    int *nearleaves = (int *)malloc(8192 * sizeof(int));
    long long nleafdone = 0, nleaftot = 0;
    for (int li = 0; li < nnodes; li++) if (nodes[li].lch < 0) nleaftot++;
    for (int li = 0; li < nnodes; li++) {
        int T = li;
        if (nodes[T].lch >= 0) continue;
        double tx = nodes[T].cx, ty = nodes[T].cy, tz = nodes[T].cz;
        int nfar = 0, nnear = 0;
        int sp = 0;
        stack[sp++] = root;
        while (sp) {
            int nd = stack[--sp];
            Node *ndp = &nodes[nd];
            double dx = tx - ndp->cx, dy = ty - ndp->cy, dz = tz - ndp->cz;
            double d2 = dx * dx + dy * dy + dz * dz;
            double r2 = ndp->rad * ndp->rad;
            ninter++;
            if (d2 > r2 * theta2inv) {
                nmp++;
                if (nfar < 8192) farcells[nfar++] = nd;
            } else if (ndp->lch < 0) {
                nleaf++;
                if (nnear < 8192) nearleaves[nnear++] = nd;
            } else {
                stack[sp++] = ndp->lch;
                stack[sp++] = ndp->rch;
            }
        }
        int shared = (nodes[T].rad <= 4.0 * MEDRAD);
        for (int j = 0; j < nodes[T].cnt; j++) {
            size_t i = (size_t)nodes[T].start + j;
            double F[3] = { 0, 0, 0 };
            double xi = px[i], yi = py[i], zi = pz[i];
            int needfull = !shared;
            for (int k = 0; k < nfar && !needfull; k++) {
                int nd = farcells[k];
                Node *ndp = &nodes[nd];
                double ex = xi - ndp->cx, ey = yi - ndp->cy, ez = zi - ndp->cz;
                double d2 = ex * ex + ey * ey + ez * ez;
                double r2 = ndp->rad * ndp->rad;
                /* only fall back when the multipole expansion is not even valid */
                if (d2 <= r2) { needfull = 1; break; }
            }
            if (needfull) {
                /* this particle is too close to one of the shared far cells:
                   redo the walk for it alone */
                int sp2 = 0;
                stack[sp2++] = root;
                while (sp2) {
                    int nd = stack[--sp2];
                    Node *ndp = &nodes[nd];
                    double ex = xi - ndp->cx, ey = yi - ndp->cy, ez = zi - ndp->cz;
                    double d2 = ex * ex + ey * ey + ez * ez;
                    double r2 = ndp->rad * ndp->rad;
                    if (d2 > r2 * theta2inv) {
                        double sp3[3] = { ex, ey, ez };
                        add_multipole(mom + (size_t)nd * nmi, sp3, F);
                    } else if (ndp->lch < 0) {
                        int s0 = ndp->start, s1 = s0 + ndp->cnt;
                        for (int q = s0; q < s1; q++) {
                            /* the self pair contributes exactly zero (d = 0) */
                            double ux = px[q] - xi, uy = py[q] - yi, uz = pz[q] - zi;
                            double rr = ux * ux + uy * uy + uz * uz + EPS2;
                            double inv = pmass[q] / (rr * sqrt(rr));
                            F[0] += ux * inv; F[1] += uy * inv; F[2] += uz * inv;
                        }
                    } else {
                        stack[sp2++] = ndp->lch;
                        stack[sp2++] = ndp->rch;
                    }
                }
            } else {
                for (int k = 0; k < nfar; k++) {
                    int nd = farcells[k];
                    Node *ndp = &nodes[nd];
                    if (k + 6 < nfar) {
                        __builtin_prefetch(&mom[(size_t)farcells[k + 6] * nmi], 0, 1);
                        __builtin_prefetch(&nodes[farcells[k + 6]], 0, 1);
                    }
                    double sp3[3] = { xi - ndp->cx, yi - ndp->cy, zi - ndp->cz };
                    add_multipole(mom + (size_t)nd * nmi, sp3, F);
                }
                for (int k = 0; k < nnear; k++) {
                    int nd = nearleaves[k];
                    int s0 = nodes[nd].start, s1 = s0 + nodes[nd].cnt;
                    for (int q = s0; q < s1; q++) {
                        /* the self pair contributes exactly zero (d = 0) */
                        double ux = px[q] - xi, uy = py[q] - yi, uz = pz[q] - zi;
                        double rr = ux * ux + uy * uy + uz * uz + EPS2;
                        double inv = pmass[q] / (rr * sqrt(rr));
                        F[0] += ux * inv; F[1] += uy * inv; F[2] += uz * inv; npair++;
                    }
                }
            }
            size_t oi = (size_t)orig[i];
            out[3 * oi] = F[0]; out[3 * oi + 1] = F[1]; out[3 * oi + 2] = F[2];
        }
        nleafdone++;
        if ((nleafdone & 31) == 31) {
            double el = cpu_time() - t0;
            double proj = el * (double)nleaftot / (double)nleafdone;
            proj *= 1.25;                 /* later leaves can be more expensive */
            if (proj > budget) {
                double f = pow(proj / budget, 1.0 / 3.0);
                if (f > 1.12) f = 1.12;
                theta *= f;
                if (theta > 50.0) theta = 50.0;  /* safety bound only */
                theta2inv = 1.0 / (theta * theta);
            } else if (proj < 0.90 * budget && theta > 0.03) {
                theta *= (proj < 0.5 * budget) ? 0.85 : 0.94;
                if (theta < 0.03) theta = 0.03;
                theta2inv = 1.0 / (theta * theta);
            }
        }
    }

    (void)gstack; (void)gtop;

    /* ---- write output ---- */
    int ofd = open(fout, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror("open output"); return 2; }
    size_t obytes = N * 24;
    size_t w = 0;
    while (w < obytes) {
        ssize_t r = write(ofd, (char *)out + w, obytes - w);
        if (r <= 0) break;
        w += (size_t)r;
    }
    close(ofd);
    double t_end = cpu_time();
    fprintf(stderr, "solve: N=%zu order=%d theta=%.3f time=%.3f inter=%lld mp=%lld leaf=%lld pairs=%lld fall=%lld\n", N, order, theta, t_end - t_start, nnodes, RMAX, ninter/(long long)N, nmp/(long long)N, nleaf/(long long)N, npair/(long long)N, nfall/(long long)N);
    if (getenv("GALAXY_DEBUG")) { int nl=0,md=0; long tot=0; for(int i=0;i<nnodes;i++){ if(nodes[i].lch<0){nl++; tot+=nodes[i].cnt; if(nodes[i].cnt>md)md=nodes[i].cnt;} } fprintf(stderr,"nodes=%d leaves=%d maxleaf=%d totalparticles=%ld\n",nnodes,nl,md,tot); for (int i=0;i<40;i++) if(lvdbg[i]) fprintf(stderr,"  depth %d: %.1f visits/target\n", i, (double)lvdbg[i]/N); }
    return 0;
}
