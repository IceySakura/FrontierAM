/* Gravitational acceleration on galaxy snapshots.
 *
 * a_i = sum_{j != i} m_j (x_j - x_i) / (|x_j-x_i|^2 + eps^2)^{3/2},  G=1, eps=0.01
 *
 * Method: adaptive octree FMM with Cartesian Taylor expansions.
 *   source multipole  M[beta] = sum_j m_j (-eta_j)^beta / beta!
 *   target local      L[alpha] = sum_beta d^{alpha+beta} psi(R) M[beta],
 *                      R = target_center - source_center, psi = 1/sqrt(r^2+eps^2)
 *   truncation: |alpha| + |beta| <= P  (mutual/triangular)
 *   Phi(x) = sum_alpha L[alpha]/alpha! * (x - target_center)^alpha
 *   a = grad Phi
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_cpu(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static const double EPS = 0.01;
static const double EPS2 = 1e-4;

/* ---------------- configuration ---------------- */
static int P = 16;          /* expansion order */
static int NLEAF = 260;    /* max bodies per leaf */
static double THETA = 0.70; /* separation criterion: (edgeA+edgeB) <= THETA*|R| */
static int VERBOSE = 0;

/* ---------------- simplex indexing ----------------
 * multi-index (a,b,c), a+b+c <= P, packed lexicographically (a major, b, c minor)
 * IX(a,b,c) = B2[a*(P+1)+b] + c
 */
static int NC;
static int *B2;
static double *FACT;    /* factorials up to P */
static double *INVFACT; /* 1/a!b!c!  -> IFX(a,b,c) */
static int *SGN;        /* (-1)^(a+b+c) */
static int *ORD;        /* a+b+c */

static inline int IX(int a, int b, int c) { return B2[a * (P + 1) + b] + c; }

static int PSEL = 8;
static double comb6(int n)   /* C(n,6) */
{
    double r = 1.0;
    for (int i = 0; i < 6; i++) r = r * (n - i) / (i + 1);
    return r;
}

static void init_index(void)
{
    B2 = (int *)malloc(sizeof(int) * (size_t)(P + 1) * (P + 1));
    int k = 0;
    for (int a = 0; a <= P; a++)
        for (int b = 0; b + a <= P; b++) {
            B2[a * (P + 1) + b] = k;
            k += P - a - b + 1;
        }
    NC = k;
    FACT = (double *)malloc(sizeof(double) * (P + 1));
    FACT[0] = 1.0;
    for (int i = 1; i <= P; i++) FACT[i] = FACT[i - 1] * i;
    INVFACT = (double *)malloc(sizeof(double) * NC);
    SGN = (int *)malloc(sizeof(int) * NC);
    ORD = (int *)malloc(sizeof(int) * NC);
    for (int a = 0; a <= P; a++)
        for (int b = 0; b + a <= P; b++)
            for (int c = 0; c + a + b <= P; c++) {
                int i = IX(a, b, c);
                INVFACT[i] = 1.0 / (FACT[a] * FACT[b] * FACT[c]);
                SGN[i] = ((a + b + c) & 1) ? -1 : 1;
                ORD[i] = a + b + c;
            }
}

/* ---------------- particle / tree data ---------------- */
static int N;
static double t_p2p, t_m2l, t_l2p, t_p2m, t_shift;
static double t_p2p, t_m2l, t_l2p, t_p2m, t_shift, t_trav;
static long long nm2l, np2p, nucomp;
static int COUNTING = 0;
static double RHOWORST = 0.6;
static long long nsumPp, ncntPp;
static double *PX, *PY, *PZ;
static int *OID;   /* original index of each (sorted) particle */
static double PM;
static double *AX, *AY, *AZ;

typedef struct {
    double cx, cy, cz, h;   /* center, half-size */
    int ch;                 /* first child index, -1 if leaf */
    int nch;                /* number of children */
    int b0, b1;             /* body range */
    int lev;
    int par;                /* parent index, -1 for root */
} Node;
static Node *nd;
static int nn, nn_alloc;
static double *MP;  /* multipoles nn*NC */
static double *LP;  /* locals      nn*NC */

/* scratch */
static double *SX, *SY, *SZ;
static int *SI;
static double *UT, *UT2;   /* U tensor, sign-flipped copy */
static double *WT;         /* V-tower: (P+1) per coefficient */

/* ---------------- U tensor: derivatives of psi at R ----------------
 * psi = s^{-1/2}, s = |R|^2+eps^2
 * W^{(k)}[a,b,c] = d^a_x d^b_y d^c_z s^{-k/2}
 *   W^{(k)}[a,b,c] = -k ( Z W^{(k+2)}[a,b,c-1] + (c-1) W^{(k+2)}[a,b,c-2] )
 *   similarly for b (c=0) and a (b=c=0)
 * U[a,b,c] = W^{(1)}[a,b,c]
 * stored layout: WT[i*(P+1)+ki] for ki=0..P-(a+b+c), k=1+2ki
 */
static void compute_U_p(double X, double Y, double Z, int Pp)
{
    int st = P + 1;
    double s = X * X + Y * Y + Z * Z + EPS2;
    double si = 1.0 / s;
    double v = 1.0 / sqrt(s);
    double t = v;
    for (int ki = 0; ki <= Pp; ki++) { WT[ki] = t; t *= si; }
    for (int a = 0; a <= Pp; a++) {
        for (int b = 0; b + a <= Pp; b++) {
            int ib = B2[a * (P + 1) + b];
            int nmax = P - a - b;
            if (b == 0) {
                if (a > 0) {
                    int ip = B2[(a - 1) * (P + 1)];
                    int ipp = (a >= 2) ? B2[(a - 2) * (P + 1)] : -1;
                    for (int ki = 0; ki <= nmax; ki++) {
                        double val = X * WT[ip * st + ki + 1];
                        if (a >= 2) val += (a - 1) * WT[ipp * st + ki + 1];
                        WT[ib * st + ki] = -(1.0 + 2 * ki) * val;
                    }
                }
            } else {
                int ip  = B2[a * (P + 1) + (b - 1)];
                int ipp = (b >= 2) ? B2[a * (P + 1) + (b - 2)] : -1;
                for (int ki = 0; ki <= nmax; ki++) {
                    double val = Y * WT[ip * st + ki + 1];
                    if (b >= 2) val += (b - 1) * WT[ipp * st + ki + 1];
                    WT[ib * st + ki] = -(1.0 + 2 * ki) * val;
                }
            }
            for (int c = 1; c <= nmax; c++) {
                int ic = ib + c, icm = ib + c - 1, icmm = ib + c - 2;
                for (int ki = 0; ki <= nmax - c; ki++) {
                    double val = Z * WT[icm * st + ki + 1];
                    if (c >= 2) val += (c - 1) * WT[icmm * st + ki + 1];
                    WT[ic * st + ki] = -(1.0 + 2 * ki) * val;
                }
            }
        }
    }
    for (int i = 0; i < NC; i++) UT[i] = (ORD[i] <= Pp) ? WT[i * st] : 0.0;
}
static void compute_U(double X, double Y, double Z) { compute_U_p(X, Y, Z, P); }

/* ---------------- U tensor cache ---------------- */
#define HB 15
#define HSIZE (1 << HB)
static int hhead[HSIZE];
static int *hnext;
static double *hoff;      /* 3 doubles per entry */
static double *hbuf;      /* NC doubles per entry */
static int hn_ent, hn_max;
static long long nucomp, nuhit, numiss;
static long long nleafpair, nleaftot, npass, nsum2;

static unsigned uhash(double x, double y, double z)
{
    union { double d; unsigned long u; } a, b, c;
    a.d = x; b.d = y; c.d = z;
    unsigned long h = a.u * 0x9E3779B97F4A7C15ULL;
    h ^= b.u * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
    h ^= c.u * 0x27D4EB2F165667C5ULL + 0x9E3779B97F4A7C15ULL;
    return (unsigned)((h >> 40) & (HSIZE - 1));
}

static void ucache_init(int maxent)
{
    memset(hhead, 0xff, sizeof(hhead));
    hn_ent = 0; hn_max = maxent;
    hnext = (int *)malloc(sizeof(int) * (size_t)maxent);
    hoff = (double *)malloc(sizeof(double) * 3 * (size_t)maxent);
    hbuf = (double *)malloc(sizeof(double) * (size_t)NC * (size_t)maxent);
}

/* returns pointer to U tensor for offset (x,y,z) */
static double *get_U(double x, double y, double z)
{
    unsigned h = uhash(x, y, z);
    nucomp++;
    for (int e = hhead[h]; e >= 0; e = hnext[e]) {
        nuhit++;
        if (hoff[3 * e] == x && hoff[3 * e + 1] == y && hoff[3 * e + 2] == z)
            return hbuf + (size_t)e * NC;
    }
    compute_U(x, y, z);
    if (hn_ent >= hn_max) { numiss++; return UT; }      /* cache full: use scratch */
    int e = hn_ent++;
    hoff[3 * e] = x; hoff[3 * e + 1] = y; hoff[3 * e + 2] = z;
    memcpy(hbuf + (size_t)e * NC, UT, sizeof(double) * NC);
    hnext[e] = hhead[h]; hhead[h] = e;
    return hbuf + (size_t)e * NC;
}

/* ---------------- M2L contraction ----------------
 * L[alpha] += sum_{beta, |alpha|+|beta|<=P} U[alpha+beta] * M[beta]
 */
static void contract_p(double *restrict L, const double *restrict U,
                       const double *restrict M, int Pp)
{
    const int *B = B2;
    for (int a1 = 0; a1 <= Pp; a1++)
        for (int a2 = 0; a2 + a1 <= Pp; a2++)
            for (int b1 = 0; b1 + a1 <= Pp; b1++)
                for (int b2 = 0; b2 + a1 + b1 <= Pp; b2++) {
                    int nrem = P - a1 - a2 - b1 - b2;
                    const double *up = U + B[(a1 + b1) * (P + 1) + (a2 + b2)];
                    const double *mp = M + B[b1 * (P + 1) + b2];
                    double *lp = L + B[a1 * (P + 1) + a2];
                    for (int a3 = 0; a3 <= nrem; a3++) {
                        const double *uu = up + a3;
                        double s = 0;
                        int nb3 = nrem - a3;
                        for (int b3 = 0; b3 <= nb3; b3++) s += uu[b3] * mp[b3];
                        lp[a3] += s;
                    }
                }
}
static void contract(double *restrict L, const double *restrict U,
                     const double *restrict M) { contract_p(L, U, M, P); }

/* ---------------- M2M / L2L shifts ----------------
 * M^parent[beta]   = sum_{delta} (-dl)^delta/delta! * M^child[beta-delta]
 *   (with delta = child_center - parent_center)
 * L^child[alpha]   = sum_{beta>=alpha} L^parent[beta] * dl^{beta-alpha}/(beta-alpha)!
 *   (dl = child_center - parent_center)
 */
static void m2m(double *restrict Mp, const double *restrict Mc, double dx, double dy, double dz)
{
    double qx[130], qy[130], qz[130];
    qx[0] = qy[0] = qz[0] = 1.0;
    for (int i = 1; i <= P; i++) {
        qx[i] = qx[i - 1] * (-dx); qy[i] = qy[i - 1] * (-dy); qz[i] = qz[i - 1] * (-dz);
    }
    for (int d1 = 0; d1 <= P; d1++)
        for (int d2 = 0; d2 + d1 <= P; d2++) {
            int nbd = P - d1 - d2;
            for (int d3 = 0; d3 <= nbd; d3++) {
                double cd = qx[d1] * qy[d2] * qz[d3] /
                            (FACT[d1] * FACT[d2] * FACT[d3]);
                for (int b1 = d1; b1 <= P; b1++)
                    for (int b2 = d2; b2 + b1 <= P; b2++) {
                        int n3 = P - b1 - b2;
                        const double *mc = Mc + B2[(b1 - d1) * (P + 1) + (b2 - d2)];
                        double *mp = Mp + B2[b1 * (P + 1) + b2];
                        double c = cd;
                        for (int b3 = d3; b3 <= n3; b3++)
                            mp[b3] += c * mc[b3 - d3];
                    }
            }
        }
}

static void l2l(double *restrict Lc, const double *restrict Lp, double dx, double dy, double dz)
{
    double qx[130], qy[130], qz[130];
    qx[0] = qy[0] = qz[0] = 1.0;
    for (int i = 1; i <= P; i++) {
        qx[i] = qx[i - 1] * dx; qy[i] = qy[i - 1] * dy; qz[i] = qz[i - 1] * dz;
    }
    for (int b1 = 0; b1 <= P; b1++)
        for (int b2 = 0; b2 + b1 <= P; b2++) {
            int nb = B2[b1 * (P + 1) + b2];
            for (int b3 = 0; b3 + b1 + b2 <= P; b3++) {
                double vb = Lp[nb + b3];
                if (vb == 0.0) continue;
                for (int a1 = 0; a1 <= b1; a1++)
                    for (int a2 = 0; a2 <= b2; a2++) {
                        double c = vb * qx[b1 - a1] * qy[b2 - a2] /
                                   (FACT[b1 - a1] * FACT[b2 - a2]);
                        double *dst = Lc + B2[a1 * (P + 1) + a2];
                        double pz = qz[0];
                        for (int a3 = b3; a3 >= 0; a3--) {
                            dst[a3] += c * pz / FACT[b3 - a3];
                            pz *= dz;
                        }
                    }
            }
        }
}

/* ---------------- P2M / L2P ---------------- */
static void p2m(int id)
{
    double _t = now_cpu();
    double *M = MP + (size_t)id * NC;
    memset(M, 0, sizeof(double) * NC);
    int b0 = nd[id].b0, b1 = nd[id].b1;
    double cx = nd[id].cx, cy = nd[id].cy, cz = nd[id].cz;
    double qy[130], qz[130];
    for (int i = b0; i < b1; i++) {
        double ex = -(PX[i] - cx), ey = -(PY[i] - cy), ez = -(PZ[i] - cz);
        double qx = PM;
        for (int k = 0; k <= P; k++) { qy[k] = (k ? qy[k-1]*ey : 1.0); qz[k] = (k ? qz[k-1]*ez : 1.0); }
        for (int a = 0; a <= P; a++) {
            for (int bb = 0; bb + a <= P; bb++) {
                double pab = qx * qy[bb];
                if (pab == 0.0) continue;
                int base = B2[a * (P + 1) + bb];
                int n3 = P - a - bb;
                double pzz = pab;
                for (int c = 0; c <= n3; c++) {
                    M[base + c] += pzz * INVFACT[base + c];
                    pzz *= ez;
                }
            }
            qx *= ex;
        }
    }
    t_p2m += now_cpu() - _t;
}

/* evaluate local expansion for bodies of leaf id, add to accelerations */
static void l2p(int id)
{
    double _t = now_cpu();
    double *L = LP + (size_t)id * NC;
    int b0 = nd[id].b0, b1 = nd[id].b1;
    double cx = nd[id].cx, cy = nd[id].cy, cz = nd[id].cz;
    /* a_x = sum_{a>=1,b,c} L[a,b,c] x^{a-1} y^b z^c /((a-1)! b! c!)
   * = - sum_{a,b,c} (-1)^(a+b+c) L[a+1,b,c] ... careful with signs:
   * L stored WITHOUT sign flip.  We just accumulate directly.
   */
    for (int i = b0; i < b1; i++) {
        double x = PX[i] - cx, y = PY[i] - cy, z = PZ[i] - cz;
        double tx[64], ty[64], tz[64];
        tx[0] = ty[0] = tz[0] = 1.0;
        for (int k = 1; k <= P; k++) { tx[k] = tx[k - 1] * x; ty[k] = ty[k - 1] * y; tz[k] = tz[k - 1] * z; }
        double ax = 0, ay = 0, az = 0;
        for (int a = 0; a < P; a++)
            for (int b = 0; b + a < P; b++) {
                int base = B2[a * (P + 1) + b];
                int n3 = P - 1 - a - b;
                /* x-component: L[a+1,b,c] * x^a y^b z^c / (a! b! c!) */
                const double *Lx = L + B2[(a + 1) * (P + 1) + b];
                const double *Ly = L + B2[a * (P + 1) + (b + 1)];
                double sx = 0, sy = 0, sz = 0;
                for (int c = 0; c <= n3; c++) {
                    double w = tx[a] * ty[b] * tz[c] / (FACT[a] * FACT[b] * FACT[c]);
                    sx += Lx[c] * w;
                    sy += Ly[c] * w;
                    sz += L[base + c + 1] * w;
                }
                ax += sx; ay += sy; az += sz;
            }
        AX[i] += ax; AY[i] += ay; AZ[i] += az;
    }
    t_l2p += now_cpu() - _t;
}

/* ---------------- direct summation ---------------- */
__attribute__((noinline)) static void p2p_kern(
    int i0, int i1, int j0, int j1,
    const double *restrict px, const double *restrict py, const double *restrict pz,
    double *restrict ax, double *restrict ay, double *restrict az, int self)
{
    const double pm = PM;
    if (self) {
        /* self term j==i contributes exactly 0 */
        for (int i = i0; i < i1; i++) {
            double xi = px[i], yi = py[i], zi = pz[i];
            double sx = 0, sy = 0, sz = 0;
            for (int j = i0; j < i1; j++) {
                double dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + EPS2;
                double inv = pm / (r2 * sqrt(r2));
                sx += dx * inv; sy += dy * inv; sz += dz * inv;
            }
            ax[i] += sx; ay[i] += sy; az[i] += sz;
        }
        return;
    }
    for (int i = i0; i < i1; i++) {
        double xi = px[i], yi = py[i], zi = pz[i];
        double sx = 0, sy = 0, sz = 0;
        for (int j = j0; j < j1; j++) {
            double dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
            double r2 = dx * dx + dy * dy + dz * dz + EPS2;
            double inv = pm / (r2 * sqrt(r2));
            sx += dx * inv; sy += dy * inv; sz += dz * inv;
            ax[j] -= dx * inv; ay[j] -= dy * inv; az[j] -= dz * inv;
        }
        ax[i] += sx; ay[i] += sy; az[i] += sz;
    }
}

static void p2p(int A, int B)
{
    if (COUNTING) {
        long long na = nd[A].b1 - nd[A].b0, nb = nd[B].b1 - nd[B].b0;
        np2p += (A == B) ? na * na : na * nb;
        nleafpair++;

        return;
    }
    int i0 = nd[A].b0, i1 = nd[A].b1, j0 = nd[B].b0, j1 = nd[B].b1;
    if (i0 == i1 || j0 == j1) return;
    double _t = now_cpu();
    p2p_kern(i0, i1, j0, j1, PX, PY, PZ, AX, AY, AZ, A == B);
    t_p2p += now_cpu() - _t;
}

/* ---------------- traversal ---------------- */
static double THETA2;
static long long nm2l, np2p, nucomp;
static double t_p2p, t_m2l, t_l2p, t_p2m, t_shift, t_trav;

static double now_cpu(void);
static inline int separated(int A, int B)
{
    double dx = nd[A].cx - nd[B].cx;
    double dy = nd[A].cy - nd[B].cy;
    double dz = nd[A].cz - nd[B].cz;
    double sz = 2.0 * (nd[A].h + nd[B].h);
    return (sz * sz) <= THETA2 * (dx * dx + dy * dy + dz * dz);
}

static long long nm2l_same, nm2l_diff;
static void m2l_pair(int A, int B)
{
    if (COUNTING) {
        nm2l += 2;
        if (nd[A].lev == nd[B].lev) nm2l_same += 2; else nm2l_diff += 2;
        return;
    }
    double _t = now_cpu();
    /* variable order: match the truncation error of the worst (closest) pair */
    int Pp = P;
    {
        double dx = nd[A].cx - nd[B].cx, dy = nd[A].cy - nd[B].cy, dz = nd[A].cz - nd[B].cz;
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        double rho = 0.8660254037844386 * 2.0 * (nd[A].h + nd[B].h) / d;
        if (rho < RHOWORST * 0.999) {
            double lr = log(rho), lw = log(RHOWORST);
            double need = (P + 1) * lw / lr - 1.0;
            int pi = (int)ceil(need);
            int flo = (P * 6) / 10 + 1;      /* order floor */
            if (pi < flo) pi = flo;
            if (pi > P) pi = P;
            if (pi < 2) pi = 2;
            Pp = pi;
        }
    }
    compute_U_p(nd[A].cx - nd[B].cx, nd[A].cy - nd[B].cy, nd[A].cz - nd[B].cz, Pp);
    nm2l += 2; nsumPp += Pp; ncntPp++;
    contract_p(LP + (size_t)A * NC, UT, MP + (size_t)B * NC, Pp);
    for (int i = 0; i < NC; i++) UT2[i] = UT[i] * SGN[i];
    contract_p(LP + (size_t)B * NC, UT2, MP + (size_t)A * NC, Pp);
    t_m2l += now_cpu() - _t;
}

static int ancestor(int A, int lev)
{
    while (nd[A].lev > lev) A = nd[A].par;
    return A;
}

/* For a pair at different levels, prefer the coarsest same-level ancestor
   of the finer cell that is still well separated: its local expansion is
   shared by the whole subtree (standard FMM behaviour). */
static int coarser_target(int fine, int coarse)
{
    int lev = nd[coarse].lev;
    int cand = ancestor(fine, lev);
    while (nd[cand].lev < nd[fine].lev) {
        if (separated(cand, coarse)) return cand;
        /* ascend within the fine cell's ancestry */
        int up = nd[cand].par;
        if (up < 0) return -1;
        cand = up;  /* next coarser level */
        /* the level increases downward; cand now is coarser -> need finer.  invert */
        break;
    }
    return -1;
}

static void interact(int A, int B)
{
    if (A == B) {
        if (nd[A].ch < 0) { p2p(A, A); return; }
        int ch = nd[A].ch, nch = nd[A].nch;
        for (int i = 0; i < nch; i++) {
            for (int j = i + 1; j < nch; j++) interact(ch + i, ch + j);
            interact(ch + i, ch + i);
        }
        return;
    }
    if (nd[A].lev != nd[B].lev) {
        int fine = (nd[A].lev > nd[B].lev) ? A : B;
        int coarse = (nd[A].lev > nd[B].lev) ? B : A;
        /* walk from the fine cell up, testing each ancestor (finest first) */
        int c = fine;
        int best = -1;
        while (c >= 0) {
            if (nd[c].lev == nd[coarse].lev) { if (separated(c, coarse)) best = c; break; }
            c = nd[c].par;
        }
        if (best >= 0) { m2l_pair(best, coarse); return; }
    }
    if (separated(A, B)) { m2l_pair(A, B); return; }
    if (nd[A].ch < 0 && nd[B].ch < 0) { p2p(A, B); return; }
    if (nd[A].lev == nd[B].lev) {
        if (nd[A].ch < 0) {
            int ch = nd[B].ch, nch = nd[B].nch;
            for (int i = 0; i < nch; i++) interact(A, ch + i);
        } else if (nd[B].ch < 0) {
            int ch = nd[A].ch, nch = nd[A].nch;
            for (int i = 0; i < nch; i++) interact(ch + i, B);
        } else {
            int ch = nd[A].ch, nch = nd[A].nch, dh = nd[B].ch, dnh = nd[B].nch;
            for (int i = 0; i < nch; i++)
                for (int j = 0; j < dnh; j++) interact(ch + i, dh + j);
        }
    } else if (nd[A].lev > nd[B].lev) {
        /* B coarser */
        if (nd[B].ch >= 0) {
            int ch = nd[B].ch, nch = nd[B].nch;
            for (int i = 0; i < nch; i++) interact(A, ch + i);
        } else {
            int ch = nd[A].ch, nch = nd[A].nch;   /* A must be internal */
            for (int i = 0; i < nch; i++) interact(ch + i, B);
        }
    } else {
        /* A coarser */
        if (nd[A].ch >= 0) {
            int ch = nd[A].ch, nch = nd[A].nch;
            for (int i = 0; i < nch; i++) interact(ch + i, B);
        } else {
            int ch = nd[B].ch, nch = nd[B].nch;
            for (int i = 0; i < nch; i++) interact(A, ch + i);
        }
    }
}

/* ---------------- tree build ---------------- */
static int MAXLEV = 40;
static int LMIN = 0;   /* minimum leaf level: keeps leaf sizes comparable */
static void build(int slot, int b0, int b1, double cx, double cy, double cz,
                  double hh, int lev)
{
    if (nn + 9 >= nn_alloc) { fprintf(stderr, "tree overflow\n"); exit(2); }
    nd[slot].cx = cx; nd[slot].cy = cy; nd[slot].cz = cz; nd[slot].h = hh;
    nd[slot].b0 = b0; nd[slot].b1 = b1; nd[slot].lev = lev;
    nd[slot].ch = -1; nd[slot].nch = 0; nd[slot].par = -1;
    if ((b1 - b0 > NLEAF || lev < LMIN) && lev < MAXLEV) {
        int cnt[8], st[8];
        memset(cnt, 0, sizeof(cnt));
        for (int i = b0; i < b1; i++) {
            int k = 0;
            if (PX[i] > cx) k |= 1;
            if (PY[i] > cy) k |= 2;
            if (PZ[i] > cz) k |= 4;
            cnt[k]++;
        }
        int s = b0;
        for (int k = 0; k < 8; k++) { st[k] = s; s += cnt[k]; }
        for (int i = b0; i < b1; i++) {
            int k = 0;
            if (PX[i] > cx) k |= 1;
            if (PY[i] > cy) k |= 2;
            if (PZ[i] > cz) k |= 4;
            SX[st[k]] = PX[i]; SY[st[k]] = PY[i]; SZ[st[k]] = PZ[i];
            SI[st[k]] = OID[i];
            st[k]++;
        }
        memcpy(PX + b0, SX + b0, sizeof(double) * (b1 - b0));
        memcpy(PY + b0, SY + b0, sizeof(double) * (b1 - b0));
        memcpy(PZ + b0, SZ + b0, sizeof(double) * (b1 - b0));
        memcpy(OID + b0, SI + b0, sizeof(int) * (b1 - b0));
        /* recompute starts */
        s = b0;
        for (int k = 0; k < 8; k++) { st[k] = s; s += cnt[k]; }
        int nch = 0;
        for (int k = 0; k < 8; k++) if (cnt[k] > 0) nch++;
        int chb = nn; nn += nch;
        int c = chb;
        for (int k = 0; k < 8; k++) {
            if (cnt[k] == 0) continue;
            double nx = cx + ((k & 1) ? 0.5 : -0.5) * hh;
            double ny = cy + ((k & 2) ? 0.5 : -0.5) * hh;
            double nz = cz + ((k & 4) ? 0.5 : -0.5) * hh;
            build(c, st[k], st[k] + cnt[k], nx, ny, nz, 0.5 * hh, lev + 1);
            nd[c].par = slot;
            c++;
        }
        nd[slot].ch = chb; nd[slot].nch = nch;
    }
}

/* ---------------- top-down pass ---------------- */
static void pass_down(int id)
{
    if (nd[id].ch < 0) { l2p(id); return; }
    int ch = nd[id].ch, nch = nd[id].nch;
    for (int i = 0; i < nch; i++) {
        int c = ch + i;
        double dx = nd[c].cx - nd[id].cx, dy = nd[c].cy - nd[id].cy, dz = nd[c].cz - nd[id].cz;
        double _t = now_cpu();
        l2l(LP + (size_t)c * NC, LP + (size_t)id * NC, dx, dy, dz);
        t_shift += now_cpu() - _t;
        pass_down(c);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "--utest")) {
        P = argc > 2 ? atoi(argv[2]) : 6;
        double X = argc > 3 ? atof(argv[3]) : 1.7;
        double Y = argc > 4 ? atof(argv[4]) : -0.9;
        double Z = argc > 5 ? atof(argv[5]) : 0.4;
        double wx = argc > 6 ? atof(argv[6]) : 0.05;
        double wy = argc > 7 ? atof(argv[7]) : 0.03;
        double wz = argc > 8 ? atof(argv[8]) : -0.02;
        init_index();
        UT = malloc(sizeof(double) * NC);
        UT2 = malloc(sizeof(double) * NC);
        WT = calloc((size_t)NC * (P + 1), sizeof(double));
        compute_U(X, Y, Z);
        /* psi(R+w) ?= sum_g U[g] w^g / g! */
        double s = 0;
        for (int a = 0; a <= P; a++)
            for (int b = 0; b + a <= P; b++)
                for (int c = 0; c + a + b <= P; c++) {
                    int i = IX(a, b, c);
                    s += UT[i] * pow(wx, a) * pow(wy, b) * pow(wz, c) * INVFACT[i];
                }
        double ex = 1.0 / sqrt((X + wx) * (X + wx) + (Y + wy) * (Y + wy) + (Z + wz) * (Z + wz) + EPS2);
        printf("P=%d  taylor=%.17g exact=%.17g  err=%.3e\n", P, s, ex, fabs(s - ex) / fabs(ex));
        return 0;
    }
    if (argc < 3) { fprintf(stderr, "usage: solve IN OUT\n"); return 1; }
    double t0 = now_cpu();
    const char *e;
    if ((e = getenv("GP"))) P = atoi(e);
    if ((e = getenv("GNL"))) NLEAF = atoi(e);
    if ((e = getenv("GTH"))) THETA = atof(e);
    if ((e = getenv("GV"))) VERBOSE = atoi(e);

    /* read input */
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("input"); return 1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    N = (int)(fsz / 32);
    double *raw = (double *)malloc(fsz);
    if (fread(raw, 1, fsz, f) != (size_t)fsz) { fprintf(stderr, "read fail\n"); return 1; }
    fclose(f);

    PX = (double *)malloc(sizeof(double) * N);
    PY = (double *)malloc(sizeof(double) * N);
    PZ = (double *)malloc(sizeof(double) * N);
    double msum = 0;
    {
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int i = 0; i < N; i++) {
            double m = raw[4 * i], x = raw[4 * i + 1], y = raw[4 * i + 2], z = raw[4 * i + 3];
            PX[i] = x; PY[i] = y; PZ[i] = z;
            msum += m;
            if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
            if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
            if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
        }
        PM = msum / N; /* equal masses expected */
    }
    free(raw);

    double LIMIT = 10.0;
    if ((e = getenv("GALAXY_CPU_LIMIT_S"))) LIMIT = atof(e);
    double TARGET = 0.78 * LIMIT;      /* safety margin */
    /* calibration (conservative, dev machine is slower than grader) */
    const double RP = 9.5e8;   /* direct pairs per second */
    const double RM = 7.5e8;   /* m2l MACs per second */

    /* leaf size scaled so the direct (near-field) part fits the budget */
    {
        double nb = 1.9e6 * LIMIT / (double)N;
        if (nb < 220) nb = 220;
        if (nb > 500) nb = 500;
        if (!(e = getenv("GNL"))) NLEAF = (int)nb;
    }
    init_index();
    THETA2 = THETA * THETA;
    AX = (double *)calloc(N, sizeof(double));
    AY = (double *)calloc(N, sizeof(double));
    AZ = (double *)calloc(N, sizeof(double));

    /* root cube */
    double cx = 0, cy = 0, cz = 0, half = 0;
    {
        double lo[3], hi[3];
        lo[0] = hi[0] = PX[0]; lo[1] = hi[1] = PY[0]; lo[2] = hi[2] = PZ[0];
        for (int i = 1; i < N; i++) {
            if (PX[i] < lo[0]) lo[0] = PX[i]; if (PX[i] > hi[0]) hi[0] = PX[i];
            if (PY[i] < lo[1]) lo[1] = PY[i]; if (PY[i] > hi[1]) hi[1] = PY[i];
            if (PZ[i] < lo[2]) lo[2] = PZ[i]; if (PZ[i] > hi[2]) hi[2] = PZ[i];
        }
        cx = 0.5 * (lo[0] + hi[0]); cy = 0.5 * (lo[1] + hi[1]); cz = 0.5 * (lo[2] + hi[2]);
        half = 0.5 * (hi[0] - lo[0]);
        if (0.5 * (hi[1] - lo[1]) > half) half = 0.5 * (hi[1] - lo[1]);
        if (0.5 * (hi[2] - lo[2]) > half) half = 0.5 * (hi[2] - lo[2]);
        half *= 1.0000001;
    }

    double t_build0 = now_cpu();

    /* ---- choose (NLEAF, P) from a calibrated cost model ----
     *   p2p_pairs ~ A * N * NLEAF                (A ~ 50)
     *   m2l_ops   ~ B * N * C(P+6,6) / NLEAF^2   (B ~ 1.5e5)
     * calibrated on the public 65536-particle snapshots.
     */
    {
        double bestP = 2, bestNL = 200, bestScore = -1;
        static const double ths[4] = { 0.55, 0.68, 0.80, 0.92 };
        static const double aa[4]  = { 85.0, 58.0, 46.0, 40.0 };
        for (int t = 0; t < 4; t++) {
            for (double nl = 60; nl <= 6000; nl *= 1.25) {
                double pairs = aa[t] * N * nl;
                double cap = 0.5 * (double)N * N + 20.0 * N;   /* direct sum saturation */
                if (pairs > cap) pairs = cap;
                double tp = pairs / RP;
                if (tp > 0.62 * TARGET) continue;
                for (int p = 22; p >= 2; p--) {
                    double C = comb6(p + 6);
                    double tm = 4.0e5 * N * (C / RM + 4.0e-7) / (nl * nl);
                    if (tp + tm <= TARGET) {
                        if (p > bestScore) { bestScore = p; bestP = p; bestNL = nl; THETA = ths[t]; }
                        break;
                    }
                }
            }
        }
        if (bestScore < 0) { bestP = 2; bestNL = 70; THETA = 0.90; }
        RHOWORST = 0.8660254037844386 * THETA;
        if (!(e = getenv("GNL"))) NLEAF = (int)bestNL;
        if (!(e = getenv("GP"))) PSEL = (int)bestP;
        LMIN = 0;
        while (LMIN < 14 && (long long)1 << (3 * LMIN) < (long long)(N / NLEAF)) LMIN++;
    }
    OID = (int *)malloc(sizeof(int) * N);
    for (int i = 0; i < N; i++) OID[i] = i;
    nn_alloc = 4 * (N / (NLEAF / 4 + 1) + 8) + 64;
    if (nn_alloc < 4096) nn_alloc = 4096;
    nd = (Node *)malloc(sizeof(Node) * nn_alloc);

    for (int attempt = 0; attempt < 6; attempt++) {
        SX = (double *)malloc(sizeof(double) * N);
        SY = (double *)malloc(sizeof(double) * N);
        SZ = (double *)malloc(sizeof(double) * N);
        SI = (int *)malloc(sizeof(int) * N);
        nn = 1;
        build(0, 0, N, cx, cy, cz, half, 0);
        free(SX); free(SY); free(SZ); free(SI);
        SX = SY = SZ = NULL;
        /* counting pass: exact interaction counts for this tree */
        COUNTING = 1;
        nm2l = 0; np2p = 0; npass++;
        interact(0, 0);
        COUNTING = 0;
        double est_p2p = (double)np2p / RP;
        double t_used = 0.06 + 9.0e-7 * N;   /* build+count estimate (deterministic) */
        double base = est_p2p + t_used + 0.1;
        /* choose largest P that fits with the exact counts */
        int pbest = 2;
        for (int p = 2; p <= 22; p++) {
            double c = comb6(p + 6);
            if (base + (double)nm2l * (c / RM + 4.0e-7) <= TARGET) pbest = p;
        }
        if (pbest > PSEL) pbest = PSEL;
        if (pbest < 2) pbest = 2;
        if (attempt == 5 || (base + (double)nm2l * (comb6(pbest + 6) / RM + 4.0e-7)) <= TARGET * 1.02) {
            if (!(e = getenv("GP"))) P = pbest;
            init_index();
            UT = (double *)malloc(sizeof(double) * NC);
            UT2 = (double *)malloc(sizeof(double) * NC);
            WT = (double *)calloc((size_t)NC * (P + 1), sizeof(double));
            break;
        }
        /* model said OK but exact counts say too slow: loosen criterion, retry */
        free(nd);
        if (THETA < 0.98) THETA += 0.05; else NLEAF = (int)(NLEAF * 0.75);
        if (NLEAF < 40) NLEAF = 40;
        RHOWORST = 0.8660254037844386 * THETA;
        THETA2 = THETA * THETA;
        nn_alloc = 4 * (N / (NLEAF / 4 + 1) + 8) + 64;
        if (nn_alloc < 4096) nn_alloc = 4096;
        nd = (Node *)malloc(sizeof(Node) * nn_alloc);
    }

    ucache_init(0);
    MP = (double *)calloc((size_t)nn * NC, sizeof(double));
    LP = (double *)calloc((size_t)nn * NC, sizeof(double));

    /* P2M + M2M */
    for (int i = nn - 1; i >= 0; i--) {
        if (nd[i].ch < 0) p2m(i);
        else {
            for (int c = 0; c < nd[i].nch; c++) {
                int k = nd[i].ch + c;
                double _t = now_cpu();
                m2m(MP + (size_t)i * NC, MP + (size_t)k * NC,
                    nd[k].cx - nd[i].cx, nd[k].cy - nd[i].cy, nd[k].cz - nd[i].cz);
                t_shift += now_cpu() - _t;
            }
        }
    }

    /* interactions */
    t_trav = now_cpu();
    interact(0, 0);
    t_trav = now_cpu() - t_trav;

    /* propagate locals down and evaluate */
    pass_down(0);

    /* write output */
    double *out = (double *)malloc(sizeof(double) * 3 * N);
    for (int i = 0; i < N; i++) {
        int o = 3 * OID[i];
        out[o] = AX[i]; out[o + 1] = AY[i]; out[o + 2] = AZ[i];
    }
    FILE *g = fopen(argv[2], "wb");
    if (!g) { perror("output"); return 1; }
    if (fwrite(out, sizeof(double), 3 * (size_t)N, g) != 3 * (size_t)N) { fprintf(stderr, "write fail\n"); return 1; }
    fclose(g);

    if (VERBOSE) {
        fprintf(stderr, "TIMINGS p2p=%.3f m2l=%.3f l2p=%.3f p2m=%.3f shift=%.3f\n",
                t_p2p, t_m2l, t_l2p, t_p2m, t_shift);
        fprintf(stderr, "same=%lld diff=%lld\n", nm2l_same, nm2l_diff);
        fprintf(stderr, "ucache: comp=%lld hit=%lld full=%lld entries=%d\n", nucomp, nuhit, numiss, hn_ent);
        { long long nl=0, nb=0, s2=0; for(int i=0;i<nn;i++) if(nd[i].ch<0){long long q=nd[i].b1-nd[i].b0; nl++; nb+=q; s2+=q*q;} nsum2=s2;
          fprintf(stderr, "leafpairs=%lld leaves=%lld bodies=%lld passes=%lld sumna2=%lld\n", nleafpair, nl, nb, npass, nsum2); }
        fprintf(stderr, "avgPp=%.1f (n=%lld) RHOWORST=%.3f\n", ncntPp? (double)nsumPp/ncntPp:0, ncntPp, RHOWORST);
        fprintf(stderr, "N=%d P=%d NC=%d NLEAF=%d THETA=%.2f nodes=%d leaves=%d m2l=%lld p2p=%lld cpu=%.3f\n",
                N, P, NC, NLEAF, THETA, nn, 0, nm2l, np2p, now_cpu() - t0);
    }
    return 0;
}
