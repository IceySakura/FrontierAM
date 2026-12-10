/*
 * Gravitational acceleration of a galaxy snapshot.
 *
 * Adaptive octree fast-multipole method (dual tree walk) with Cartesian
 * multipole / local expansions of order P, direct summation for the near
 * field, and AVX2 kernels.  All work is single threaded.
 *
 * build:  gcc -O3 -march=native -ffast-math -funroll-loops -o solve solve.c -lm
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#define EPS2 (0.01 * 0.01)
#define MAXP 24

static double cpu_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ------------------------------------------------------------------ */
/* particles (Morton order)                                            */
/* ------------------------------------------------------------------ */
static int N;
static double *X, *Y, *Z, *MS;
static double *AX, *AY, *AZ;
static int *PERM;
static uint64_t *CODE;
static double ROOTC[3], ROOTH;
static int EQM = 1;
static double PMASS = 1.0;

/* ------------------------------------------------------------------ */
/* tree                                                                */
/* ------------------------------------------------------------------ */
typedef struct {
    int start, end, parent, level, leaf;
    int child[8], nchild;
    double cx, cy, cz, half;
} Node;
static Node *ND;
static int NND, CAPND;

static int new_node(void)
{
    if (NND == CAPND) {
        CAPND = CAPND ? CAPND * 2 : 4096;
        ND = realloc(ND, sizeof(Node) * (size_t)CAPND);
    }
    Node *n = &ND[NND];
    n->nchild = 0;
    for (int c = 0; c < 8; c++) n->child[c] = -1;
    return NND++;
}

static int NLEAF = 192;

static int build_node(int lo, int hi, int level, int parent,
                      double cx, double cy, double cz, double half)
{
    /* collapse single-child chains */
    while (hi - lo > NLEAF && level < 21) {
        int shift = 3 * (20 - level);
        int c0 = (int)((CODE[lo] >> shift) & 7);
        int all = 1;
        for (int i = lo + 1; i < hi; i++)
            if ((int)((CODE[i] >> shift) & 7) != c0) { all = 0; break; }
        if (!all) break;
        double h2 = half * 0.5;
        cx += ((c0 & 4) ? h2 : -h2);
        cy += ((c0 & 2) ? h2 : -h2);
        cz += ((c0 & 1) ? h2 : -h2);
        half = h2;
        level++;
    }
    int id = new_node();
    ND[id].start = lo; ND[id].end = hi; ND[id].parent = parent;
    ND[id].level = level; ND[id].leaf = 1;
    ND[id].cx = cx; ND[id].cy = cy; ND[id].cz = cz; ND[id].half = half;
    if (hi - lo <= NLEAF || level >= 21) return id;
    int shift = 3 * (20 - level);
    int pos = lo;
    double h2 = half * 0.5;
    for (int c = 0; c < 8; c++) {
        int e = pos;
        while (e < hi && (int)((CODE[e] >> shift) & 7) == c) e++;
        if (e > pos) {
            int ch = build_node(pos, e, level + 1, id,
                                cx + ((c & 4) ? h2 : -h2),
                                cy + ((c & 2) ? h2 : -h2),
                                cz + ((c & 1) ? h2 : -h2), h2);
            ND[id].child[c] = ch;
            ND[id].nchild++;
            ND[id].leaf = 0;
        }
        pos = e;
        if (pos >= hi) break;
    }
    return id;
}

/* ------------------------------------------------------------------ */
/* coefficient layout                                                  */
/* coefficient (i,j,k) with i+j+k<=P lives at RS[i*PM1+j]+k; the row   */
/* (i,j) has padded length RL (multiple of 4, zero padded).            */
/* ------------------------------------------------------------------ */
static int P, PM1, K1;
static int *RS, *RL, *RKS, *RKL;
static int NMOM, NKER;
static double *KER, *SHF;
static int NBETA, *B1, *B2, *B3, *BIDX;
static int LENS[MAXP + 8];
/* (n,i) row layout used for the M2L source moments and the kernel:
   row (n,i) holds the elements (i,j,k) with i+j+k=n, j=0..n-i, k=n-i-j.
   Rows are ordered by n so that any truncation order p is a prefix.        */
static int W1;
static int NMOMSH;
static int *ROFF, *RLEN;          /* moments: row (n,i) */
static int *RKOFF, *RKLEN;        /* kernel:  row (n,i), extra padding */
static int *KBASE, *KLEN;         /* kernel rows with a uniform stride per i */
static double *MOMSH, *KERSH;
static int NBG, *BG1, *BG2, *BGN;
static int TRACELESS = 0;
static double INV[MAXP + 8];

static void layout(int p)
{
    P = p; PM1 = p + 1; K1 = 2 * p + 1;
    free(RS); free(RL); free(RKS); free(RKL);
    RS = malloc(sizeof(int) * PM1 * PM1);
    RL = malloc(sizeof(int) * PM1 * PM1);
    RKS = malloc(sizeof(int) * K1 * K1);
    RKL = malloc(sizeof(int) * K1 * K1);
    int off = 0;
    /* rows ordered by s = i+j so that all rows of one s share the same padded length */
    for (int ss = 0; ss <= p; ss++) {
        int len = ((p - ss + 1) + 3) / 4 * 4;
        LENS[ss] = len;
        for (int i = 0; i <= ss; i++) {
            int j = ss - i;
            RS[i * PM1 + j] = off;
            RL[i * PM1 + j] = len;
            off += len;
        }
    }
    NMOM = off;
    off = 0;
    for (int i = 0; i <= 2 * p; i++)
        for (int j = 0; j <= 2 * p - i; j++) {
            RKS[i * K1 + j] = off;
            int len = ((2 * p - i - j + 1) + 3) / 4 * 4 + 12;
            RKL[i * K1 + j] = len;
            off += len;
        }
    NKER = off;
    KER = realloc(KER, sizeof(double) * (size_t)NKER);
    memset(KER, 0, sizeof(double) * (size_t)NKER);
    SHF = realloc(SHF, sizeof(double) * (size_t)NMOM);

    free(B1); free(B2); free(B3); free(BIDX);
    int cap = PM1 * PM1 * PM1;
    B1 = malloc(sizeof(int) * cap);
    B2 = malloc(sizeof(int) * cap);
    B3 = malloc(sizeof(int) * cap);
    BIDX = malloc(sizeof(int) * cap);
    NBETA = 0;
    for (int b1 = 0; b1 <= p; b1++)
        for (int b2 = 0; b2 <= p - b1; b2++)
            for (int b3 = 0; b3 <= p - b1 - b2; b3++) {
                if (TRACELESS && b3 > 1) continue;
                B1[NBETA] = b1; B2[NBETA] = b2; B3[NBETA] = b3;
                BIDX[NBETA] = RS[b1 * PM1 + b2] + b3;
                NBETA++;
            }
    free(ROFF); free(RLEN); free(RKOFF); free(RKLEN);
    W1 = 2 * p + 1;
    ROFF = malloc(sizeof(int) * W1 * W1);
    RLEN = malloc(sizeof(int) * W1 * W1);
    RKOFF = malloc(sizeof(int) * W1 * W1);
    RKLEN = malloc(sizeof(int) * W1 * W1);
    free(KBASE); free(KLEN);
    KBASE = malloc(sizeof(int) * W1);
    KLEN = malloc(sizeof(int) * W1);
    { int o = 0, ok = 0;
      for (int n = 0; n <= 2 * p; n++)
          for (int i = 0; i <= n; i++) {
              ROFF[n * W1 + i] = o;
              int len = ((n - i + 1) + 3) / 4 * 4;
              RLEN[n * W1 + i] = len;
              o += len;
          }
      for (int i = 0; i <= 2 * p; i++) {
          int l = ((2 * p - i + 1) + 3) / 4 * 4 + 8;
          KBASE[i] = ok; KLEN[i] = l;
          ok += (2 * p - i + 1) * l;
      }
      for (int n = 0; n <= 2 * p; n++)
          for (int i = 0; i <= n; i++) {
              RKOFF[n * W1 + i] = KBASE[i] + (n - i) * KLEN[i];
              RKLEN[n * W1 + i] = KLEN[i];
          }
      NKER = ok;
      KERSH = realloc(KERSH, sizeof(double) * (size_t)ok);
      memset(KERSH, 0, sizeof(double) * (size_t)ok);
      NMOMSH = ROFF[(p + 1) * W1];
    }
    free(BG1); free(BG2); free(BGN);
    BG1 = malloc(sizeof(int) * PM1 * PM1);
    BG2 = malloc(sizeof(int) * PM1 * PM1);
    BGN = malloc(sizeof(int) * PM1 * PM1);
    NBG = 0;
    for (int b1 = 0; b1 <= p; b1++)
        for (int b2 = 0; b2 <= p - b1; b2++) {
            BG1[NBG] = b1; BG2[NBG] = b2; BGN[NBG] = p - b1 - b2 + 1;
            NBG++;
        }
    for (int i = 0; i < MAXP + 8; i++) INV[i] = 1.0 / (double)i;
}

static inline double hsum256(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, sh));
}

/* ------------------------------------------------------------------ */
/* expansions                                                          */
/* ------------------------------------------------------------------ */
static double *MOM, *LOC;

static void p2m(int id)
{
    const Node *nd = &ND[id];
    double *M = MOM + (size_t)id * NMOM;
    memset(M, 0, sizeof(double) * (size_t)NMOM);
    double e1[MAXP + 8], e2[MAXP + 8], e3[MAXP + 8];
    for (int p = nd->start; p < nd->end; p++) {
        double m = EQM ? 1.0 : MS[p];
        double y1 = -(X[p] - nd->cx), y2 = -(Y[p] - nd->cy), y3 = -(Z[p] - nd->cz);
        e1[0] = e2[0] = e3[0] = m;
        for (int i = 1; i <= P; i++) {
            e1[i] = e1[i - 1] * y1 * INV[i];
            e2[i] = e2[i - 1] * y2 * INV[i];
            e3[i] = e3[i - 1] * y3 * INV[i];
        }
        for (int k = P + 1; k < P + 8; k++) e3[k] = 0.0;
        for (int i = 0; i <= P; i++) {
            double f1 = e1[i];
            for (int j = 0; j <= P - i; j++) {
                double f = f1 * e2[j];
                double *row = M + RS[i * PM1 + j];
                int len = P - i - j + 1;
                for (int k = 0; k < len; k++) row[k] += f * e3[k];
            }
        }
    }
}

static void shift_coeffs(double d1, double d2, double d3, int neg)
{
    double e1[MAXP + 8], e2[MAXP + 8], e3[MAXP + 8];
    if (neg) { d1 = -d1; d2 = -d2; d3 = -d3; }
    e1[0] = e2[0] = e3[0] = 1.0;
    for (int i = 1; i <= P; i++) {
        e1[i] = e1[i - 1] * d1 * INV[i];
        e2[i] = e2[i - 1] * d2 * INV[i];
        e3[i] = e3[i - 1] * d3 * INV[i];
    }
    for (int k = P + 1; k < P + 8; k++) e3[k] = 0.0;
    for (int i = 0; i <= P; i++)
        for (int j = 0; j <= P - i; j++) {
            double f = e1[i] * e2[j];
            double *s = SHF + RS[i * PM1 + j];
            int len = P - i - j + 1, plen = RL[i * PM1 + j];
            for (int k = 0; k < len; k++) s[k] = f * e3[k];
            for (int k = len; k < plen; k++) s[k] = 0.0;
        }
}

/* parent moments += shifted child moments */
static void m2m(int par, int ch)
{
    double d1 = ND[ch].cx - ND[par].cx, d2 = ND[ch].cy - ND[par].cy, d3 = ND[ch].cz - ND[par].cz;
    shift_coeffs(d1, d2, d3, 1);
    double *Mp = MOM + (size_t)par * NMOM;
    const double *Mc = MOM + (size_t)ch * NMOM;
    for (int i = 0; i <= P; i++)
        for (int j = 0; j <= P - i; j++) {
            double *out = Mp + RS[i * PM1 + j];
            int len = P - i - j + 1;
            for (int i2 = 0; i2 <= i; i2++)
                for (int j2 = 0; j2 <= j; j2++) {
                    const double *a = Mc + RS[i2 * PM1 + j2];
                    const double *s = SHF + RS[(i - i2) * PM1 + (j - j2)];
                    for (int k2 = 0; k2 < len; k2++) {
                        double av = a[k2];
                        double *o = out + k2;
                        int n = len - k2;
                        for (int t = 0; t < n; t++) o[t] += av * s[t];
                    }
                }
        }
}

/* child locals += shifted parent locals */
static void l2l(int par, int ch)
{
    double d1 = ND[ch].cx - ND[par].cx, d2 = ND[ch].cy - ND[par].cy, d3 = ND[ch].cz - ND[par].cz;
    shift_coeffs(d1, d2, d3, 0);
    const double *Lp = LOC + (size_t)par * NMOM;
    double *Lc = LOC + (size_t)ch * NMOM;
    for (int i = 0; i <= P; i++)
        for (int j = 0; j <= P - i; j++) {
            double *out = Lc + RS[i * PM1 + j];
            int len = P - i - j + 1;
            for (int i2 = i; i2 <= P; i2++)
                for (int j2 = j; j2 <= P - i2; j2++) {
                    const double *a = Lp + RS[i2 * PM1 + j2];
                    const double *s = SHF + RS[(i2 - i) * PM1 + (j2 - j)];
                    int l2 = P - i2 - j2 + 1;
                    for (int k = 0; k < len; k++) {
                        int n = l2 - k;
                        if (n <= 0) break;
                        double sum = 0.0;
                        const double *aa = a + k;
                        for (int t = 0; t < n; t++) sum += aa[t] * s[t];
                        out[k] += sum;
                    }
                }
        }
}

/* kernel D^gamma(1/|r|), |gamma|<=2p, in the (n,i) row layout.
   Recurrence (from R^2 d_i f = -x_i f, f = 1/sqrt(r^2+eps^2)):
   R^2 T[i][j][k] = -(2i-1) x T[i-1][j][k] - (i-1)^2 T[i-2][j][k]
                    - 2j y T[i][j-1][k] - 2k z T[i][j][k-1]
                    - j(j-1) T[i][j-2][k] - k(k-1) T[i][j][k-2]            */
static void kernel(double dx, double dy, double dz, int p)
{
    double r2 = dx * dx + dy * dy + dz * dz + EPS2;
    double ib = 1.0 / r2;
    int P2 = 2 * p;
    KERSH[RKOFF[0]] = sqrt(ib);
    for (int n = 1; n <= P2; n++) {
        for (int i = 0; i <= n; i++) {
            double *row = KERSH + RKOFF[n * W1 + i];
            int len = n - i + 1, plen = RKLEN[n * W1 + i];
            const double *C = KERSH + RKOFF[(n - 1) * W1 + i];
            const double *D = (n >= 2) ? KERSH + RKOFF[(n - 2) * W1 + i] : NULL;
            if (i >= 1) {
                const double *A = KERSH + RKOFF[(n - 1) * W1 + (i - 1)];
                const double *B = (i >= 2 && n >= 2) ? KERSH + RKOFF[(n - 2) * W1 + (i - 2)] : NULL;
                double c1 = -(2.0 * i - 1) * dx, c2 = (double)(i - 1) * (i - 1);
                for (int j = 0; j < len; j++) {
                    int k = n - i - j;
                    double s = c1 * A[j];
                    if (B) s -= c2 * B[j];
                    if (j >= 1) s -= 2.0 * j * dy * C[j - 1];
                    if (k >= 1) s -= 2.0 * k * dz * C[j];
                    if (D && j >= 2) s -= (double)j * (j - 1) * D[j - 2];
                    if (D && k >= 2) s -= (double)k * (k - 1) * D[j];
                    row[j] = s * ib;
                }
            } else {
                for (int j = 0; j < len; j++) {
                    int k = n - j;
                    double s;
                    if (j >= 1) {
                        s = -(2.0 * j - 1) * dy * C[j - 1];
                        if (D && j >= 2) s -= (double)(j - 1) * (j - 1) * D[j - 2];
                        if (k >= 1) s -= 2.0 * k * dz * C[j];
                        if (D && k >= 2) s -= (double)k * (k - 1) * D[j];
                    } else {
                        s = -(2.0 * k - 1) * dz * C[0];
                        if (D && k >= 2) s -= (double)(k - 1) * (k - 1) * D[0];
                    }
                    row[j] = s * ib;
                }
            }
            for (int j = len; j < plen; j++) row[j] = 0.0;
        }
    }
}

/* L[beta] += sum_alpha M[alpha] K[alpha+beta], order p */
static inline void m2l_core(const double *M, double *L, int p)
{
    for (int g = 0; g < NBG; g++) {
        int b1 = BG1[g], b2 = BG2[g];
        int nb = p - b1 - b2 + 1;
        if (nb <= 0) continue;
        int base = RS[b1 * PM1 + b2];
        int b3 = 0;
        for (; b3 + 8 <= nb; b3 += 8) {
            int m0 = b1 + b2 + b3;
            __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int n = 0; n <= p; n++) {
                for (int i = 0; i <= n; i++) {
                    const double *m = M + ROFF[n * W1 + i];
                    int len = RLEN[n * W1 + i];
                    const double *k = KERSH + KBASE[i + b1] + (n + m0 - i - b1) * KLEN[i + b1] + b2;
                    int kl = KLEN[i + b1];
                    for (int t = 0; t < len; t += 4) {
                        __m256d mv = _mm256_loadu_pd(m + t);
                        a0 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + t), a0);
                        a1 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + kl + t), a1);
                        a2 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 2 * kl + t), a2);
                        a3 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 3 * kl + t), a3);
                        a4 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 4 * kl + t), a4);
                        a5 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 5 * kl + t), a5);
                        a6 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 6 * kl + t), a6);
                        a7 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 7 * kl + t), a7);
                    }
                }
            }
            L[base + b3] += hsum256(a0);
            L[base + b3 + 1] += hsum256(a1);
            L[base + b3 + 2] += hsum256(a2);
            L[base + b3 + 3] += hsum256(a3);
            L[base + b3 + 4] += hsum256(a4);
            L[base + b3 + 5] += hsum256(a5);
            L[base + b3 + 6] += hsum256(a6);
            L[base + b3 + 7] += hsum256(a7);
        }
        for (; b3 + 4 <= nb; b3 += 4) {
            int m0 = b1 + b2 + b3;
            __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
            for (int n = 0; n <= p; n++) {
                for (int i = 0; i <= n; i++) {
                    const double *m = M + ROFF[n * W1 + i];
                    int len = RLEN[n * W1 + i];
                    const double *k = KERSH + KBASE[i + b1] + (n + m0 - i - b1) * KLEN[i + b1] + b2;
                    int kl = KLEN[i + b1];
                    for (int t = 0; t < len; t += 4) {
                        __m256d mv = _mm256_loadu_pd(m + t);
                        a0 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + t), a0);
                        a1 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + kl + t), a1);
                        a2 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 2 * kl + t), a2);
                        a3 = _mm256_fmadd_pd(mv, _mm256_loadu_pd(k + 3 * kl + t), a3);
                    }
                }
            }
            L[base + b3] += hsum256(a0);
            L[base + b3 + 1] += hsum256(a1);
            L[base + b3 + 2] += hsum256(a2);
            L[base + b3 + 3] += hsum256(a3);
        }
        for (; b3 < nb; b3++) {
            int m0 = b1 + b2 + b3;
            __m256d a0 = _mm256_setzero_pd();
            for (int n = 0; n <= p; n++) {
                for (int i = 0; i <= n; i++) {
                    const double *m = M + ROFF[n * W1 + i];
                    int len = RLEN[n * W1 + i];
                    const double *k = KERSH + KBASE[i + b1] + (n + m0 - i - b1) * KLEN[i + b1] + b2;
                    for (int t = 0; t < len; t += 4)
                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(m + t), _mm256_loadu_pd(k + t), a0);
                }
            }
            L[base + b3] += hsum256(a0);
        }
    }
}

/* locals of a += translated moments of b */
static void m2l(int a, int b, double dx, double dy, double dz, int p)
{
    kernel(dx, dy, dz, p);
    m2l_core(MOMSH + (size_t)b * NMOMSH, LOC + (size_t)a * NMOM, p);
}

/* mutual M2L: locals of a += moments of b, and locals of b += moments of a */
static void m2l_pair(int a, int b, double dx, double dy, double dz, int p)
{
    kernel(dx, dy, dz, p);
    m2l_core(MOMSH + (size_t)b * NMOMSH, LOC + (size_t)a * NMOM, p);
    /* K_gamma(-r) = (-1)^|gamma| K_gamma(r) */
    int P2 = 2 * p;
    for (int n = 0; n <= P2; n++)
        for (int i = 0; i <= n; i++) {
            double *r = KERSH + RKOFF[n * W1 + i];
            int len = n - i + 1, plen = RKLEN[n * W1 + i];
            double sg = (n & 1) ? -1.0 : 1.0;         /* all elements of row (n,i) have |gamma| = n */
            for (int j = 0; j < len; j++) r[j] *= sg;
        }
    m2l_core(MOMSH + (size_t)a * NMOMSH, LOC + (size_t)b * NMOM, p);
}

/* reconstruct the harmonic (trace free) components with b3>=2 */
static void reconstruct(int a)
{
    double *L = LOC + (size_t)a * NMOM;
    for (int b3 = 2; b3 <= P; b3++)
        for (int b1 = 0; b1 <= P - b3; b1++)
            for (int b2 = 0; b2 <= P - b3 - b1; b2++) {
                double v = -L[RS[(b1 + 2) * PM1 + b2] + (b3 - 2)]
                           - L[RS[b1 * PM1 + (b2 + 2)] + (b3 - 2)];
                L[RS[b1 * PM1 + b2] + b3] = v;
            }
}

/* local expansion -> particles of leaf a */
static void l2p(int id)
{
    const Node *nd = &ND[id];
    const double *L = LOC + (size_t)id * NMOM;
    for (int p = nd->start; p < nd->end; p++) {
        double z1 = X[p] - nd->cx, z2 = Y[p] - nd->cy, z3 = Z[p] - nd->cz;
        double W[MAXP + 2], W2[MAXP + 2], W3[MAXP + 2];
        for (int i = 0; i <= P; i++) {
            int jn = P - i;
            double w = 0.0, w2 = 0.0, w3 = 0.0;
            for (int j = jn; j >= 0; j--) {
                const double *row = L + RS[i * PM1 + j];
                int n = P - i - j;
                double u = row[n];
                for (int k = n - 1; k >= 0; k--) u = row[k] + u * z3 * INV[k + 1];
                double dv = (n >= 1) ? row[n] : 0.0;
                for (int k = n - 1; k >= 1; k--) dv = row[k] + dv * z3 * INV[k];
                double zj = z2 * INV[j + 1];
                w = u + w * zj;
                w3 = dv + w3 * zj;
                if (j >= 1) w2 = u + w2 * z2 * INV[j];
            }
            W[i] = w; W2[i] = w2; W3[i] = w3;
        }
        double q = 0.0, q2 = 0.0, q3 = 0.0, d1 = 0.0;
        for (int i = P; i >= 0; i--) {
            double zi = z1 * INV[i + 1];
            q = W[i] + q * zi;
            q2 = W2[i] + q2 * zi;
            q3 = W3[i] + q3 * zi;
            if (i >= 1) d1 = W[i] + d1 * z1 * INV[i];
        }
        AX[p] += d1;      /* a = +grad(Phi) with Phi = sum m_j/|x-x_j| */
        AY[p] += q2;
        AZ[p] += q3;
    }
}

/* ------------------------------------------------------------------ */
/* direct summation                                                    */
/* ------------------------------------------------------------------ */
static void p2p(int a, int b)
{
    int a0 = ND[a].start, a1 = ND[a].end, b0 = ND[b].start, b1 = ND[b].end;
    const __m256d eps2 = _mm256_set1_pd(EPS2), one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5), three_halves = _mm256_set1_pd(1.5);
    for (int i = a0; i < a1; i++) {
        __m256d xi = _mm256_set1_pd(X[i]), yi = _mm256_set1_pd(Y[i]), zi = _mm256_set1_pd(Z[i]);
        __m256d sx = _mm256_setzero_pd(), sy = _mm256_setzero_pd(), sz = _mm256_setzero_pd();
        int j = b0;
        for (; j + 4 <= b1; j += 4) {
            __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(X + j), xi);
            __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(Y + j), yi);
            __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(Z + j), zi);
            __m256d r2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_fmadd_pd(dz, dz, eps2)));
            __m256d inv = _mm256_div_pd(one, _mm256_mul_pd(r2, _mm256_sqrt_pd(r2)));
            if (!EQM) inv = _mm256_mul_pd(inv, _mm256_loadu_pd(MS + j));
            sx = _mm256_fmadd_pd(dx, inv, sx);
            sy = _mm256_fmadd_pd(dy, inv, sy);
            sz = _mm256_fmadd_pd(dz, inv, sz);
        }
        double tx = hsum256(sx), ty = hsum256(sy), tz = hsum256(sz);
        double x0 = X[i], y0 = Y[i], z0 = Z[i];
        for (; j < b1; j++) {
            double dx = X[j] - x0, dy = Y[j] - y0, dz = Z[j] - z0;
            double r2 = dx * dx + dy * dy + dz * dz + EPS2;
            double inv = 1.0 / (r2 * sqrt(r2));
            if (!EQM) inv *= MS[j];
            tx += dx * inv; ty += dy * inv; tz += dz * inv;
        }
        AX[i] += tx; AY[i] += ty; AZ[i] += tz;
    }
}

/* ------------------------------------------------------------------ */
/* dual tree walk                                                      */
/* ------------------------------------------------------------------ */
static double TM_M2L = 0, TM_P2P = 0, TM_L2L = 0, TM_L2P = 0, TM_WALK = 0;
static int SKIP_P2P = 0;
static int DRY = 1;
static long CNT_M2L = 0, CNT_P2P = 0;
static double CNT_P2PC = 0.0;
static double MACC = 2.0;

static int ANC[32];
static double ORDK = 1.1;
static int PCUR = 0;

/* truncation order for a source cell of half-size hm at squared distance r2:
   keeps the error at the level of the (0.87/MACC)^(P+1) worst case */
static inline int order_for(double r2, double hm)
{
    double ratio = sqrt(r2) / (2.0 * hm);
    if (ratio <= 2.02) return PCUR;
    double pp = (double)(P + 1) * ORDK / log(ratio / 0.87);
    int q = (int)pp - 1;
    if (q < 4) q = 4;
    if (q < P / 2) q = P / 2;
    if (q > P) q = P;
    if (q > PCUR) q = PCUR;
    return q;
}

static void set_anc(int a)
{
    for (int i = 0; i < 32; i++) ANC[i] = -1;
    int p = a;
    while (p >= 0) { ANC[ND[p].level] = p; p = ND[p].parent; }
}

static void walk(int a, int b)
{
    const Node *na = &ND[a], *nb = &ND[b];
    int l = nb->level;
    if (l <= na->level) {
        int t = ANC[l];
        if (t >= 0) {
            const Node *nt = &ND[t];
            double dx = nt->cx - nb->cx, dy = nt->cy - nb->cy, dz = nt->cz - nb->cz;
            double r2 = dx * dx + dy * dy + dz * dz;
            double hm = nt->half > nb->half ? nt->half : nb->half;
            double crit = MACC * 2.0 * hm;
            if (r2 > crit * crit) {
                if (t == a && a < b) { CNT_M2L += 2; if (!DRY) m2l_pair(a, b, dx, dy, dz, order_for(r2, hm)); }
                return;               /* covered by the ancestor t */
            }
        }
        if (l == na->level && !na->leaf) return;   /* deeper cells: handled by descendants */
    } else {
        if (!na->leaf) return;
        double dx = na->cx - nb->cx, dy = na->cy - nb->cy, dz = na->cz - nb->cz;
        double r2 = dx * dx + dy * dy + dz * dz;
        double hm = na->half > nb->half ? na->half : nb->half;
        double crit = MACC * 2.0 * hm;
        if (r2 > crit * crit) { CNT_M2L++; if (!DRY) m2l(a, b, dx, dy, dz, order_for(r2, hm)); return; }
    }
    if (nb->leaf) {
        if (na->leaf) { CNT_P2P++; CNT_P2PC += (double)(na->end - na->start) * (double)(nb->end - nb->start); if (!DRY && !SKIP_P2P) p2p(a, b); }
        return;
    }
    for (int c = 0; c < 8; c++) {
        int ch = nb->child[c];
        if (ch >= 0) walk(a, ch);
    }
}

/* ------------------------------------------------------------------ */
/* input / output                                                      */
/* ------------------------------------------------------------------ */
static void read_input(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    N = (int)(sz / 32);
    X = malloc(sizeof(double) * (size_t)N);
    Y = malloc(sizeof(double) * (size_t)N);
    Z = malloc(sizeof(double) * (size_t)N);
    MS = malloc(sizeof(double) * (size_t)N);
    AX = calloc((size_t)N, sizeof(double));
    AY = calloc((size_t)N, sizeof(double));
    AZ = calloc((size_t)N, sizeof(double));
    PERM = malloc(sizeof(int) * (size_t)N);
    int chunk = 1 << 16;
    double *buf = malloc(sizeof(double) * 4 * chunk);
    int got = 0;
    while (got < N) {
        int n = (N - got < chunk) ? (N - got) : chunk;
        if (fread(buf, 32, n, f) != (size_t)n) { fprintf(stderr, "short read\n"); exit(1); }
        for (int i = 0; i < n; i++) {
            MS[got + i] = buf[4 * i];
            X[got + i] = buf[4 * i + 1];
            Y[got + i] = buf[4 * i + 2];
            Z[got + i] = buf[4 * i + 3];
        }
        got += n;
    }
    free(buf);
    fclose(f);
    EQM = 1;
    PMASS = MS[0];
    for (int i = 1; i < N; i++)
        if (fabs(MS[i] - PMASS) > 1e-12 * fabs(PMASS)) { EQM = 0; break; }
}

static inline uint64_t spread21(uint32_t v)
{
    uint64_t x = v & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}

static void morton_sort(void)
{
    double xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
    for (int i = 1; i < N; i++) {
        if (X[i] < xmin) xmin = X[i];
        if (X[i] > xmax) xmax = X[i];
        if (Y[i] < ymin) ymin = Y[i];
        if (Y[i] > ymax) ymax = Y[i];
        if (Z[i] < zmin) zmin = Z[i];
        if (Z[i] > zmax) zmax = Z[i];
    }
    double size = xmax - xmin;
    if (ymax - ymin > size) size = ymax - ymin;
    if (zmax - zmin > size) size = zmax - zmin;
    if (size <= 0) size = 1.0;
    double cx = 0.5 * (xmin + xmax), cy = 0.5 * (ymin + ymax), cz = 0.5 * (zmin + zmax);
    double scale = (double)(1 << 21) / size;
    CODE = malloc(sizeof(uint64_t) * (size_t)N);
    int *idx = malloc(sizeof(int) * (size_t)N);
    int *tmp = malloc(sizeof(int) * (size_t)N);
    uint64_t *ctmp = malloc(sizeof(uint64_t) * (size_t)N);
    for (int i = 0; i < N; i++) {
        double ux = (X[i] - cx + 0.5 * size) * scale;
        double uy = (Y[i] - cy + 0.5 * size) * scale;
        double uz = (Z[i] - cz + 0.5 * size) * scale;
        if (ux < 0) ux = 0;
        if (ux > 2097151.0) ux = 2097151.0;
        if (uy < 0) uy = 0;
        if (uy > 2097151.0) uy = 2097151.0;
        if (uz < 0) uz = 0;
        if (uz > 2097151.0) uz = 2097151.0;
        CODE[i] = (spread21((uint32_t)ux) << 2) | (spread21((uint32_t)uy) << 1) | spread21((uint32_t)uz);
        idx[i] = i;
    }
    int *cnt = malloc(sizeof(int) * (1 << 21));
    for (int pass = 0; pass < 3; pass++) {
        int sh = 21 * pass;
        memset(cnt, 0, sizeof(int) * (1 << 21));
        for (int i = 0; i < N; i++) cnt[(CODE[i] >> sh) & 0x1fffff]++;
        int sum = 0;
        for (int b = 0; b < (1 << 21); b++) { int c = cnt[b]; cnt[b] = sum; sum += c; }
        for (int i = 0; i < N; i++) {
            int b = (int)((CODE[i] >> sh) & 0x1fffff);
            int t = cnt[b]++;
            tmp[t] = idx[i];
            ctmp[t] = CODE[i];
        }
        memcpy(idx, tmp, sizeof(int) * (size_t)N);
        memcpy(CODE, ctmp, sizeof(uint64_t) * (size_t)N);
    }
    free(cnt);
    double *nx = malloc(sizeof(double) * (size_t)N);
    double *ny = malloc(sizeof(double) * (size_t)N);
    double *nz = malloc(sizeof(double) * (size_t)N);
    double *nm = malloc(sizeof(double) * (size_t)N);
    for (int i = 0; i < N; i++) {
        int s = idx[i];
        nx[i] = X[s]; ny[i] = Y[s]; nz[i] = Z[s]; nm[i] = MS[s];
        PERM[i] = s;
    }
    free(X); free(Y); free(Z); free(MS); free(idx); free(tmp); free(ctmp);
    X = nx; Y = ny; Z = nz; MS = nm;
    NND = 0;
    build_node(0, N, 0, -1, cx, cy, cz, 0.5 * size);
    ROOTC[0] = cx; ROOTC[1] = cy; ROOTC[2] = cz; ROOTH = 0.5 * size;
    if (getenv("GALAXY_DBG")) { int sorted = 1; for (int i = 1; i < N; i++) if (CODE[i] < CODE[i-1]) { sorted = 0; break; }
      fprintf(stderr, "size=%g nodes=%d root nchild=%d level=%d sorted=%d code0=%llx codeN=%llx\n", size, NND, ND[0].nchild, ND[0].level, sorted, (unsigned long long)CODE[0], (unsigned long long)CODE[N-1]); }
}
static void rebuild_tree(void)
{
    NND = 0;
    build_node(0, N, 0, -1, ROOTC[0], ROOTC[1], ROOTC[2], ROOTH);
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */
static double T_M2L[MAXP + 2], T_KER[MAXP + 2], T_CON[MAXP + 2];

static void calibrate(void)
{
    for (int p = 4; p <= 16; p++) {
        layout(p);
        double *M = calloc((size_t)NMOMSH, sizeof(double));
        double *L = calloc((size_t)NMOM, sizeof(double));
        for (int i = 0; i < NMOMSH; i++) M[i] = 1e-3 * ((i * 37) % 101);
        int reps = 30;
        double t0 = cpu_now();
        for (int r = 0; r < reps; r++) kernel(1.0 + 0.01 * r, 0.3, -0.2, p);
        double t1 = cpu_now();
        for (int r = 0; r < reps; r++) m2l_core(M, L, p);
        double t2 = cpu_now();
        T_KER[p] = (t1 - t0) / reps;
        T_CON[p] = (t2 - t1) / reps;
        T_M2L[p] = T_KER[p] + T_CON[p];
        free(M); free(L);
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: solve INPUT OUTPUT\n"); return 1; }
    double t_start = cpu_now();
    const char *lim = getenv("GALAXY_CPU_LIMIT_S");
    double budget = lim ? atof(lim) : 0.0;
    const char *e;
    if ((e = getenv("GALAXY_NLEAF"))) NLEAF = atoi(e);
    if ((e = getenv("GALAXY_MACC"))) MACC = atof(e);
    int force_p = 0;
    if ((e = getenv("GALAXY_P"))) force_p = atoi(e);
    if ((e = getenv("GALAXY_TRACELESS"))) TRACELESS = atoi(e);
    if ((e = getenv("GALAXY_ORDK"))) ORDK = atof(e);

    read_input(argv[1]);
    double t_read = cpu_now();
    morton_sort();
    double t_tree = cpu_now();

    /* dry run: count the interactions */
    DRY = 1;
    CNT_M2L = CNT_P2P = 0;
    for (int id = 0; id < NND; id++) { set_anc(id); walk(id, 0); }
    DRY = 0;
    long nm2l = CNT_M2L, np2p = CNT_P2P;
    double np2pc = CNT_P2PC;
    { int nleaf = 0, maxlev = 0; for (int i = 0; i < NND; i++) { if (ND[i].leaf) nleaf++; if (ND[i].level > maxlev) maxlev = ND[i].level; }
      if (getenv("GALAXY_DBG")) fprintf(stderr, "leaves=%d maxlev=%d p2p_interactions=%.3g (%.1f per particle) m2l per node=%.1f\n", nleaf, maxlev, np2pc, np2pc / N, (double)nm2l / NND); }
    double t_dry = cpu_now();

    calibrate();
    double t_cal = cpu_now();
    int alt_tried = 0;
    double t_fixed = t_cal - t_start;
    double t_p2p = 1.25e-9, t_l2p = 0.5e-6, t_l2l = 1.5e-5;
    if (budget <= 0) budget = t_fixed + (nm2l * 3e-6 + np2pc * t_p2p + N * t_l2p + NND * t_l2l) * 1.5;
    double avail = budget * 0.65 - t_fixed;
    if (avail < 0.01) avail = 0.01;
    if (!force_p) {
        /* if even the cheapest order does not fit, use smaller leaves */
        if ((0.65 * (0.5 * nm2l * T_KER[4] + nm2l * T_CON[4]) + np2pc * t_p2p) > avail && NLEAF > 96) {
            NLEAF = 96;
            rebuild_tree();
            DRY = 1; CNT_M2L = CNT_P2P = 0; CNT_P2PC = 0;
            for (int id = 0; id < NND; id++) { set_anc(id); walk(id, 0); }
            DRY = 0;
            nm2l = CNT_M2L; np2p = CNT_P2P; np2pc = CNT_P2PC;
        }
    }
    int pbest = 4;
    for (int p = 4; p <= 16; p++) {
        double est = 0.65 * (0.5 * nm2l * T_KER[p] + nm2l * T_CON[p]) + np2pc * t_p2p
                     + N * t_l2p * (p + 1) / 11.0 + NND * t_l2l * (double)(p + 1) * (p + 1) / 121.0;
        if (est <= avail) pbest = p; else break;
    }
    if (force_p) pbest = force_p;
    PCUR = pbest;
    layout(pbest);

    MOM = malloc(sizeof(double) * (size_t)NND * NMOM);
    LOC = calloc((size_t)NND * NMOM, sizeof(double));

    for (int id = NND - 1; id >= 0; id--) {
        if (ND[id].leaf) p2m(id);
        else {
            memset(MOM + (size_t)id * NMOM, 0, sizeof(double) * (size_t)NMOM);
            for (int c = 0; c < 8; c++) { int ch = ND[id].child[c]; if (ch >= 0) m2m(id, ch); }
        }
    }
    /* moments in the (n,i) row layout for the M2L */
    NMOMSH = ROFF[(P + 1) * W1];
    MOMSH = malloc(sizeof(double) * (size_t)NND * NMOMSH);
    for (int id = 0; id < NND; id++) {
        const double *Ms = MOM + (size_t)id * NMOM;
        double *Md = MOMSH + (size_t)id * NMOMSH;
        memset(Md, 0, sizeof(double) * (size_t)NMOMSH);
        for (int i = 0; i <= P; i++)
            for (int j = 0; j <= P - i; j++) {
                const double *row = Ms + RS[i * PM1 + j];
                for (int k = 0; k <= P - i - j; k++)
                    Md[ROFF[(i + j + k) * W1 + i] + j] = row[k];
            }
    }
    double t_mom = cpu_now();

    double t_main0 = t_mom;
    double total_work = 0.65 * (0.5 * nm2l * T_KER[pbest] + nm2l * T_CON[pbest]) + np2pc * t_p2p;
    long cm = 0, cp = 0;
    CNT_M2L = CNT_P2P = 0;
    for (int id = 0; id < NND; id++) {
        set_anc(id);
        walk(id, 0);
        if (TRACELESS) reconstruct(id);
        if (ND[id].parent >= 0) l2l(ND[id].parent, id);
        if (ND[id].leaf) l2p(id);
        if ((id & 31) == 31) {
            cm = CNT_M2L;
            double done_work = 0.65 * (0.5 * cm * T_KER[PCUR] + cm * T_CON[PCUR]) + CNT_P2PC * t_p2p;
            double frac = done_work / total_work;
            double el = cpu_now() - t_main0;
            double proj = frac > 0.02 ? el / frac : 0.0;
            double limit = budget * 0.90 - t_fixed;
            if (proj > 1.0 * limit && el < limit) {
                if (PCUR > 5) PCUR--;
                else {
                    double ratio = proj / limit;
                    double m = MACC / cbrt(ratio);
                    if (m < 1.75) m = 1.75;
                    if (m < MACC) MACC = m;
                }
            }
        }
    }
    double t_main = cpu_now();

    double *out = malloc(sizeof(double) * 3 * (size_t)N);
    double sc = EQM ? PMASS : 1.0;
    for (int i = 0; i < N; i++) {
        int o = PERM[i];
        out[3 * o] = AX[i] * sc;
        out[3 * o + 1] = AY[i] * sc;
        out[3 * o + 2] = AZ[i] * sc;
    }
    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    fwrite(out, 8, 3 * (size_t)N, fo);
    fclose(fo);
    double t_end = cpu_now();
    if (getenv("GALAXY_DBG")) fprintf(stderr, "TIMES m2l=%.3f p2p=%.3f l2l=%.3f l2p=%.3f\n", TM_M2L, TM_P2P, TM_L2L, TM_L2P);
    if (getenv("GALAXY_DBG")) fprintf(stderr, "EST: nm2l=%ld np2pc=%.3g P=%d est=%.3f actual_main=%.3f  (p2p part est=%.3f m2l part est=%.3f)\n", nm2l, np2pc, pbest, nm2l*T_M2L[pbest]+np2pc*t_p2p, t_main-t_mom, np2pc*t_p2p, nm2l*T_M2L[pbest]);
    if (getenv("GALAXY_VERBOSE"))
        fprintf(stderr, "N=%d nodes=%d m2l=%ld p2p=%ld P=%d nleaf=%d macc=%.3f read=%.3f tree=%.3f dry=%.3f cal=%.3f mom=%.3f main=%.3f total=%.3f budget=%.2f tM2L=%.2e\n",
                N, NND, nm2l, np2p, pbest, NLEAF, MACC, t_read - t_start, t_tree - t_read,
                t_dry - t_tree, t_cal - t_dry, t_mom - t_cal, t_main - t_mom, t_end - t_start, budget, T_M2L[pbest]);
    return 0;
}
