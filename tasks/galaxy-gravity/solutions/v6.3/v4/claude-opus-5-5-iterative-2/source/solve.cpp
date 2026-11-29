// Gravitational accelerations with Plummer softening via a Cartesian FMM.
// Full (non-traceless) Taylor tensors of G(r) = -(r^2+eps^2)^(-1/2), total-order truncation P,
// dual-tree traversal (target-major), AVX2 batched M2L and exact double-precision P2P.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <x86intrin.h>
static unsigned long long TPROF[8];
#define PROF_BEGIN unsigned long long _t0 = __rdtsc();
#define PROF_END(k) TPROF[k] += __rdtsc() - _t0;

typedef __m256d v4d;

static double cpu_now() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}

static const double EPS2 = 1.0e-4;
#define MAXP 20
#define NTMAX 1771      // C(MAXP+3,3)
#define TTMAX 14950     // C(MAXP+5,4)
#define NTMAX1 2024     // C(MAXP+4,3)

// ---------------------------------------------------------------- tensor tables
static int P = 8, NT = 0, TTOT = 0;
static int OFF[MAXP + 2][MAXP + 2];
static int TA[NTMAX], TBb[NTMAX], TC[NTMAX];
static int TBASE[NTMAX], TLEN[NTMAX], TDIR[NTMAX], TN1[NTMAX], TN2[NTMAX];
static double TCOEF[NTMAX];
static double INV[MAXP + 2];

struct DTab {
    int q, nt, ttot;
    int off[MAXP + 3][MAXP + 3];
    int base[NTMAX1], len[NTMAX1], dir[NTMAX1], n1[NTMAX1], n2[NTMAX1];
    double coef[NTMAX1];
    void init(int qq) {
        q = qq;
        int k = 0;
        int ta[NTMAX1], tb[NTMAX1], tc[NTMAX1];
        for (int a = 0; a <= q; a++)
            for (int b = 0; b <= q - a; b++) {
                off[a][b] = k;
                for (int c = 0; c <= q - a - b; c++) { ta[k] = a; tb[k] = b; tc[k] = c; k++; }
            }
        nt = k;
        int t = 0;
        for (int n = 0; n < nt; n++) {
            int a = ta[n], b = tb[n], c = tc[n], o = a + b + c;
            base[n] = t; len[n] = q - o + 1; t += len[n];
            if (o == 0) { dir[n] = -1; continue; }
            int d, nd;
            if (a > 0) { d = 0; nd = a; n1[n] = off[a - 1][b] + c; n2[n] = (a >= 2) ? off[a - 2][b] + c : -1; }
            else if (b > 0) { d = 1; nd = b; n1[n] = off[a][b - 1] + c; n2[n] = (b >= 2) ? off[a][b - 2] + c : -1; }
            else { d = 2; nd = c; n1[n] = off[a][b] + c - 1; n2[n] = (c >= 2) ? off[a][b] + c - 2 : -1; }
            dir[n] = d; coef[n] = nd - 1;
        }
        ttot = t;
    }
};
static DTab DT0, DT1;   // order P (M2L) and P+1 (M2P)

static void init_tables(int p) {
    P = p;
    int k = 0;
    for (int a = 0; a <= P; a++)
        for (int b = 0; b <= P - a; b++) {
            OFF[a][b] = k;
            for (int c = 0; c <= P - a - b; c++) { TA[k] = a; TBb[k] = b; TC[k] = c; k++; }
        }
    NT = k;
    int t = 0;
    for (int n = 0; n < NT; n++) {
        int a = TA[n], b = TBb[n], c = TC[n], o = a + b + c;
        TBASE[n] = t; TLEN[n] = P - o + 1; t += TLEN[n];
        if (o == 0) { TDIR[n] = -1; continue; }
        int d, nd;
        if (a > 0) { d = 0; nd = a; TN1[n] = OFF[a - 1][b] + c; TN2[n] = (a >= 2) ? OFF[a - 2][b] + c : -1; }
        else if (b > 0) { d = 1; nd = b; TN1[n] = OFF[a][b - 1] + c; TN2[n] = (b >= 2) ? OFF[a][b - 2] + c : -1; }
        else { d = 2; nd = c; TN1[n] = OFF[a][b] + c - 1; TN2[n] = (c >= 2) ? OFF[a][b] + c - 2 : -1; }
        TDIR[n] = d; TCOEF[n] = nd - 1;
    }
    TTOT = t;
    for (int i = 1; i <= MAXP + 1; i++) INV[i] = 1.0 / i;
    DT0.init(P); DT1.init(P + 1);
}

// ---------------------------------------------------------------- particles / tree
static int N;
static double *X, *Y, *Z, *MS;      // sorted SoA (padded)
static double *AX, *AY, *AZ;        // accelerations (sorted order, padded)
static int *IDX;                    // sorted -> original
static double *PREAX, *PREAY, *PREAZ;

struct Cell {
    int b, e;
    int child, nch;
    double cx, cy, cz, rmax, mass;
};
static std::vector<Cell> cells;
static int NLEAF = 32;

struct PA { double x, y, z, m; };
static PA *pa, *pt;
static int *ia, *itmp;
static unsigned char *oc;

static void build(int ci, int depth) {
    int b = cells[ci].b, e = cells[ci].e, n = e - b;
    cells[ci].child = -1; cells[ci].nch = 0;
    if (n <= NLEAF || depth >= 60) return;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; i++) {
        const PA &p = pa[i];
        lo[0] = std::min(lo[0], p.x); hi[0] = std::max(hi[0], p.x);
        lo[1] = std::min(lo[1], p.y); hi[1] = std::max(hi[1], p.y);
        lo[2] = std::min(lo[2], p.z); hi[2] = std::max(hi[2], p.z);
    }
    double ext[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    double L = std::max(ext[0], std::max(ext[1], ext[2]));
    if (!(L > 0)) return;
    double mid[3];
    bool sp[3];
    for (int d = 0; d < 3; d++) { sp[d] = ext[d] >= 0.5 * L; mid[d] = 0.5 * (lo[d] + hi[d]); }
    int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = b; i < e; i++) {
        const PA &p = pa[i];
        int o = (sp[0] && p.x > mid[0]) | ((sp[1] && p.y > mid[1]) << 1) | ((sp[2] && p.z > mid[2]) << 2);
        oc[i] = (unsigned char)o; cnt[o]++;
    }
    int start[8], pos[8], s = b, nch = 0;
    for (int o = 0; o < 8; o++) { start[o] = s; pos[o] = s; s += cnt[o]; if (cnt[o]) nch++; }
    if (nch <= 1) {
        // could not split (degenerate); make leaf
        return;
    }
    for (int i = b; i < e; i++) { int o = oc[i]; pt[pos[o]] = pa[i]; itmp[pos[o]] = ia[i]; pos[o]++; }
    memcpy(pa + b, pt + b, sizeof(PA) * n);
    memcpy(ia + b, itmp + b, sizeof(int) * n);
    int first = (int)cells.size();
    cells.resize(first + nch);
    cells[ci].child = first; cells[ci].nch = nch;
    int k = 0;
    for (int o = 0; o < 8; o++)
        if (cnt[o]) { cells[first + k].b = start[o]; cells[first + k].e = start[o] + cnt[o]; k++; }
    for (int q = 0; q < nch; q++) build(first + q, depth + 1);
}

static void cell_props() {
    for (size_t ci = 0; ci < cells.size(); ci++) {
        Cell &c = cells[ci];
        double m = 0, sx = 0, sy = 0, sz = 0;
        for (int i = c.b; i < c.e; i++) { m += MS[i]; sx += MS[i] * X[i]; sy += MS[i] * Y[i]; sz += MS[i] * Z[i]; }
        c.mass = m;
        if (m > 0) { c.cx = sx / m; c.cy = sy / m; c.cz = sz / m; }
        else {
            sx = sy = sz = 0;
            for (int i = c.b; i < c.e; i++) { sx += X[i]; sy += Y[i]; sz += Z[i]; }
            int n = c.e - c.b; c.cx = sx / n; c.cy = sy / n; c.cz = sz / n;
        }
        double r2 = 0;
        for (int i = c.b; i < c.e; i++) {
            double dx = X[i] - c.cx, dy = Y[i] - c.cy, dz = Z[i] - c.cz;
            r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
        }
        c.rmax = sqrt(r2);
    }
}

// ---------------------------------------------------------------- P2P
static inline v4d rsqrt_full(v4d r2) {
    __m128 f = _mm256_cvtpd_ps(r2);
    f = _mm_rsqrt_ps(f);
    v4d y = _mm256_cvtps_pd(f);
    v4d y2 = _mm256_mul_pd(y, y);
    v4d e = _mm256_fnmadd_pd(r2, y2, _mm256_set1_pd(1.0));
    v4d p = _mm256_fmadd_pd(e, _mm256_set1_pd(35.0 / 128), _mm256_set1_pd(5.0 / 16));
    p = _mm256_fmadd_pd(p, e, _mm256_set1_pd(3.0 / 8));
    p = _mm256_fmadd_pd(p, e, _mm256_set1_pd(0.5));
    p = _mm256_mul_pd(p, e);
    return _mm256_fmadd_pd(y, p, y);
}

static void p2p_(int tb, int te, const double *SX, const double *SY, const double *SZ, const double *SM, int sb, int se);
static void p2p(int tb, int te, const double *SX, const double *SY, const double *SZ, const double *SM, int sb, int se) { PROF_BEGIN p2p_(tb, te, SX, SY, SZ, SM, sb, se); PROF_END(0) }
static void p2p_(int tb, int te, const double *SX, const double *SY, const double *SZ, const double *SM, int sb, int se) {
    // sources vectorized (source buffer padded with zero masses to a multiple of 8)
    const v4d eps2 = _mm256_set1_pd(EPS2);
    for (int i = tb; i < te; i++) {
        v4d xi = _mm256_broadcast_sd(X + i), yi = _mm256_broadcast_sd(Y + i), zi = _mm256_broadcast_sd(Z + i);
        v4d ax0 = _mm256_setzero_pd(), ay0 = ax0, az0 = ax0, ax1 = ax0, ay1 = ax0, az1 = ax0;
        for (int j = sb; j < se; j += 8) {
            v4d dx0 = _mm256_sub_pd(_mm256_loadu_pd(SX + j), xi), dy0 = _mm256_sub_pd(_mm256_loadu_pd(SY + j), yi), dz0 = _mm256_sub_pd(_mm256_loadu_pd(SZ + j), zi);
            v4d dx1 = _mm256_sub_pd(_mm256_loadu_pd(SX + j + 4), xi), dy1 = _mm256_sub_pd(_mm256_loadu_pd(SY + j + 4), yi), dz1 = _mm256_sub_pd(_mm256_loadu_pd(SZ + j + 4), zi);
            v4d r0 = _mm256_fmadd_pd(dx0, dx0, eps2), r1 = _mm256_fmadd_pd(dx1, dx1, eps2);
            r0 = _mm256_fmadd_pd(dy0, dy0, r0); r1 = _mm256_fmadd_pd(dy1, dy1, r1);
            r0 = _mm256_fmadd_pd(dz0, dz0, r0); r1 = _mm256_fmadd_pd(dz1, dz1, r1);
            // r^3 for both vectors, one shared division (requires equal masses within the pair of vectors handled below)
            v4d c0 = _mm256_mul_pd(r0, _mm256_sqrt_pd(r0)), c1 = _mm256_mul_pd(r1, _mm256_sqrt_pd(r1));
            v4d inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(c0, c1));
            v4d w0 = _mm256_mul_pd(_mm256_mul_pd(inv, c1), _mm256_loadu_pd(SM + j));
            v4d w1 = _mm256_mul_pd(_mm256_mul_pd(inv, c0), _mm256_loadu_pd(SM + j + 4));
            ax0 = _mm256_fmadd_pd(dx0, w0, ax0); ay0 = _mm256_fmadd_pd(dy0, w0, ay0); az0 = _mm256_fmadd_pd(dz0, w0, az0);
            ax1 = _mm256_fmadd_pd(dx1, w1, ax1); ay1 = _mm256_fmadd_pd(dy1, w1, ay1); az1 = _mm256_fmadd_pd(dz1, w1, az1);
        }
        ax0 = _mm256_add_pd(ax0, ax1); ay0 = _mm256_add_pd(ay0, ay1); az0 = _mm256_add_pd(az0, az1);
        // horizontal sums
        __m128d lx = _mm_add_pd(_mm256_castpd256_pd128(ax0), _mm256_extractf128_pd(ax0, 1));
        __m128d ly = _mm_add_pd(_mm256_castpd256_pd128(ay0), _mm256_extractf128_pd(ay0, 1));
        __m128d lz = _mm_add_pd(_mm256_castpd256_pd128(az0), _mm256_extractf128_pd(az0, 1));
        AX[i] += _mm_cvtsd_f64(_mm_add_sd(lx, _mm_unpackhi_pd(lx, lx)));
        AY[i] += _mm_cvtsd_f64(_mm_add_sd(ly, _mm_unpackhi_pd(ly, ly)));
        AZ[i] += _mm_cvtsd_f64(_mm_add_sd(lz, _mm_unpackhi_pd(lz, lz)));
    }
}

// ---------------------------------------------------------------- expansions
static double *MSTORE;   // multipoles, NT per cell

static inline v4d lane_mask(int nvalid) {
    alignas(32) static const int64_t tbl[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    return _mm256_castsi256_pd(_mm256_loadu_si256((const __m256i *)(tbl + 4 - nvalid)));
}

static v4d VBUF[NTMAX];

static void p2m_range_(int pb, int pe, double ccx, double ccy, double ccz, double *Mout);
static void p2m_range(int pb, int pe, double ccx, double ccy, double ccz, double *Mout) { PROF_BEGIN p2m_range_(pb, pe, ccx, ccy, ccz, Mout); PROF_END(5) }
static void p2m_range_(int pb, int pe, double ccx, double ccy, double ccz, double *Mout) {
    for (int n = 0; n < NT; n++) VBUF[n] = _mm256_setzero_pd();
    v4d cx = _mm256_set1_pd(ccx), cy = _mm256_set1_pd(ccy), cz = _mm256_set1_pd(ccz);
    v4d px[MAXP + 1], py[MAXP + 1], pz[MAXP + 1];
    for (int i = pb; i < pe; i += 4) {
        int nv = std::min(4, pe - i);
        v4d m = _mm256_and_pd(_mm256_loadu_pd(MS + i), lane_mask(nv));
        v4d dx = _mm256_sub_pd(cx, _mm256_loadu_pd(X + i));
        v4d dy = _mm256_sub_pd(cy, _mm256_loadu_pd(Y + i));
        v4d dz = _mm256_sub_pd(cz, _mm256_loadu_pd(Z + i));
        px[0] = m; py[0] = _mm256_set1_pd(1.0); pz[0] = py[0];
        for (int a = 1; a <= P; a++) {
            v4d inv = _mm256_set1_pd(INV[a]);
            px[a] = _mm256_mul_pd(_mm256_mul_pd(px[a - 1], dx), inv);
            py[a] = _mm256_mul_pd(_mm256_mul_pd(py[a - 1], dy), inv);
            pz[a] = _mm256_mul_pd(_mm256_mul_pd(pz[a - 1], dz), inv);
        }
        for (int a = 0; a <= P; a++)
            for (int b = 0; b <= P - a; b++) {
                v4d w = _mm256_mul_pd(px[a], py[b]);
                v4d *row = VBUF + OFF[a][b];
                int q = P - a - b;
                for (int cc = 0; cc <= q; cc++) row[cc] = _mm256_fmadd_pd(w, pz[cc], row[cc]);
            }
    }
    for (int n = 0; n < NT; n++) {
        alignas(32) double t[4];
        _mm256_store_pd(t, VBUF[n]);
        Mout[n] += (t[0] + t[1]) + (t[2] + t[3]);
    }
}

// shift multipole about child center to parent center: d = z_parent - z_child; Mp += shifted
static void m2m_add_(const double *Mc, double dx, double dy, double dz, double *Mp);
static void m2m_add(const double *Mc, double dx, double dy, double dz, double *Mp) { PROF_BEGIN m2m_add_(Mc, dx, dy, dz, Mp); PROF_END(6) }
static void m2m_add_(const double *Mc, double dx, double dy, double dz, double *Mp) {
    static double T[NTMAX];
    double pwx[MAXP + 1], pwy[MAXP + 1], pwz[MAXP + 1];
    pwx[0] = pwy[0] = pwz[0] = 1;
    for (int k = 1; k <= P; k++) { pwx[k] = pwx[k - 1] * dx * INV[k]; pwy[k] = pwy[k - 1] * dy * INV[k]; pwz[k] = pwz[k - 1] * dz * INV[k]; }
    memcpy(T, Mc, sizeof(double) * NT);
    // z pass
    for (int a = 0; a <= P; a++)
        for (int b = 0; b <= P - a; b++) {
            double *row = T + OFF[a][b];
            for (int c = P - a - b; c >= 1; c--) {
                double s = row[c];
                for (int k = 1; k <= c; k++) s += row[c - k] * pwz[k];
                row[c] = s;
            }
        }
    // y pass
    for (int a = 0; a <= P; a++)
        for (int c = 0; c <= P - a; c++)
            for (int b = P - a - c; b >= 1; b--) {
                double s = T[OFF[a][b] + c];
                for (int k = 1; k <= b; k++) s += T[OFF[a][b - k] + c] * pwy[k];
                T[OFF[a][b] + c] = s;
            }
    // x pass
    for (int b = 0; b <= P; b++)
        for (int c = 0; c <= P - b; c++)
            for (int a = P - b - c; a >= 1; a--) {
                double s = T[OFF[a][b] + c];
                for (int k = 1; k <= a; k++) s += T[OFF[a - k][b] + c] * pwx[k];
                T[OFF[a][b] + c] = s;
            }
    for (int n = 0; n < NT; n++) Mp[n] += T[n];
}

// shift local expansion: Lc = sum_b L_{a+b} d^b/b!, d = z_child - z_parent
static void l2l_(const double *Lp, double dx, double dy, double dz, double *Lc);
static void l2l(const double *Lp, double dx, double dy, double dz, double *Lc) { PROF_BEGIN l2l_(Lp, dx, dy, dz, Lc); PROF_END(4) }
static void l2l_(const double *Lp, double dx, double dy, double dz, double *Lc) {
    double pwx[MAXP + 1], pwy[MAXP + 1], pwz[MAXP + 1];
    pwx[0] = pwy[0] = pwz[0] = 1;
    for (int k = 1; k <= P; k++) { pwx[k] = pwx[k - 1] * dx * INV[k]; pwy[k] = pwy[k - 1] * dy * INV[k]; pwz[k] = pwz[k - 1] * dz * INV[k]; }
    double *T = Lc;
    memcpy(T, Lp, sizeof(double) * NT);
    // x pass (ascending a)
    for (int b = 0; b <= P; b++)
        for (int c = 0; c <= P - b; c++)
            for (int a = 0; a <= P - b - c; a++) {
                double s = T[OFF[a][b] + c];
                for (int k = 1; a + k <= P - b - c; k++) s += T[OFF[a + k][b] + c] * pwx[k];
                T[OFF[a][b] + c] = s;
            }
    // y pass
    for (int a = 0; a <= P; a++)
        for (int c = 0; c <= P - a; c++)
            for (int b = 0; b <= P - a - c; b++) {
                double s = T[OFF[a][b] + c];
                for (int k = 1; b + k <= P - a - c; k++) s += T[OFF[a][b + k] + c] * pwy[k];
                T[OFF[a][b] + c] = s;
            }
    // z pass
    for (int a = 0; a <= P; a++)
        for (int b = 0; b <= P - a; b++) {
            double *row = T + OFF[a][b];
            int q = P - a - b;
            for (int c = 0; c <= q; c++) {
                double s = row[c];
                for (int k = 1; c + k <= q; k++) s += row[c + k] * pwz[k];
                row[c] = s;
            }
        }
}

static void l2p_(const Cell &c, const double *L);
static void l2p(const Cell &c, const double *L) { PROF_BEGIN l2p_(c, L); PROF_END(3) }
static void l2p_(const Cell &c, const double *L) {
    v4d cx = _mm256_set1_pd(c.cx), cy = _mm256_set1_pd(c.cy), cz = _mm256_set1_pd(c.cz);
    v4d px[MAXP + 1], py[MAXP + 1], pz[MAXP + 1];
    int Pm = P - 1;
    for (int i = c.b; i < c.e; i += 4) {
        int nv = std::min(4, c.e - i);
        v4d dx = _mm256_sub_pd(_mm256_loadu_pd(X + i), cx);
        v4d dy = _mm256_sub_pd(_mm256_loadu_pd(Y + i), cy);
        v4d dz = _mm256_sub_pd(_mm256_loadu_pd(Z + i), cz);
        px[0] = py[0] = pz[0] = _mm256_set1_pd(1.0);
        for (int a = 1; a <= Pm; a++) {
            v4d inv = _mm256_set1_pd(INV[a]);
            px[a] = _mm256_mul_pd(_mm256_mul_pd(px[a - 1], dx), inv);
            py[a] = _mm256_mul_pd(_mm256_mul_pd(py[a - 1], dy), inv);
            pz[a] = _mm256_mul_pd(_mm256_mul_pd(pz[a - 1], dz), inv);
        }
        v4d ax = _mm256_setzero_pd(), ay = ax, az = ax;
        for (int a = 0; a <= Pm; a++)
            for (int b = 0; b <= Pm - a; b++) {
                v4d w = _mm256_mul_pd(px[a], py[b]);
                const double *Lx = L + OFF[a + 1][b];
                const double *Ly = L + OFF[a][b + 1];
                const double *Lz = L + OFF[a][b] + 1;
                v4d sx = _mm256_setzero_pd(), sy = sx, sz = sx;
                int q = Pm - a - b;
                for (int cc = 0; cc <= q; cc++) {
                    sx = _mm256_fmadd_pd(_mm256_broadcast_sd(Lx + cc), pz[cc], sx);
                    sy = _mm256_fmadd_pd(_mm256_broadcast_sd(Ly + cc), pz[cc], sy);
                    sz = _mm256_fmadd_pd(_mm256_broadcast_sd(Lz + cc), pz[cc], sz);
                }
                ax = _mm256_fmadd_pd(w, sx, ax);
                ay = _mm256_fmadd_pd(w, sy, ay);
                az = _mm256_fmadd_pd(w, sz, az);
            }
        alignas(32) double tx[4], ty[4], tz[4];
        _mm256_store_pd(tx, ax); _mm256_store_pd(ty, ay); _mm256_store_pd(tz, az);
        for (int l = 0; l < nv; l++) { AX[i + l] -= tx[l]; AY[i + l] -= ty[l]; AZ[i + l] -= tz[l]; }
    }
}

// ---------------------------------------------------------------- M2L
static v4d TBUF[TTMAX];
static v4d DBUF[NTMAX1];
static v4d MBATCH[NTMAX];
static v4d LACC[NTMAX];


#include "dtensor_gen.h"
static int USE_GEN_D = 1;
static void compute_D_rec(const DTab &tb, v4d rx, v4d ry, v4d rz, v4d *Dout);
static inline void compute_D(const DTab &tb, v4d rx, v4d ry, v4d rz, v4d *Dout) {
    if (USE_GEN_D && tb.q >= 1 && tb.q <= 15) DTENSOR[tb.q](rx, ry, rz, Dout);
    else compute_D_rec(tb, rx, ry, rz, Dout);
}
static void compute_D_rec(const DTab &tb, v4d rx, v4d ry, v4d rz, v4d *Dout) {
    v4d r2 = _mm256_fmadd_pd(rx, rx, _mm256_fmadd_pd(ry, ry, _mm256_fmadd_pd(rz, rz, _mm256_set1_pd(EPS2))));
    v4d inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(r2));
    v4d inv2 = _mm256_mul_pd(inv, inv);
    v4d h = _mm256_sub_pd(_mm256_setzero_pd(), inv);
    TBUF[0] = h;
    for (int k = 1; k <= tb.q; k++) {
        h = _mm256_mul_pd(_mm256_mul_pd(h, inv2), _mm256_set1_pd(-(2.0 * k - 1.0)));
        TBUF[k] = h;
    }
    Dout[0] = TBUF[0];
    v4d R[3] = {rx, ry, rz};
    for (int n = 1; n < tb.nt; n++) {
        v4d Rd = R[tb.dir[n]];
        v4d *out = TBUF + tb.base[n];
        const v4d *t1 = TBUF + tb.base[tb.n1[n]] + 1;
        int len = tb.len[n];
        if (tb.n2[n] >= 0) {
            const v4d *t2 = TBUF + tb.base[tb.n2[n]] + 1;
            v4d cf = _mm256_set1_pd(tb.coef[n]);
            for (int k = 0; k < len; k++) out[k] = _mm256_fmadd_pd(Rd, t1[k], _mm256_mul_pd(cf, t2[k]));
        } else {
            for (int k = 0; k < len; k++) out[k] = _mm256_mul_pd(Rd, t1[k]);
        }
        Dout[n] = out[0];
    }
}

static void m2l_contract_generic(const v4d *D, const v4d *M, v4d *L) {
    for (int na = 0; na <= P; na++)
        for (int nb = 0; nb <= P - na; nb++) {
            int Q0 = P - na - nb;
            v4d *Lrow = L + OFF[na][nb];
            for (int ma = 0; ma <= Q0; ma++)
                for (int mb = 0; mb <= Q0 - ma; mb++) {
                    int Q = Q0 - ma - mb;
                    const v4d *Dp = D + OFF[na + ma][nb + mb];
                    const v4d *Mp = M + OFF[ma][mb];
                    for (int nc = 0; nc <= Q; nc++) {
                        v4d acc = Lrow[nc];
                        for (int mc = 0; mc <= Q - nc; mc++) acc = _mm256_fmadd_pd(Dp[nc + mc], Mp[mc], acc);
                        Lrow[nc] = acc;
                    }
                }
        }
}

// ---- templated row kernels: L row chunk kept in registers, two alternating accumulator sets
template <int Q0, int C0, int CN, int ma, int mb, int PAR>
struct ChunkRun {
    static inline __attribute__((always_inline)) void run(v4d *__restrict a0, v4d *__restrict a1, const v4d *__restrict D,
                                                          const v4d *__restrict M, int na, int nb) {
        constexpr int Q = Q0 - ma - mb;
        if constexpr (Q >= C0) {
            const v4d *Dp = D + OFF[na + ma][nb + mb];
            const v4d *Mp = M + OFF[ma][mb];
            v4d *acc = PAR ? a1 : a0;
#pragma GCC unroll 64
            for (int mc = 0; mc <= Q - C0; mc++) {
                const v4d m = Mp[mc];
#pragma GCC unroll 64
                for (int k = 0; k < CN; k++)
                    if (C0 + k + mc <= Q) acc[k] = _mm256_fmadd_pd(Dp[C0 + k + mc], m, acc[k]);
            }
        }
        constexpr int NPAR = (Q >= C0) ? 1 - PAR : PAR;
        if constexpr (mb < Q0 - ma) ChunkRun<Q0, C0, CN, ma, mb + 1, NPAR>::run(a0, a1, D, M, na, nb);
        else if constexpr (ma < Q0) ChunkRun<Q0, C0, CN, ma + 1, 0, NPAR>::run(a0, a1, D, M, na, nb);
    }
};

template <int Q0, int C0, int CN>
static inline __attribute__((always_inline)) void m2l_chunk(v4d *Lrow, const v4d *D, const v4d *M, int na, int nb) {
    v4d a0[CN], a1[CN];
#pragma GCC unroll 64
    for (int k = 0; k < CN; k++) { a0[k] = Lrow[C0 + k]; a1[k] = _mm256_setzero_pd(); }
    ChunkRun<Q0, C0, CN, 0, 0, 0>::run(a0, a1, D, M, na, nb);
#pragma GCC unroll 64
    for (int k = 0; k < CN; k++) Lrow[C0 + k] = _mm256_add_pd(a0[k], a1[k]);
}

#define CHUNK 6
template <int Q0>
static void m2l_row(v4d *Lrow, const v4d *D, const v4d *M, int na, int nb) {
    constexpr int L = Q0 + 1;
    m2l_chunk<Q0, 0, (L < CHUNK ? L : CHUNK)>(Lrow, D, M, na, nb);
    if constexpr (L > CHUNK) m2l_chunk<Q0, CHUNK, (L - CHUNK < CHUNK ? L - CHUNK : CHUNK)>(Lrow, D, M, na, nb);
    if constexpr (L > 2 * CHUNK) m2l_chunk<Q0, 2 * CHUNK, (L - 2 * CHUNK < CHUNK ? L - 2 * CHUNK : CHUNK)>(Lrow, D, M, na, nb);
}

typedef void (*rowfn_t)(v4d *, const v4d *, const v4d *, int, int);
#define MAXQT 14
static rowfn_t ROWFN[MAXQT + 1] = {
    m2l_row<0>, m2l_row<1>, m2l_row<2>, m2l_row<3>, m2l_row<4>, m2l_row<5>, m2l_row<6>, m2l_row<7>, m2l_row<8>,
    m2l_row<9>, m2l_row<10>, m2l_row<11>, m2l_row<12>, m2l_row<13>, m2l_row<14>};

static void m2l_contract(const v4d *D, const v4d *M, v4d *L) {
    if (P > MAXQT) { m2l_contract_generic(D, M, L); return; }
    for (int na = 0; na <= P; na++)
        for (int nb = 0; nb <= P - na; nb++) ROWFN[P - na - nb](L + OFF[na][nb], D, M, na, nb);
}

// ---------------------------------------------------------------- traversal
static double THETA2 = 0.25;
static double RATIO = 1000;     // M2L cost in units of pair interactions
static double RATIO_M2P = 60;   // M2P cost per target particle in units of pair interactions
static int MACMODE = 0;         // 0: plain theta; 1: relative error criterion
static double TOL = 1e-8;
static int NSTORE = 64;
static std::vector<double> AMIN; // per cell: min |a| estimate of particles in the cell
static std::vector<double> REFF; // per cell: mass-weighted (P+1)-th moment radius
static int USE_REFF = 1;
static std::vector<long> MIDX;   // per cell: offset into MSTORE or -1
static inline double ipow(double x, int p) {
    double r = 1.0;
    while (p) { if (p & 1) r *= x; x *= x; p >>= 1; }
    return r;
}
static double cnt_m2l, cnt_pp, cnt_l2p, cnt_m2p, cnt_otf, cnt_exam, cnt_visit;
static double ABORT_T = 1e30;
static double OVERHEAD = 1.03, PRED_CHOSEN = 0;
static double EXAM_US = 0.024, VISIT_US = 2.0;
static int SAMPLE_K = 1, SAMPLE_DEPTH = 4;
static double CW = 1.0;   // count weight
static bool ABORTED = false;
static long VISITS = 0;
static std::vector<unsigned char> DONE;
static double *SBX, *SBY, *SBZ, *SBM; static long SBCAP = 0, SBN = 0;
static void sb_add(int b, int e) {
    long n = e - b;
    if (SBN + n + 8 > SBCAP) {
        long nc = std::max(2 * SBCAP, SBN + n + 4096);
        SBX = (double *)realloc(SBX, sizeof(double) * nc); SBY = (double *)realloc(SBY, sizeof(double) * nc);
        SBZ = (double *)realloc(SBZ, sizeof(double) * nc); SBM = (double *)realloc(SBM, sizeof(double) * nc);
        SBCAP = nc;
    }
    memcpy(SBX + SBN, X + b, sizeof(double) * n); memcpy(SBY + SBN, Y + b, sizeof(double) * n);
    memcpy(SBZ + SBN, Z + b, sizeof(double) * n); memcpy(SBM + SBN, MS + b, sizeof(double) * n);
    SBN += n;
}
static std::vector<int> deferv[160];
static std::vector<int> work;
static double *LSTACK;          // (depth) * NT
static int BSRC[4], NB = 0;
static int CUR_A;
static double OTFBUF[4][NTMAX];
static int M2P_IX[NTMAX], M2P_IY[NTMAX], M2P_IZ[NTMAX];

static void init_m2p_index() {
    for (int a = 0; a <= P; a++)
        for (int b = 0; b <= P - a; b++)
            for (int c = 0; c <= P - a - b; c++) {
                int n = OFF[a][b] + c;
                M2P_IX[n] = DT1.off[a + 1][b] + c;
                M2P_IY[n] = DT1.off[a][b + 1] + c;
                M2P_IZ[n] = DT1.off[a][b] + c + 1;
            }
}

static const double *cell_M(int B, int lane) {
    if (MIDX[B] >= 0) return MSTORE + MIDX[B];
    const Cell &b = cells[B];
    double *M = OTFBUF[lane];
    memset(M, 0, sizeof(double) * NT);
    p2m_range(b.b, b.e, b.cx, b.cy, b.cz, M);
    return M;
}

static void flush_m2l_();
static void flush_m2l() { PROF_BEGIN flush_m2l_(); PROF_END(1) }
static void flush_m2l_() {
    if (NB == 0) return;
    const Cell &a = cells[CUR_A];
    alignas(32) double rx[4], ry[4], rz[4];
    const double *Mp[4];
    static double zeros[NTMAX];
    for (int l = 0; l < 4; l++) {
        if (l < NB) {
            const Cell &b = cells[BSRC[l]];
            rx[l] = a.cx - b.cx; ry[l] = a.cy - b.cy; rz[l] = a.cz - b.cz;
            Mp[l] = cell_M(BSRC[l], l);
        } else { rx[l] = 1.0; ry[l] = 0.0; rz[l] = 0.0; Mp[l] = zeros; }
    }
    int n4 = NT & ~3;
    for (int n = 0; n < n4; n += 4) {
        v4d a = _mm256_loadu_pd(Mp[0] + n), b = _mm256_loadu_pd(Mp[1] + n), c = _mm256_loadu_pd(Mp[2] + n), d = _mm256_loadu_pd(Mp[3] + n);
        v4d t0 = _mm256_unpacklo_pd(a, b), t1 = _mm256_unpackhi_pd(a, b), t2 = _mm256_unpacklo_pd(c, d), t3 = _mm256_unpackhi_pd(c, d);
        MBATCH[n] = _mm256_permute2f128_pd(t0, t2, 0x20);
        MBATCH[n + 1] = _mm256_permute2f128_pd(t1, t3, 0x20);
        MBATCH[n + 2] = _mm256_permute2f128_pd(t0, t2, 0x31);
        MBATCH[n + 3] = _mm256_permute2f128_pd(t1, t3, 0x31);
    }
    for (int n = n4; n < NT; n++) MBATCH[n] = _mm256_set_pd(Mp[3][n], Mp[2][n], Mp[1][n], Mp[0][n]);
    compute_D(DT0, _mm256_load_pd(rx), _mm256_load_pd(ry), _mm256_load_pd(rz), DBUF);
    m2l_contract(DBUF, MBATCH, LACC);
    NB = 0;
}

// evaluate multipole of B directly at the particles of A
static void m2p_(int A, int B);
static void m2p(int A, int B) { PROF_BEGIN m2p_(A, B); PROF_END(2) }
static void m2p_(int A, int B) {
    const Cell &a = cells[A], &b = cells[B];
    const double *M = cell_M(B, 0);
    v4d bx = _mm256_set1_pd(b.cx), by = _mm256_set1_pd(b.cy), bz = _mm256_set1_pd(b.cz);
    for (int i = a.b; i < a.e; i += 4) {
        int nv = std::min(4, a.e - i);
        v4d rx = _mm256_sub_pd(_mm256_loadu_pd(X + i), bx);
        v4d ry = _mm256_sub_pd(_mm256_loadu_pd(Y + i), by);
        v4d rz = _mm256_sub_pd(_mm256_loadu_pd(Z + i), bz);
        compute_D(DT1, rx, ry, rz, DBUF);
        v4d ax = _mm256_setzero_pd(), ay = ax, az = ax, ax2 = ax, ay2 = ax, az2 = ax;
        int n = 0;
        for (; n + 1 < NT; n += 2) {
            v4d m0 = _mm256_broadcast_sd(M + n), m1 = _mm256_broadcast_sd(M + n + 1);
            ax = _mm256_fmadd_pd(DBUF[M2P_IX[n]], m0, ax); ay = _mm256_fmadd_pd(DBUF[M2P_IY[n]], m0, ay); az = _mm256_fmadd_pd(DBUF[M2P_IZ[n]], m0, az);
            ax2 = _mm256_fmadd_pd(DBUF[M2P_IX[n + 1]], m1, ax2); ay2 = _mm256_fmadd_pd(DBUF[M2P_IY[n + 1]], m1, ay2); az2 = _mm256_fmadd_pd(DBUF[M2P_IZ[n + 1]], m1, az2);
        }
        for (; n < NT; n++) {
            v4d m0 = _mm256_broadcast_sd(M + n);
            ax = _mm256_fmadd_pd(DBUF[M2P_IX[n]], m0, ax); ay = _mm256_fmadd_pd(DBUF[M2P_IY[n]], m0, ay); az = _mm256_fmadd_pd(DBUF[M2P_IZ[n]], m0, az);
        }
        ax = _mm256_add_pd(ax, ax2); ay = _mm256_add_pd(ay, ay2); az = _mm256_add_pd(az, az2);
        alignas(32) double tx[4], ty[4], tz[4];
        _mm256_store_pd(tx, ax); _mm256_store_pd(ty, ay); _mm256_store_pd(tz, az);
        for (int l = 0; l < nv; l++) { AX[i + l] -= tx[l]; AY[i + l] -= ty[l]; AZ[i + l] -= tz[l]; }
    }
}

template <bool COUNT>
static void visit(int A, int depth, const int *cand, int ncand, const double *Lpar, int parent) {
    if (!COUNT) {
        if (ABORTED) return;
        if ((++VISITS & 63) == 0 && cpu_now() > ABORT_T) { ABORTED = true; return; }
    }
    const Cell &a = cells[A];
    std::vector<int> &df = deferv[depth];
    df.clear();
    work.assign(cand, cand + ncand);
    double na = a.e - a.b;
    bool anym2l = false;
    double tolA = 0;
    if (MACMODE == 1) { tolA = TOL * AMIN[A]; tolA *= tolA; }
    if (!COUNT) { CUR_A = A; NB = 0; SBN = 0; }
    if (COUNT) cnt_visit += 1;
    while (!work.empty()) {
        int B = work.back(); work.pop_back();
        if (COUNT) cnt_exam += 1;
        const Cell &b = cells[B];
        double nbp = b.e - b.b;
        double npair = na * nbp;
        double cost_m2l = RATIO + (MIDX[B] < 0 ? nbp * (NT * 0.06) : 0.0);
        if (npair <= cost_m2l) {
            if (COUNT) cnt_pp += CW * npair; else sb_add(b.b, b.e);
            continue;
        }
        double dx = a.cx - b.cx, dy = a.cy - b.cy, dz = a.cz - b.cz;
        double R2 = dx * dx + dy * dy + dz * dz;
        double s = a.rmax + b.rmax;
        bool acc = s * s < THETA2 * R2;
        if (acc && MACMODE == 1) {
            if (USE_REFF) { double se = a.rmax + REFF[B]; acc = (b.mass * b.mass) * ipow(se * se / R2, P + 1) <= tolA * R2 * R2; }
            else acc = (b.mass * b.mass) * ipow(s * s / R2, P) <= tolA * R2 * R2;
        }
        if (acc) {
            if (COUNT) { cnt_m2l += CW; if (MIDX[B] < 0) cnt_otf += CW * nbp; }
            else {
                if (!anym2l) { for (int n = 0; n < NT; n++) LACC[n] = _mm256_setzero_pd(); }
                BSRC[NB++] = B;
                if (NB == 4) flush_m2l();
            }
            anym2l = true;
            continue;
        }
        if (a.nch == 0) {
            if (b.nch == 0) {
                if (COUNT) cnt_pp += CW * npair; else sb_add(b.b, b.e);
                continue;
            }
            // M2P: per-particle evaluation of B's multipole (target radius -> 0)
            double R = sqrt(R2), Rm = R - a.rmax;
            if (nbp > RATIO_M2P && Rm > 0 && b.rmax < 0.8 * Rm) {
                double Rm2 = Rm * Rm;
                double rb = (MACMODE == 1 && USE_REFF) ? REFF[B] : b.rmax;
                bool ok = MACMODE == 0 ? (b.rmax * b.rmax < THETA2 * Rm2)
                                       : (b.mass * b.mass) * ipow(rb * rb / Rm2, P + 1 + (USE_REFF ? 1 : 0)) <= tolA * Rm2 * Rm2;
                if (ok) {
                    if (COUNT) { cnt_m2p += CW * na; if (MIDX[B] < 0) cnt_otf += CW * nbp; }
                    else m2p(A, B);
                    continue;
                }
            }
            for (int q = 0; q < b.nch; q++) work.push_back(b.child + q);
            continue;
        }
        if (b.nch != 0 && b.rmax > a.rmax) {
            for (int q = 0; q < b.nch; q++) work.push_back(b.child + q);
        } else df.push_back(B);
    }
    double *LA = nullptr;
    if (!COUNT && SBN > 0) {
        while (SBN & 7) { SBX[SBN] = SBY[SBN] = SBZ[SBN] = 0.0; SBM[SBN] = 0.0; SBN++; }
        p2p(a.b, a.e, SBX, SBY, SBZ, SBM, 0, (int)SBN);
        SBN = 0;
    }
    if (!COUNT) {
        bool has = false;
        LA = LSTACK + (size_t)depth * NT;
        if (Lpar) {
            const Cell &pc = cells[parent];
            l2l(Lpar, a.cx - pc.cx, a.cy - pc.cy, a.cz - pc.cz, LA);
            has = true;
        }
        if (anym2l) {
            flush_m2l();
            if (!has) memset(LA, 0, sizeof(double) * NT);
            for (int n = 0; n < NT; n++) {
                alignas(32) double t[4];
                _mm256_store_pd(t, LACC[n]);
                LA[n] += (t[0] + t[1]) + (t[2] + t[3]);
            }
            has = true;
        }
        if (!has) LA = nullptr;
    } else {
        if (Lpar || anym2l) LA = (double *)1;
    }
    if (a.nch == 0) {
        if (LA) { if (COUNT) cnt_l2p += CW * na; else l2p(a, LA); }
        if (!COUNT) DONE[A] = 1;
        return;
    }
    if (COUNT && SAMPLE_K > 1 && depth == SAMPLE_DEPTH) {
        double w0 = CW;
        unsigned h = (unsigned)A * 2654435761u;
        int cnt = 0;
        for (int q = 0; q < a.nch; q++) {
            if (((h >> 7) + q) % SAMPLE_K != 0) continue;
            cnt++;
        }
        if (cnt == 0) { CW = w0 * a.nch; visit<COUNT>(a.child + (int)((h >> 7) % a.nch), depth + 1, df.data(), (int)df.size(), LA, A); CW = w0; return; }
        CW = w0 * (double)a.nch / cnt;
        for (int q = 0; q < a.nch; q++)
            if (((h >> 7) + q) % SAMPLE_K == 0) visit<COUNT>(a.child + q, depth + 1, df.data(), (int)df.size(), LA, A);
        CW = w0;
        return;
    }
    for (int q = 0; q < a.nch; q++) visit<COUNT>(a.child + q, depth + 1, df.data(), (int)df.size(), LA, A);
}

static void choose_nstore(int ncell, double membytes) {
    // smallest NSTORE (>= NLEAF/2) whose multipole storage fits in membytes
    std::vector<long> hist(65, 0);
    for (int ci = 0; ci < ncell; ci++) { int n = cells[ci].e - cells[ci].b; hist[std::min(n, 64)]++; }
    long cum = 0; int ns = 65;
    for (int s = 64; s >= 1; s--) {
        cum += hist[s];
        if ((double)cum * NT * 8.0 > membytes) break;
        ns = s;
    }
    NSTORE = std::max(1, std::min(ns, 64));
    if (ns == 65) NSTORE = 64;
}
static void setup_store(int ncell) {
    MIDX.assign(ncell, -1);
    long k = 0;
    for (int ci = 0; ci < ncell; ci++)
        if (cells[ci].e - cells[ci].b >= NSTORE || ci == 0) { MIDX[ci] = k; k += NT; }
    MSTORE = (double *)malloc(sizeof(double) * (size_t)std::max(k, 1L));
}

static double MEMBYTES = 700e6;
static void run_fmm(int ncell) {
    choose_nstore(ncell, MEMBYTES);
    setup_store(ncell);
    init_m2p_index();
    for (int ci = ncell - 1; ci >= 0; ci--) {
        if (MIDX[ci] < 0) continue;
        Cell &c = cells[ci];
        double *M = MSTORE + MIDX[ci];
        memset(M, 0, sizeof(double) * NT);
        if (c.nch == 0) p2m_range(c.b, c.e, c.cx, c.cy, c.cz, M);
        else {
            for (int q = 0; q < c.nch; q++) {
                int ch = c.child + q;
                const Cell &cc = cells[ch];
                if (MIDX[ch] >= 0) m2m_add(MSTORE + MIDX[ch], c.cx - cc.cx, c.cy - cc.cy, c.cz - cc.cz, M);
                else p2m_range(cc.b, cc.e, c.cx, c.cy, c.cz, M);
            }
        }
    }
    if (!LSTACK) LSTACK = (double *)malloc(sizeof(double) * NTMAX * 160);
    int root = 0;
    visit<false>(0, 0, &root, 1, nullptr, -1);
    free(MSTORE); MSTORE = nullptr;
}

// ---------------------------------------------------------------- cost model (dev machine, microseconds)
static const double PP_COST_US = 1.075e-3;
static double m2l_cost_us(int p) {
    static const double tab[MAXP + 1] = {0.01, 0.012, 0.025, 0.045, 0.07, 0.12, 0.2, 0.31, 0.45, 0.63, 0.91, 1.35, 1.95, 2.8, 4.0, 5.8, 7.9, 14, 18.5, 24, 31};
    return tab[std::min(std::max(p, 0), MAXP)];
}
static double m2p_cost_us(int p) {
    static const double tab[MAXP + 1] = {0.01, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.27, 0.35, 0.45, 0.57, 0.7, 0.86, 1.05, 1.3, 1.6, 2.0, 2.4, 2.9};
    return tab[std::min(std::max(p, 0), MAXP)];
}
static double cell_cost_us(int p) { double r = p / 12.0; return 7.5 * r * r * r * r; }
static double part_cost_us(int p) { double r = p / 12.0; return 0.42 * r * r * r; }
static double predict_us(int p, int ncell) {
    return cnt_pp * PP_COST_US + cnt_m2l * m2l_cost_us(p) + cnt_m2p * m2p_cost_us(p) + (double)ncell * cell_cost_us(p) +
           (double)N * part_cost_us(p) + cnt_otf * 0.25 * (p / 12.0) * (p / 12.0) * (p / 12.0) + cnt_exam * EXAM_US + cnt_visit * VISIT_US;
}
static double err_factor(int p) { return p <= 8 ? 0.3 : p <= 10 ? 0.16 : p <= 12 ? 0.09 : 0.075; }

static void compute_reff(int p) {
    int ncell = (int)cells.size();
    REFF.assign(ncell, 0.0);
    for (int ci = 0; ci < ncell; ci++) {
        const Cell &c = cells[ci];
        double s = 0;
        for (int i = c.b; i < c.e; i++) {
            double dx = X[i] - c.cx, dy = Y[i] - c.cy, dz = Z[i] - c.cz;
            double d2 = dx * dx + dy * dy + dz * dz;
            s += MS[i] * ipow(d2, (p + 1) / 2) * (((p + 1) & 1) ? sqrt(d2) : 1.0);
        }
        REFF[ci] = c.mass > 0 ? pow(s / c.mass, 1.0 / (p + 1)) : c.rmax;
        if (REFF[ci] > c.rmax) REFF[ci] = c.rmax;
    }
}
static void set_order(int p) {
    init_tables(p);
    RATIO = m2l_cost_us(P) / PP_COST_US;
    RATIO_M2P = m2p_cost_us(P) / PP_COST_US;
}
static void count_pass(int ncell) {
    MIDX.assign(ncell, -1);
    for (int ci = 0; ci < ncell; ci++) if (cells[ci].e - cells[ci].b >= NSTORE || ci == 0) MIDX[ci] = 0;
    cnt_m2l = cnt_pp = cnt_l2p = cnt_m2p = cnt_otf = cnt_exam = cnt_visit = 0;
    int root = 0;
    visit<true>(0, 0, &root, 1, nullptr, -1);
}

// smallest-eigenvalue fraction of the covariance of the inner 90% of particles (subsampled); small => flat disc
static double flatness(const PA *p, int n) {
    int stride = std::max(1, n / 65536);
    std::vector<double> xs, ys, zs;
    for (int i = 0; i < n; i += stride) { xs.push_back(p[i].x); ys.push_back(p[i].y); zs.push_back(p[i].z); }
    int m = (int)xs.size();
    if (m < 16) return 1.0;
    auto med = [](std::vector<double> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
    double cx = med(xs), cy = med(ys), cz = med(zs);
    std::vector<double> d(m);
    for (int i = 0; i < m; i++) d[i] = (xs[i] - cx) * (xs[i] - cx) + (ys[i] - cy) * (ys[i] - cy) + (zs[i] - cz) * (zs[i] - cz);
    std::vector<double> dd = d;
    std::nth_element(dd.begin(), dd.begin() + (int)(0.9 * m), dd.end());
    double lim = dd[(int)(0.9 * m)];
    double C[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, mx = 0, my = 0, mz = 0; int k = 0;
    for (int i = 0; i < m; i++) if (d[i] <= lim) { mx += xs[i]; my += ys[i]; mz += zs[i]; k++; }
    if (k < 8) return 1.0;
    mx /= k; my /= k; mz /= k;
    for (int i = 0; i < m; i++) if (d[i] <= lim) {
        double v[3] = {xs[i] - mx, ys[i] - my, zs[i] - mz};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) C[a][b] += v[a] * v[b];
    }
    // Jacobi eigenvalues
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = fabs(C[0][1]) + fabs(C[0][2]) + fabs(C[1][2]);
        if (off < 1e-14 * (fabs(C[0][0]) + fabs(C[1][1]) + fabs(C[2][2]))) break;
        for (int pp = 0; pp < 2; pp++) for (int qq = pp + 1; qq < 3; qq++) {
            if (fabs(C[pp][qq]) < 1e-300) continue;
            double th = 0.5 * atan2(2 * C[pp][qq], C[qq][qq] - C[pp][pp]);
            double c = cos(th), s = sin(th);
            for (int r = 0; r < 3; r++) { double a1 = C[r][pp], a2 = C[r][qq]; C[r][pp] = c * a1 - s * a2; C[r][qq] = s * a1 + c * a2; }
            for (int r = 0; r < 3; r++) { double a1 = C[pp][r], a2 = C[qq][r]; C[pp][r] = c * a1 - s * a2; C[qq][r] = s * a1 + c * a2; }
        }
    }
    double e0 = C[0][0], e1 = C[1][1], e2 = C[2][2];
    double tot = e0 + e1 + e2;
    if (!(tot > 0)) return 1.0;
    return std::min(e0, std::min(e1, e2)) / tot;
}

// ---------------------------------------------------------------- main
static double env_d(const char *name, double def) {
    const char *s = getenv(name);
    return s ? atof(s) : def;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: solve INPUT OUTPUT\n"); return 1; }
    double t_start = cpu_now();
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("input"); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    N = (int)(sz / 32);
    pa = (PA *)malloc(sizeof(PA) * (N + 8));
    {
        double *raw = (double *)pa;
        size_t got = fread(raw, 32, N, f);
        (void)got;
        // input rows are m,x,y,z -> reorder to x,y,z,m
        for (int i = 0; i < N; i++) {
            double m = raw[4 * i], x = raw[4 * i + 1], y = raw[4 * i + 2], z = raw[4 * i + 3];
            pa[i].x = x; pa[i].y = y; pa[i].z = z; pa[i].m = m;
        }
    }
    fclose(f);
    double budget = env_d("GALAXY_CPU_LIMIT_S", 0.0);
    if (!(budget > 0)) budget = std::max(0.5, 13.7e-6 * N);   // conservative default if the limit is not provided
    if (N == 0) {
        FILE *g0 = fopen(argv[2], "wb");
        if (!g0) return 1;
        fclose(g0);
        return 0;
    }
    int verbose = (int)env_d("FMM_VERBOSE", 0);

    int p = (int)env_d("FMM_P", 10);
    double theta = env_d("FMM_THETA", 0.75);
    double flat = flatness(pa, N);
    NLEAF = (int)env_d("FMM_NLEAF", flat < 0.05 ? 32 : 24);
    NSTORE = (int)env_d("FMM_NSTORE", 64);
    RATIO_M2P = env_d("FMM_RM2P", 0.6 * m2l_cost_us(p) / PP_COST_US);
    init_tables(p);
    THETA2 = theta * theta;
    RATIO = env_d("FMM_RATIO", m2l_cost_us(P) / PP_COST_US);

    // tree
    pt = (PA *)malloc(sizeof(PA) * (N + 8));
    ia = (int *)malloc(sizeof(int) * (N + 8));
    itmp = (int *)malloc(sizeof(int) * (N + 8));
    oc = (unsigned char *)malloc(N + 8);
    for (int i = 0; i < N; i++) ia[i] = i;
    cells.reserve(N / 4 + 16);
    cells.resize(1);
    cells[0].b = 0; cells[0].e = N;
    build(0, 0);
    free(pt); free(itmp); free(oc);
    int NP = N + 16;
    X = (double *)aligned_alloc(64, sizeof(double) * NP);
    Y = (double *)aligned_alloc(64, sizeof(double) * NP);
    Z = (double *)aligned_alloc(64, sizeof(double) * NP);
    MS = (double *)aligned_alloc(64, sizeof(double) * NP);
    AX = (double *)aligned_alloc(64, sizeof(double) * NP);
    AY = (double *)aligned_alloc(64, sizeof(double) * NP);
    AZ = (double *)aligned_alloc(64, sizeof(double) * NP);
    for (int i = 0; i < N; i++) { X[i] = pa[i].x; Y[i] = pa[i].y; Z[i] = pa[i].z; MS[i] = pa[i].m; }
    for (int i = N; i < NP; i++) { X[i] = Y[i] = Z[i] = 0; MS[i] = 0; }
    memset(AX, 0, sizeof(double) * NP); memset(AY, 0, sizeof(double) * NP); memset(AZ, 0, sizeof(double) * NP);
    IDX = ia;
    free(pa);
    cell_props();
    double t_tree = cpu_now();

    int ncell = (int)cells.size();
    MACMODE = 1;
    // ---- cheap pre-pass for |a| estimates (also the fallback answer)
    DONE.assign(ncell, 0);
    {
        int p0 = (int)env_d("FMM_P0", 2);
        set_order(p0);
        THETA2 = env_d("FMM_TH0", 0.95); THETA2 *= THETA2; RATIO = env_d("FMM_RATIO0", 64); MACMODE = 0;
        run_fmm(ncell);
        if (verbose) fprintf(stderr, "pre prof(s): p2p %.3f m2l %.3f m2p %.3f l2p %.3f l2l %.3f p2m %.3f m2m %.3f\n", TPROF[0]/2.595e9, TPROF[1]/2.595e9, TPROF[2]/2.595e9, TPROF[3]/2.595e9, TPROF[4]/2.595e9, TPROF[5]/2.595e9, TPROF[6]/2.595e9);
        memset(TPROF, 0, sizeof(TPROF));
        AMIN.assign(ncell, 0.0);
        for (int ci = ncell - 1; ci >= 0; ci--) {
            const Cell &c = cells[ci];
            double m = 1e300;
            if (c.nch == 0) {
                for (int i = c.b; i < c.e; i++) m = std::min(m, AX[i] * AX[i] + AY[i] * AY[i] + AZ[i] * AZ[i]);
                m = sqrt(m);
            } else
                for (int q = 0; q < c.nch; q++) m = std::min(m, AMIN[c.child + q]);
            AMIN[ci] = m;
        }
        // keep fallback copy
        PREAX = (double *)malloc(sizeof(double) * NP); PREAY = (double *)malloc(sizeof(double) * NP); PREAZ = (double *)malloc(sizeof(double) * NP);
        memcpy(PREAX, AX, sizeof(double) * NP); memcpy(PREAY, AY, sizeof(double) * NP); memcpy(PREAZ, AZ, sizeof(double) * NP);
        memset(AX, 0, sizeof(double) * NP); memset(AY, 0, sizeof(double) * NP); memset(AZ, 0, sizeof(double) * NP);
        MACMODE = 1;
        THETA2 = theta * theta;
    }
    double t_pre = cpu_now();
    // ---- parameter selection
    double safety = env_d("FMM_SAFETY", budget < 3.0 ? 0.85 : (budget < 8.0 ? 0.87 : 0.89));
    double t_out_est = 0.02 + 6e-8 * N;
    int ncount = 0;
    USE_REFF = (int)env_d("FMM_REFF", 1);
    if (getenv("FMM_P") && getenv("FMM_TOL")) {
        set_order(p);
        if (USE_REFF) compute_reff(P);
        TOL = env_d("FMM_TOL", 1e-8);
        count_pass(ncell); ncount++;
    } else {
        // order from the budget per particle; tolerance by secant search on predicted time
        double bpp = budget / N * 1e6;
        int pp = (int)env_d("FMM_PAUTO", (bpp < 11 ? 7 : (bpp < 20 ? 9 : (bpp < 40 ? 10 : 11))) + (flat < 0.05 ? 1 : 0));
        SAMPLE_K = 1;
        set_order(pp);
        if (USE_REFF) compute_reff(pp);
        double lt = std::max(-9.0, std::min(-4.0, -4.8 - 0.12 * (bpp - 13.7) - (flat < 0.05 ? 0.6 : 0.0)));
        double slope = 0.3;
        std::vector<std::pair<double, double>> pts;   // (log tol, predicted seconds)
        int maxit = (int)env_d("FMM_MAXIT", N > 2000000 ? 3 : (N > 300000 ? 4 : 5));
        for (int it = 0; it < maxit + 4; it++) {
            if (it >= maxit) {   // extra iterations only while nothing fits
                double av = budget * safety - cpu_now() - t_out_est;
                bool any = false;
                for (auto &q : pts) if (q.second <= av) any = true;
                if (any) break;
            }
            TOL = pow(10.0, lt);
            count_pass(ncell); ncount++;
            double tpred = predict_us(pp, ncell) * 1e-6 * OVERHEAD * (N > 2000000 ? 1.05 : 1.0);
            pts.emplace_back(lt, tpred);
            double avail = budget * safety - cpu_now() - t_out_est;
            if (verbose) fprintf(stderr, "  P=%d lt=%.2f pred=%.3f avail=%.3f (m2l=%.3g pp=%.3g m2p=%.3g)\n", pp, lt, tpred, avail, cnt_m2l, cnt_pp, cnt_m2p);
            if (tpred <= avail && tpred >= 0.92 * avail) break;          // close enough below the target
            if (lt >= -2.5 && tpred > avail) {
                // tolerance no longer binds: widen the opening-angle cap and re-count
                double th = sqrt(THETA2);
                if (th < 0.9) { THETA2 = std::min(0.9, th + 0.1); THETA2 *= THETA2; pts.clear(); continue; }
                break;
            }
            // local slope from the two nearest evaluated points
            if (pts.size() >= 2) {
                auto &p1 = pts[pts.size() - 2], &p2 = pts.back();
                if (fabs(p2.first - p1.first) > 0.05) {
                    double s = (log10(p1.second) - log10(p2.second)) / (p2.first - p1.first);
                    if (s > 0.03 && s < 1.5) slope = s;
                }
            }
            double target = log10(std::max(avail * 0.965, 1e-3));
            double nlt = lt + (log10(std::max(tpred, 1e-6)) - target) / slope;
            // stay inside the bracket of known feasible / infeasible points
            double fe = 1e9, in = -1e9;
            for (auto &q : pts) { if (q.second <= avail) fe = std::min(fe, q.first); else in = std::max(in, q.first); }
            if (fe < 1e8 && in > -1e8 && (nlt >= fe || nlt <= in)) nlt = 0.5 * (fe + in);
            if (fe < 1e8 && in > -1e8 && fe - in < 0.12) break;
            nlt = std::max(lt - 2.5, std::min(lt + 2.5, nlt));
            nlt = std::max(-14.0, std::min(-2.0, nlt));
            if (fabs(nlt - lt) < 0.03) break;
            lt = nlt;
        }
        // final choice against the time that is actually left now
        double favail = budget * safety - cpu_now() - t_out_est;
        double feas_lt = 1e9;
        for (auto &q : pts) if (q.second <= favail && q.first < feas_lt) { feas_lt = q.first; PRED_CHOSEN = q.second; }
        if (feas_lt > 1e8) {
            // nothing fit: loosest evaluated point if it is not far off, else loosest tolerance and wider angle
            double best = 1e300, bl = -2.0;
            for (auto &q : pts) if (q.second < best) { best = q.second; bl = q.first; }
            if (best <= favail * 1.05) { feas_lt = bl; PRED_CHOSEN = best; }
            else { feas_lt = -2.0; THETA2 = 0.85 * 0.85; PRED_CHOSEN = -1; }
        }
        if (verbose) fprintf(stderr, "  chosen lt=%.2f pred=%.3f favail=%.3f\n", feas_lt, PRED_CHOSEN, favail);
        SAMPLE_K = 1;
        int best_p = pp; double best_lt = feas_lt;
        set_order(best_p);
        TOL = pow(10.0, best_lt);
        p = best_p;
    }
    ABORT_T = budget * env_d("FMM_ABORT", 0.97) - t_out_est - 0.01;
    double t_count = cpu_now();
    if (verbose) {
        fprintf(stderr, "flat=%.4f ", flat);
        fprintf(stderr, "N=%d cells=%d P=%d tol=%.3g nleaf=%d ratio=%.0f counts=%d tree %.3fs pre %.3fs select %.3fs | m2l=%.4g pp=%.4g m2p=%.4g l2p=%.4g exam=%.4g visit=%.4g raw=%.4f\n",
                N, ncell, P, TOL, NLEAF, RATIO, ncount, t_tree - t_start, t_pre - t_tree, t_count - t_pre, cnt_m2l, cnt_pp, cnt_m2p, cnt_l2p, cnt_exam, cnt_visit, predict_us(P, ncell) * 1e-6);
    }
    DONE.assign(ncell, 0);
    run_fmm(ncell);
    double t_walk = cpu_now();
    if (verbose) fprintf(stderr, "prof(s): p2p %.3f m2l %.3f m2p %.3f l2p %.3f l2l %.3f p2m %.3f m2m %.3f\n", TPROF[0]/2.595e9, TPROF[1]/2.595e9, TPROF[2]/2.595e9, TPROF[3]/2.595e9, TPROF[4]/2.595e9, TPROF[5]/2.595e9, TPROF[6]/2.595e9);
    if (ABORTED) {
        long nfb = 0;
        for (int ci = 0; ci < ncell; ci++) {
            const Cell &c = cells[ci];
            if (c.nch == 0 && !DONE[ci]) {
                for (int i = c.b; i < c.e; i++) { AX[i] = PREAX[i]; AY[i] = PREAY[i]; AZ[i] = PREAZ[i]; }
                nfb += c.e - c.b;
            }
        }
        if (verbose) fprintf(stderr, "ABORTED: %ld particles use fallback\n", nfb);
    }
    // output
    double *out = (double *)malloc(sizeof(double) * 3 * (size_t)N);
    for (int k = 0; k < N; k++) {
        int o = IDX[k];
        out[3 * (size_t)o] = AX[k]; out[3 * (size_t)o + 1] = AY[k]; out[3 * (size_t)o + 2] = AZ[k];
    }
    FILE *g = fopen(argv[2], "wb");
    if (!g) { perror("output"); return 1; }
    fwrite(out, sizeof(double), 3 * (size_t)N, g);
    fclose(g);
    double t_end = cpu_now();
    if (verbose) {
        FILE *st = fopen("/proc/self/status", "r");
        char line[256];
        while (st && fgets(line, sizeof line, st)) if (!strncmp(line, "VmHWM", 5)) fprintf(stderr, "%s", line);
        if (st) fclose(st);
    }
    if (verbose)
        fprintf(stderr, "times: tree %.3f pre %.3f select %.3f fmm %.3f (pred %.3f) out %.3f total %.3f (budget %.2f)\n", t_tree - t_start,
                t_pre - t_tree, t_count - t_pre, t_walk - t_count, PRED_CHOSEN, t_end - t_walk, t_end - t_start, budget);
    return 0;
}
