// galaxy.cpp -- Cartesian fast multipole method (Dehnen-style dual tree traversal)
// for gravitational accelerations of galaxy snapshots.
//
//   a_i = G * sum_{j != i} m_j (x_j - x_i) / (|x_j-x_i|^2 + eps^2)^{3/2}
//   G = 1, eps = 0.01, equal masses, total mass 1.
//
// Build:  g++ -O3 -mavx2 -mfma -fno-math-errno -o solve galaxy.cpp
// Usage:  ./solve INPUT OUTPUT        (GALAXY_CPU_LIMIT_S gives the CPU budget)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <ctime>

#define PMAX 10
static const double EPS2 = 1.0e-4;

static inline double cpu_now() {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// ------------------------------------------------------------------ SIMD
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
typedef __m256d V4;
static inline V4 vload(const double* p) { return _mm256_loadu_pd(p); }
static inline void vstore(double* p, V4 v) { _mm256_storeu_pd(p, v); }
static inline V4 vfmadd(V4 a, V4 b, V4 c) { return _mm256_fmadd_pd(a, b, c); }
static inline V4 vmul(V4 a, V4 b) { return _mm256_mul_pd(a, b); }
static inline V4 vsub(V4 a, V4 b) { return _mm256_sub_pd(a, b); }
static inline V4 vbcast(double a) { return _mm256_set1_pd(a); }
static inline V4 vzero() { return _mm256_setzero_pd(); }
static inline double vhsum(V4 v) {
    __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
}
// rinv = 1/sqrt(r2) via single precision rsqrt + two Newton steps (full double accuracy)
static inline V4 vrsqrt(V4 r2) {
    __m128 f = _mm256_cvtpd_ps(r2);
    f = _mm_rsqrt_ps(f);
    V4 y = _mm256_cvtps_pd(f);
    V4 h = _mm256_set1_pd(0.5), t = _mm256_set1_pd(1.5);
    y = _mm256_mul_pd(y, _mm256_fnmadd_pd(_mm256_mul_pd(h, r2), _mm256_mul_pd(y, y), t));
    y = _mm256_mul_pd(y, _mm256_fnmadd_pd(_mm256_mul_pd(h, r2), _mm256_mul_pd(y, y), t));
    return y;
}
#define HAVE_SIMD 1
#else
struct V4 { double v[4]; };
static inline V4 vload(const double* p) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = p[i]; return r; }
static inline void vstore(double* p, V4 v) { for (int i = 0; i < 4; ++i) p[i] = v.v[i]; }
static inline V4 vfmadd(V4 a, V4 b, V4 c) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b.v[i] + c.v[i]; return r; }
static inline V4 vmul(V4 a, V4 b) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b.v[i]; return r; }
static inline V4 vsub(V4 a, V4 b) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] - b.v[i]; return r; }
static inline V4 vbcast(double a) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = a; return r; }
static inline V4 vzero() { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = 0; return r; }
static inline double vhsum(V4 v) { return v.v[0] + v.v[1] + v.v[2] + v.v[3]; }
static inline V4 vrsqrt(V4 r2) { V4 r; for (int i = 0; i < 4; ++i) r.v[i] = 1.0 / std::sqrt(r2.v[i]); return r; }
#define HAVE_SIMD 0
#endif

static inline void axpy(double* L, const double* D, V4 vma, int len) {
    V4 l = vfmadd(vma, vload(D), vload(L));
    vstore(L, l);
    if (len > 4) {
        l = vfmadd(vma, vload(D + 4), vload(L + 4));
        vstore(L + 4, l);
        if (len > 8) {
            l = vfmadd(vma, vload(D + 8), vload(L + 8));
            vstore(L + 8, l);
        }
    }
}

// ------------------------------------------------------------------ layout
// 3D index (a,b,c) with a+b+c <= P, rows (a,b) of length pad4(P-a-b+1)+EXTRA.
// Rows are grouped by the first index a so that all rows with the same a are contiguous.
static constexpr int pad4(int n) { return (n + 3) & ~3; }

template <int P, int EXTRA>
struct Layout {
    int abase[P + 1];        // offset of the block of rows with first index a
    int rowlen[P + 1];       // rowlen[a+b] = padded length of the row (a,b)
    int roff[P + 1][P + 1];  // roff[a][b] = offset of the row (a,b)
    int size;
    constexpr Layout() : abase(), rowlen(), roff(), size(0) {
        int off = 0;
        for (int a = 0; a <= P; ++a) {
            abase[a] = off;
            for (int b = 0; b <= P - a; ++b) {
                int len = pad4(P - a - b + 1) + EXTRA;
                rowlen[a + b] = len;
                roff[a][b] = off;
                off += len;
            }
        }
        size = off;
    }
    inline int idx(int a, int b, int c) const { return roff[a][b] + c; }
};

static constexpr Layout<PMAX, 0> ML{};     // moments and local coefficients
static constexpr Layout<2 * PMAX, 4> WL{}; // shift kernel buffer

// ------------------------------------------------------------------ tree
struct Cell {
    double cx, cy, cz, rad, mass;
    int start, count, pcount; // particle range (tree order); pcount is padded to a multiple of 4
    int child, next;
};

static int N = 0, NCELL = 0;
static Cell* cells = nullptr;
static double *X = nullptr, *Y = nullptr, *Z = nullptr, *MASS = nullptr; // padded, tree order
static double *AX = nullptr, *AY = nullptr, *AZ = nullptr;
static double* mom = nullptr; // NCELL * ML.size
static double* Lstack[80];
static double* Lbuf = nullptr;
static std::vector<int> lists[80];

// tuning
static int pmax_g = 10, pmin_g = 2;
static double tol_g = 1e-4;
static double thr2[PMAX + 2];
static double theta2_acc = 1.0;
static int sampling_g = 1;
static unsigned long long t_work_g = 0;
static int nproc_cells = 0;
static double budget_fmm = 0, t_fmm_start = 0;
static int degraded = 0;
static int abort_fmm = 0;
static double hard_deadline = 0;
static long long n_m2l = 0, n_p2p = 0, n_mac = 0;
static int dbg = 0;

// ------------------------------------------------------------------ tree build
static double *X0 = nullptr, *Y0 = nullptr, *Z0 = nullptr, *M0 = nullptr; // file order
static std::vector<int> perm;
static int nleaf_g = 128;

static int build_rec(int start, int count) {
    int id = NCELL++;
    cells[id].start = start; cells[id].count = count; cells[id].pcount = count;
    cells[id].child = -1; cells[id].next = -1;
    if (count <= nleaf_g) return id;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = start; i < start + count; ++i) {
        int k = perm[i];
        double p[3] = {X0[k], Y0[k], Z0[k]};
        for (int a = 0; a < 3; ++a) {
            if (p[a] < lo[a]) lo[a] = p[a];
            if (p[a] > hi[a]) hi[a] = p[a];
        }
    }
    int ax = 0; double ext = hi[0] - lo[0];
    if (hi[1] - lo[1] > ext) { ax = 1; ext = hi[1] - lo[1]; }
    if (hi[2] - lo[2] > ext) { ax = 2; }
    const double* A = (ax == 0 ? X0 : (ax == 1 ? Y0 : Z0));
    int mid = count / 2;
    std::nth_element(perm.begin() + start, perm.begin() + start + mid, perm.begin() + start + count,
                     [A](int a, int b) { return A[a] < A[b]; });
    int c1 = build_rec(start, mid);
    int c2 = build_rec(start + mid, count - mid);
    cells[id].child = c1;
    cells[c1].next = c2;
    return id;
}

static double invf_tab[PMAX + 2];

// ------------------------------------------------------------------ moments
// A[a][b][c] = (-1)^(a+b+c) / (a!b!c!) * sum_j m_j dx^a dy^b dz^c   (dx = x_j - cx ...)
static void p2m(int id) {
    const Cell& c = cells[id];
    double* M = mom + (size_t)id * ML.size;
    memset(M, 0, ML.size * sizeof(double));
    double px[PMAX + 4], py[PMAX + 4], pz[PMAX + 4];
    for (int a = 0; a < PMAX + 4; ++a) px[a] = py[a] = pz[a] = 0.0;
    int p = pmax_g;
    for (int j = c.start; j < c.start + c.pcount; ++j) {
        double ex = -(X[j] - c.cx), ey = -(Y[j] - c.cy), ez = -(Z[j] - c.cz);
        double m = MASS[j];
        px[0] = py[0] = pz[0] = 1.0;
        for (int a = 1; a <= p; ++a) {
            px[a] = px[a - 1] * ex * invf_tab[a];   // (-ex)^a / a!
            py[a] = py[a - 1] * ey * invf_tab[a];
            pz[a] = pz[a - 1] * ez * invf_tab[a];
        }
        for (int a = 0; a <= p; ++a)
            for (int b = 0; a + b <= p; ++b) {
                V4 vt = vbcast(m * px[a] * py[b]);
                double* row = M + ML.idx(a, b, 0);
                int len = ML.rowlen[a + b];
                for (int k = 0; k < len; k += 4)
                    vstore(row + k, vfmadd(vt, vload(pz + k), vload(row + k)));
            }
    }
}

// shift kernel W[g] = s^g / g!  (stored with the 2*PMAX layout, padding zeroed)
static void build_w(double* W, double sx, double sy, double sz) {
    int p = pmax_g;
    double px[PMAX + 2], py[PMAX + 2], pz[PMAX + 2];
    double invf[PMAX + 2];
    invf[0] = 1.0;
    for (int a = 1; a <= PMAX; ++a) invf[a] = invf[a - 1] / a;
    px[0] = py[0] = pz[0] = 1.0;
    for (int a = 1; a <= p; ++a) { px[a] = px[a - 1] * sx; py[a] = py[a - 1] * sy; pz[a] = pz[a - 1] * sz; }
    for (int a = 0; a <= p; ++a)
        for (int b = 0; a + b <= p; ++b) {
            double t = px[a] * invf[a] * py[b] * invf[b];
            double* row = W + WL.idx(a, b, 0);
            int valid = p - a - b + 1;
            for (int k = 0; k < valid; ++k) row[k] = t * pz[k] * invf[k];
            int len = WL.rowlen[a + b];
            for (int k = valid; k < len; ++k) row[k] = 0.0;
        }
}

// B[a] += sum_{b <= a} A[b] * W[a-b]
static void shift_add(const double* A, double* B, const double* W) {
    int p = pmax_g;
    for (int a1 = 0; a1 <= p; ++a1)
        for (int a2 = 0; a2 <= p - a1; ++a2) {
            const double* Arow = A + ML.idx(a1, a2, 0);
            int nma = p - a1 - a2;
            for (int c3 = 0; c3 <= nma; ++c3) {
                double av = Arow[c3];
                if (av == 0.0) continue;
                V4 va = vbcast(av);
                for (int b1 = 0; b1 <= p - a1 - a2; ++b1) {
                    double* Bp = B + ML.idx(a1 + b1, a2, 0);
                    const double* Wp = W + WL.idx(b1, 0, c3);
                    int n = a1 + b1 + a2;
                    for (int b2 = 0; b2 <= p - a1 - a2 - b1; ++b2, ++n) {
                        int len = ML.rowlen[n];
                        axpy(Bp, Wp, va, len);
                        Bp += len;
                        Wp += WL.rowlen[b1 + b2];
                    }
                }
            }
        }
}

static void m2m(int id) {
    double* Mp = mom + (size_t)id * ML.size;
    memset(Mp, 0, ML.size * sizeof(double));
    double W[WL.size];
    for (int ch = cells[id].child; ch >= 0; ch = cells[ch].next) {
        const double* Mc = mom + (size_t)ch * ML.size;
        build_w(W, cells[id].cx - cells[ch].cx, cells[id].cy - cells[ch].cy, cells[id].cz - cells[ch].cz);
        shift_add(Mc, Mp, W);
    }
}

// ------------------------------------------------------------------ M2L
template <int P>
struct M2L {
    static constexpr Layout<2 * P, 4> DL{};
    static void run(const double* M, double* L, double dx, double dy, double dz) {
        double D[DL.size];
        double u = dx * dx + dy * dy + dz * dz + EPS2;
        double iu = 1.0 / u;
        D[0] = 1.0 / std::sqrt(u);
        for (int n = 0; n < 2 * P; ++n) {
            for (int a = 0; a <= n; ++a) {
                for (int b = 0; a + b <= n; ++b) {
                    int c = n - a - b;
                    int ia = a, ib = b, ic = c;
                    {
                        double s = -dz * D[DL.idx(ia, ib, ic)];
                        if (ic > 0) s -= ic * D[DL.idx(ia, ib, ic - 1)];
                        if (ia > 0) s -= 2.0 * dx * ia * D[DL.idx(ia - 1, ib, ic + 1)];
                        if (ib > 0) s -= 2.0 * dy * ib * D[DL.idx(ia, ib - 1, ic + 1)];
                        if (ic > 0) s -= 2.0 * dz * ic * D[DL.idx(ia, ib, ic)];
                        if (ia > 1) s -= ia * (ia - 1.0) * D[DL.idx(ia - 2, ib, ic + 1)];
                        if (ib > 1) s -= ib * (ib - 1.0) * D[DL.idx(ia, ib - 2, ic + 1)];
                        if (ic > 1) s -= ic * (ic - 1.0) * D[DL.idx(ia, ib, ic - 1)];
                        D[DL.idx(ia, ib, ic + 1)] = s * iu;
                    }
                    if (ic == 0) {
                        {
                            double s = -dy * D[DL.idx(ia, ib, 0)];
                            if (ib > 0) s -= ib * D[DL.idx(ia, ib - 1, 0)];
                            if (ia > 0) s -= 2.0 * dx * ia * D[DL.idx(ia - 1, ib + 1, 0)];
                            if (ib > 0) s -= 2.0 * dy * ib * D[DL.idx(ia, ib, 0)];
                            if (ia > 1) s -= ia * (ia - 1.0) * D[DL.idx(ia - 2, ib + 1, 0)];
                            if (ib > 1) s -= ib * (ib - 1.0) * D[DL.idx(ia, ib - 1, 0)];
                            D[DL.idx(ia, ib + 1, 0)] = s * iu;
                        }
                        if (ib == 0) {
                            double s = -dx * D[DL.idx(ia, 0, 0)];
                            if (ia > 0) s -= ia * D[DL.idx(ia - 1, 0, 0)];
                            if (ia > 0) s -= 2.0 * dx * ia * D[DL.idx(ia, 0, 0)];
                            if (ia > 1) s -= ia * (ia - 1.0) * D[DL.idx(ia - 1, 0, 0)];
                            D[DL.idx(ia + 1, 0, 0)] = s * iu;
                        }
                    }
                }
            }
        }
        // zero row padding
        for (int a = 0; a <= 2 * P; ++a)
            for (int b = 0; a + b <= 2 * P; ++b) {
                double* row = D + DL.idx(a, b, 0);
                int valid = 2 * P - a - b + 1;
                int len = DL.rowlen[a + b];
                for (int k = valid; k < len; ++k) row[k] = 0.0;
            }
        // contraction:  L[b] += sum_a M[a] * D[a+b]
        for (int a1 = 0; a1 <= P; ++a1) {
            for (int a2 = 0; a2 <= P - a1; ++a2) {
                const double* Mrow = M + ML.idx(a1, a2, 0);
                int nma = P - a1 - a2;
                for (int c3 = 0; c3 <= nma; ++c3) {
                    double ma = Mrow[c3];
                    if (ma == 0.0) continue;
                    V4 vma = vbcast(ma);
                    for (int b1 = 0; b1 <= P; ++b1) {
                        double* Lp = L + ML.abase[b1];
                        const double* Dp = D + DL.idx(a1 + b1, a2, c3);
                        int n = a1 + b1 + a2;
                        for (int b2 = 0; b2 <= P - b1; ++b2, ++n) {
                            int len = ML.rowlen[b1 + b2];
                            axpy(Lp, Dp, vma, len);
                            Lp += len;
                            Dp += DL.rowlen[n];
                        }
                    }
                }
            }
        }
    }
};

static inline void m2l_dispatch(const double* M, double* L, double dx, double dy, double dz, int p) {
    switch (p) {
        case 2: M2L<2>::run(M, L, dx, dy, dz); break;
        case 3: M2L<3>::run(M, L, dx, dy, dz); break;
        case 4: M2L<4>::run(M, L, dx, dy, dz); break;
        case 5: M2L<5>::run(M, L, dx, dy, dz); break;
        case 6: M2L<6>::run(M, L, dx, dy, dz); break;
        case 7: M2L<7>::run(M, L, dx, dy, dz); break;
        case 8: M2L<8>::run(M, L, dx, dy, dz); break;
        case 9: M2L<9>::run(M, L, dx, dy, dz); break;
        default: M2L<10>::run(M, L, dx, dy, dz); break;
    }
}

// ------------------------------------------------------------------ P2P
static void p2p(int B, int A) {
    if (dbg) ++n_p2p;
    const Cell& cb = cells[B];
    const Cell& ca = cells[A];
    const double* sx = X + ca.start;
    const double* sy = Y + ca.start;
    const double* sz = Z + ca.start;
    const double* sm = MASS + ca.start;
    int n = ca.pcount;
    V4 veps2 = vbcast(EPS2);
    for (int i = cb.start; i < cb.start + cb.pcount; ++i) {
        V4 tx = vbcast(X[i]), ty = vbcast(Y[i]), tz = vbcast(Z[i]);
        V4 ax = vzero(), ay = vzero(), az = vzero();
        for (int j = 0; j < n; j += 4) {
            V4 dx = vsub(vload(sx + j), tx);
            V4 dy = vsub(vload(sy + j), ty);
            V4 dz = vsub(vload(sz + j), tz);
            V4 r2 = vfmadd(dx, dx, vfmadd(dy, dy, vfmadd(dz, dz, veps2)));
            V4 rinv = vrsqrt(r2);
            V4 t = vmul(vload(sm + j), vmul(vmul(rinv, rinv), rinv));
            ax = vfmadd(t, dx, ax);
            ay = vfmadd(t, dy, ay);
            az = vfmadd(t, dz, az);
        }
        AX[i] += vhsum(ax);
        AY[i] += vhsum(ay);
        AZ[i] += vhsum(az);
    }
}

// ------------------------------------------------------------------ L2L / L2P
static void l2l(int parent, double* Lp, double* Lc, int child) {
    memset(Lc, 0, ML.size * sizeof(double));
    double W[WL.size];
    build_w(W, cells[child].cx - cells[parent].cx, cells[child].cy - cells[parent].cy,
            cells[child].cz - cells[parent].cz);
    shift_add(Lp, Lc, W);
}

static void l2p(int id, const double* L) {
    const Cell& c = cells[id];
    int p = pmax_g;
    double Ls[ML.size];
    memset(Ls, 0, ML.size * sizeof(double));
    for (int a = 0; a <= p; ++a)
        for (int b = 0; a + b <= p; ++b) {
            const double* src = L + ML.idx(a, b, 0);
            double* dst = Ls + ML.idx(a, b, 0);
            int valid = p - a - b + 1;
            double t = invf_tab[a] * invf_tab[b];
            for (int k = 0; k < valid; ++k) dst[k] = src[k] * t * invf_tab[k];
        }
    double px[PMAX + 4], py[PMAX + 4], pz[PMAX + 4], pzd[PMAX + 4];
    for (int a = 0; a < PMAX + 4; ++a) { px[a] = py[a] = pz[a] = pzd[a] = 0.0; }
    for (int j = c.start; j < c.start + c.pcount; ++j) {
        double ex = X[j] - c.cx, ey = Y[j] - c.cy, ez = Z[j] - c.cz;
        px[0] = py[0] = pz[0] = 1.0;
        for (int a = 1; a <= p; ++a) { px[a] = px[a - 1] * ex; py[a] = py[a - 1] * ey; pz[a] = pz[a - 1] * ez; }
        pzd[0] = 0.0;
        for (int a = 1; a <= p; ++a) pzd[a] = a * pz[a - 1];
        V4 ax = vzero(), ay = vzero(), az = vzero();
        for (int a = 0; a <= p; ++a)
            for (int b = 0; a + b <= p; ++b) {
                const double* row = Ls + ML.idx(a, b, 0);
                int len = ML.rowlen[a + b];
                V4 wx = vbcast(a * px[a - 1 >= 0 ? a - 1 : 0] * py[b]);
                V4 wy = vbcast(b * px[a] * py[b - 1 >= 0 ? b - 1 : 0]);
                V4 wz = vbcast(px[a] * py[b]);
                for (int k = 0; k < len; k += 4) {
                    V4 l = vload(row + k);
                    V4 t = vmul(l, vload(pz + k));
                    ax = vfmadd(wx, t, ax);
                    ay = vfmadd(wy, t, ay);
                    az = vfmadd(wz, vmul(l, vload(pzd + k)), az);
                }
            }
        AX[j] += vhsum(ax);
        AY[j] += vhsum(ay);
        AZ[j] += vhsum(az);
    }
}

// ------------------------------------------------------------------ traversal
static inline bool mac(int B, int A) {
    double dx = cells[B].cx - cells[A].cx, dy = cells[B].cy - cells[A].cy, dz = cells[B].cz - cells[A].cz;
    double r2 = dx * dx + dy * dy + dz * dz;
    double sa = cells[A].rad, sb = cells[B].rad;
    double r = std::sqrt(r2);
    double t = r - sa;
    if (t <= sb) return false;
    double th = sa / r;
    double tb = sb / t;
    if (tb > th) th = tb;
    return th * th <= theta2_acc;
}

static inline int order_for(double r2, double s2) {
    int lo = pmin_g, hi = pmax_g;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (s2 <= r2 * thr2[mid]) hi = mid; else lo = mid + 1;
    }
    return lo;
}


static inline void do_m2l(int B, int A, double* L) {
    if (dbg) ++n_m2l;
    double dx = cells[B].cx - cells[A].cx, dy = cells[B].cy - cells[A].cy, dz = cells[B].cz - cells[A].cz;
    double r2 = dx * dx + dy * dy + dz * dz;
    double sa = cells[A].rad, sb = cells[B].rad;
    double r = std::sqrt(r2);
    double t = r - sa;
    if (t < 1e-300) t = 1e-300;
    double th = sa / r;
    double tb = sb / t;
    if (tb > th) th = tb;
    int p = order_for(1.0, th * th);
    m2l_dispatch(mom + (size_t)A * ML.size, L, dx, dy, dz, p);
}

static void set_tol(double tol, int pmax) {
    tol_g = tol;
    pmax_g = pmax;
    if (pmax_g > PMAX) pmax_g = PMAX;
    for (int p = 0; p <= PMAX; ++p) thr2[p] = std::pow(tol, 2.0 / (p + 1.0));
    theta2_acc = thr2[pmax_g];
}

static std::vector<int>* cur_out = nullptr;
static int cur_tcell = 0;
static bool cur_leaf = false;
static bool cur_sampled = false;
static double* cur_L = nullptr;

static void src_walk(int A) {
    if (mac(cur_tcell, A)) {
        if (cur_sampled) do_m2l(cur_tcell, A, cur_L);
        return;
    }
    const Cell& ca = cells[A];
    if (ca.child < 0) {
        if (cur_leaf) { if (cur_sampled) p2p(cur_tcell, A); }
        else cur_out->push_back(A);
        return;
    }
    if (!cur_leaf) {
        for (int A2 = ca.child; A2 >= 0; A2 = cells[A2].next) {
            if (mac(cur_tcell, A2)) { if (cur_sampled) do_m2l(cur_tcell, A2, cur_L); }
            else cur_out->push_back(A2);
        }
    } else {
        for (int A2 = ca.child; A2 >= 0; A2 = cells[A2].next) src_walk(A2);
    }
}

static void fmm_cell(int tcell, int depth, bool parent_l) {
    if (abort_fmm) return;
    const Cell& cb = cells[tcell];
    double* L = Lstack[depth];
    bool leaf = (cb.child < 0);
    bool sampled = (sampling_g == 1) || (tcell % sampling_g == 0);
    if (sampled && !parent_l) memset(L, 0, ML.size * sizeof(double));
    unsigned long long t0 = 0;
    if (sampled) t0 = __builtin_ia32_rdtsc();
    std::vector<int>& out = lists[depth + 1];
    out.clear();
    cur_out = &out; cur_tcell = tcell; cur_leaf = leaf; cur_sampled = sampled; cur_L = L;
    const std::vector<int>& in = lists[depth];
    int nin = (int)in.size();
    for (int q = 0; q < nin; ++q) src_walk(in[q]);
    if (sampled) { t_work_g += __builtin_ia32_rdtsc() - t0; t0 = 0; }
    if (!leaf) {
        for (int C = cb.child; C >= 0; C = cells[C].next) {
            bool pl = sampled;
            if (sampled) {
                unsigned long long ta = __builtin_ia32_rdtsc();
                l2l(tcell, L, Lstack[depth + 1], C);
                t_work_g += __builtin_ia32_rdtsc() - ta;
            }
            fmm_cell(C, depth + 1, pl);
            if (sampling_g == 1) {
                if ((++nproc_cells & 255) == 0 && budget_fmm > 0) {
                    double el = cpu_now() - t_fmm_start;
                    if (cpu_now() > hard_deadline) { abort_fmm = 1; return; }
                    double frac = (double)nproc_cells / (double)NCELL;
                    if (el > 0.85 * budget_fmm * frac + 0.01 * budget_fmm && degraded < 40) {
                        ++degraded;
                        double tc = std::pow(0.6, pmax_g + 1.0);
                        set_tol(tol_g * 3.0 < tc ? tol_g * 3.0 : tc, pmax_g);
                    }
                }
            }
        }
    } else {
        if (sampled) l2p(tcell, L);
    }
    if (sampled && t0) t_work_g += __builtin_ia32_rdtsc() - t0;
}

static void run_fmm() {
    lists[0].clear();
    lists[0].push_back(0);
    t_work_g = 0;
    nproc_cells = 0;
    fmm_cell(0, 0, false);
}

// ------------------------------------------------------------------ direct sum (tiny N)
static void direct_sum(const double* x, const double* y, const double* z, const double* m,
                       double* ax, double* ay, double* az, int n) {
    for (int i = 0; i < n; ++i) {
        double tx = x[i], ty = y[i], tz = z[i];
        double sx = 0, sy = 0, sz = 0;
        for (int j = 0; j < n; ++j) {
            double dx = x[j] - tx, dy = y[j] - ty, dz = z[j] - tz;
            double r2 = dx * dx + dy * dy + dz * dz + EPS2;
            double rinv = 1.0 / std::sqrt(r2);
            double t = m[j] * rinv * rinv * rinv;
            sx += t * dx; sy += t * dy; sz += t * dz;
        }
        ax[i] = sx; ay[i] = sy; az[i] = sz;
    }
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s INPUT OUTPUT\n", argv[0]); return 1; }
    double t_start = cpu_now();
    double limit = 60.0;
    const char* e = getenv("GALAXY_CPU_LIMIT_S");
    if (e && atof(e) > 0) limit = atof(e);

    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open input\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    N = (int)(fsize / 32);
    if (N <= 0) { fprintf(stderr, "empty input\n"); fclose(f); return 1; }

    X0 = (double*)malloc((size_t)N * sizeof(double));
    Y0 = (double*)malloc((size_t)N * sizeof(double));
    Z0 = (double*)malloc((size_t)N * sizeof(double));
    M0 = (double*)malloc((size_t)N * sizeof(double));
    if (!X0 || !Y0 || !Z0 || !M0) { fprintf(stderr, "oom\n"); return 1; }
    {
        const int CH = 32768;
        std::vector<double> buf((size_t)CH * 4);
        int done = 0;
        while (done < N) {
            int want = std::min(CH, N - done);
            size_t got = fread(buf.data(), 32, (size_t)want, f);
            if ((int)got != want) { fprintf(stderr, "short read\n"); fclose(f); return 1; }
            for (int i = 0; i < want; ++i) {
                M0[done + i] = buf[4 * i + 0];
                X0[done + i] = buf[4 * i + 1];
                Y0[done + i] = buf[4 * i + 2];
                Z0[done + i] = buf[4 * i + 3];
            }
            done += want;
        }
    }
    fclose(f);

    FILE* fo = fopen(argv[2], "wb");
    if (!fo) { fprintf(stderr, "cannot open output\n"); return 1; }

    // ---- tiny problem: exact direct sum
    int direct_thr = 30000;
    if (getenv("GALAXY_DIRECT")) direct_thr = atoi(getenv("GALAXY_DIRECT"));
    if (N <= direct_thr) {
        std::vector<double> ax(N), ay(N), az(N);
        direct_sum(X0, Y0, Z0, M0, ax.data(), ay.data(), az.data(), N);
        std::vector<double> ob((size_t)N * 3);
        for (int i = 0; i < N; ++i) { ob[3 * i] = ax[i]; ob[3 * i + 1] = ay[i]; ob[3 * i + 2] = az[i]; }
        fwrite(ob.data(), 24, (size_t)N, fo);
        fclose(fo);
        return 0;
    }

    // ---- tree
    nleaf_g = (N >= 500000) ? 160 : ((N >= 100000) ? 128 : 96);
    if (getenv("GALAXY_NLEAF")) nleaf_g = atoi(getenv("GALAXY_NLEAF"));
    perm.resize(N);
    for (int i = 0; i < N; ++i) perm[i] = i;
    int maxcell = 4 * (N / nleaf_g + 2) + 16;
    cells = (Cell*)malloc((size_t)maxcell * sizeof(Cell));
    if (!cells) { fprintf(stderr, "oom\n"); return 1; }
    NCELL = 0;
    build_rec(0, N);

    // padded tree-order particle arrays
    long tot = 0;
    for (int i = 0; i < NCELL; ++i) {
        if (cells[i].child < 0) {
            cells[i].start = (int)tot;
            cells[i].pcount = (cells[i].count + 3) & ~3;
            tot += cells[i].pcount;
        }
    }
    size_t alloc = (size_t)tot + 16;
    X = (double*)malloc(alloc * sizeof(double));
    Y = (double*)malloc(alloc * sizeof(double));
    Z = (double*)malloc(alloc * sizeof(double));
    MASS = (double*)malloc(alloc * sizeof(double));
    AX = (double*)calloc(alloc, sizeof(double));
    AY = (double*)calloc(alloc, sizeof(double));
    AZ = (double*)calloc(alloc, sizeof(double));
    if (!X || !Y || !Z || !MASS || !AX || !AY || !AZ) { fprintf(stderr, "oom\n"); return 1; }
    std::vector<int> pos(N);
    {
        int k = 0;
        for (int i = 0; i < NCELL; ++i) {
            if (cells[i].child < 0) {
                int cnt = cells[i].count, pc = cells[i].pcount, st = cells[i].start;
                for (int j = 0; j < cnt; ++j, ++k) {
                    int id = perm[k];
                    X[st + j] = X0[id]; Y[st + j] = Y0[id]; Z[st + j] = Z0[id]; MASS[st + j] = M0[id];
                    pos[id] = st + j;
                }
                for (int j = cnt; j < pc; ++j) { X[st + j] = 0; Y[st + j] = 0; Z[st + j] = 0; MASS[st + j] = 0; }
            }
        }
    }
    free(X0); free(Y0); free(Z0); free(M0);
    X0 = Y0 = Z0 = M0 = nullptr;

    // ---- cell centers and radii
    for (int i = NCELL - 1; i >= 0; --i) {
        Cell& c = cells[i];
        double m = 0, sx = 0, sy = 0, sz = 0;
        if (c.child < 0) {
            for (int j = c.start; j < c.start + c.count; ++j) {
                double mm = MASS[j];
                m += mm; sx += mm * X[j]; sy += mm * Y[j]; sz += mm * Z[j];
            }
        } else {
            for (int ch = c.child; ch >= 0; ch = cells[ch].next) {
                double mm = cells[ch].mass;
                m += mm; sx += mm * cells[ch].cx; sy += mm * cells[ch].cy; sz += mm * cells[ch].cz;
            }
        }
        c.mass = m;
        if (m > 0) { c.cx = sx / m; c.cy = sy / m; c.cz = sz / m; }
        else { c.cx = X[c.start]; c.cy = Y[c.start]; c.cz = Z[c.start]; }
    }
    for (int i = 0; i < NCELL; ++i) {
        Cell& c = cells[i];
        double r2max = 0;
        if (c.child < 0) {
            for (int j = c.start; j < c.start + c.count; ++j) {
                double dx = X[j] - c.cx, dy = Y[j] - c.cy, dz = Z[j] - c.cz;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > r2max) r2max = r2;
            }
        } else {
            for (int ch = c.child; ch >= 0; ch = cells[ch].next) {
                const Cell& cc = cells[ch];
                for (int j = cc.start; j < cc.start + cc.count; ++j) {
                    double dx = X[j] - c.cx, dy = Y[j] - c.cy, dz = Z[j] - c.cz;
                    double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > r2max) r2max = r2;
                }
            }
        }
        c.rad = std::sqrt(r2max);
    }

    // ---- moments
    mom = (double*)malloc((size_t)NCELL * ML.size * sizeof(double));
    if (!mom) { fprintf(stderr, "oom moments\n"); return 1; }
    invf_tab[0] = 1.0;
    for (int a = 1; a <= PMAX; ++a) invf_tab[a] = invf_tab[a - 1] / a;
    pmax_g = PMAX;
    for (int i = NCELL - 1; i >= 0; --i) {
        if (cells[i].child < 0) p2m(i); else m2m(i);
    }

    Lbuf = (double*)malloc((size_t)80 * ML.size * sizeof(double));
    if (!Lbuf) { fprintf(stderr, "oom\n"); return 1; }
    for (int d = 0; d < 80; ++d) Lstack[d] = Lbuf + (size_t)d * ML.size;

    double t_prep = cpu_now() - t_start;
    double t_out_est = 0.15 + 24.0 * N / 1.5e9;
    int sampling = (N >= 1000000) ? 64 : 32;
    budget_fmm = (limit * 0.72 - t_prep - t_out_est) / (1.0 + 3.0 / sampling);
    if (budget_fmm < 0.05) budget_fmm = 0.05;

    const char* et = getenv("GALAXY_TOL");
    const char* ep = getenv("GALAXY_PMAX");
    // ---- calibrate the tolerance
    double tsc_hz = 1.0;
    {
        double c0 = cpu_now();
        unsigned long long r0 = __builtin_ia32_rdtsc();
        while (cpu_now() - c0 < 0.01) {}
        tsc_hz = (double)(__builtin_ia32_rdtsc() - r0) / (cpu_now() - c0);
    }
    int pmax = PMAX;
    double tol = 1e-2;
    double t_full = 0;
    for (int iter = 0; iter < 2; ++iter) {
        set_tol(tol, pmax);
        sampling_g = sampling;
        run_fmm();
        t_full = (double)t_work_g / tsc_hz * sampling;
        if (t_full <= budget_fmm) break;
        // work ~ tol^{-3/(p+1)}: predict a looser tolerance
        double ratio = t_full / budget_fmm;
        double nt = tol * std::pow(ratio, (pmax + 1.0) / 3.0);
        double tcap = std::pow(0.55, pmax + 1.0);
        if (nt > tcap) {
            if (pmax > 4) { pmax -= 2; nt = std::pow(0.55, pmax + 1.0); }
            else nt = tcap;
        }
        tol = nt;
    }
    // use leftover: tighten if there is slack (at most one extra pass)
    {
        double slack = budget_fmm / t_full;
        if (slack > 1.5) {
            double nt = tol * std::pow(slack, -(pmax + 1.0) / 3.0);
            if (nt < tol * 0.2) nt = tol * 0.2;
            set_tol(nt, pmax);
            sampling_g = sampling;
            run_fmm();
            double tf2 = (double)t_work_g / tsc_hz * sampling;
            if (tf2 <= budget_fmm) { tol = nt; t_full = tf2; }
            else set_tol(tol, pmax);
        }
    }
    if (getenv("GALAXY_DBG")) { dbg = 1; }
    fprintf(stderr, "N=%d cells=%d pmax=%d tol=%.3e t_prep=%.2f budget=%.2f est=%.2f limit=%.2f\n",
            N, NCELL, pmax_g, tol_g, t_prep, budget_fmm, t_full, limit);

    if (et) { set_tol(atof(et), ep ? atoi(ep) : pmax); }
    // ---- full run
    sampling_g = 1;
    size_t nz = (size_t)NCELL; // placeholder to keep the compiler happy
    (void)nz;
    {
        size_t totp = 0;
        for (int i = 0; i < NCELL; ++i) if (cells[i].child < 0) totp += (size_t)cells[i].pcount;
        memset(AX, 0, totp * sizeof(double));
        memset(AY, 0, totp * sizeof(double));
        memset(AZ, 0, totp * sizeof(double));
    }
    t_fmm_start = cpu_now();
    hard_deadline = t_start + limit - t_out_est - 0.45;
    run_fmm();
    fprintf(stderr, "full run fmm time %.3f (est %.3f)\n", cpu_now() - t_fmm_start, t_full);

    // ---- write output in file order
    {
        const int CH = 65536;
        std::vector<double> ob((size_t)CH * 3);
        int done = 0;
        while (done < N) {
            int want = std::min(CH, N - done);
            for (int i = 0; i < want; ++i) {
                int p = pos[done + i];
                ob[3 * i] = AX[p]; ob[3 * i + 1] = AY[p]; ob[3 * i + 2] = AZ[p];
            }
            fwrite(ob.data(), 24, (size_t)want, fo);
            done += want;
        }
    }
    fclose(fo);
    fprintf(stderr, "m2l=%lld p2p=%lld total cpu %.2f s\n", n_m2l, n_p2p, cpu_now() - t_start);
    return 0;
}
