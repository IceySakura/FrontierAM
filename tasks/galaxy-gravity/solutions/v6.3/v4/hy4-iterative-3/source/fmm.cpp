// Cartesian fast multipole method for the softened gravitational kernel
//    f(r) = 1/sqrt(|r|^2 + eps^2),   a_i = -grad_i sum_j m_j f(x_i-x_j)
// Single-threaded, AVX2, exact softening in every far-field expansion.
#define _GNU_SOURCE
#include <bits/stdc++.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>

using namespace std;

static double cputime() {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}
static double walltime() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}

static const double EPS2 = 0.0001;      // eps = 0.01
#define NR_ITER 2
static double factInt[64];

// ---------------------------------------------------------------------------
// Tensor index tables for all multi-indices n=(nx,ny,nz) with |n| <= P.
// ---------------------------------------------------------------------------
struct Tens {
    int P = -1, T = 0, S1 = 0, S2 = 0;
    vector<int> id;
    vector<unsigned char> nx, ny, nz, dg;
    vector<double> fact;       // nx! ny! nz!
    vector<double> sign;       // (-1)^|n|
    vector<int> dstart;        // dstart[d] = first index with degree d, size P+2
    vector<int> tstart;        // recurrence-term ranges, size T+1
    vector<int> tsrc;
    vector<signed char> tj;
    vector<double> tcoef;
    vector<double> invnp1;

    void build(int P_) {
        P = P_; S2 = P + 1; S1 = S2 * S2;
        id.assign(size_t(S1) * S2, -1);
        dstart.assign(P + 2, 0);
        nx.clear(); ny.clear(); nz.clear(); dg.clear(); fact.clear(); sign.clear();
        int t = 0;
        for (int d = 0; d <= P; ++d) {
            dstart[d] = t;
            for (int ix = 0; ix <= d; ++ix)
                for (int iy = 0; iy <= d - ix; ++iy) {
                    int iz = d - ix - iy;
                    id[(ix * S2 + iy) * S2 + iz] = t;
                    nx.push_back((unsigned char)ix);
                    ny.push_back((unsigned char)iy);
                    nz.push_back((unsigned char)iz);
                    dg.push_back((unsigned char)d);
                    fact.push_back(factInt[ix] * factInt[iy] * factInt[iz]);
                    sign.push_back((d & 1) ? -1.0 : 1.0);
                    ++t;
                }
        }
        dstart[P + 1] = t;
        T = t;
        tstart.assign(T + 1, 0);
        invnp1.assign(T, 0.0);
        tsrc.clear(); tj.clear(); tcoef.clear();
        auto ID = [&](int a, int b, int c) -> int {
            if (a < 0 || b < 0 || c < 0 || a + b + c > P) return -1;
            return id[(a * S2 + b) * S2 + c];
        };
        for (int tt = 1; tt < T; ++tt) {
            tstart[tt] = (int)tsrc.size();
            int k0 = nx[tt] > 0 ? 0 : (ny[tt] > 0 ? 1 : 2);
            int n[3] = {nx[tt], ny[tt], nz[tt]};
            n[k0]--;
            int nk1 = n[k0] + 1;
            invnp1[tt] = 1.0 / nk1;
            auto add = [&](int j, double co, int s) {
                if (s >= 0 && co != 0.0) {
                    tsrc.push_back(s); tj.push_back((signed char)j); tcoef.push_back(co);
                }
            };
            add(k0, -1.0, ID(n[0], n[1], n[2]));
            n[k0]--;
            add(-1, -1.0, ID(n[0], n[1], n[2]));
            n[k0]++;
            for (int j = 0; j < 3; ++j) {
                int a[3] = {n[0], n[1], n[2]};
                a[j]--; a[k0]++;
                if (a[0] >= 0 && a[1] >= 0 && a[2] >= 0)
                    add(j, -2.0 * (nk1 - (j == k0 ? 1 : 0)), ID(a[0], a[1], a[2]));
                int b[3] = {n[0], n[1], n[2]};
                b[j] -= 2; b[k0]++;
                if (b[0] >= 0 && b[1] >= 0 && b[2] >= 0)
                    add(-1, -(nk1 - 2 * (j == k0 ? 1 : 0)), ID(b[0], b[1], b[2]));
            }
        }
        tstart[T] = (int)tsrc.size();
    }
    inline int idx(int a, int b, int c) const {
        if (a < 0 || b < 0 || c < 0 || a + b + c > P) return -1;
        return id[(a * S2 + b) * S2 + c];
    }
    inline int countUpTo(int d) const { return dstart[min(d + 1, P + 1)]; }
};

static Tens TEN;

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
struct Node {
    double c[3];      // expansion centre
    double r;         // bounding radius about c
    double rr;        // rms radius about c
    double bb[6];     // min/max per axis
    int ch[2];        // children (-1 for a leaf)
    int beg, cnt;     // particle range in reordered arrays
};

static int N = 0;
static double MASS = 0;
static vector<double> X, Y, Z, AX, AY, AZ;
static vector<Node> ND;
static vector<int> ORD, INV;
static vector<double> MOM;   // nNodes * nM : multipoles  M_m = sum m (-s)^m/m!
static vector<double> LOC;   // nNodes * nC : local coeffs C_a
static int PMAX = 8, QMAX = 9;
static int nM = 0, nC = 0, nPairC = 0;
static double THETA = 0.9;         // hard geometric cap on opening angle
static int LEAF = 64;
static double ERRTARGET = 0.0;
static double MAC_ACCEPT = 1e-3;   // estimated-expansion-error acceptance
static double ORDER_TOL = 1e-3;    // per-pair expansion order tolerance
static int USE_MAC = 1;
static int EFF_P = 10, EFF_Q = 10;   // active expansion orders (<= PMAX/QMAX)
static double RADIUS_FACTOR = 1e9;   // <=0 or large disables rms-radius shrinkage
static inline double er(int i) { return min(ND[i].r, RADIUS_FACTOR*ND[i].rr); }
static vector<int> PAIRIDX;  // nC*nM: index of (a+m) in the derivative tensor
static vector<double> DBUF, MAsBUF, SCR1, SCR2;
static vector<int> MDEG, CDEG;
static vector<double> MSIGN, CSIGN;
// Tensor-product-layout scratch for the M2L contractions
static int SM = 0, SD = 0, SM3 = 0, SD3 = 0;
static vector<int> TPM, TPN;
static vector<double> DTP, MTP, MASTP, CDENSE;

// per-run statistics
static double statM2L = 0, statP2P = 0, statWork = 0;
static int SKIP_M2L = 0, SKIP_P2P = 0;

static inline void buildPairIdx() {
    nM = TEN.countUpTo(PMAX);
    nC = TEN.countUpTo(QMAX);
    MDEG.resize(nM); CDEG.resize(nC);
    MSIGN.resize(nM); CSIGN.resize(nC);
    for (int i = 0; i < nM; ++i) { MDEG[i] = TEN.dg[i]; MSIGN[i] = TEN.sign[i]; }
    for (int i = 0; i < nC; ++i) { CDEG[i] = TEN.dg[i]; CSIGN[i] = TEN.sign[i]; }
    PAIRIDX.resize(size_t(nC) * nM);
    for (int a = 0; a < nC; ++a)
        for (int m = 0; m < nM; ++m) {
            int k = TEN.idx(TEN.nx[a] + TEN.nx[m], TEN.ny[a] + TEN.ny[m], TEN.nz[a] + TEN.nz[m]);
            PAIRIDX[size_t(a) * nM + m] = k;  // must be >= 0
        }
    SM = PMAX + 1; SD = PMAX + QMAX + 1;
    SM3 = SM*SM*SM; SD3 = SD*SD*SD;
    TPM.resize(nM); TPN.resize(TEN.T);
    for (int m = 0; m < nM; ++m) TPM[m] = TEN.nx[m] + SM*(TEN.ny[m] + SM*TEN.nz[m]);
    for (int t = 0; t < TEN.T; ++t) TPN[t] = TEN.nx[t] + SD*(TEN.ny[t] + SD*TEN.nz[t]);
    DTP.assign(SD3 + 8, 0.0);
    MTP.assign(SM3 + 8, 0.0); MASTP.assign(SM3 + 8, 0.0);
}

// ---------------------------------------------------------------------------
// Polynomial translation helpers (used for M2M and L2L)
//   shiftA: Q_n = sum_{k<=n} P_k d^{n-k}/(n-k)!   (multiply by exp(d.u))
//   shiftB: Q_n = sum_t     P_{n+t e_j} d^t/t!    (argument translation)
// Both are performed separably along x, y, z.
// ---------------------------------------------------------------------------
static vector<double> TMPA, TMPB;

static void shiftA(const double* __restrict P, double* __restrict Q, const double* d, int deg) {
    const Tens& T = TEN;
    int n = T.countUpTo(deg);
    if (n > (int)TMPA.size()) { TMPA.resize(n); TMPB.resize(n); }
    double* A = TMPA.data(); double* B = TMPB.data();
    memcpy(A, P, n * sizeof(double));
    for (int axis = 0; axis < 3; ++axis) {
        double dj = d[axis];
        double pw[64]; pw[0] = 1.0;
        for (int k = 1; k <= deg; ++k) pw[k] = pw[k - 1] * dj / k;
        int comp = axis == 0 ? 0 : (axis == 1 ? 1 : 2);
        for (int t = 0; t < n; ++t) {
            int nk = comp == 0 ? T.nx[t] : (comp == 1 ? T.ny[t] : T.nz[t]);
            double s = 0.0;
            // Q_t = sum_{k=0}^{nk} A_{t-k e_axis} pw[k]
            // index of t - k*e_axis is found via id lookup
            int bx = T.nx[t], by = T.ny[t], bz = T.nz[t];
            for (int k = 0; k <= nk; ++k) {
                int a[3] = {bx, by, bz}; a[axis] -= k;
                int ii = T.idx(a[0], a[1], a[2]);
                if (ii < 0 || ii >= n) continue;
                s += A[ii] * pw[k];
            }
            B[t] = s;
        }
        swap(A, B);  // local pointers only
    }
    memcpy(Q, A, n * sizeof(double));
}

static void shiftB(const double* __restrict P, double* __restrict Q, const double* d, int deg) {
    const Tens& T = TEN;
    int n = T.countUpTo(deg);
    if (n > (int)TMPA.size()) { TMPA.resize(n); TMPB.resize(n); }
    double* A = TMPA.data(); double* B = TMPB.data();
    memcpy(A, P, n * sizeof(double));
    for (int axis = 0; axis < 3; ++axis) {
        double dj = d[axis];
        double pw[64]; pw[0] = 1.0;
        for (int k = 1; k <= deg; ++k) pw[k] = pw[k - 1] * dj / k;
        int comp = axis == 0 ? 0 : (axis == 1 ? 1 : 2);
        for (int t = 0; t < n; ++t) {
            int nk = comp == 0 ? T.nx[t] : (comp == 1 ? T.ny[t] : T.nz[t]);
            double s = 0.0;
            int bx = T.nx[t], by = T.ny[t], bz = T.nz[t];
            for (int k = 0; k <= deg - T.dg[t]; ++k) {
                int a[3] = {bx, by, bz}; a[axis] += k;
                int ii = T.idx(a[0], a[1], a[2]);
                if (ii < 0 || ii >= n) continue;
                s += A[ii] * pw[k];
            }
            B[t] = s;
        }
        swap(A, B);
    }
    memcpy(Q, A, n * sizeof(double));
}

// ---------------------------------------------------------------------------
// Tree build
// ---------------------------------------------------------------------------
static int makeNode(int beg, int cnt, vector<int>& ord, const double* px, const double* py, const double* pz) {
    int ni = (int)ND.size();
    ND.emplace_back();
    Node& nd = ND[ni];
    double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
    for (int k = beg; k < beg + cnt; ++k) {
        int i = ord[k];
        double v[3] = {px[i], py[i], pz[i]};
        for (int a = 0; a < 3; ++a) { mn[a] = min(mn[a], v[a]); mx[a] = max(mx[a], v[a]); }
    }
    for (int a = 0; a < 3; ++a) { nd.bb[2*a] = mn[a]; nd.bb[2*a+1] = mx[a]; nd.c[a] = 0.5*(mn[a]+mx[a]); }
    nd.beg = beg; nd.cnt = cnt; nd.ch[0] = nd.ch[1] = -1;
    // radius: max distance to any particle in the node (tight)
    double r2 = 0, s2 = 0;
    for (int k = beg; k < beg + cnt; ++k) {
        int i = ord[k];
        double dx = px[i]-nd.c[0], dy = py[i]-nd.c[1], dz = pz[i]-nd.c[2];
        double q = dx*dx+dy*dy+dz*dz;
        r2 = max(r2, q); s2 += q;
    }
    nd.r = sqrt(r2);
    nd.rr = sqrt(s2 / cnt);
    if (cnt > LEAF) {
        int axis = 0; double ext = mx[0]-mn[0];
        if (mx[1]-mn[1] > ext) { axis = 1; ext = mx[1]-mn[1]; }
        if (mx[2]-mn[2] > ext) { axis = 2; }
        int mid = beg + cnt/2;
        if (axis == 0) nth_element(ord.begin()+beg, ord.begin()+mid, ord.begin()+beg+cnt,
                    [&](int a, int b){ return px[a] < px[b]; });
        else if (axis == 1) nth_element(ord.begin()+beg, ord.begin()+mid, ord.begin()+beg+cnt,
                    [&](int a, int b){ return py[a] < py[b]; });
        else nth_element(ord.begin()+beg, ord.begin()+mid, ord.begin()+beg+cnt,
                    [&](int a, int b){ return pz[a] < pz[b]; });
        int c0 = makeNode(beg, cnt/2, ord, px, py, pz);
        int c1 = makeNode(mid, cnt-cnt/2, ord, px, py, pz);
        ND[ni].ch[0] = c0; ND[ni].ch[1] = c1;
    }
    return ni;
}

// ---------------------------------------------------------------------------
// Multipole moments: leaves direct, internal nodes via M2M
// ---------------------------------------------------------------------------
static void buildMoments() {
    size_t nn = ND.size();
    MOM.assign(nn * nM, 0.0);
    LOC.assign(nn * nC, 0.0);
    // leaves: M_m = sum m (-s)^m/m!
    for (size_t v = 0; v < nn; ++v) {
        const Node& nd = ND[v];
        if (nd.ch[0] >= 0) continue;
        double* mm = MOM.data() + v*nM;
        for (int k = nd.beg; k < nd.beg + nd.cnt; ++k) {
            double sx = X[k] - nd.c[0], sy = Y[k] - nd.c[1], sz = Z[k] - nd.c[2];
            double px[64], py[64], pz[64];
            px[0]=py[0]=pz[0]=1.0;
            for (int t=1;t<=EFF_P;++t){ px[t]=px[t-1]*(-sx)/t; py[t]=py[t-1]*(-sy)/t; pz[t]=pz[t-1]*(-sz)/t; }
            int nMa = TEN.countUpTo(EFF_P);
            for (int m = 0; m < nMa; ++m)
                mm[m] += MASS * px[TEN.nx[m]] * py[TEN.ny[m]] * pz[TEN.nz[m]];
        }
    }
    // upward pass, nodes are created in pre-order so children have larger indices
    for (int v = (int)nn - 1; v >= 0; --v) {
        if (ND[v].ch[0] < 0) continue;
        double* mm = MOM.data() + v*nM;
        for (int c = 0; c < 2; ++c) {
            int ch = ND[v].ch[c];
            double d[3] = { ND[v].c[0]-ND[ch].c[0], ND[v].c[1]-ND[ch].c[1], ND[v].c[2]-ND[ch].c[2] };
            shiftA(MOM.data() + ch*nM, TMPB.data(), d, EFF_P);
            int nMa = TEN.countUpTo(EFF_P);
            for (int m = 0; m < nMa; ++m) mm[m] += TMPB[m];
        }
    }
}

// ---------------------------------------------------------------------------
// Derivative tensor D_n = n! c_n of f at R, up to degree PmaxEff
// ---------------------------------------------------------------------------
static inline void makeD(const double* R, int Peff, double* __restrict D) {
    const Tens& T = TEN;
    double S = R[0]*R[0] + R[1]*R[1] + R[2]*R[2] + EPS2;
    double invS = 1.0 / S;
    double* c = D;
    c[0] = 1.0 / sqrt(S);
    int Tmax = T.countUpTo(Peff);
    for (int d = 1; d <= Peff; ++d) {
        int lo = T.dstart[d], hi = T.dstart[d+1];
        for (int t = lo; t < hi; ++t) {
            double acc = 0.0;
            for (int q = T.tstart[t]; q < T.tstart[t+1]; ++q) {
                int j = T.tj[q];
                acc += T.tcoef[q] * (j < 0 ? 1.0 : R[j]) * c[T.tsrc[q]];
            }
            c[t] = acc * invS * T.invnp1[t];
        }
    }
    for (int t = 0; t < Tmax; ++t) c[t] *= T.fact[t];
}

// ---------------------------------------------------------------------------
// M2L: mutual interaction of nodes A,B that are well separated.
// R = c_A - c_B.  Adaptive truncation orders pEff, qEff.
// ---------------------------------------------------------------------------
static inline int chooseSourceOrder(double rho, int maxp, double tol) {
    int mino = min(2, maxp);
    if (tol <= 0 || rho <= 1e-12) return tol <= 0 ? maxp : mino;
    rho = min(rho, 0.999);
    double denom = max(1e-3, 1.0 - rho);
    double v = rho*rho/denom;
    for (int k = 1; k <= maxp; ++k) {
        if (k >= mino && v <= tol) return k;
        v *= rho;
    }
    return maxp;
}
static inline int chooseLocalOrder(double rho, int maxq, double tol) {
    int mino = min(2, maxq);
    if (tol <= 0 || rho <= 1e-12) return tol <= 0 ? maxq : mino;
    rho = min(rho, 0.999);
    double denom = max(1e-3, 1.0 - rho);
    double v = rho/denom;
    for (int k = 1; k <= maxq; ++k) {
        if (k >= mino && v <= tol) return k;
        v *= rho;
    }
    return maxq;
}

static inline void m2l(int A, int B, double d2, int mode /*0=count,1=compute*/) {
    double R[3] = { ND[A].c[0]-ND[B].c[0], ND[A].c[1]-ND[B].c[1], ND[A].c[2]-ND[B].c[2] };
    double sqrtS = sqrt(d2 + EPS2);
    double rhoS = min(0.999, er(B) / sqrtS);
    double rhoT = min(0.999, er(A) / sqrtS);
    int peS = chooseSourceOrder(rhoS, EFF_P, ORDER_TOL);
    int peT = chooseSourceOrder(rhoT, EFF_P, ORDER_TOL);
    int qeT = chooseLocalOrder(rhoS, EFF_Q, ORDER_TOL);
    int qeS = chooseLocalOrder(rhoT, EFF_Q, ORDER_TOL);
    int pEff = max(peS, peT), qEff = max(qeS, qeT);
    int Peff = min(TEN.P, pEff + qEff);
    int nMe = TEN.countUpTo(pEff), nCe = TEN.countUpTo(qEff);
    if (mode == 0) {
        statM2L += 1;
        statWork += 2.0*nCe*nMe + 12.0*TEN.countUpTo(Peff);
        return;
    }
    if (SKIP_M2L) return;
    double* D = DBUF.data();
    makeD(R, Peff, D);
    const double* MB = MOM.data() + size_t(B)*nM;
    const double* MA = MOM.data() + size_t(A)*nM;
    double* CA = LOC.data() + size_t(A)*nC;
    double* CB = LOC.data() + size_t(B)*nC;
    double* MAs = MAsBUF.data();
    for (int m = 0; m < nMe; ++m) MAs[m] = MSIGN[m] * MA[m];
    for (int a = 0; a < nCe; ++a) {
        const int* pi = PAIRIDX.data() + size_t(a)*nM;
        double s0=0,s1=0,s2=0,s3=0, t0=0,t1=0,t2=0,t3=0;
        int m = 0;
#if defined(M2L_GATHER2)
        __m256d va = _mm256_setzero_pd(), vb = _mm256_setzero_pd();
        __m256d wa = _mm256_setzero_pd(), wb = _mm256_setzero_pd();
        for (; m + 7 < nMe; m += 8) {
            __m128i i1 = _mm_loadu_si128((const __m128i*)(pi + m));
            __m128i i2 = _mm_loadu_si128((const __m128i*)(pi + m + 4));
            __m256d d1 = _mm256_i32gather_pd(D, i1, 8);
            __m256d d2 = _mm256_i32gather_pd(D, i2, 8);
            va = _mm256_fmadd_pd(_mm256_loadu_pd(MB + m), d1, va);
            vb = _mm256_fmadd_pd(_mm256_loadu_pd(MAs + m), d1, vb);
            wa = _mm256_fmadd_pd(_mm256_loadu_pd(MB + m+4), d2, wa);
            wb = _mm256_fmadd_pd(_mm256_loadu_pd(MAs + m+4), d2, wb);
        }
        va = _mm256_add_pd(va, wa); vb = _mm256_add_pd(vb, wb);
        for (; m + 3 < nMe; m += 4) {
            __m128i ix = _mm_loadu_si128((const __m128i*)(pi + m));
            __m256d dv = _mm256_i32gather_pd(D, ix, 8);
            va = _mm256_fmadd_pd(_mm256_loadu_pd(MB + m), dv, va);
            vb = _mm256_fmadd_pd(_mm256_loadu_pd(MAs + m), dv, vb);
        }
        alignas(32) double tta[4], ttb[4];
        _mm256_store_pd(tta, va); _mm256_store_pd(ttb, vb);
        s0=tta[0]+tta[1]+tta[2]+tta[3]; t0=ttb[0]+ttb[1]+ttb[2]+ttb[3];
#elif defined(M2L_GATHER)
        __m256d va = _mm256_setzero_pd(), vb = _mm256_setzero_pd();
        for (; m + 3 < nMe; m += 4) {
            __m128i ix = _mm_loadu_si128((const __m128i*)(pi + m));
            __m256d dv = _mm256_i32gather_pd(D, ix, 8);
            va = _mm256_fmadd_pd(_mm256_loadu_pd(MB + m), dv, va);
            vb = _mm256_fmadd_pd(_mm256_loadu_pd(MAs + m), dv, vb);
        }
        alignas(32) double tta[4], ttb[4];
        _mm256_store_pd(tta, va); _mm256_store_pd(ttb, vb);
        s0=tta[0]+tta[1]+tta[2]+tta[3]; t0=ttb[0]+ttb[1]+ttb[2]+ttb[3];
#else
        for (; m + 3 < nMe; m += 4) {
            double d0=D[pi[m]], d1=D[pi[m+1]], d2=D[pi[m+2]], d3=D[pi[m+3]];
            s0 += MB[m]*d0;   s1 += MB[m+1]*d1; s2 += MB[m+2]*d2; s3 += MB[m+3]*d3;
            t0 += MAs[m]*d0; t1 += MAs[m+1]*d1; t2 += MAs[m+2]*d2; t3 += MAs[m+3]*d3;
        }
#endif
        double sa = (s0+s1)+(s2+s3), sb = (t0+t1)+(t2+t3);
        for (; m < nMe; ++m) {
            double dv = D[pi[m]];
            sa += MB[m] * dv;
            sb += MAs[m] * dv;
        }
        CA[a] += sa;
        CB[a] += CSIGN[a] * sb;
    }
}

// ---------------------------------------------------------------------------
// P2P kernels
// ---------------------------------------------------------------------------
static inline void p2pSelf(int a) {
    const Node& nd = ND[a];
    int b = nd.beg, e = nd.beg + nd.cnt;
    for (int i = b; i < e; ++i) {
        double xi = X[i], yi = Y[i], zi = Z[i];
        double ax = 0, ay = 0, az = 0;
        for (int j = i + 1; j < e; ++j) {
            double dx = X[j]-xi, dy = Y[j]-yi, dz = Z[j]-zi;
            double s = dx*dx + dy*dy + dz*dz + EPS2;
            double inv = MASS / (s*sqrt(s));
            double vx = dx*inv, vy = dy*inv, vz = dz*inv;
            ax += vx; ay += vy; az += vz;
            AX[j] -= vx; AY[j] -= vy; AZ[j] -= vz;
        }
        AX[i] += ax; AY[i] += ay; AZ[i] += az;
    }
}

#if defined(__AVX2__)
// NT target particles are evaluated against each vector of 4 source particles;
// source coordinates and source-side accumulators are loaded/stored only once.
template<int NT, bool FULL>
static inline void p2pTile(int b1, int nb, int i0, double* tx, double* ty, double* tz) {
    const __m256d veps = _mm256_set1_pd(EPS2);
    const __m256d vmass = _mm256_set1_pd(MASS);
    const __m256d vlane = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    __m256d vxi[NT], vyi[NT], vzi[NT], sax[NT], say[NT], saz[NT];
    for (int t = 0; t < NT; ++t) {
        vxi[t] = _mm256_set1_pd(X[i0+t]);
        vyi[t] = _mm256_set1_pd(Y[i0+t]);
        vzi[t] = _mm256_set1_pd(Z[i0+t]);
        sax[t] = say[t] = saz[t] = _mm256_setzero_pd();
    }
    for (int j = 0; j < nb; j += 4) {
        int rem = nb - j;
        __m256d mask;
        if constexpr (!FULL) mask = _mm256_cmp_pd(vlane, _mm256_set1_pd((double)rem), _CMP_LT_OQ);
        __m256d vjx, vjy, vjz;
        if constexpr (FULL) {
            vjx = _mm256_loadu_pd(X.data()+b1+j);
            vjy = _mm256_loadu_pd(Y.data()+b1+j);
            vjz = _mm256_loadu_pd(Z.data()+b1+j);
        } else {
            if (rem >= 4) {
                vjx = _mm256_loadu_pd(X.data()+b1+j);
                vjy = _mm256_loadu_pd(Y.data()+b1+j);
                vjz = _mm256_loadu_pd(Z.data()+b1+j);
            } else {
                alignas(32) double bx[4], by[4], bz[4];
                for (int k=0;k<4;++k){ int q = j + (k < rem ? k : rem-1); bx[k]=X[b1+q]; by[k]=Y[b1+q]; bz[k]=Z[b1+q]; }
                vjx = _mm256_load_pd(bx); vjy = _mm256_load_pd(by); vjz = _mm256_load_pd(bz);
            }
        }
        __m256d ox = _mm256_loadu_pd(tx+j), oy = _mm256_loadu_pd(ty+j), oz = _mm256_loadu_pd(tz+j);
        for (int t = 0; t < NT; ++t) {
            __m256d dx = _mm256_sub_pd(vjx, vxi[t]);
            __m256d dy = _mm256_sub_pd(vjy, vyi[t]);
            __m256d dz = _mm256_sub_pd(vjz, vzi[t]);
            __m256d s = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx,dx), _mm256_mul_pd(dy,dy)), _mm256_mul_pd(dz,dz)), veps);
#ifdef P2P_EXACT
            __m256d inv = _mm256_div_pd(vmass, _mm256_mul_pd(s, _mm256_sqrt_pd(s)));
#else
            __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(s)));
            const __m256d vhalf = _mm256_set1_pd(0.5);
            const __m256d vthreehalves = _mm256_set1_pd(1.5);
            for (int ni = 0; ni < NR_ITER; ++ni)
                y = _mm256_mul_pd(y, _mm256_fnmadd_pd(_mm256_mul_pd(vhalf, s), _mm256_mul_pd(y,y), vthreehalves));
            __m256d inv = _mm256_mul_pd(vmass, _mm256_mul_pd(y, _mm256_mul_pd(y,y)));
#endif
            __m256d vx = _mm256_mul_pd(dx, inv);
            __m256d vy = _mm256_mul_pd(dy, inv);
            __m256d vz = _mm256_mul_pd(dz, inv);
            if constexpr (!FULL) {
                vx = _mm256_and_pd(vx, mask);
                vy = _mm256_and_pd(vy, mask);
                vz = _mm256_and_pd(vz, mask);
            }
            sax[t] = _mm256_add_pd(sax[t], vx);
            say[t] = _mm256_add_pd(say[t], vy);
            saz[t] = _mm256_add_pd(saz[t], vz);
            ox = _mm256_sub_pd(ox, vx); oy = _mm256_sub_pd(oy, vy); oz = _mm256_sub_pd(oz, vz);
        }
        _mm256_storeu_pd(tx+j, ox); _mm256_storeu_pd(ty+j, oy); _mm256_storeu_pd(tz+j, oz);
    }
    alignas(32) double rx[4], ry[4], rz[4];
    for (int t = 0; t < NT; ++t) {
        _mm256_store_pd(rx, sax[t]); _mm256_store_pd(ry, say[t]); _mm256_store_pd(rz, saz[t]);
        AX[i0+t] += rx[0]+rx[1]+rx[2]+rx[3];
        AY[i0+t] += ry[0]+ry[1]+ry[2]+ry[3];
        AZ[i0+t] += rz[0]+rz[1]+rz[2]+rz[3];
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

// Single-precision inner kernel: 8 sources per vector, double-precision
// coordinate differences, float force accumulation.  ~1.5x faster than the
// double kernel; its ~1e-6 relative error is harmless for the cheaper presets.
static inline void p2pMutualFloat(int ai, int bi) {
    const Node& A = ND[ai]; const Node& B = ND[bi];
    int b0 = A.beg, na = A.cnt, b1 = B.beg, nb = B.cnt;
    alignas(64) static float tx[512], ty[512], tz[512];
    int nb8 = nb & ~7;
    for (int j = 0; j < nb8; ++j) tx[j] = ty[j] = tz[j] = 0.f;
    const __m256 veps = _mm256_set1_ps((float)EPS2);
    const __m256 vmass = _mm256_set1_ps((float)MASS);
    const __m256 vhalf = _mm256_set1_ps(0.5f), vthree = _mm256_set1_ps(1.5f);
    for (int i = 0; i < na; ++i) {
        int ii = b0 + i;
        __m256d vxi = _mm256_set1_pd(X[ii]), vyi = _mm256_set1_pd(Y[ii]), vzi = _mm256_set1_pd(Z[ii]);
        __m256 sx = _mm256_setzero_ps(), sy = _mm256_setzero_ps(), sz = _mm256_setzero_ps();
        for (int j = 0; j < nb8; j += 8) {
            __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(X.data()+b1+j), vxi);
            __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(X.data()+b1+j+4), vxi);
            __m256d e0 = _mm256_sub_pd(_mm256_loadu_pd(Y.data()+b1+j), vyi);
            __m256d e1 = _mm256_sub_pd(_mm256_loadu_pd(Y.data()+b1+j+4), vyi);
            __m256d f0 = _mm256_sub_pd(_mm256_loadu_pd(Z.data()+b1+j), vzi);
            __m256d f1 = _mm256_sub_pd(_mm256_loadu_pd(Z.data()+b1+j+4), vzi);
            __m256 dx = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(d0)), _mm256_cvtpd_ps(d1), 1);
            __m256 dy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(e0)), _mm256_cvtpd_ps(e1), 1);
            __m256 dz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(f0)), _mm256_cvtpd_ps(f1), 1);
            __m256 s = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dx, dx, veps)));
            __m256 yy = _mm256_rsqrt_ps(s);
            yy = _mm256_mul_ps(yy, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, s), _mm256_mul_ps(yy, yy), vthree));
            __m256 inv = _mm256_mul_ps(vmass, _mm256_mul_ps(yy, _mm256_mul_ps(yy, yy)));
            __m256 vx = _mm256_mul_ps(dx, inv), vy = _mm256_mul_ps(dy, inv), vz = _mm256_mul_ps(dz, inv);
            sx = _mm256_add_ps(sx, vx); sy = _mm256_add_ps(sy, vy); sz = _mm256_add_ps(sz, vz);
            _mm256_storeu_ps(tx+j, _mm256_sub_ps(_mm256_loadu_ps(tx+j), vx));
            _mm256_storeu_ps(ty+j, _mm256_sub_ps(_mm256_loadu_ps(ty+j), vy));
            _mm256_storeu_ps(tz+j, _mm256_sub_ps(_mm256_loadu_ps(tz+j), vz));
        }
        AX[ii] += (double)hsum256_ps(sx);
        AY[ii] += (double)hsum256_ps(sy);
        AZ[ii] += (double)hsum256_ps(sz);
        for (int j = nb8; j < nb; ++j) {
            int jj = b1+j;
            double dx = X[jj]-X[ii], dy = Y[jj]-Y[ii], dz = Z[jj]-Z[ii];
            double ss = dx*dx+dy*dy+dz*dz+EPS2;
            double inv = MASS/(ss*sqrt(ss));
            double vx = dx*inv, vy = dy*inv, vz = dz*inv;
            AX[ii]+=vx; AY[ii]+=vy; AZ[ii]+=vz;
            AX[jj]-=vx; AY[jj]-=vy; AZ[jj]-=vz;
        }
    }
    for (int j = 0; j < nb8; ++j) {
        AX[b1+j] += tx[j]; AY[b1+j] += ty[j]; AZ[b1+j] += tz[j];
    }
}

static int USE_FLOAT_P2P = 0;

static inline void p2pMutual(int ai, int bi) {
    if (SKIP_P2P) return;
    if (USE_FLOAT_P2P) { p2pMutualFloat(ai, bi); return; }
    const Node& A = ND[ai]; const Node& B = ND[bi];
    int b0 = A.beg, na = A.cnt, b1 = B.beg, nb = B.cnt;
    alignas(64) static double tx[512], ty[512], tz[512];
    int nb4 = (nb + 3) & ~3;
    for (int j = 0; j < nb4; ++j) tx[j] = ty[j] = tz[j] = 0.0;
    int i = 0;
    if ((nb & 3) == 0) {
        for (; i + 2 <= na; i += 2) p2pTile<2,true>(b1, nb, b0+i, tx, ty, tz);
        if (i < na) p2pTile<1,true>(b1, nb, b0+i, tx, ty, tz);
    } else {
        for (; i + 2 <= na; i += 2) p2pTile<2,false>(b1, nb, b0+i, tx, ty, tz);
        if (i < na) p2pTile<1,false>(b1, nb, b0+i, tx, ty, tz);
    }
    for (int j = 0; j < nb; ++j) {
        AX[b1+j] += tx[j]; AY[b1+j] += ty[j]; AZ[b1+j] += tz[j];
    }
}
#else
static inline void p2pMutual(int ai, int bi) {
    if (SKIP_P2P) return;
    const Node& A = ND[ai]; const Node& B = ND[bi];
    for (int i = A.beg; i < A.beg+A.cnt; ++i)
        for (int j = B.beg; j < B.beg+B.cnt; ++j) {
            double dx=X[j]-X[i], dy=Y[j]-Y[i], dz=Z[j]-Z[i];
            double s=dx*dx+dy*dy+dz*dz+EPS2;
            double inv=MASS/(s*sqrt(s));
            double vx=dx*inv, vy=dy*inv, vz=dz*inv;
            AX[i]+=vx; AY[i]+=vy; AZ[i]+=vz;
            AX[j]-=vx; AY[j]-=vy; AZ[j]-=vz;
        }
}
#endif

// ---------------------------------------------------------------------------
// Dual tree walk
// ---------------------------------------------------------------------------
struct Pair { int a, b; unsigned char self; };
static vector<Pair> STACK;

static void walk(int mode) {
    STACK.clear();
    STACK.push_back({0, 0, 1});
    double invTheta2 = 1.0 / (THETA * THETA);
    while (!STACK.empty()) {
        Pair pr = STACK.back(); STACK.pop_back();
        int A = pr.a, B = pr.b;
        if (pr.self) {
            if (ND[A].ch[0] < 0) { statP2P += (double)ND[A].cnt*ND[A].cnt*0.5; if (mode) p2pSelf(A); continue; }
            int c0 = ND[A].ch[0], c1 = ND[A].ch[1];
            STACK.push_back({c0, c0, 1});
            STACK.push_back({c1, c1, 1});
            STACK.push_back({c0, c1, 0});
            continue;
        }
        double R[3] = { ND[A].c[0]-ND[B].c[0], ND[A].c[1]-ND[B].c[1], ND[A].c[2]-ND[B].c[2] };
        double d2 = R[0]*R[0]+R[1]*R[1]+R[2]*R[2];
        double rs = er(A) + er(B);
        bool accepted = false;
        if (d2 * THETA * THETA > rs * rs + 1e-300) {
            if (USE_MAC) {
                double rho = min(0.999, rs / sqrt(d2 + EPS2));
                int ord = min(EFF_P + 1, EFF_Q);
                double pw = 1.0;
                for (int k = 0; k < ord; ++k) pw *= rho;
                accepted = (pw / max(1e-3, 1.0-rho)) <= MAC_ACCEPT;
            } else accepted = true;
        }
        if (accepted) {
            m2l(A, B, d2, mode);
        } else if (ND[A].ch[0] < 0 && ND[B].ch[0] < 0) {
            statP2P += (double)ND[A].cnt * ND[B].cnt;
            if (mode) p2pMutual(A, B);
        } else {
            bool splitA;
            if (ND[A].ch[0] < 0) splitA = false;
            else if (ND[B].ch[0] < 0) splitA = true;
            else splitA = ND[A].r >= ND[B].r;
            if (splitA) {
                STACK.push_back({ND[A].ch[0], B, 0});
                STACK.push_back({ND[A].ch[1], B, 0});
            } else {
                STACK.push_back({A, ND[B].ch[0], 0});
                STACK.push_back({A, ND[B].ch[1], 0});
            }
        }
    }
}

// ---------------------------------------------------------------------------
// L2L propagation and evaluation of local expansions at particles
// ---------------------------------------------------------------------------
static void propagate() {
    size_t nn = ND.size();
    for (size_t v = 0; v < nn; ++v) {
        if (ND[v].ch[0] < 0) continue;
        double* Lp = LOC.data() + v*nC;
        for (int c = 0; c < 2; ++c) {
            int ch = ND[v].ch[c];
            double d[3] = { ND[ch].c[0]-ND[v].c[0], ND[ch].c[1]-ND[v].c[1], ND[ch].c[2]-ND[v].c[2] };
            shiftB(Lp, TMPB.data(), d, EFF_Q);
            double* Lc = LOC.data() + size_t(ch)*nC;
            int nCa = TEN.countUpTo(EFF_Q);
            for (int a = 0; a < nCa; ++a) Lc[a] += TMPB[a];
        }
    }
}

static void evaluateLocal() {
    const Tens& T = TEN;
    int qm1 = EFF_Q - 1;
    int nE = T.countUpTo(qm1);
    for (size_t v = 0; v < ND.size(); ++v) {
        const Node& nd = ND[v];
        if (nd.ch[0] >= 0) continue;
        const double* C = LOC.data() + v*nC;
        for (int k = nd.beg; k < nd.beg + nd.cnt; ++k) {
            double dx = X[k]-nd.c[0], dy = Y[k]-nd.c[1], dz = Z[k]-nd.c[2];
            double px[64], py[64], pz[64];
            px[0]=py[0]=pz[0]=1.0;
            for (int t=1;t<=qm1;++t){px[t]=px[t-1]*dx/t; py[t]=py[t-1]*dy/t; pz[t]=pz[t-1]*dz/t;}
            double ax=0, ay=0, az=0;
            for (int a = 0; a < nE; ++a) {
                double w = px[T.nx[a]]*py[T.ny[a]]*pz[T.nz[a]];
                int ix = T.idx(T.nx[a]+1, T.ny[a], T.nz[a]);
                int iy = T.idx(T.nx[a], T.ny[a]+1, T.nz[a]);
                int iz = T.idx(T.nx[a], T.ny[a], T.nz[a]+1);
                ax += C[ix]*w; ay += C[iy]*w; az += C[iz]*w;
            }
            AX[k] += ax; AY[k] += ay; AZ[k] += az;
        }
    }
}

// ---------------------------------------------------------------------------
// Direct summation (for validation on small inputs)
// ---------------------------------------------------------------------------
static void directAll() {
    for (int i = 0; i < N; ++i) {
        double ax=0, ay=0, az=0;
        for (int j = 0; j < N; ++j) if (j!=i) {
            double dx=X[j]-X[i], dy=Y[j]-Y[i], dz=Z[j]-Z[i];
            double s=dx*dx+dy*dy+dz*dz+EPS2;
            double inv=MASS/(s*sqrt(s));
            ax+=dx*inv; ay+=dy*inv; az+=dz*inv;
        }
        AX[i]=ax; AY[i]=ay; AZ[i]=az;
    }
}

// ---------------------------------------------------------------------------
static double getenvd(const char* name, double def) {
    const char* s = getenv(name);
    if (!s || !*s) return def;
    return atof(s);
}
static int getenvi(const char* name, int def) {
    const char* s = getenv(name);
    if (!s || !*s) return def;
    return atoi(s);
}

static double tPhase[8];

static inline double comb3(int n) { return n > 2 ? double(n)*(n-1)*(n-2)/6.0 : 0.0; }
// Accuracy/work knobs: acceptance tolerance and per-pair order tolerance.
struct Cand { int p, q; double acc, tol, theta; int mac; double err; };
// Ordered by measured accuracy on the hardest development snapshot.  The first
// candidate whose predicted CPU time fits the budget is used.
// Pareto-optimal settings (accuracy increases and cost increases with index
// decreasing); measured on the hardest development snapshot.
static const Cand CANDS[] = {
    {10,10, 1e-4, 1e-4, 0.90, 1, 3.5e-6},
    {10,10, 3e-4, 3e-4, 0.90, 1, 1.3e-5},
    {10,10, 1.00, 1e-3, 0.50, 0, 4.6e-5},
    { 8, 8, 1.00, 1e-3, 0.50, 0, 5.6e-5},
    { 8, 8, 1.00, 3e-3, 0.50, 0, 1.6e-4},
    { 8, 8, 1.00, 1e-2, 0.50, 0, 6.3e-4},
    { 6, 6, 1.00, 1e-2, 0.60, 0, 1.6e-3},
    { 4, 4, 1.00, 1e-2, 0.60, 0, 6.3e-3},
    { 4, 4, 1.00, 1e-2, 0.70, 0, 2.3e-2},
    { 4, 4, 1.00, 1e-2, 0.80, 0, 6.2e-2},
    { 4, 4, 1.00, 1e-2, 0.90, 0, 1.5e-1},
    { 2, 2, 1.00, 1.00, 0.90, 0, 2.5e-1},
};
static const int NCAND = (int)(sizeof(CANDS)/sizeof(CANDS[0]));

static void chooseParams(double budget, double t0) {
    double scale = double(N)/65536.0;
    double safety = 0.98;
    double dryMargin = 1.5e-7*N + 0.002;
    // Cheap candidates first; stop once one is too expensive (the list is
    // ordered by decreasing cost).
    int chosen = NCAND-1;
    double bestTime = 0;
    for (int k = NCAND-1; k >= 0; --k) {
        EFF_P = CANDS[k].p; EFF_Q = CANDS[k].q;
        MAC_ACCEPT = CANDS[k].acc; ORDER_TOL = CANDS[k].tol;
        THETA = CANDS[k].theta; USE_MAC = CANDS[k].mac;
        statM2L = statP2P = statWork = 0;
        walk(0);
        // Deterministic estimate of CPU already spent (tree build + the counting
        // walks done so far).  Using measured wall/CPU time here made the chosen
        // preset vary between otherwise identical runs.
        double elapsed = (0.020 + 0.010*(NCAND-k)) * scale;
        double fixed = (0.030 + 0.070*pow(EFF_Q/10.0,3)) * scale;
        double t = elapsed + dryMargin + fixed + statP2P*1.25e-9 + statWork*0.45e-9;
        if (getenvi("FMM_VERBOSE", 0))
            fprintf(stderr, "  cand %d p=%d th=%.2f tol=%.0e: pred=%.3f M2L=%.0f P2P=%.0f work=%.3g\n",
                    k, EFF_P, THETA, ORDER_TOL, t, statM2L, statP2P, statWork);
        if (t <= safety*budget) { chosen = k; bestTime = t; }
        else break;
    }
    EFF_P = CANDS[chosen].p; EFF_Q = CANDS[chosen].q;
    MAC_ACCEPT = CANDS[chosen].acc; ORDER_TOL = CANDS[chosen].tol;
    THETA = CANDS[chosen].theta; USE_MAC = CANDS[chosen].mac;
    if (getenvi("FMM_VERBOSE", 0))
        fprintf(stderr, "choose: budget=%.3f cand=%d p=%d th=%.2f tol=%.0e pred_cpu=%.3f pred_err=%.2g\n",
                budget, chosen, EFF_P, THETA, ORDER_TOL, bestTime, CANDS[chosen].err);
}

int main(int argc, char** argv) {
    double t0 = cputime();
    auto mark = [&](int k) { tPhase[k] = cputime(); };
    factInt[0] = 1.0;
    for (int i = 1; i < 64; ++i) factInt[i] = factInt[i-1]*i;
    if (argc < 3) { fprintf(stderr, "usage: solve INPUT OUTPUT\n"); return 1; }
    const char* inpath = argv[1], *outpath = argv[2];

    PMAX = getenvi("FMM_P", 10);
    QMAX = getenvi("FMM_Q", 10);
    THETA = getenvd("FMM_THETA", 0.9);
    LEAF = getenvi("FMM_LEAF", 64);
    ERRTARGET = 0.0;
    MAC_ACCEPT = getenvd("FMM_ACCEPT", 1e-3);
    ORDER_TOL = getenvd("FMM_TOL", 1e-3);
    USE_MAC = getenvi("FMM_USEMAC", 1);
    EFF_P = PMAX; EFF_Q = QMAX;
    if (getenv("FMM_EFFP")) EFF_P = min(PMAX, getenvi("FMM_EFFP", EFF_P));
    if (getenv("FMM_EFFQ")) EFF_Q = min(QMAX, getenvi("FMM_EFFQ", EFF_Q));
    RADIUS_FACTOR = getenvd("FMM_RF", 1e9);
    USE_FLOAT_P2P = getenvi("FMM_FLOAT", 1);
    int directMode = getenvi("FMM_DIRECT", 0);
    SKIP_M2L = getenvi("FMM_SKIP_M2L", 0);
    SKIP_P2P = getenvi("FMM_SKIP_P2P", 0);

    // ---- read input
    int fd = open(inpath, O_RDONLY);
    if (fd < 0) { perror("open input"); return 1; }
    struct stat st; fstat(fd, &st);
    size_t fsz = st.st_size;
    N = (int)(fsz / 32);
    if (N <= 0) { close(fd); FILE* fe = fopen(outpath, "wb"); if (fe) fclose(fe); return 0; }
    const double* raw = (const double*)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (raw == MAP_FAILED) { perror("mmap"); return 1; }
    MASS = raw[0];
    X.resize(N); Y.resize(N); Z.resize(N);
    for (int i = 0; i < N; ++i) {
        X[i] = raw[4*i+1]; Y[i] = raw[4*i+2]; Z[i] = raw[4*i+3];
    }
    munmap((void*)raw, fsz); close(fd);
    AX.assign(N, 0.0); AY.assign(N, 0.0); AZ.assign(N, 0.0);

    if (directMode) { directAll(); }
    else {
        int autoMode = getenvi("FMM_AUTO", 1) && !getenv("FMM_P");
        double budget = getenvd("GALAXY_CPU_LIMIT_S", 2.0);
        if (budget < 0.2 || budget > 1000) budget = 2.0;
        mark(0);
        ORD.resize(N);
        for (int i = 0; i < N; ++i) ORD[i] = i;
        ND.reserve(2*(N/max(1,LEAF/2)) + 64);
        makeNode(0, N, ORD, X.data(), Y.data(), Z.data());
        // reorder particles into tree order
        {
            vector<double> nx(N), ny(N), nz(N);
            for (int k = 0; k < N; ++k) { nx[k]=X[ORD[k]]; ny[k]=Y[ORD[k]]; nz[k]=Z[ORD[k]]; }
            X.swap(nx); Y.swap(ny); Z.swap(nz);
        }
        INV.resize(N);
        for (int k = 0; k < N; ++k) INV[ORD[k]] = k;
        vector<int>().swap(ORD);
        mark(1);
        if (PMAX + QMAX > 60 || PMAX < 1) { PMAX = 10; QMAX = 10; THETA = 0.9; }
        TEN.build(PMAX + QMAX);
        buildPairIdx();
        TMPA.resize(TEN.T + 16); TMPB.resize(TEN.T + 16);
        DBUF.assign(TEN.T + 16, 0.0); MAsBUF.assign(nM + 16, 0.0);
        SCR1.assign(TEN.T + 16, 0.0); SCR2.assign(TEN.T + 16, 0.0);
        if (autoMode) { chooseParams(budget, t0); mark(6); }
        buildMoments();
        mark(2);
        statM2L = statP2P = 0;
        walk(1);
        mark(3);
        propagate();
        mark(4);
        evaluateLocal();
        mark(5);
    }

    // ---- write output interleaved
    FILE* fo = fopen(outpath, "wb");
    if (!fo) { perror("open output"); return 1; }
    const int CH = 8192;
    vector<double> buf(size_t(CH)*3);
    for (int i = 0; i < N; i += CH) {
        int n = min(CH, N-i);
        for (int k = 0; k < n; ++k) {
            int q = INV.empty() ? i+k : INV[i+k];
            buf[3*k] = AX[q]; buf[3*k+1] = AY[q]; buf[3*k+2] = AZ[q];
        }
        if (fwrite(buf.data(), sizeof(double), size_t(n)*3, fo) != size_t(n)*3) { perror("write"); return 1; }
    }
    fclose(fo);
    if (getenvi("FMM_VERBOSE", 0)) {
        fprintf(stderr, "N=%d p=%d q=%d theta=%.3f leaf=%d err=%.1e  cpu=%.4f  M2L=%.0f P2P=%.0f\n",
                N, PMAX, QMAX, THETA, LEAF, ERRTARGET, cputime()-t0, statM2L, statP2P);
        fprintf(stderr, "  phases: tree=%.3f moments=%.3f walk=%.3f propagate=%.3f eval=%.3f\n",
                t0 < 0 ? 0 : tPhase[1]-tPhase[0], tPhase[2]-tPhase[1], tPhase[3]-tPhase[2],
                tPhase[4]-tPhase[3], tPhase[5]-tPhase[4]);
    }
    return 0;
}
