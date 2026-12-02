// Gravitational accelerations for an isolated N-body snapshot.
// Octree + Cartesian Taylor FMM (multipole/local expansions), exact softened kernel.
//
//   a_i = G * sum_{j!=i} m_j (x_j-x_i) / (|x_j-x_i|^2 + eps^2)^{3/2},  G=1, eps=0.01
//
// Expansions (Cartesian Taylor form, normalised by 1/k!):
//   multipole  M_J(c) = sum_j m_j (x_j-c)^J / J!
//   local      L_K(t) = sum_J (-1)^|J| M_J * A_{K+J}(t-c)
//   where A_b(D) = d^b u / dD^b,  u(D) = (|D|^2+eps^2)^{-1/2}
//   acceleration  a = grad sum_K L_K rho^K  (rho = x-t)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <ctime>
#include <immintrin.h>

using std::vector;

static double cpuNow() {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static const double EPS2 = 1e-4;

// ------------------------------------------------------------------ layout tables
struct Layout {
    int P;
    int NM, NA;
    vector<int> rowD;     // (P+1)x(P+1) row offsets, order-P tensor
    vector<int> rowA;     // (2P+1)x(2P+1) row offsets, order-2P tensor
    vector<double> invf;  // 1/(a!b!c!) for order-P indices
    vector<double> factA; // a!b!c! for order-2P indices

    Layout(int P_) : P(P_) {
        NM = (P + 1) * (P + 2) * (P + 3) / 6;
        NA = (2 * P + 1) * (2 * P + 2) * (2 * P + 3) / 6;
        rowD.assign((P + 1) * (P + 1), 0);
        rowA.assign((2 * P + 1) * (2 * P + 1), 0);
        int o = 0;
        for (int a = 0; a <= P; a++)
            for (int b = 0; b <= P - a; b++) { rowD[a * (P + 1) + b] = o; o += P - a - b + 1; }
        o = 0;
        for (int a = 0; a <= 2 * P; a++)
            for (int b = 0; b <= 2 * P - a; b++) { rowA[a * (2 * P + 1) + b] = o; o += 2 * P - a - b + 1; }
        invf.resize(NM); factA.resize(NA);
        int i = 0;
        for (int a = 0; a <= P; a++)
            for (int b = 0; b <= P - a; b++)
                for (int c = 0; c <= P - a - b; c++, i++)
                    invf[i] = 1.0 / (tgamma(a + 1.0) * tgamma(b + 1.0) * tgamma(c + 1.0));
        i = 0;
        for (int a = 0; a <= 2 * P; a++)
            for (int b = 0; b <= 2 * P - a; b++)
                for (int c = 0; c <= 2 * P - a - b; c++, i++)
                    factA[i] = tgamma(a + 1.0) * tgamma(b + 1.0) * tgamma(c + 1.0);
    }
    inline int d(int a, int b, int c) const { return rowD[a * (P + 1) + b] + c; }
    inline int A(int a, int b, int c) const { return rowA[a * (2 * P + 1) + b] + c; }
};

// ------------------------------------------------------------------ node
struct Node {
    double cx, cy, cz;
    float r;
    int beg, cnt;
    int ch[8];
    int8_t nch;
};

// ------------------------------------------------------------------ direct sum (AVX2)
static void dirSum(const double *__restrict tx, const double *__restrict ty,
                   const double *__restrict tz, double *__restrict ax,
                   double *__restrict ay, double *__restrict az, int nt,
                   const double *__restrict sx, const double *__restrict sy,
                   const double *__restrict sz, const double *__restrict sm, int ns) {
    const __m256d ve2 = _mm256_set1_pd(EPS2), vone = _mm256_set1_pd(1.0);
    for (int t = 0; t < nt; t += 8) {
        int m = nt - t; if (m > 8) m = 8;
        double lx[8], ly[8], lz[8];
        for (int k = 0; k < 8; k++) {
            int idx = t + (k < m ? k : m - 1);
            lx[k] = tx[idx]; ly[k] = ty[idx]; lz[k] = tz[idx];
        }
        __m256d vx0 = _mm256_loadu_pd(lx), vy0 = _mm256_loadu_pd(ly), vz0 = _mm256_loadu_pd(lz);
        __m256d vx1 = _mm256_loadu_pd(lx + 4), vy1 = _mm256_loadu_pd(ly + 4), vz1 = _mm256_loadu_pd(lz + 4);
        __m256d axv0 = _mm256_setzero_pd(), ayv0 = _mm256_setzero_pd(), azv0 = _mm256_setzero_pd();
        __m256d axv1 = _mm256_setzero_pd(), ayv1 = _mm256_setzero_pd(), azv1 = _mm256_setzero_pd();
        for (int j = 0; j < ns; j++) {
            __m256d bx = _mm256_broadcast_sd(sx + j);
            __m256d by = _mm256_broadcast_sd(sy + j);
            __m256d bz = _mm256_broadcast_sd(sz + j);
            __m256d bm = _mm256_broadcast_sd(sm + j);
            __m256d dx0 = _mm256_sub_pd(bx, vx0), dy0 = _mm256_sub_pd(by, vy0), dz0 = _mm256_sub_pd(bz, vz0);
            __m256d dx1 = _mm256_sub_pd(bx, vx1), dy1 = _mm256_sub_pd(by, vy1), dz1 = _mm256_sub_pd(bz, vz1);
            __m256d r20 = _mm256_fmadd_pd(dz0, dz0, _mm256_fmadd_pd(dy0, dy0, _mm256_mul_pd(dx0, dx0)));
            __m256d r21 = _mm256_fmadd_pd(dz1, dz1, _mm256_fmadd_pd(dy1, dy1, _mm256_mul_pd(dx1, dx1)));
            r20 = _mm256_add_pd(r20, ve2); r21 = _mm256_add_pd(r21, ve2);
            __m256d w0 = _mm256_div_pd(vone, _mm256_mul_pd(r20, _mm256_sqrt_pd(r20)));
            __m256d w1 = _mm256_div_pd(vone, _mm256_mul_pd(r21, _mm256_sqrt_pd(r21)));
            w0 = _mm256_mul_pd(w0, bm); w1 = _mm256_mul_pd(w1, bm);
            axv0 = _mm256_fmadd_pd(dx0, w0, axv0); ayv0 = _mm256_fmadd_pd(dy0, w0, ayv0); azv0 = _mm256_fmadd_pd(dz0, w0, azv0);
            axv1 = _mm256_fmadd_pd(dx1, w1, axv1); ayv1 = _mm256_fmadd_pd(dy1, w1, ayv1); azv1 = _mm256_fmadd_pd(dz1, w1, azv1);
        }
        double o0[4], o1[4], o2[4], o3[4], o4[4], o5[4];
        _mm256_storeu_pd(o0, axv0); _mm256_storeu_pd(o1, ayv0); _mm256_storeu_pd(o2, azv0);
        _mm256_storeu_pd(o3, axv1); _mm256_storeu_pd(o4, ayv1); _mm256_storeu_pd(o5, azv1);
        for (int k = 0; k < m; k++) {
            if (k < 4) { ax[t + k] = o0[k]; ay[t + k] = o1[k]; az[t + k] = o2[k]; }
            else { ax[t + k] = o3[k - 4]; ay[t + k] = o4[k - 4]; az[t + k] = o5[k - 4]; }
        }
    }
}

// ------------------------------------------------------------------ solver
struct Solver {
    int P, NM, NA;
    Layout ly;
    vector<Node> nd;
    vector<double> px, py, pz, pm;
    vector<int> orig;
    vector<double> ax, ay, az;
    vector<double> Mall;   // NM doubles per node
    vector<double> Lall;
    int bucket;
    double tau, tau2;

    vector<double> A, H0, H1, mon;
    vector<int> far, nearL;
    vector<double> gx, gy, gz, gm;
    long long nM2L = 0, nDir = 0;

    Solver(int P_, int bucket_, double tau_)
        : P(P_), NM(0), NA(0), ly(P_), bucket(bucket_), tau(tau_) {
        NM = ly.NM; NA = ly.NA;
        tau2 = tau * tau;
        A.resize(NA); H0.resize(NA); H1.resize(NA); mon.resize(NM);
    }

    // ---- A_b(D) = d^b u(D) (raw derivatives)
    void buildA(double Dx, double Dy, double Dz) {
        double *cur = H0.data(), *nxt = H1.data();
        const double s = Dx * Dx + Dy * Dy + Dz * Dz + EPS2;
        const double Dv[3] = {Dx, Dy, Dz};
        double um = 1.0 / std::sqrt(s);
        for (int k = 0; k < 2 * P; k++) um /= s;
        cur[0] = um;
        for (int m = 2 * P - 1; m >= 0; m--) {
            std::swap(cur, nxt);
            const int top = 2 * P - m;
            um *= s;
            cur[0] = um;
            const double cf = -(2 * m + 1);
            const double *prev = nxt;
            for (int n = 1; n <= top; n++)
                for (int a = 0; a <= n; a++)
                    for (int b = 0; b <= n - a; b++) {
                        int c = n - a - b;
                        int i = a > 0 ? 0 : (b > 0 ? 1 : 2);
                        int g0 = a, g1 = b, g2 = c;
                        if (i == 0) g0--; else if (i == 1) g1--; else g2--;
                        double v = Dv[i] * prev[ly.A(g0, g1, g2)];
                        int bi = (i == 0) ? a : (i == 1) ? b : c;
                        if (bi >= 2) {
                            int h0 = a, h1 = b, h2 = c;
                            if (i == 0) h0 -= 2; else if (i == 1) h1 -= 2; else h2 -= 2;
                            v += prev[ly.A(h0, h1, h2)];
                        }
                        cur[ly.A(a, b, c)] = cf * v / bi;
                    }
        }
        double *A = this->A.data();
        for (int i = 0; i < NA; i++) A[i] = cur[i] * ly.factA[i];
    }

    // ---- L[K] += (-1)^|J| M[J] A[K+J]
    void m2l(const double *__restrict M, double *__restrict L) {
        const double *__restrict A = this->A.data();
        for (int pa = 0; pa <= P; pa++)
            for (int pb = 0; pb <= P - pa; pb++) {
                int rem = P - pa - pb;
                const double *Mr = M + ly.d(pa, pb, 0);
                for (int a = 0; a <= P; a++)
                    for (int b = 0; b <= P - a; b++) {
                        int len = P - a - b + 1;
                        double *__restrict Lr = L + ly.d(a, b, 0);
                        const double *Ab = A + ly.A(a + pa, b + pb, 0);
                        for (int pr = 0; pr <= rem; pr++) {
                            double mk = Mr[pr];
                            if ((pa + pb + pr) & 1) mk = -mk;
                            const double *__restrict Ar = Ab + pr;
                            for (int c = 0; c < len; c++) Lr[c] += mk * Ar[c];
                        }
                    }
            }
        nM2L++;
    }

    void leafMoments(int id, double *M) {
        const Node &N = nd[id];
        for (int i = 0; i < NM; i++) M[i] = 0.0;
        double *mn = mon.data();
        for (int i = N.beg; i < N.beg + N.cnt; i++) {
            double dx = px[i] - N.cx, dy = py[i] - N.cy, dz = pz[i] - N.cz;
            double mm = pm[i];
            mn[0] = 1.0;
            for (int a = 0; a <= P; a++)
                for (int b = 0; b <= P - a; b++) {
                    double *r = mn + ly.d(a, b, 0);
                    int len = P - a - b + 1;
                    if (a > 0) r[0] = mn[ly.d(a - 1, b, 0)] * dx;
                    else if (b > 0) r[0] = mn[ly.d(0, b - 1, 0)] * dy;
                    else r[0] = 1.0;
                    for (int c = 1; c < len; c++) r[c] = r[c - 1] * dz;
                }
            for (int k = 0; k < NM; k++) M[k] += mm * mn[k];
        }
        for (int k = 0; k < NM; k++) M[k] *= ly.invf[k];
    }

    // multipole shift about c -> about c+d :  M'_K = sum_J M_J (-d)^{K-J}/(K-J)!
    void m2m(const double *Mi, double *Mo, double dx, double dy, double dz) {
        double *mn = mon.data();
        mn[0] = 1.0;
        for (int n = 1; n <= P; n++)
            for (int a = 0; a <= n; a++)
                for (int b = 0; b <= n - a; b++) {
                    int c = n - a - b;
                    int i = ly.d(a, b, 0) + c;
                    if (a > 0) mn[i] = mn[ly.d(a - 1, b, 0) + c] * (-dx) / a;
                    else if (b > 0) mn[i] = mn[ly.d(a, b - 1, 0) + c] * (-dy) / b;
                    else mn[i] = mn[ly.d(a, b, 0) + c - 1] * (-dz) / c;
                }
        for (int a = 0; a <= P; a++)
            for (int b = 0; b <= P - a; b++)
                for (int c = 0; c <= P - a - b; c++) {
                    int ki = ly.d(a, b, c);
                    double s = 0.0;
                    for (int ja = 0; ja <= a; ja++)
                        for (int jb = 0; jb <= b; jb++)
                            for (int jc = 0; jc <= c; jc++)
                                s += Mi[ly.d(ja, jb, jc)] * mn[ly.d(a - ja, b - jb, c - jc)];
                    Mo[ki] += s;
                }
    }

    // acceleration from local expansion at offset rho
    void evalLocal(const double *L, double rx, double ry, double rz,
                   double &oax, double &oay, double &oaz) {
        double *mn = mon.data();
        mn[0] = 1.0;
        for (int n = 1; n <= P; n++)
            for (int a = 0; a <= n; a++)
                for (int b = 0; b <= n - a; b++) {
                    int c = n - a - b;
                    int i = ly.d(a, b, 0) + c;
                    if (a > 0) mn[i] = mn[ly.d(a - 1, b, 0) + c] * rx / a;
                    else if (b > 0) mn[i] = mn[ly.d(a, b - 1, 0) + c] * ry / b;
                    else mn[i] = mn[ly.d(a, b, 0) + c - 1] * rz / c;
                }
        double sx = 0, sy = 0, sz = 0;
        for (int a = 1; a <= P; a++)
            for (int b = 0; b <= P - a; b++)
                for (int c = 0; c <= P - a - b; c++)
                    sx += L[ly.d(a, b, c)] * mn[ly.d(a - 1, b, c)];
        for (int a = 0; a <= P; a++)
            for (int b = 1; b <= P - a; b++)
                for (int c = 0; c <= P - a - b; c++)
                    sy += L[ly.d(a, b, c)] * mn[ly.d(a, b - 1, c)];
        for (int a = 0; a <= P; a++)
            for (int b = 0; b <= P - a; b++)
                for (int c = 1; c <= P - a - b; c++)
                    sz += L[ly.d(a, b, c)] * mn[ly.d(a, b, c - 1)];
        oax = sx; oay = sy; oaz = sz;
    }

    void traverse(int self) {
        far.clear(); nearL.clear();
        static vector<int> stk;
        stk.clear();
        stk.push_back(0);
        const Node &S = nd[self];
        while (!stk.empty()) {
            int n = stk.back(); stk.pop_back();
            const Node &N = nd[n];
            if (n == self) { nearL.push_back(n); continue; }
            double dx = N.cx - S.cx, dy = N.cy - S.cy, dz = N.cz - S.cz;
            double rs = double(N.r) + double(S.r);
            if (rs * rs <= tau2 * (dx * dx + dy * dy + dz * dz)) { far.push_back(n); continue; }
            if (N.nch == 0) { nearL.push_back(n); continue; }
            for (int k = 0; k < N.nch; k++) stk.push_back(N.ch[k]);
        }
    }

    void processLeaf(int self) {
        const Node &S = nd[self];
        traverse(self);
        double *L = &Lall[(size_t)self * NM];
        for (int k = 0; k < NM; k++) L[k] = 0.0;
        for (int n : far) {
            const Node &N = nd[n];
            buildA(S.cx - N.cx, S.cy - N.cy, S.cz - N.cz);
            m2l(&Mall[(size_t)n * NM], L);
        }
        int tot = 0;
        for (int n : nearL) tot += nd[n].cnt;
        if (tot) {
            gx.resize(tot); gy.resize(tot); gz.resize(tot); gm.resize(tot);
            int q = 0;
            for (int n : nearL) {
                const Node &N = nd[n];
                for (int i = N.beg; i < N.beg + N.cnt; i++) {
                    gx[q] = px[i]; gy[q] = py[i]; gz[q] = pz[i]; gm[q] = pm[i]; q++;
                }
            }
            dirSum(&px[S.beg], &py[S.beg], &pz[S.beg],
                   &ax[S.beg], &ay[S.beg], &az[S.beg], S.cnt,
                   gx.data(), gy.data(), gz.data(), gm.data(), tot);
            nDir += (long long)tot * S.cnt;
        }
        for (int i = S.beg; i < S.beg + S.cnt; i++) {
            double sax, say, saz;
            evalLocal(L, px[i] - S.cx, py[i] - S.cy, pz[i] - S.cz, sax, say, saz);
            ax[i] += sax; ay[i] += say; az[i] += saz;
        }
    }

    void run() {
        size_t nn = nd.size();
        Mall.assign(nn * NM, 0.0);
        Lall.assign(nn * NM, 0.0);
        ax.assign(px.size(), 0.0); ay.assign(px.size(), 0.0); az.assign(px.size(), 0.0);
        for (size_t i = nn; i-- > 0;) {
            double *M = &Mall[i * NM];
            if (nd[i].nch == 0) { leafMoments((int)i, M); continue; }
            for (int k = 0; k < NM; k++) M[k] = 0.0;
            for (int q = 0; q < nd[i].nch; q++) {
                int c = nd[i].ch[q];
                if (c < 0) continue;
                double dx = nd[i].cx - nd[c].cx, dy = nd[i].cy - nd[c].cy, dz = nd[i].cz - nd[c].cz;
                m2m(&Mall[(size_t)c * NM], M, dx, dy, dz);
            }
        }
        for (size_t i = 0; i < nn; i++) if (nd[i].nch == 0) processLeaf((int)i);
    }
};

// ------------------------------------------------------------------ main
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: solve INPUT OUTPUT\n"); return 2; }
    double t0 = cpuNow();
    double tau = 0.6;
    int bucket = 64, Psel = 8;
    if (const char *s = getenv("GAL_TAU")) tau = atof(s);
    if (const char *s = getenv("GAL_BUCKET")) bucket = atoi(s);
    if (const char *s = getenv("GAL_ORDER")) Psel = atoi(s);

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    fseek(fi, 0, SEEK_END);
    long long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    long long n = fsz / 32;

    vector<double> px(n), py(n), pz(n), pm(n);
    vector<int> orig(n);
    {
        vector<double> buf(4096 * 4);
        for (long long i = 0; i < n; i += 4096) {
            int m = (int)std::min(4096LL, n - i);
            if ((int)fread(buf.data(), 32, m, fi) != m) { fprintf(stderr, "short read\n"); return 2; }
            for (int k = 0; k < m; k++) {
                pm[i + k] = buf[4 * k]; px[i + k] = buf[4 * k + 1];
                py[i + k] = buf[4 * k + 2]; pz[i + k] = buf[4 * k + 3];
                orig[i + k] = (int)(i + k);
            }
        }
    }
    fclose(fi);
    double tRead = cpuNow() - t0;

    Solver S(Psel, bucket, tau);
    S.px.swap(px); S.py.swap(py); S.pz.swap(pz); S.pm.swap(pm); S.orig.swap(orig);

    // ---------------- build tree (iterative, children pushed on a stack)
    {
        vector<Node> &nd = S.nd;
        nd.reserve((size_t)(n / std::max(1, bucket)) * 2 + 64);
        nd.push_back(Node());
        nd[0].beg = 0; nd[0].cnt = (int)n;
        vector<double> tx(n), ty(n), tz(n), tm(n);
        vector<int> torig(n), io(n);
        vector<int> stk; stk.push_back(0);
        while (!stk.empty()) {
            int id = stk.back(); stk.pop_back();
            Node &N = nd[id];
            int beg = N.beg, cnt = N.cnt;
            double mnx = 1e300, mny = 1e300, mnz = 1e300, mxx = -1e300, mxy = -1e300, mxz = -1e300;
            for (int i = beg; i < beg + cnt; i++) {
                double x = S.px[i], y = S.py[i], z = S.pz[i];
                if (x < mnx) mnx = x; if (x > mxx) mxx = x;
                if (y < mny) mny = y; if (y > mxy) mxy = y;
                if (z < mnz) mnz = z; if (z > mxz) mxz = z;
            }
            double cx = 0.5 * (mnx + mxx), cy = 0.5 * (mny + mxy), cz = 0.5 * (mnz + mxz);
            double ex = 0.5 * (mxx - mnx), ey = 0.5 * (mxy - mny), ez = 0.5 * (mxz - mnz);
            N.cx = cx; N.cy = cy; N.cz = cz;
            N.r = (float)(sqrt(ex * ex + ey * ey + ez * ez) + 1e-12);
            N.nch = 0;
            if (cnt <= bucket) continue;

            int c8[8] = {0,0,0,0,0,0,0,0};
            for (int i = beg; i < beg + cnt; i++) {
                int o = (S.px[i] > cx ? 1 : 0) | (S.py[i] > cy ? 2 : 0) | (S.pz[i] > cz ? 4 : 0);
                io[i] = o; c8[o]++;
            }
            int big = 0; for (int k = 0; k < 8; k++) big = std::max(big, c8[k]);
            if (big == cnt) {
                int ax = 0; double ext = mxx - mnx;
                if (mxy - mny > ext) { ext = mxy - mny; ax = 1; }
                if (mxz - mnz > ext) { ext = mxz - mnz; ax = 2; }
                double mid = (ax == 0) ? cx : (ax == 1) ? cy : cz;
                int n1 = 0;
                for (int i = beg; i < beg + cnt; i++) {
                    double v = (ax == 0) ? S.px[i] : (ax == 1) ? S.py[i] : S.pz[i];
                    io[i] = v <= mid; n1 += (v <= mid);
                }
                if (n1 == 0 || n1 == cnt) continue;
                int st[2] = {beg, beg + n1};
                for (int i = beg; i < beg + cnt; i++) {
                    int d = st[io[i]]++;
                    tx[d] = S.px[i]; ty[d] = S.py[i]; tz[d] = S.pz[i]; tm[d] = S.pm[i]; torig[d] = S.orig[i];
                }
                for (int i = beg; i < beg + cnt; i++) {
                    S.px[i] = tx[i]; S.py[i] = ty[i]; S.pz[i] = tz[i]; S.pm[i] = tm[i]; S.orig[i] = torig[i];
                }
                int i0 = (int)nd.size(); nd.push_back(Node());
                nd[i0].beg = beg; nd[i0].cnt = n1;
                int i1 = (int)nd.size(); nd.push_back(Node());
                nd[i1].beg = beg + n1; nd[i1].cnt = cnt - n1;
                nd[id].ch[0] = i0; nd[id].ch[1] = i1; nd[id].nch = 2;
                stk.push_back(i0); stk.push_back(i1);
                continue;
            }
            int st[8]; int s = beg;
            for (int k = 0; k < 8; k++) { st[k] = s; s += c8[k]; }
            for (int i = beg; i < beg + cnt; i++) {
                int d = st[io[i]]++;
                tx[d] = S.px[i]; ty[d] = S.py[i]; tz[d] = S.pz[i]; tm[d] = S.pm[i]; torig[d] = S.orig[i];
            }
            for (int i = beg; i < beg + cnt; i++) {
                S.px[i] = tx[i]; S.py[i] = ty[i]; S.pz[i] = tz[i]; S.pm[i] = tm[i]; S.orig[i] = torig[i];
            }
            nd[id].nch = 8;
            s = beg;
            for (int k = 0; k < 8; k++) {
                nd[id].ch[k] = -1;
                if (c8[k] == 0) continue;
                int ik = (int)nd.size(); nd.push_back(Node());
                nd[ik].beg = s; nd[ik].cnt = c8[k];
                nd[id].ch[k] = ik; s += c8[k];
            }
            for (int k = 0; k < 8; k++) if (nd[id].ch[k] >= 0) stk.push_back(nd[id].ch[k]);
        }
        nd.shrink_to_fit();
    }
    double tTree = cpuNow() - t0 - tRead;

    S.run();
    double tSolve = cpuNow() - t0 - tRead - tTree;

    {
        FILE *fo = fopen(argv[2], "wb");
        if (!fo) { fprintf(stderr, "cannot create %s\n", argv[2]); return 2; }
        vector<double> ob(4096 * 3);
        vector<int> inv(n);
        for (long long i = 0; i < n; i++) inv[S.orig[i]] = (int)i;
        for (long long i = 0; i < n; i += 4096) {
            int m = (int)std::min(4096LL, n - i);
            for (int k = 0; k < m; k++) {
                int j = inv[i + k];
                ob[3 * k] = S.ax[j]; ob[3 * k + 1] = S.ay[j]; ob[3 * k + 2] = S.az[j];
            }
            fwrite(ob.data(), 24, m, fo);
        }
        fclose(fo);
    }
    fprintf(stderr, "nodes=%zu M2L=%lld dir=%lld | read=%.3f tree=%.3f solve=%.3f total=%.3f\n",
            S.nd.size(), S.nM2L, S.nDir, tRead, tTree, tSolve, cpuNow() - t0);
    return 0;
}
