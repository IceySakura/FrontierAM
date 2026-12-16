// Exponential propagation  y = exp(-tL) b0 + t*phi1(-tL) b1  for symmetric PSD sparse L.
// Adaptive Chebyshev expansion on a certified spectral interval, with a Laplacian
// (edge) form operator, tight eigenvalue bounds from a short Lanczos run and
// direct evaluation for diagonal / 2x2-block operators.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unistd.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <time.h>
static double now_s() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static void fatal(const char* msg) { fprintf(stderr, "fatal: %s\n", msg); exit(2); }

// ------------------------------------------------------------------ I/O
static void read_exact(void* buf, size_t len) {
    char* p = static_cast<char*>(buf); size_t got = 0;
    while (got < len) {
        ssize_t r = ::read(0, p + got, len - got);
        if (r <= 0) fatal("unexpected end of input");
        got += (size_t)r;
    }
}
static void write_all(const void* buf, size_t len) {
    const char* p = static_cast<const char*>(buf); size_t done = 0;
    while (done < len) {
        ssize_t r = ::write(1, p + done, len - done);
        if (r <= 0) fatal("write failed");
        done += (size_t)r;
    }
}
// Uninitialised, 64-byte aligned storage; large blocks are backed by huge pages so that the
// first touch does not pay thousands of small page faults.
static void* big_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= (4u << 20)) {
        const size_t len = (bytes + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1);
        void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) { madvise(p, len, MADV_HUGEPAGE); return p; }
    }
    void* p = nullptr;
    if (posix_memalign(&p, 64, (bytes + 63) / 64 * 64) != 0 || !p) fatal("out of memory");
    return p;
}
static double* alloc_aligned(size_t n) { return static_cast<double*>(big_alloc(n * 8)); }
static double json_num(const char* js, const char* key) {
    const char* p = strstr(js, key);
    if (!p) fatal("missing header field");
    return strtod(p + strlen(key), nullptr);
}

// ------------------------------------------------------------------ matrix
struct Mat {
    int n; long long nnz;
    const uint64_t* ip; const uint32_t* ix; const double* a;
};
struct Stats {
    double norminf = 0;      // max_i sum_j |a_ij|
    double gersh_lo = 0;     // min_i (a_ii - sum_{j!=i}|a_ij|)
    double diagmax = 0; int ihub = 0;
    long long noff = 0;      // number of off-diagonal stored entries
    bool unit = true;        // every off-diagonal entry equals -1
    double* rowsum = nullptr;
};

// w = L*b plus all structural statistics (single pass over the matrix)
static void csr_mv_stats(const Mat& M, const double* x, double* y, Stats& st) {
    const int n = M.n;
    if (!st.rowsum) st.rowsum = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n));
    double maxabs = 0.0, minlow = 1e300, dmax = -1e300; int ihub = 0;
    long long noff = 0; bool unit = true;
    for (int i = 0; i < n; i++) {
        double s = 0, rs = 0, as = 0, dg = 0;
        const uint64_t e1 = M.ip[i + 1];
        for (uint64_t j = M.ip[i]; j < e1; j++) {
            const double aij = M.a[j];
            s += aij * x[M.ix[j]];
            rs += aij; as += fabs(aij);
            if (M.ix[j] == (uint32_t)i) dg = aij; else { noff++; if (aij != -1.0) unit = false; }
        }
        y[i] = s; st.rowsum[i] = rs;
        const double off = as - fabs(dg);
        if (as > maxabs) maxabs = as;
        const double low = dg - off;
        if (low < minlow) minlow = low;
        if (dg > dmax) { dmax = dg; ihub = i; }
    }
    st.norminf = maxabs; st.gersh_lo = minlow; st.diagmax = dmax; st.ihub = ihub;
    st.noff = noff; st.unit = unit && (noff > 0);
}

// ------------------------------------------------------------------ edge form
// L = diag(v) + sum_{edges (i<j)} w_ij (e_i-e_j)(e_i-e_j)^T , w_ij = -a_ij, v_i = sum_j a_ij
struct EdgeOp {
    int n = 0;
    int* eptr = nullptr; int* nbr = nullptr;
    double* w = nullptr;        // null when unit weights
    double* v = nullptr;
    double w0 = 1.0;
    bool unit = false;
};
static void build_edges(const Mat& M, const Stats& st, EdgeOp& E) {
    const int n = M.n;
    E.n = n; E.unit = st.unit;
    const long long cap = st.noff / 2 + 1;
    E.eptr = static_cast<int*>(big_alloc(sizeof(int) * (size_t)(n + 1)));
    E.nbr = static_cast<int*>(big_alloc(sizeof(int) * (size_t)(cap + 8)));
    if (!E.unit) E.w = static_cast<double*>(big_alloc(sizeof(double) * (size_t)(cap + 8)));
    E.v = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n));
    long long e = 0;
    for (int i = 0; i < n; i++) {
        E.eptr[i] = (int)e;
        const uint64_t e1 = M.ip[i + 1];
        for (uint64_t j = M.ip[i]; j < e1; j++) {
            if (M.ix[j] > (uint32_t)i) {
                E.nbr[e] = (int)M.ix[j];
                if (!E.unit) E.w[e] = -M.a[j];
                e++;
            }
        }
    }
    E.eptr[n] = (int)e;
    for (int i = 0; i < n; i++) E.v[i] = st.rowsum[i];
}
static void edge_mv(const EdgeOp& E, const double* __restrict x, double* __restrict y) {
    const int n = E.n;
    const int* eptr = E.eptr; const int* nbr = E.nbr;
    const double* w = E.w; const double* v = E.v;
    for (int i = 0; i < n; i++) y[i] = v[i] * x[i];
    if (E.unit) {
        const double w0 = E.w0;
        for (int i = 0; i < n; i++) {
            const double xi = x[i];
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int e = eptr[i]; const int e1 = eptr[i + 1];
            for (; e + 4 <= e1; e += 4) {
                const int j0 = nbr[e], j1 = nbr[e + 1], j2 = nbr[e + 2], j3 = nbr[e + 3];
                const double d0 = w0 * (xi - x[j0]), d1 = w0 * (xi - x[j1]), d2 = w0 * (xi - x[j2]), d3 = w0 * (xi - x[j3]);
                y[j0] -= d0; y[j1] -= d1; y[j2] -= d2; y[j3] -= d3;
                s0 += d0; s1 += d1; s2 += d2; s3 += d3;
            }
            for (; e < e1; e++) { const int j = nbr[e]; const double d = w0 * (xi - x[j]); y[j] -= d; s0 += d; }
            y[i] += (s0 + s1) + (s2 + s3);
        }
    } else {
        for (int i = 0; i < n; i++) {
            const double xi = x[i];
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int e = eptr[i]; const int e1 = eptr[i + 1];
            for (; e + 4 <= e1; e += 4) {
                const int j0 = nbr[e], j1 = nbr[e + 1], j2 = nbr[e + 2], j3 = nbr[e + 3];
                const double d0 = w[e] * (xi - x[j0]), d1 = w[e + 1] * (xi - x[j1]);
                const double d2 = w[e + 2] * (xi - x[j2]), d3 = w[e + 3] * (xi - x[j3]);
                y[j0] -= d0; y[j1] -= d1; y[j2] -= d2; y[j3] -= d3;
                s0 += d0; s1 += d1; s2 += d2; s3 += d3;
            }
            for (; e < e1; e++) { const int j = nbr[e]; const double d = w[e] * (xi - x[j]); y[j] -= d; s0 += d; }
            y[i] += (s0 + s1) + (s2 + s3);
        }
    }
}
// Fused Chebyshev step on the edge form:  y = (A*L + B) x - Told ,  acc += c*y, with the
// edge weights pre-scaled by A and the potential by A*v+B, so that one pass over the edges
// and three vector streams produce the next Chebyshev vector and its accumulations.
// One Chebyshev step on the edge form:  y = (A*L + B) x - Told ,  acc += c*y, with the edge
// weights pre-scaled by A and the potential by A*v+B, so that one pass over the edges and three
// vector streams produce the next Chebyshev vector together with its accumulations and norms.
static void step_edge_fused(const EdgeOp& E, const double* __restrict x, const double* __restrict Told,
                            double* __restrict y, double* __restrict acc, double c,
                            double& mxT, double& mxA, double& sT2) {
    const int n = E.n;
    const int* eptr = E.eptr; const int* nbr = E.nbr;
    const double* w = E.w; const double* v = E.v;
    for (int i = 0; i < n; i++) y[i] = 0.0;
    double mT = 0, mA = 0, q2 = 0;
    const double w0 = E.unit ? E.w0 : 0.0;
    for (int i = 0; i < n; i++) {
        const double xi = x[i];
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int e = eptr[i]; const int e1 = eptr[i + 1];
        if (E.unit) {
            for (; e + 4 <= e1; e += 4) {
                const int j0 = nbr[e], j1 = nbr[e + 1], j2 = nbr[e + 2], j3 = nbr[e + 3];
                const double d0 = w0 * (xi - x[j0]), d1 = w0 * (xi - x[j1]), d2 = w0 * (xi - x[j2]), d3 = w0 * (xi - x[j3]);
                y[j0] -= d0; y[j1] -= d1; y[j2] -= d2; y[j3] -= d3;
                s0 += d0; s1 += d1; s2 += d2; s3 += d3;
            }
            for (; e < e1; e++) { const int j = nbr[e]; const double d = w0 * (xi - x[j]); y[j] -= d; s0 += d; }
        } else {
            for (; e + 4 <= e1; e += 4) {
                const int j0 = nbr[e], j1 = nbr[e + 1], j2 = nbr[e + 2], j3 = nbr[e + 3];
                const double d0 = w[e] * (xi - x[j0]), d1 = w[e + 1] * (xi - x[j1]);
                const double d2 = w[e + 2] * (xi - x[j2]), d3 = w[e + 3] * (xi - x[j3]);
                y[j0] -= d0; y[j1] -= d1; y[j2] -= d2; y[j3] -= d3;
                s0 += d0; s1 += d1; s2 += d2; s3 += d3;
            }
            for (; e < e1; e++) { const int j = nbr[e]; const double d = w[e] * (xi - x[j]); y[j] -= d; s0 += d; }
        }
        const double yi = y[i] + ((s0 + s1) + (s2 + s3)) + v[i] * xi - Told[i];
        y[i] = yi;
        const double an = acc[i] + c * yi; acc[i] = an;
        const double at = fabs(yi), aa = fabs(an);
        if (!(at <= mT)) mT = at;
        if (!(aa <= mA)) mA = aa;
        q2 += yi * yi;
    }
    mxT = mT; mxA = mA; sT2 = q2;
}
static void csr_mv(const Mat& M, const double* __restrict x, double* __restrict y) {
    const int n = M.n;
    for (int i = 0; i < n; i++) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint64_t j = M.ip[i]; const uint64_t e1 = M.ip[i + 1];
        for (; j + 4 <= e1; j += 4) {
            s0 += M.a[j] * x[M.ix[j]]; s1 += M.a[j + 1] * x[M.ix[j + 1]];
            s2 += M.a[j + 2] * x[M.ix[j + 2]]; s3 += M.a[j + 3] * x[M.ix[j + 3]];
        }
        for (; j < e1; j++) s0 += M.a[j] * x[M.ix[j]];
        y[i] = (s0 + s1) + (s2 + s3);
    }
}

// operator abstraction
struct Op {
    const Mat* M = nullptr; const EdgeOp* E = nullptr;
    bool edge() const { return E != nullptr; }
    void apply(const double* x, double* y) const { if (E) edge_mv(*E, x, y); else csr_mv(*M, x, y); }
};

// ------------------------------------------------------------------ Chebyshev coefficients
// ive(k,nu) = exp(-nu) I_k(nu), k = 0..K, by backward (Miller) recurrence with normalisation
static void bessel_ive(double nu, int K, std::vector<double>& f) {
    const int Ks = std::max(K + 60, (int)std::ceil(nu) + 60);
    f.assign(Ks + 2, 0.0);
    f[Ks + 1] = 1.0;
    const double two_over_nu = 2.0 / nu;
    for (int k = Ks; k >= 1; k--) {
        f[k - 1] = f[k + 1] + (two_over_nu * k) * f[k];
        if (fabs(f[k - 1]) > 1e150) { for (int q = k - 1; q <= Ks + 1; q++) f[q] *= 1e-150; }
    }
    double s = f[0];
    for (int k = 1; k <= Ks + 1; k++) s += 2.0 * f[k];
    const double inv = 1.0 / s;
    f.resize(K + 1);
    for (int k = 0; k <= K; k++) f[k] *= inv;
}
struct Coeffs {
    std::vector<double> c0, c1;      // Chebyshev coefficients of exp(-x) and (1-exp(-x))/x on [a,b]
    std::vector<double> t0, t1;      // suffix sums of absolute values
    int K = -1; double a = 0, b = 0;
};
static void cheb_coeffs(double a, double b, int K, Coeffs& C) {
    const double nu = 0.5 * (b - a), mu = 0.5 * (a + b);
    std::vector<double> ive;
    bessel_ive(nu, K + 2, ive);
    const double ea = exp(-a);
    C.c0.assign(K + 3, 0.0); C.c1.assign(K + 3, 0.0);
    C.c0[0] = ea * ive[0];
    for (int k = 1; k <= K + 2; k++) C.c0[k] = ((k & 1) ? -2.0 : 2.0) * ea * ive[k];
    // phi1: x F1(x) = 1 - exp(-x);  mu c_k + (nu/2)(c_{k-1}+c_{k+1}) = d_k
    std::vector<double> d(K + 3);
    for (int k = 0; k <= K + 2; k++) d[k] = -C.c0[k];
    d[0] = 1.0 - C.c0[0];
    const double two_over_nu = 2.0 / nu;
    if (a > 45.0 && a > 0.0) {
        // (1-exp(-x))/x = 1/x to within 1e-22 on [a,b]; Chebyshev coefficients of 1/x are explicit
        const double q = (sqrt(b) - sqrt(a)) / (sqrt(b) + sqrt(a)), s0 = 1.0 / sqrt(a * b);
        double pw = 1.0;
        for (int k = 1; k <= K + 2; k++) { pw *= q; C.c1[k] = ((k & 1) ? -2.0 : 2.0) * s0 * pw; }
        C.c1[0] = s0;
    } else {
        for (int k = K + 1; k >= 2; k--) C.c1[k - 1] = two_over_nu * (d[k] - mu * C.c1[k]) - C.c1[k + 1];
        C.c1[0] = (d[1] - mu * C.c1[1] - 0.5 * nu * C.c1[2]) / nu;
    }
    C.c0.resize(K + 1); C.c1.resize(K + 1);
    C.t0.assign(K + 2, 0.0); C.t1.assign(K + 2, 0.0);
    for (int k = K; k >= 0; k--) { C.t0[k] = C.t0[k + 1] + fabs(C.c0[k]); C.t1[k] = C.t1[k + 1] + fabs(C.c1[k]); }
    C.K = K; C.a = a; C.b = b;
}
// predicted degree: smallest m with max(tail0[m+1], t*tail1[m+1]) <= tol.
// The phi1 coefficients come from a backward recurrence truncated at K. With g the magnitude of
// the dominant root of the homogeneous recurrence and r the local decay rate of the coefficients,
// the error left at degree m is about |c[m]|*exp(-(K-m)*(r+ln g)); K must sit beyond m by
// 25/(min(r,ln g)+ln g) + 24 terms.
static int coeff_margin(double a, double b, int m) {
    const double nu = 0.5 * (b - a), mu = 0.5 * (a + b);
    const double rG = (2.0 * m + 1.0) / (2.0 * nu);
    double lg = 0.0;
    if (mu > nu) { const double s = mu / nu; lg = log(s + sqrt(s * s - 1.0)); }
    const double rate = (lg > 0.0) ? std::min(rG + lg, 2.0 * lg) : rG;
    if (!(rate > 1e-300)) return 4000;
    return std::min(4000, (int)(25.0 / rate) + 24);
}
static int predict_degree(double t, double lo, double hi, double tol) {
    const double a = t * lo, b = t * hi;
    Coeffs C;
    double mest = sqrt(2.0 * (0.5 * (b - a)) * log(1.0 / std::max(tol, 1e-300))) + 8.0;
    for (int it = 0; it < 10; it++) {
        const int K = (int)mest + coeff_margin(a, b, (int)mest) + 40;
        cheb_coeffs(a, b, K, C);
        int m = -1;
        for (int q = 0; q <= K; q++) if (std::max(C.t0[q + 1], t * C.t1[q + 1]) <= tol) { m = q; break; }
        if (m >= 0 && m + coeff_margin(a, b, m) <= K) return m;
        mest = (m >= 0) ? (double)m + 8.0 : mest * 2.0;
    }
    return (int)mest;
}

// ------------------------------------------------------------------ tridiagonal eigen solver
static void tridiag_eig(int k, std::vector<double>& d, std::vector<double>& e, std::vector<double>& Z) {
    // d: diagonal (k), e: off-diagonal in e[0..k-2]; Z: k*k identity, columns become eigenvectors
    Z.assign((size_t)k * k, 0.0);
    for (int i = 0; i < k; i++) Z[(size_t)i * k + i] = 1.0;
    if (k == 1) return;
    e.resize(k); e[k - 1] = 0.0;
    for (int l = 0; l < k; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < k - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-300 + 2.3e-16 * dd) break;
            }
            if (m == l) break;
            if (++iter > 200) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                if (fabs(f) >= fabs(g)) { c = g / f; r = hypot(c, 1.0); e[i + 1] = f * r; s = 1.0 / r; c *= s; }
                else { s = f / g; r = hypot(s, 1.0); e[i + 1] = g * r; c = 1.0 / r; s *= c; }
                g = d[i + 1] - p; r = (d[i] - g) * s + 2.0 * c * b; p = s * r;
                d[i + 1] = g + p; g = c * r - b;
                for (int q = 0; q < k; q++) {
                    double zq = Z[(size_t)q * k + i + 1];
                    Z[(size_t)q * k + i + 1] = s * Z[(size_t)q * k + i] + c * zq;
                    Z[(size_t)q * k + i] = c * Z[(size_t)q * k + i] - s * zq;
                }
            }
            d[l] += p; e[l] = g; e[m] = 0.0;
        } while (m != l);
    }
    // sort ascending
    for (int i = 0; i < k - 1; i++) {
        int p = i; double v = d[i];
        for (int j = i + 1; j < k; j++) if (d[j] < v) { v = d[j]; p = j; }
        if (p != i) {
            d[p] = d[i]; d[i] = v;
            for (int q = 0; q < k; q++) std::swap(Z[(size_t)q * k + i], Z[(size_t)q * k + p]);
        }
    }
}

// ------------------------------------------------------------------ Lanczos spectral bounds
// Short Lanczos run (no reorthogonalisation). The extreme Ritz values converge from inside the
// spectrum; they are accepted once their drift over the last four steps is tiny, and the
// remaining distance to the limit is extrapolated. The Chebyshev iteration monitors the
// iterates and falls back to the certified Gershgorin interval if a bound was too optimistic.
struct LanczosOut { double hi = -1, lo = -1; bool hi_ok = false, lo_ok = false; int steps = 0; };
static double drift_corr(double d, double dprev, int k) {
    if (dprev > 0 && d < dprev) { const double r = d / dprev; if (r < 0.9) return d * r / (1.0 - r); }
    return 1.5 * k * fabs(d);
}
static void run_lanczos(const Op& op, int n, const Stats& st, int khi, int klo, LanczosOut& out) {
    double* v = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n));
    double* vp = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n));
    double* w = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n));
    uint64_t s = 0x9E3779B97F4A7C15ull;
    double nr = 0;
    for (int i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        double r = (s & 1) ? 1.0 : -1.0;
        r += 0.5; if (i == st.ihub) r += 4.0;
        v[i] = r; nr += r * r;
    }
    nr = 1.0 / sqrt(nr);
    for (int i = 0; i < n; i++) v[i] *= nr;
    const int kmax = std::max(khi, klo);
    std::vector<double> al, be, d, e, Z;
    double ph_hi = -1, ph_lo = -1, dhi_prev = 0, dlo_prev = 0;
    for (int j = 0; j < kmax; j++) {
        op.apply(v, w);
        double alpha = 0; for (int i = 0; i < n; i++) alpha += v[i] * w[i];
        const double bprev = (j > 0) ? be[j - 1] : 0.0;
        double nw = 0;
        for (int i = 0; i < n; i++) { const double q = w[i] - alpha * v[i] - bprev * vp[i]; w[i] = q; nw += q * q; }
        al.push_back(alpha);
        const double beta = sqrt(nw);
        be.push_back(beta);
        if (!(beta > 0)) break;
        const double inv = 1.0 / beta;
        for (int i = 0; i < n; i++) { vp[i] = v[i]; v[i] = w[i] * inv; }
        const int k = j + 1;
        if ((k % 4) != 0 && k != kmax) continue;
        d = al; e = be; tridiag_eig(k, d, e, Z);
        const double tmin = d[0], tmax = d[k - 1];
        if (ph_hi >= 0) {
            const double dhi = tmax - ph_hi, dlo = ph_lo - tmin;
            if (!out.hi_ok && k <= khi && fabs(dhi) <= 1e-6 * fabs(tmax)) {
                out.hi_ok = true; out.hi = tmax + drift_corr(dhi, dhi_prev, k);
            }
            if (!out.lo_ok && k <= klo && tmin > 0 && fabs(dlo) <= 1e-4 * tmin) {
                out.lo_ok = true; out.lo = tmin - drift_corr(dlo, dlo_prev, k);
            }
            dhi_prev = dhi; dlo_prev = dlo;
            // smallest Ritz value already at zero: nothing to gain from a positive lower bound
            if (!out.lo_ok && k <= klo && tmin <= 1e-9 * tmax) { out.steps = k; return; }
            // still sliding by more than 1% after 48 steps: a continuous spectrum down to zero
            if (!out.lo_ok && k == 48 && klo > 48 && fabs(dlo) > 1e-2 * tmin) { out.steps = k; return; }
        }
        ph_hi = tmax; ph_lo = tmin;
        if (out.hi_ok && (klo == 0 || out.lo_ok || k >= klo)) { out.steps = k; return; }
        if (!out.hi_ok && k >= khi && klo == 0) { out.steps = k; return; }
    }
    out.steps = (int)al.size();
}

// ------------------------------------------------------------------ fused Chebyshev kernels
// Tnew = A*(L*Tcur) + B*Tcur - Told  (stored over Told); acc += c*Tnew
static void step_csr(const Mat& M, const double* __restrict Tc, double* __restrict To, double* __restrict acc,
                     double* __restrict w, double c, double A, double B, double& mxT, double& mxA, double& sT2) {
    const int n = M.n; double mT = 0, mA = 0, q2 = 0;
    for (int i = 0; i < n; i++) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint64_t j = M.ip[i]; const uint64_t e1 = M.ip[i + 1];
        for (; j + 4 <= e1; j += 4) {
            s0 += M.a[j] * Tc[M.ix[j]]; s1 += M.a[j + 1] * Tc[M.ix[j + 1]];
            s2 += M.a[j + 2] * Tc[M.ix[j + 2]]; s3 += M.a[j + 3] * Tc[M.ix[j + 3]];
        }
        for (; j < e1; j++) s0 += M.a[j] * Tc[M.ix[j]];
        const double tn = A * ((s0 + s1) + (s2 + s3)) + B * Tc[i] - To[i];
        To[i] = tn;
        const double an = acc[i] + c * tn; acc[i] = an;
        const double at = fabs(tn), aa = fabs(an);
        if (!(at <= mT)) mT = at;
        if (!(aa <= mA)) mA = aa;
        q2 += tn * tn;
    }
    (void)w; mxT = mT; mxA = mA; sT2 = q2;
}
static int g_force_trip = 0;

// ------------------------------------------------------------------ solver
static const double SAFETY = 6.0;     // truncation-error safety factor
static const double MONITOR = 1.5;    // growth monitor: ||T_k b||_2 <= MONITOR*||b||_2
static const double MARGIN = 1e-3;   // relative spectral interval widening

struct Part {
    const double* b = nullptr;
    double* Tp = nullptr; double* Tc = nullptr; double* acc = nullptr; double* w = nullptr;
    const double* c = nullptr; const double* tl = nullptr;
    double bmax = 0, b2 = 0, mxA = 0, sT2 = 0, win[8] = {0}; int nwin = 0;
    bool have_w = false;
    double winmax() const { double m = 0; for (int i = 0; i < nwin; i++) if (!(win[i] <= m)) m = win[i]; return m; }
    void push(double v) { if (nwin < 8) win[nwin++] = v; else { for (int i = 0; i < 7; i++) win[i] = win[i + 1]; win[7] = v; } }
};

struct Solver {
    Mat M; Stats st; EdgeOp E; Op op;
    double t = 0, rtol = 0, atol = 0; int requests = 1;
    bool stats_ready = false, safe_mode = false, trivial = false, blockmode = false;
    double hi_safe = 0, lo_safe = 0;
    double lo = 0, hi = 0;        // working interval (lambda units)
    double tolc = 0;              // coefficient-level tolerance used for verification
    double alpha = 0, beta = 0, A = 0, B = 0;
    Coeffs C;
    int m_pred = 0;
    bool combined = false;       // both right-hand sides non-zero and the single-recurrence form is safe
    int debug = 0;
    // block (1x1 / 2x2) representation
    std::vector<int> partner; std::vector<double> da, dc;

    // ---- structure detection: diagonal or 2x2 block diagonal
    bool detect_blocks() {
        const int n = M.n;
        if (M.nnz > 2LL * n + 2) return false;
        partner.assign(n, -1); da.assign(n, 0.0); dc.assign(n, 0.0);
        for (int i = 0; i < n; i++) {
            const uint64_t e0 = M.ip[i], e1 = M.ip[i + 1];
            if (e1 - e0 > 2) return false;
            int off = -1; double dg = 0, ov = 0; bool hasdg = false;
            for (uint64_t j = e0; j < e1; j++) {
                if (M.ix[j] == (uint32_t)i) { dg = M.a[j]; hasdg = true; }
                else { if (off >= 0) return false; off = (int)M.ix[j]; ov = M.a[j]; }
            }
            if (off >= 0) {
                // partner row must point back
                const uint64_t f0 = M.ip[off], f1 = M.ip[off + 1];
                if (f1 - f0 > 2) return false;
                bool back = false;
                for (uint64_t j = f0; j < f1; j++) if (M.ix[j] == (uint32_t)i) { back = true; if (M.a[j] != ov) return false; }
                if (!back) return false;
                partner[i] = off; dc[i] = ov;
            }
            (void)hasdg; da[i] = dg;
        }
        return true;
    }
    static inline double fphi(double x, double t) { return (x > 1e-8) ? -expm1(-x) / (x / t) : t * (1.0 - 0.5 * x + x * x / 6.0); }
    // Closed-form action on the 1x1 and 2x2 blocks (rotated eigenbasis of each pair).
    void solve_blocks(const double* b0, const double* b1, double* y) {
        const int n = M.n; const double t = this->t;
        bool h0 = false, h1 = false;
        for (int i = 0; i < n; i++) { if (b0[i] != 0.0) { h0 = true; break; } }
        for (int i = 0; i < n; i++) { if (b1[i] != 0.0) { h1 = true; break; } }
        for (int i = 0; i < n; i++) {
            const int j = partner[i];
            if (j < 0) {
                const double lam = da[i], x = t * lam;
                const double g = !h1 ? 0.0 : ((x > 46.0) ? 1.0 / lam : fphi(x, t));
                y[i] = (h0 ? exp(-x) : 0.0) * b0[i] + g * b1[i];
                continue;
            }
            if (j < i) continue;
            const double a = da[i], d = da[j], c = dc[i];
            const double u = 0.5 * (a - d), rad = hypot(u, c), mid = 0.5 * (a + d);
            const double lp = mid + rad, lm = mid - rad;
            double cs = 1.0, sn = 0.0;
            if (rad > 0.0) {   // stable Jacobi rotation: cos^2 = (rad+u)/(2 rad), sin^2 = (rad-u)/(2 rad)
                if (u >= 0.0) { cs = sqrt(0.5 * (rad + u) / rad); sn = c / (2.0 * rad * cs); }
                else { sn = sqrt(0.5 * (rad - u) / rad); cs = c / (2.0 * rad * sn); }
            }
            const double xp = t * lp, xm = t * lm;
            const double gp = !h1 ? 0.0 : ((xp > 46.0) ? 1.0 / lp : fphi(xp, t));
            const double gm = !h1 ? 0.0 : ((xm > 46.0) ? 1.0 / lm : fphi(xm, t));
            double up = gp * (cs * b1[i] + sn * b1[j]), um = gm * (-sn * b1[i] + cs * b1[j]);
            if (h0) {
                up += exp(-xp) * (cs * b0[i] + sn * b0[j]);
                um += exp(-xm) * (-sn * b0[i] + cs * b0[j]);
            }
            y[i] = cs * up - sn * um; y[j] = sn * up + cs * um;
        }
    }

    // ---- plan
    void set_interval(double lo_, double hi_) {
        lo = lo_; hi = hi_;
        // widen slightly for numerical safety, but never so much that exp(-t*lo) blows up the coefficients
        const double del = std::min(MARGIN * hi, 0.02 / std::max(t, 1e-300));
        const double he = hi + del;
        const double le = (lo > 0) ? lo - del : -del;
        const double span = he - le;
        alpha = 2.0 / span; beta = -(he + le) / span; A = 2.0 * alpha; B = 2.0 * beta;
        tolc = (atol + rtol * 0.1) / SAFETY;
        const int mp = predict_degree(t, le, he, tolc);
        C.a = t * le; C.b = t * he; C.K = -1;
        ensure_coeffs(mp);
        if (op.E) {   // fold the Chebyshev scaling into the edge operator
            const int n = M.n, ne = E.eptr[n];
            if (E.unit) { E.w0 = A; } else { for (int e = 0; e < ne; e++) E.w[e] *= A; }
            for (int i = 0; i < n; i++) E.v[i] = A * E.v[i] + B;
        }
        if (debug) fprintf(stderr, "[plan] lo=%.6g hi=%.6g (safe hi %.6g) K=%d t=%.4g\n", le, he, hi_safe, C.K, t);
    }
    void prepare_plan() {
        hi_safe = st.norminf; lo_safe = std::max(0.0, st.gersh_lo);
        if (!(hi_safe > 0)) { trivial = true; return; }
        const double tolc = (atol + rtol * 0.1) / SAFETY;
        m_pred = predict_degree(t, 0.0, hi_safe, tolc);
        const double tplan0 = now_s();
        const double work = (double)m_pred * requests;
        if (work >= 6) { build_edges(M, st, E); op.E = &E; }
        double hi = hi_safe, lo = lo_safe;
        if (work >= 100) {
            const int khi = std::min(48, std::max(8, (int)(work / 8)));
            const int klo = (work >= 600) ? 96 : 0;
            LanczosOut L; run_lanczos(op, M.n, st, khi, klo, L);
            if (L.hi_ok && L.hi < hi) hi = L.hi;
            if (L.lo_ok && L.lo > lo) {
                const int m_with = predict_degree(t, L.lo, hi, tolc);
                if (m_with < 0.7 * predict_degree(t, 0.0, hi, tolc)) lo = L.lo;
            }
            if (debug) fprintf(stderr, "[time] plan so far %.4f s\n", now_s() - tplan0);
            if (debug) fprintf(stderr, "[lanczos] steps=%d hi_ok=%d hi=%.6g lo_ok=%d lo=%.6g -> hi=%.6g lo=%.6g m_pred=%d\n",
                               L.steps, (int)L.hi_ok, L.hi, (int)L.lo_ok, L.lo, hi, lo, m_pred);
        }
        set_interval(lo, hi);
    }

    // Coefficients valid (and verified against a second, longer computation) up to degree mneed.
    void ensure_coeffs(int mneed) {
        int K = mneed + coeff_margin(C.a, C.b, mneed) + 40;
        if (K <= C.K) return;
        Coeffs C2;
        for (int it = 0; it < 6; it++) {
            cheb_coeffs(C.a, C.b, K, C);
            const int K2 = K + std::max(64, K / 4);
            cheb_coeffs(C.a, C.b, K2, C2);
            double err = 0;
            const int lim = std::min(mneed, K);
            for (int k = 0; k <= lim; k++) {
                err = std::max(err, std::max(fabs(C.c0[k] - C2.c0[k]), fabs(C.c1[k] - C2.c1[k])));
            }
            if (err <= 1e-2 * tolc || K > 400000) break;
            K = 2 * K + 256;
        }
    }

    // ---- one request
    void solve(const double* b0, const double* b1, double* y) {
        const int n = M.n;
        if (trivial) { for (int i = 0; i < n; i++) y[i] = b0[i] + t * b1[i]; return; }
        if (blockmode) { solve_blocks(b0, b1, y); return; }
        bool h0 = false, h1 = false; double bm0 = 0, bm1 = 0, b20 = 0, b21 = 0;
        for (int i = 0; i < n; i++) {
            const double a0 = fabs(b0[i]), a1 = fabs(b1[i]);
            if (a0 > bm0) bm0 = a0; if (a1 > bm1) bm1 = a1;
            b20 += b0[i] * b0[i]; b21 += b1[i] * b1[i];
        }
        h0 = bm0 > 0; h1 = bm1 > 0;
        if (!h0 && !h1) { memset(y, 0, sizeof(double) * n); return; }
        const int nbuf = (h0 && h1) ? 8 : 4;
        if (!pool || pool_n < n * nbuf) { pool = static_cast<double*>(big_alloc(sizeof(double) * (size_t)n * nbuf)); pool_n = n * nbuf; }
        double* buf = pool;
        Part p0, p1;
        p0.b = b0; p0.Tp = buf; p0.Tc = buf + n; p0.acc = buf + 2 * n; p0.w = buf + 3 * n;
        double* buf1 = (h0 && h1) ? buf + 4 * n : buf;   // a single active part reuses the first block
        p1.b = b1; p1.Tp = buf1; p1.Tc = buf1 + n; p1.acc = buf1 + 2 * n; p1.w = buf1 + 3 * n;
        p0.bmax = bm0; p1.bmax = bm1; p0.b2 = b20; p1.b2 = b21; yb0 = bm0;
        // first matvec of the session also produces the statistics
        if (!stats_ready) {
            const double* bf = h0 ? b0 : b1; double* wf = h0 ? p0.w : p1.w;
            const double tA = now_s();
            csr_mv_stats(M, bf, wf, st);
            stats_ready = true;
            if (debug) fprintf(stderr, "[time] first matvec+stats %.4f s\n", now_s() - tA);
            (h0 ? p0 : p1).have_w = true;
            prepare_plan();
            if (trivial) { for (int i = 0; i < n; i++) y[i] = b0[i] + t * b1[i]; return; }
        }
        // y = b0 + t*phi1(-tL)*(b1 - L b0): one recurrence instead of two. The intermediate
        // vector has norm ~||L||, so the cancellation error is about 4e-14*t*||L||; the form
        // is used only when that is far below atol.
        if (h0 && h1 && !plan_done) {
            plan_done = true;
            combined = (4e-14 * t * st.norminf <= 0.05 * atol);
        }
        if (h0 && h1 && combined) {
            double* vbuf = buf; double* lb0 = buf + 3 * n;
            if (!p0.have_w) {
                op.apply(b0, lb0);
                if (op.edge()) { const double un = 0.5 / alpha; for (int i = 0; i < n; i++) lb0[i] = (lb0[i] - B * b0[i]) * un; }
            } else lb0 = p0.w;
            double vm = 0, v2 = 0;
            for (int i = 0; i < n; i++) { const double vi = b1[i] - lb0[i]; vbuf[i] = vi; const double av = fabs(vi); if (av > vm) vm = av; v2 += vi * vi; }
            p1.b = vbuf; p1.bmax = vm; p1.b2 = v2; p1.have_w = false;
            h0 = false;   // only the phi1 recurrence on v runs; part 0's buffers are reused
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            if (run_cheb(p0, p1, h0, h1)) {
                if (combined && !h0 && bm0 > 0) for (int i = 0; i < n; i++) y[i] = b0[i] + p1.acc[i];
                else if (h0 && h1) for (int i = 0; i < n; i++) y[i] = p0.acc[i] + p1.acc[i];
                else memcpy(y, h0 ? p0.acc : p1.acc, sizeof(double) * n);
                return;
            }
            // monitor tripped: fall back to the certified interval for the rest of the session
            if (debug) fprintf(stderr, "[fallback] monitor tripped, using safe interval\n");
            safe_mode = true;
            if (op.E) build_edges(M, st, E);   // restore the unscaled operator
            set_interval(lo_safe, hi_safe);
            p0.have_w = false; p1.have_w = false;
        }
        fatal("chebyshev iteration did not converge");
    }
    double* pool = nullptr; int pool_n = 0;

    double yb0 = 0;   // ||b0||_inf, added to the norm estimate when the combined form is used
    bool plan_done = false;
    bool run_cheb(Part& p0, Part& p1, bool h0, bool h1) {
        const int n = M.n;
        if (g_force_trip && !safe_mode) return false;   // test hook: exercise the fallback path
        const double tol_atol = atol, tol_rtol = rtol;
        for (int pass = 0; pass < 2; pass++) {
            Part& p = (pass == 0) ? p0 : p1;
            if ((pass == 0 && !h0) || (pass == 1 && !h1)) continue;
            p.c = (pass == 0) ? C.c0.data() : C.c1.data();
            p.tl = (pass == 0) ? C.t0.data() : C.t1.data();
            const double scale = (pass == 0) ? 1.0 : t;
            bool scaled = false;
            if (!p.have_w) { op.apply(p.b, p.w); scaled = op.edge(); }
            p.have_w = false;
            const double unscale = 0.5 / alpha;   // 1/A: the edge operator carries the factor A
            for (int i = 0; i < n; i++) {
                const double lb = scaled ? (p.w[i] - B * p.b[i]) * unscale : p.w[i];
                const double tc = alpha * lb + beta * p.b[i];
                p.Tc[i] = tc; p.Tp[i] = p.b[i];
                p.acc[i] = scale * (p.c[0] * p.b[i] + p.c[1] * tc);
            }
            p.nwin = 0; p.push(p.bmax);
            double mT = 0, mA = 0;
            for (int i = 0; i < n; i++) { const double a = fabs(p.Tc[i]), b = fabs(p.acc[i]); if (!(a <= mT)) mT = a; if (!(b <= mA)) mA = b; }
            p.push(mT); p.mxA = mA;
        }
        int k = 1;
        const double tcheb0 = now_s();
        {   // degree one may already be enough (very small t*||L||)
            const double est1 = (h0 ? p0.winmax() * p0.tl[2] : 0.0) + (h1 ? t * p1.winmax() * p1.tl[2] : 0.0);
            const double yn1 = (h0 ? p0.mxA : 0.0) + (h1 ? p1.mxA : 0.0) + (combined ? yb0 : 0.0);
            if (est1 <= (tol_atol + tol_rtol * yn1) / SAFETY) {
                if (debug) fprintf(stderr, "[cheb] degree 1 est=%.3g ynorm=%.3g\n", est1, yn1);
                return true;
            }
        }
        for (;;) {
            k++;
            if (k + 1 + coeff_margin(C.a, C.b, C.K) > C.K) {
                ensure_coeffs(2 * C.K + 64);
                if (h0) { p0.c = C.c0.data(); p0.tl = C.t0.data(); }
                if (h1) { p1.c = C.c1.data(); p1.tl = C.t1.data(); }
            }
            if (k + 1 > C.K) return false;
            double mT0 = 0, mA0 = 0, mT1 = 0, mA1 = 0;
            const double tstep0 = debug > 2 ? now_s() : 0.0;
            if (h0) {
                if (op.edge()) { step_edge_fused(E, p0.Tc, p0.Tp, p0.w, p0.acc, p0.c[k], mT0, mA0, p0.sT2); double* tmp = p0.Tp; p0.Tp = p0.Tc; p0.Tc = p0.w; p0.w = tmp; }
                else { step_csr(M, p0.Tc, p0.Tp, p0.acc, p0.w, p0.c[k], A, B, mT0, mA0, p0.sT2); std::swap(p0.Tp, p0.Tc); }
                p0.push(mT0); p0.mxA = mA0;
            }
            if (h1) {
                if (op.edge()) { step_edge_fused(E, p1.Tc, p1.Tp, p1.w, p1.acc, t * p1.c[k], mT1, mA1, p1.sT2); double* tmp = p1.Tp; p1.Tp = p1.Tc; p1.Tc = p1.w; p1.w = tmp; }
                else { step_csr(M, p1.Tc, p1.Tp, p1.acc, p1.w, t * p1.c[k], A, B, mT1, mA1, p1.sT2); std::swap(p1.Tp, p1.Tc); }
                p1.push(mT1); p1.mxA = mA1;
            }
            if (debug > 2 && (k < 4 || k % 50 == 0)) fprintf(stderr, "   step k=%d took %.6f s\n", k, now_s() - tstep0);
            const double est = (h0 ? p0.winmax() * p0.tl[k + 1] : 0.0) + (h1 ? t * p1.winmax() * p1.tl[k + 1] : 0.0);
            const double ynorm = (h0 ? p0.mxA : 0.0) + (h1 ? p1.mxA : 0.0) + (combined ? yb0 : 0.0);
            if (!(est <= (tol_atol + tol_rtol * ynorm) / SAFETY)) {
                // ||T_k(X) b||_2 <= ||b||_2 whenever the spectrum lies in the interval
                if (h0 && !(p0.sT2 <= MONITOR * MONITOR * p0.b2)) return false;
                if (h1 && !(p1.sT2 <= MONITOR * MONITOR * p1.b2)) return false;
                if (k + 1 > C.K) return false;
                if (k > 200000) return false;
                continue;
            }
            if (debug) fprintf(stderr, "[cheb] degree %d est=%.3g ynorm=%.3g  (%.4f s)\n", k, est, ynorm, now_s() - tcheb0);
            return true;
        }
    }
};

int main() {
    Solver S;
    S.debug = getenv("FAMEXP_DEBUG") ? atoi(getenv("FAMEXP_DEBUG")) : 0;
    g_force_trip = getenv("FAMEXP_FORCE_TRIP") ? atoi(getenv("FAMEXP_FORCE_TRIP")) : 0;
    write_all("READY\n", 6);
    const double tmain0 = now_s();
    char magic[8]; read_exact(magic, 8);
    if (memcmp(magic, "FAMEXP2\n", 8) != 0) fatal("bad magic");
    uint32_t jlen = 0; read_exact(&jlen, 4);
    if (jlen == 0 || jlen > 4096) fatal("bad header length");
    std::vector<char> js(jlen + 1); read_exact(js.data(), jlen); js[jlen] = 0;
    const int n = (int)json_num(js.data(), "\"n\":");
    const long long nnz = (long long)json_num(js.data(), "\"nnz\":");
    S.requests = (int)json_num(js.data(), "\"requests\":");
    S.t = json_num(js.data(), "\"t\":");
    S.rtol = json_num(js.data(), "\"rtol\":");
    S.atol = json_num(js.data(), "\"atol\":");
    if (n < 1 || n > 120000 || nnz < 0 || nnz > 1000000) fatal("bad dimensions");
    if (12 * nnz + 8 * (long long)n > (1 << 19)) fcntl(0, F_SETPIPE_SZ, 1 << 20);   // fewer round trips on big inputs
    uint64_t* ip = static_cast<uint64_t*>(big_alloc(8 * ((size_t)n + 1)));
    uint32_t* ix = static_cast<uint32_t*>(big_alloc(4 * ((size_t)nnz + 1)));
    double* data = alloc_aligned((size_t)nnz + 8);
    const double tmain1 = now_s();
    read_exact(ip, 8 * ((size_t)n + 1));
    const double tmain2 = now_s();
    if (nnz) { read_exact(ix, 4 * (size_t)nnz); read_exact(data, 8 * (size_t)nnz); }
    if (S.debug) fprintf(stderr, "[time] header %.4f s, indptr %.4f s, rest %.4f s\n", tmain1 - tmain0, tmain2 - tmain1, now_s() - tmain2);
    S.M.n = n; S.M.nnz = nnz; S.M.ip = ip; S.M.ix = ix; S.M.a = data;
    S.op.M = &S.M;
    if (S.t == 0.0 || nnz == 0) S.trivial = true;
    else if (S.detect_blocks()) S.blockmode = true;
    double* b0 = alloc_aligned(n); double* b1 = alloc_aligned(n); double* y = alloc_aligned(n);
    for (int r = 0; r < S.requests; r++) {
        read_exact(b0, 8 * (size_t)n); read_exact(b1, 8 * (size_t)n);
        const double tr0 = now_s();
        S.solve(b0, b1, y);
        const double tr1 = now_s();
        write_all(y, 8 * (size_t)n);
        if (S.debug) fprintf(stderr, "[time] request %d: solve %.4f s, write %.4f s, since ready %.4f s\n", r, tr1 - tr0, now_s() - tr1, now_s() - tmain0);
    }
    if (S.debug) fprintf(stderr, "[time] exiting at %.4f s\n", now_s() - tmain0);
    _exit(0);
}
