#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr double EPS2 = 1e-4;
constexpr int MAX_DEPTH = 30;
double g_radiusFactor = 1.7320508075688772;

int envInt(const char* name, int def) {
    const char* s = std::getenv(name);
    return s ? std::atoi(s) : def;
}
double envDouble(const char* name, double def) {
    const char* s = std::getenv(name);
    return s ? std::atof(s) : def;
}

inline __m256d invSqrt3(__m256d s2) {
    __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(s2)));
    for (int it = 0; it < 2; ++it) {
        __m256d y2 = _mm256_mul_pd(y, y);
        y = _mm256_mul_pd(y, _mm256_fnmadd_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(s2, y2), _mm256_set1_pd(1.5)));
    }
    return _mm256_mul_pd(_mm256_mul_pd(y, y), y);
}

inline __m256d invSqrt3Fast(__m256d s2) {
    __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(s2)));
    return _mm256_mul_pd(_mm256_mul_pd(y, y), y);
}

struct MultiIndex {
    int x, y, z, total;
};

struct Expansion {
    int order;
    int count;
    std::vector<MultiIndex> idx;
    std::vector<int> offset;
    std::vector<double> invfact;
    std::vector<double> sign;
    std::vector<int> minus1;
    std::vector<int> minus2;

    explicit Expansion(int p) : order(p) {
        offset.assign(p + 2, 0);
        int n = 0;
        for (int t = 0; t <= p; ++t) {
            offset[t] = n;
            for (int i = 0; i <= t; ++i)
                for (int j = 0; j <= t - i; ++j) {
                    int k = t - i - j;
                    idx.push_back({i, j, k, t});
                    ++n;
                }
        }
        offset[p + 1] = n;
        count = n;
        invfact.resize(count);
        sign.resize(count);
        minus1.assign(count * 3, -1);
        minus2.assign(count * 3, -1);
        for (int a = 0; a < count; ++a) {
            auto [i, j, k, t] = idx[a];
            double f = 1.0;
            for (int q = 2; q <= i; ++q) f /= q;
            for (int q = 2; q <= j; ++q) f /= q;
            for (int q = 2; q <= k; ++q) f /= q;
            invfact[a] = f;
            sign[a] = (t & 1) ? -1.0 : 1.0;
            if (i > 0) minus1[a * 3 + 0] = find(i - 1, j, k);
            if (j > 0) minus1[a * 3 + 1] = find(i, j - 1, k);
            if (k > 0) minus1[a * 3 + 2] = find(i, j, k - 1);
            if (i > 1) minus2[a * 3 + 0] = find(i - 2, j, k);
            if (j > 1) minus2[a * 3 + 1] = find(i, j - 2, k);
            if (k > 1) minus2[a * 3 + 2] = find(i, j, k - 2);
        }
    }
    int find(int i, int j, int k) const {
        int t = i + j + k;
        int base = offset[t];
        int pos = 0;
        for (int a = 0; a < i; ++a) pos += t - a + 1;
        pos += j;
        return base + pos;
    }
};

struct Node {
    double cx, cy, cz, half;
    double mass = 0.0;
    double rmax = 0.0;
    int start = 0, count = 0;
    int level = 0;
    int parent = -1;
    int leaf = -1;
    std::array<int, 8> child;
    Node() { child.fill(-1); }
    bool isLeaf() const { return leaf >= 0; }
    double radius() const { return rmax > 0.0 ? rmax : half * g_radiusFactor; }
};

struct Key {
    uint64_t lo, hi;
    bool operator<(const Key& o) const {
        return hi != o.hi ? hi < o.hi : lo < o.lo;
    }
};

Key mortonKey(double x, double y, double z, double cx, double cy, double cz, double inv) {
    auto q = [](double v) -> uint32_t {
        double t = v * 1073741824.0;
        if (t < 0) return 0;
        if (t >= 1073741823.0) return 1073741823u;
        return static_cast<uint32_t>(t);
    };
    uint32_t ix = q((x - cx) * inv + 0.5);
    uint32_t iy = q((y - cy) * inv + 0.5);
    uint32_t iz = q((z - cz) * inv + 0.5);
    Key key{0, 0};
    for (int b = 0; b < 30; ++b) {
        uint64_t bit = 1ull << b;
        uint64_t bx = (ix >> b) & 1;
        uint64_t by = (iy >> b) & 1;
        uint64_t bz = (iz >> b) & 1;
        uint64_t v = bx | (by << 1) | (bz << 2);
        int shift = 3 * b;
        if (shift < 64) {
            key.lo |= v << shift;
            if (shift > 61) key.hi |= v >> (64 - shift);
        } else {
            key.hi |= v << (shift - 64);
        }
    }
    return key;
}

class Solver {
public:
    int P = 8;
    int leafMax = 32;
    double theta = 0.5;
    double tol = 1e-5;
    bool trace = false;
    double cpuLimit = 0.0;
    int n = 0;
    std::vector<double> px, py, pz, pm;
    std::vector<int> orig;
    std::vector<double> ax, ay, az;
    std::vector<Node> nodes;
    std::vector<int> leaves;
    std::vector<double> M, L;
    Expansion src{P}, loc{P}, der{2 * P};
    std::vector<int> add;
    std::vector<double> derScratch;
    std::vector<double> Wscratch;
    std::vector<float> Wfscratch;
    std::unordered_map<uint64_t, std::vector<double>> kcache;
    int cacheLimit = 20000;
    std::vector<int> dAxis, dM1, dM2;
    std::vector<double> dC2;
    std::vector<double> shiftCoeff;
    std::vector<int> shiftLow, shiftHigh;
    std::vector<int> shiftDiff;
    std::array<int, 8> shiftStart{};
    std::array<int, 8> shiftEnd{};
    double rootCx, rootCy, rootCz, rootHalf;
    bool flat = false;
    bool autoTuned = false;
    double mass0 = 0.0;
    double tBuild = 0, tUp = 0, tInteract = 0, tDown = 0, tEval = 0;
    double tDeriv = 0, tMat = 0, tP2P = 0;
    long long m2lCount = 0, p2pCount = 0;

    void configure() {
        const char* lim = std::getenv("GALAXY_CPU_LIMIT_S");
        if (lim) cpuLimit = std::atof(lim);
        bool autoTune = std::getenv("GALAXY_ORDER") == nullptr && cpuLimit > 0.0;
        P = envInt("GALAXY_ORDER", P);
        leafMax = envInt("GALAXY_LEAF", leafMax);
        theta = envDouble("GALAXY_THETA", theta);
        tol = envDouble("GALAXY_TOL", tol);
        if (autoTune) {
            autoTuned = true;
            leafMax = 128;
            double scale = std::max(1.0, n / 65536.0);
            double memFactor = n >= 1048576 ? 1.25 : (n >= 262144 ? 1.15 : 1.0);
            double B = cpuLimit / (scale * memFactor);
            theta = 0.65;
            tol = 1e-3;
            if (B < 0.8) {
                P = 4; theta = 0.8;
            } else if (B < (n >= 1048576 ? 1.05 : 1.1)) {
                P = 6; theta = 0.8;
            } else {
                if (n >= 1048576) {
                    if (flat && B < 2.0) { P = 6; theta = 0.6; }
                    else if (B < 1.05) { P = 6; theta = 0.65; }
                    else if (B < 2.0) { P = 8; theta = (n >= 4194304 && B >= 1.2) ? 0.6 : 0.65; }
                    else { P = 12; theta = 0.6; }
                } else {
                    if (B < 2.0) { P = 6; theta = 0.65; }
                    else if (B < 2.5) { P = 8; theta = 0.65; }
                    else if (B < 3.0) { P = 10; theta = 0.65; }
                    else { P = 12; theta = 0.65; }
                }
            }
            if (flat && B >= 2.0) {
                theta = 0.5;
                tol = 1e-4;
                P = B >= 3.2 ? 10 : 8;
            } else if (flat && B >= 1.0) {
                theta = 0.6;
                tol = 1e-3;
            } else if (!flat && n < 1048576 && B >= 1.5) {
                theta = 0.55;
                tol = 1e-3;
            }
        }
        g_radiusFactor = envDouble("GALAXY_RFACTOR", g_radiusFactor);
        trace = std::getenv("GALAXY_TRACE") != nullptr;
        src = Expansion(P);
        loc = Expansion(P);
        der = Expansion(2 * P);
        add.resize(loc.count * src.count);
        for (int a = 0; a < loc.count; ++a)
            for (int b = 0; b < src.count; ++b)
                add[a * src.count + b] = der.find(loc.idx[a].x + src.idx[b].x,
                                                 loc.idx[a].y + src.idx[b].y,
                                                 loc.idx[a].z + src.idx[b].z);
        derScratch.assign((2 * P + 1) * der.count, 0.0);
        Wscratch.assign(src.count * src.count, 0.0);
        Wfscratch.assign(src.count * src.count, 0.0f);
        cacheLimit = n >= 1048576 ? 50000 : 20000;
        kcache.reserve(cacheLimit);
        dAxis.resize(der.count); dM1.resize(der.count); dM2.resize(der.count); dC2.resize(der.count);
        for (int a = 1; a < der.count; ++a) {
            const MultiIndex& mi = der.idx[a];
            int axis = mi.x > 0 ? 0 : (mi.y > 0 ? 1 : 2);
            int ni = axis == 0 ? mi.x : (axis == 1 ? mi.y : mi.z);
            dAxis[a] = axis;
            dM1[a] = der.minus1[a * 3 + axis];
            dM2[a] = ni > 1 ? der.minus2[a * 3 + axis] : 0;
            dC2[a] = ni > 1 ? ni - 1 : 0.0;
        }
        buildShiftTables();
    }

    void buildShiftTables() {
        shiftLow.clear(); shiftHigh.clear(); shiftCoeff.clear(); shiftDiff.clear();
        for (int oct = 0; oct < 8; ++oct) {
            shiftStart[oct] = static_cast<int>(shiftLow.size());
            double sx = (oct & 1) ? 0.5 : -0.5;
            double sy = (oct & 2) ? 0.5 : -0.5;
            double sz = (oct & 4) ? 0.5 : -0.5;
        for (int hi = 0; hi < loc.count; ++hi) {
            auto [i, j, k, t] = loc.idx[hi];
                for (int a = 0; a <= i; ++a)
                    for (int b = 0; b <= j; ++b)
                        for (int c = 0; c <= k; ++c) {
                            int lo = src.find(a, b, c);
                            int di = i - a, dj = j - b, dk = k - c;
                            double coeff = std::pow(sx, di) * std::pow(sy, dj) * std::pow(sz, dk);
                            coeff *= der.invfact[der.find(di, dj, dk)];
                            shiftLow.push_back(lo);
                            shiftHigh.push_back(hi);
                            shiftCoeff.push_back(coeff);
                            shiftDiff.push_back(t - (a + b + c));
                        }
            }
            shiftEnd[oct] = static_cast<int>(shiftLow.size());
        }
    }

    bool readInput(const char* path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamsize bytes = f.tellg();
        f.seekg(0);
        if (bytes % 32 != 0) return false;
        n = static_cast<int>(bytes / 32);
        std::vector<double> raw(n * 4);
        f.read(reinterpret_cast<char*>(raw.data()), bytes);
        px.resize(n); py.resize(n); pz.resize(n); pm.resize(n); orig.resize(n);
        double minx = 1e300, miny = 1e300, minz = 1e300;
        double maxx = -1e300, maxy = -1e300, maxz = -1e300;
        double sx = 0, sy = 0, sz = 0;
        double sxx = 0, syy = 0, szz = 0, sxy = 0, sxz = 0, syz = 0;
        for (int i = 0; i < n; ++i) {
            pm[i] = raw[4 * i];
            px[i] = raw[4 * i + 1];
            py[i] = raw[4 * i + 2];
            pz[i] = raw[4 * i + 3];
            orig[i] = i;
            minx = std::min(minx, px[i]); maxx = std::max(maxx, px[i]);
            miny = std::min(miny, py[i]); maxy = std::max(maxy, py[i]);
            minz = std::min(minz, pz[i]); maxz = std::max(maxz, pz[i]);
            double x = px[i], y = py[i], z = pz[i];
            sx += x; sy += y; sz += z;
            sxx += x * x; syy += y * y; szz += z * z;
            sxy += x * y; sxz += x * z; syz += y * z;
        }
        rootCx = 0.5 * (minx + maxx);
        rootCy = 0.5 * (miny + maxy);
        rootCz = 0.5 * (minz + maxz);
        rootHalf = 0.5 * std::max({maxx - minx, maxy - miny, maxz - minz}) * (1.0 + 1e-12);
        mass0 = n > 0 ? pm[0] : 0.0;
        if (rootHalf <= 0) rootHalf = 1.0;
        double invn = 1.0 / std::max(1, n);
        double mx = sx * invn, my = sy * invn, mz = sz * invn;
        double cov[3][3] = {
            {sxx * invn - mx * mx, sxy * invn - mx * my, sxz * invn - mx * mz},
            {sxy * invn - mx * my, syy * invn - my * my, syz * invn - my * mz},
            {sxz * invn - mx * mz, syz * invn - my * mz, szz * invn - mz * mz}};
        double w[3] = {cov[0][0], cov[1][1], cov[2][2]};
        for (int iter = 0; iter < 20; ++iter) {
            int p = 0, q = 1;
            double off = std::abs(cov[0][1]);
            if (std::abs(cov[0][2]) > off) { off = std::abs(cov[0][2]); p = 0; q = 2; }
            if (std::abs(cov[1][2]) > off) { off = std::abs(cov[1][2]); p = 1; q = 2; }
            if (off < 1e-12) break;
            double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            for (int k = 0; k < 3; ++k) {
                double akp = cov[k][p], akq = cov[k][q];
                cov[k][p] = c * akp - s * akq;
                cov[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; ++k) {
                double apk = cov[p][k], aqk = cov[q][k];
                cov[p][k] = c * apk - s * aqk;
                cov[q][k] = s * apk + c * aqk;
            }
            w[0] = cov[0][0]; w[1] = cov[1][1]; w[2] = cov[2][2];
        }
        std::sort(w, w + 3);
        flat = w[0] < 0.05 * std::max(1e-300, w[1]);
        return true;
    }

    void buildTree() {
        std::vector<Key> keys(n);
        double inv = 1.0 / (2.0 * rootHalf);
        for (int i = 0; i < n; ++i)
            keys[i] = mortonKey(px[i], py[i], pz[i], rootCx, rootCy, rootCz, inv);
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
        std::vector<double> tx(n), ty(n), tz(n), tm(n);
        std::vector<int> to(n);
        for (int i = 0; i < n; ++i) {
            int j = order[i];
            tx[i] = px[j]; ty[i] = py[j]; tz[i] = pz[j]; tm[i] = pm[j]; to[i] = orig[j];
        }
        px.swap(tx); py.swap(ty); pz.swap(tz); pm.swap(tm); orig.swap(to);
        nodes.reserve(n / std::max(1, leafMax) * 2 + 100);
        nodes.emplace_back();
        nodes[0].cx = rootCx; nodes[0].cy = rootCy; nodes[0].cz = rootCz;
        nodes[0].half = rootHalf; nodes[0].start = 0; nodes[0].count = n;
        buildNode(0);
        M.assign(nodes.size() * src.count, 0.0);
        L.assign(nodes.size() * loc.count, 0.0);
    }

    void buildNode(int ni) {
        int start = nodes[ni].start, count = nodes[ni].count;
        int level = nodes[ni].level;
        if (count <= leafMax || level >= MAX_DEPTH) {
            nodes[ni].leaf = static_cast<int>(leaves.size());
            leaves.push_back(ni);
            return;
        }
        double cx = nodes[ni].cx, cy = nodes[ni].cy, cz = nodes[ni].cz;
        double half = nodes[ni].half;
        int childStart[8];
        int childCount[8] = {};
        for (int i = 0; i < 8; ++i) childStart[i] = -1;
        for (int i = start; i < start + count; ++i) {
            int oct = (px[i] >= cx ? 1 : 0) | (py[i] >= cy ? 2 : 0) | (pz[i] >= cz ? 4 : 0);
            if (childStart[oct] < 0) childStart[oct] = i;
            ++childCount[oct];
        }
        double h = half * 0.5;
        for (int oct = 0; oct < 8; ++oct) {
            if (childCount[oct] == 0) continue;
            int ci = static_cast<int>(nodes.size());
            nodes[ni].child[oct] = ci;
            nodes.emplace_back();
            Node& ch = nodes[ci];
            ch.cx = cx + ((oct & 1) ? h : -h);
            ch.cy = cy + ((oct & 2) ? h : -h);
            ch.cz = cz + ((oct & 4) ? h : -h);
            ch.half = h;
            ch.start = childStart[oct];
            ch.count = childCount[oct];
            ch.level = level + 1;
            ch.parent = ni;
            buildNode(ci);
        }
    }

    void upward() {
        for (int ni = static_cast<int>(nodes.size()) - 1; ni >= 0; --ni) {
            Node& nd = nodes[ni];
            double* m = M.data() + ni * src.count;
            if (nd.isLeaf()) {
                double rr = 0.0;
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    double dx = px[i] - nd.cx, dy = py[i] - nd.cy, dz = pz[i] - nd.cz;
                    rr = std::max(rr, dx * dx + dy * dy + dz * dz);
                    double mass = pm[i];
                    nd.mass += mass;
                    double xp[32], yp[32], zp[32];
                    xp[0] = yp[0] = zp[0] = 1.0;
                    for (int q = 1; q <= P; ++q) {
                        xp[q] = xp[q - 1] * dx / q;
                        yp[q] = yp[q - 1] * dy / q;
                        zp[q] = zp[q - 1] * dz / q;
                    }
                    for (int a = 0; a < src.count; ++a) {
                        auto [i, j, k, t] = src.idx[a];
                        m[a] += mass * xp[i] * yp[j] * zp[k];
                    }
                }
                nd.rmax = std::sqrt(rr);
            } else {
                double hp[64];
                hp[0] = 1.0;
                for (int q = 1; q <= P + 1; ++q) hp[q] = hp[q - 1] * nd.half;
                for (int oct = 0; oct < 8; ++oct) {
                    int ci = nd.child[oct];
                    if (ci < 0) continue;
                    nd.mass += nodes[ci].mass;
                    double dx = nodes[ci].cx - nd.cx, dy = nodes[ci].cy - nd.cy, dz = nodes[ci].cz - nd.cz;
                    nd.rmax = std::max(nd.rmax, nodes[ci].rmax + std::sqrt(dx * dx + dy * dy + dz * dz));
                    const double* mc = M.data() + ci * src.count;
                    for (int e = shiftStart[oct]; e < shiftEnd[oct]; ++e) {
                        int hi = shiftHigh[e];
                        if (hi < src.count) m[hi] += mc[shiftLow[e]] * shiftCoeff[e] * hp[shiftDiff[e]];
                    }
                }
            }
        }
    }

    bool wellSeparated(int a, int b) const {
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        double dx = A.cx - B.cx, dy = A.cy - B.cy, dz = A.cz - B.cz;
        double d2 = dx * dx + dy * dy + dz * dz;
        double r = A.radius() + B.radius();
        return d2 * theta * theta > r * r;
    }

    void kernelDerivatives(double x, double y, double z, double* K, int N, double eps2) {
        double s = x * x + y * y + z * z + eps2;
        double inv = 1.0 / s;
        int C = der.count;
        double* F = derScratch.data();
        double f = std::sqrt(inv);
        for (int k = 0; k <= N; ++k) {
            F[k * C] = f;
            f *= inv;
        }
        for (int t = 1; t <= N; ++t) {
            int beg = der.offset[t], end = der.offset[t + 1];
            for (int k = 0; k + t <= N; ++k) {
                double factor = -(2.0 * k + 1.0);
                const double* F1 = F + (k + 1) * C;
                double* F0 = F + k * C;
                double coord[3] = {x, y, z};
                for (int a = beg; a < end; ++a) {
                    double v = coord[dAxis[a]] * F1[dM1[a]] + dC2[a] * F1[dM2[a]];
                    F0[a] = factor * v;
                }
            }
        }
        std::memcpy(K, F, der.offset[N + 1] * sizeof(double));
    }

    int pairOrder(int a, int b) const {
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        double dx = A.cx - B.cx, dy = A.cy - B.cy, dz = A.cz - B.cz;
        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        double q = std::max(A.radius(), B.radius()) / d;
        double v = q * q;
        int p = 1;
        while (p < P && v >= tol) {
            v *= q;
            ++p;
        }
        return p;
    }

    void m2l(int a, int b, int p) {
        ++m2lCount;
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        if (trace)
            std::fprintf(stderr, "m2l %d %d half %.6g %.6g d %.6g counts %d %d\n",
                         a, b, A.half, B.half,
                         std::hypot(A.cx - B.cx, A.cy - B.cy, A.cz - B.cz), A.count, B.count);
        alignas(32) double K[4096];
#ifdef PROFILE
        clock_t c0 = std::clock();
#endif
        double h = std::min(A.half, B.half);
        long long ux = std::llround((A.cx - B.cx) / h);
        long long uy = std::llround((A.cy - B.cy) / h);
        long long uz = std::llround((A.cz - B.cz) / h);
        bool usedCache = false;
        if (std::abs(ux) <= 12 && std::abs(uy) <= 12 && std::abs(uz) <= 12) {
            uint64_t key = static_cast<uint64_t>(ux + 16) |
                           (static_cast<uint64_t>(uy + 16) << 5) |
                           (static_cast<uint64_t>(uz + 16) << 10) |
                           (static_cast<uint64_t>(std::max(A.level, B.level)) << 15) |
                           (static_cast<uint64_t>(p) << 20);
            auto it = kcache.find(key);
            const double* ku = nullptr;
            std::vector<double> tmp;
            if (it != kcache.end()) {
                ku = it->second.data();
            } else {
                tmp.resize(der.offset[2 * p + 1]);
                double eu = 0.01 / h;
                kernelDerivatives(static_cast<double>(ux), static_cast<double>(uy), static_cast<double>(uz), tmp.data(), 2 * p, eu * eu);
                ku = tmp.data();
            }
            double hinv = 1.0 / h;
            double scale[64];
            scale[0] = 1.0;
            for (int t = 1; t <= 2 * P + 1; ++t) scale[t] = scale[t - 1] * hinv;
            int kc = der.offset[2 * p + 1];
            for (int a = 0; a < kc; ++a) K[a] = ku[a] * scale[der.idx[a].total + 1];
            if (it == kcache.end() && kcache.size() < static_cast<size_t>(cacheLimit)) kcache.emplace(key, std::move(tmp));
            usedCache = true;
        }
        if (!usedCache)
            kernelDerivatives(A.cx - B.cx, A.cy - B.cy, A.cz - B.cz, K, 2 * p, EPS2);
#ifdef PROFILE
        clock_t c1 = std::clock();
#endif
        int C = src.offset[p + 1];
        const double* MA = M.data() + a * src.count;
        const double* MB = M.data() + b * src.count;
        double* LA = L.data() + a * loc.count;
        double* LB = L.data() + b * loc.count;
        alignas(32) double MBsign[1024];
        for (int q = 0; q < C; ++q) MBsign[q] = src.sign[q] * MB[q];
        alignas(32) double tmp[1024] = {};
        double* W = Wscratch.data();
        bool useW = C >= 120;
        if (useW) {
            for (int i = 0; i < C; ++i) {
                const int* ad = add.data() + i * src.count;
                double* row = W + i * C;
                int j = 0;
                for (; j + 4 <= C; j += 4) {
                    __m128i idx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ad + j));
                    _mm256_storeu_pd(row + j, _mm256_i32gather_pd(K, idx, 8));
                }
                for (; j < C; ++j) row[j] = K[ad[j]];
            }
            for (int i = 0; i < C; ++i) {
                __m256d ma = _mm256_set1_pd(MA[i]);
                __m256d la = _mm256_setzero_pd();
                const double* row = W + i * C;
                int j = 0;
                for (; j + 4 <= C; j += 4) {
                    __m256d k = _mm256_loadu_pd(row + j);
                    __m256d mb = _mm256_loadu_pd(MBsign + j);
                    la = _mm256_fmadd_pd(mb, k, la);
                    __m256d t = _mm256_loadu_pd(tmp + j);
                    t = _mm256_fmadd_pd(ma, k, t);
                    _mm256_storeu_pd(tmp + j, t);
                }
                alignas(32) double las[4];
                _mm256_store_pd(las, la);
                double sum = las[0] + las[1] + las[2] + las[3];
                for (; j < C; ++j) {
                    double k = row[j];
                    sum += MBsign[j] * k;
                    tmp[j] += MA[i] * k;
                }
                LA[i] += sum;
            }
        } else {
            alignas(32) float Kf[4096], MBf[1024], MAf[1024], tmpf[1024] = {};
            int kc = der.offset[2 * p + 1];
            for (int a = 0; a < kc; ++a) Kf[a] = static_cast<float>(K[a]);
            for (int q = 0; q < C; ++q) { MBf[q] = static_cast<float>(MBsign[q]); MAf[q] = static_cast<float>(MA[q]); }
            for (int i = 0; i < C; ++i) {
                __m256 ma = _mm256_set1_ps(MAf[i]);
                __m256 la = _mm256_setzero_ps();
                const int* ad = add.data() + i * src.count;
                int j = 0;
                for (; j + 8 <= C; j += 8) {
                    __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ad + j));
                    __m256 k = _mm256_i32gather_ps(Kf, idx, 4);
                    __m256 mb = _mm256_loadu_ps(MBf + j);
                    la = _mm256_fmadd_ps(mb, k, la);
                    __m256 t = _mm256_loadu_ps(tmpf + j);
                    t = _mm256_fmadd_ps(ma, k, t);
                    _mm256_storeu_ps(tmpf + j, t);
                }
                alignas(32) float las[8];
                _mm256_store_ps(las, la);
                double sum = 0;
                for (int q = 0; q < 8; ++q) sum += las[q];
                for (; j < C; ++j) {
                    float k = Kf[ad[j]];
                    sum += MBf[j] * k;
                    tmpf[j] += MAf[i] * k;
                }
                LA[i] += sum;
            }
            for (int j = 0; j < C; ++j)
                LB[j] += src.sign[j] * tmpf[j];
        }
        for (int j = 0; j < C; ++j)
            LB[j] += src.sign[j] * tmp[j];
#ifdef PROFILE
        clock_t c2 = std::clock();
        tDeriv += double(c1 - c0) / CLOCKS_PER_SEC;
        tMat += double(c2 - c1) / CLOCKS_PER_SEC;
#endif
    }

    void p2pSelf(int ni) {
#ifdef PROFILE
        clock_t c0 = std::clock();
#endif
        const Node& nd = nodes[ni];
        int s = nd.start, e = s + nd.count;
        for (int i = s; i < e; ++i) {
            double xi = px[i], yi = py[i], zi = pz[i], mi = pm[i];
            __m256d axv = _mm256_setzero_pd(), ayv = _mm256_setzero_pd(), azv = _mm256_setzero_pd();
            int j = i + 1;
            for (; j + 4 <= e; j += 4) {
                __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(px.data() + j), _mm256_set1_pd(xi));
                __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(py.data() + j), _mm256_set1_pd(yi));
                __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(pz.data() + j), _mm256_set1_pd(zi));
                __m256d s2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_fmadd_pd(dz, dz, _mm256_set1_pd(EPS2))));
                __m256d inv3 = invSqrt3(s2);
                __m256d mj = _mm256_set1_pd(mass0);
                __m256d fx = _mm256_mul_pd(dx, inv3), fy = _mm256_mul_pd(dy, inv3), fz = _mm256_mul_pd(dz, inv3);
                axv = _mm256_fmadd_pd(mj, fx, axv); ayv = _mm256_fmadd_pd(mj, fy, ayv); azv = _mm256_fmadd_pd(mj, fz, azv);
                __m256d miv = _mm256_set1_pd(mass0);
                _mm256_storeu_pd(ax.data() + j, _mm256_fnmadd_pd(miv, fx, _mm256_loadu_pd(ax.data() + j)));
                _mm256_storeu_pd(ay.data() + j, _mm256_fnmadd_pd(miv, fy, _mm256_loadu_pd(ay.data() + j)));
                _mm256_storeu_pd(az.data() + j, _mm256_fnmadd_pd(miv, fz, _mm256_loadu_pd(az.data() + j)));
            }
            alignas(32) double tmp[4];
            _mm256_store_pd(tmp, axv); ax[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            _mm256_store_pd(tmp, ayv); ay[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            _mm256_store_pd(tmp, azv); az[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            for (; j < e; ++j) {
                double dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
                double s2 = dx * dx + dy * dy + dz * dz + EPS2;
                double inv = 1.0 / std::sqrt(s2);
                double inv3 = inv * inv * inv;
                double fx = dx * inv3, fy = dy * inv3, fz = dz * inv3;
                ax[i] += pm[j] * fx; ay[i] += pm[j] * fy; az[i] += pm[j] * fz;
                ax[j] -= mi * fx; ay[j] -= mi * fy; az[j] -= mi * fz;
            }
        }
#ifdef PROFILE
        tP2P += double(std::clock() - c0) / CLOCKS_PER_SEC;
#endif
    }

    void p2pSrcVec(int a, int b) {
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        for (int i = A.start; i < A.start + A.count; ++i) {
            double xi = px[i], yi = py[i], zi = pz[i], mi = pm[i];
            __m256d axv = _mm256_setzero_pd(), ayv = _mm256_setzero_pd(), azv = _mm256_setzero_pd();
            int j = B.start;
            for (; j + 4 <= B.start + B.count; j += 4) {
                __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(px.data() + j), _mm256_set1_pd(xi));
                __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(py.data() + j), _mm256_set1_pd(yi));
                __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(pz.data() + j), _mm256_set1_pd(zi));
                __m256d s2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_fmadd_pd(dz, dz, _mm256_set1_pd(EPS2))));
                __m256d inv3 = invSqrt3Fast(s2);
                __m256d mj = _mm256_set1_pd(mass0);
                __m256d fx = _mm256_mul_pd(dx, inv3), fy = _mm256_mul_pd(dy, inv3), fz = _mm256_mul_pd(dz, inv3);
                axv = _mm256_fmadd_pd(mj, fx, axv); ayv = _mm256_fmadd_pd(mj, fy, ayv); azv = _mm256_fmadd_pd(mj, fz, azv);
                __m256d miv = _mm256_set1_pd(mass0);
                _mm256_storeu_pd(ax.data() + j, _mm256_fnmadd_pd(miv, fx, _mm256_loadu_pd(ax.data() + j)));
                _mm256_storeu_pd(ay.data() + j, _mm256_fnmadd_pd(miv, fy, _mm256_loadu_pd(ay.data() + j)));
                _mm256_storeu_pd(az.data() + j, _mm256_fnmadd_pd(miv, fz, _mm256_loadu_pd(az.data() + j)));
            }
            alignas(32) double tmp[4];
            _mm256_store_pd(tmp, axv); ax[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            _mm256_store_pd(tmp, ayv); ay[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            _mm256_store_pd(tmp, azv); az[i] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
            for (; j < B.start + B.count; ++j) {
                double dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
                double s2 = dx * dx + dy * dy + dz * dz + EPS2;
                double inv = 1.0 / std::sqrt(s2);
                double inv3 = inv * inv * inv;
                double fx = dx * inv3, fy = dy * inv3, fz = dz * inv3;
                ax[i] += pm[j] * fx; ay[i] += pm[j] * fy; az[i] += pm[j] * fz;
                ax[j] -= mi * fx; ay[j] -= mi * fy; az[j] -= mi * fz;
            }
        }
    }

    void p2pBlocked(int a, int b) {
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        int ae = A.start + A.count;
        int be = B.start + B.count;
        for (int i = A.start; i + 4 <= ae; i += 4) {
            __m256d xA = _mm256_loadu_pd(px.data() + i);
            __m256d yA = _mm256_loadu_pd(py.data() + i);
            __m256d zA = _mm256_loadu_pd(pz.data() + i);
            __m256d axv = _mm256_setzero_pd(), ayv = _mm256_setzero_pd(), azv = _mm256_setzero_pd();
            for (int j = B.start; j < be; ++j) {
                __m256d dx = _mm256_sub_pd(_mm256_set1_pd(px[j]), xA);
                __m256d dy = _mm256_sub_pd(_mm256_set1_pd(py[j]), yA);
                __m256d dz = _mm256_sub_pd(_mm256_set1_pd(pz[j]), zA);
                __m256d s2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_fmadd_pd(dz, dz, _mm256_set1_pd(EPS2))));
                __m256d inv3 = invSqrt3Fast(s2);
                __m256d mj = _mm256_set1_pd(mass0);
                __m256d fx = _mm256_mul_pd(dx, inv3), fy = _mm256_mul_pd(dy, inv3), fz = _mm256_mul_pd(dz, inv3);
                axv = _mm256_fmadd_pd(mj, fx, axv); ayv = _mm256_fmadd_pd(mj, fy, ayv); azv = _mm256_fmadd_pd(mj, fz, azv);
                alignas(32) double tx[4], ty[4], tz[4];
                _mm256_store_pd(tx, _mm256_mul_pd(_mm256_set1_pd(mass0), fx));
                _mm256_store_pd(ty, _mm256_mul_pd(_mm256_set1_pd(mass0), fy));
                _mm256_store_pd(tz, _mm256_mul_pd(_mm256_set1_pd(mass0), fz));
                ax[j] -= tx[0] + tx[1] + tx[2] + tx[3];
                ay[j] -= ty[0] + ty[1] + ty[2] + ty[3];
                az[j] -= tz[0] + tz[1] + tz[2] + tz[3];
            }
            _mm256_storeu_pd(ax.data() + i, _mm256_add_pd(axv, _mm256_loadu_pd(ax.data() + i)));
            _mm256_storeu_pd(ay.data() + i, _mm256_add_pd(ayv, _mm256_loadu_pd(ay.data() + i)));
            _mm256_storeu_pd(az.data() + i, _mm256_add_pd(azv, _mm256_loadu_pd(az.data() + i)));
        }
        for (int i = ae - (A.count % 4); i < ae; ++i) {
            double xi = px[i], yi = py[i], zi = pz[i], mi = pm[i];
            for (int j = B.start; j < be; ++j) {
                double dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
                double s2 = dx * dx + dy * dy + dz * dz + EPS2;
                double inv = 1.0 / std::sqrt(s2);
                double inv3 = inv * inv * inv;
                double fx = dx * inv3, fy = dy * inv3, fz = dz * inv3;
                ax[i] += pm[j] * fx; ay[i] += pm[j] * fy; az[i] += pm[j] * fz;
                ax[j] -= mi * fx; ay[j] -= mi * fy; az[j] -= mi * fz;
            }
        }
    }

    void interact(int a, int b) {
        if (wellSeparated(a, b)) {
            m2l(a, b, pairOrder(a, b));
            return;
        }
        const Node& A = nodes[a];
        const Node& B = nodes[b];
        if (a == b) {
            if (A.isLeaf()) {
                p2pSelf(a);
            } else {
                for (int i = 0; i < 8; ++i) {
                    int ci = A.child[i];
                    if (ci < 0) continue;
                    for (int j = i; j < 8; ++j) {
                        int cj = A.child[j];
                        if (cj >= 0) interact(ci, cj);
                    }
                }
            }
            return;
        }
        if (A.isLeaf() && B.isLeaf()) {
            p2p(a, b);
            return;
        }
        if (A.isLeaf()) {
            for (int c : B.child) if (c >= 0) interact(a, c);
            return;
        }
        if (B.isLeaf()) {
            for (int c : A.child) if (c >= 0) interact(c, b);
            return;
        }
        if (A.half > B.half) {
            for (int c : A.child) if (c >= 0) interact(c, b);
        } else if (B.half > A.half) {
            for (int c : B.child) if (c >= 0) interact(a, c);
        } else {
            for (int i = 0; i < 8; ++i) {
                int ci = A.child[i];
                if (ci < 0) continue;
                for (int j = 0; j < 8; ++j) {
                    int cj = B.child[j];
                    if (cj >= 0) interact(ci, cj);
                }
            }
        }
    }

    void p2p(int a, int b) {
#ifdef PROFILE
        clock_t c0 = std::clock();
#endif
        ++p2pCount;
        if (nodes[a].count >= 32 && nodes[b].count >= 32)
            p2pSrcVec(a, b);
        else
            p2pBlocked(a, b);
#ifdef PROFILE
        tP2P += double(std::clock() - c0) / CLOCKS_PER_SEC;
#endif
    }

    void downward() {
        for (int ni = 0; ni < static_cast<int>(nodes.size()); ++ni) {
            const Node& nd = nodes[ni];
            if (nd.isLeaf()) continue;
            const double* lp = L.data() + ni * loc.count;
            double hp[64];
            hp[0] = 1.0;
            for (int q = 1; q <= P + 1; ++q) hp[q] = hp[q - 1] * nd.half;
            for (int oct = 0; oct < 8; ++oct) {
                int ci = nd.child[oct];
                if (ci < 0) continue;
                double* lc = L.data() + ci * loc.count;
                for (int e = shiftStart[oct]; e < shiftEnd[oct]; ++e) {
                    int hi = shiftHigh[e], lo = shiftLow[e];
                    if (hi < loc.count) lc[lo] += lp[hi] * shiftCoeff[e] * hp[shiftDiff[e]];
                }
            }
        }
    }

    void evaluate() {
        for (int ni : leaves) {
            const Node& nd = nodes[ni];
            const double* ll = L.data() + ni * loc.count;
            int s = nd.start, e = s + nd.count;
            for (int i = s; i < e; i += 4) {
                int cnt = std::min(4, e - i);
                __m256d X[32], Y[32], Z[32];
                __m256d x = _mm256_setzero_pd(), y = _mm256_setzero_pd(), z = _mm256_setzero_pd();
                if (cnt > 0) { x = _mm256_set1_pd(px[i] - nd.cx); y = _mm256_set1_pd(py[i] - nd.cy); z = _mm256_set1_pd(pz[i] - nd.cz); }
                // Scalar fallback for tail; vector lanes unused are zero.
                double xs[4] = {}, ys[4] = {}, zs[4] = {};
                for (int q = 0; q < cnt; ++q) {
                    xs[q] = px[i + q] - nd.cx;
                    ys[q] = py[i + q] - nd.cy;
                    zs[q] = pz[i + q] - nd.cz;
                }
                x = _mm256_loadu_pd(xs); y = _mm256_loadu_pd(ys); z = _mm256_loadu_pd(zs);
                X[0] = Y[0] = Z[0] = _mm256_set1_pd(1.0);
                for (int q = 1; q <= P + 1; ++q) {
                    double invq = 1.0 / q;
                    X[q] = _mm256_mul_pd(_mm256_mul_pd(X[q - 1], x), _mm256_set1_pd(invq));
                    Y[q] = _mm256_mul_pd(_mm256_mul_pd(Y[q - 1], y), _mm256_set1_pd(invq));
                    Z[q] = _mm256_mul_pd(_mm256_mul_pd(Z[q - 1], z), _mm256_set1_pd(invq));
                }
                __m256d axv = _mm256_setzero_pd(), ayv = _mm256_setzero_pd(), azv = _mm256_setzero_pd();
                for (int a = 0; a < loc.count; ++a) {
                    auto [i0, j0, k0, t] = loc.idx[a];
                    double c = ll[a];
                    __m256d cv = _mm256_set1_pd(c);
                    if (i0 > 0) {
                        __m256d v = _mm256_mul_pd(_mm256_mul_pd(X[i0 - 1], Y[j0]), Z[k0]);
                        axv = _mm256_fmadd_pd(cv, v, axv);
                    }
                    if (j0 > 0) {
                        __m256d v = _mm256_mul_pd(_mm256_mul_pd(X[i0], Y[j0 - 1]), Z[k0]);
                        ayv = _mm256_fmadd_pd(cv, v, ayv);
                    }
                    if (k0 > 0) {
                        __m256d v = _mm256_mul_pd(_mm256_mul_pd(X[i0], Y[j0]), Z[k0 - 1]);
                        azv = _mm256_fmadd_pd(cv, v, azv);
                    }
                }
                double tmp[4];
                _mm256_storeu_pd(tmp, axv);
                for (int q = 0; q < cnt; ++q) ax[i + q] += tmp[q];
                _mm256_storeu_pd(tmp, ayv);
                for (int q = 0; q < cnt; ++q) ay[i + q] += tmp[q];
                _mm256_storeu_pd(tmp, azv);
                for (int q = 0; q < cnt; ++q) az[i + q] += tmp[q];
            }
        }
    }

    bool writeOutput(const char* path) {
        std::vector<double> out(n * 3);
        for (int i = 0; i < n; ++i) {
            int j = orig[i];
            out[3 * j] = ax[i]; out[3 * j + 1] = ay[i]; out[3 * j + 2] = az[i];
            if (!std::isfinite(out[3 * j]) || !std::isfinite(out[3 * j + 1]) || !std::isfinite(out[3 * j + 2]))
                return false;
        }
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(double));
        return static_cast<bool>(f);
    }

    void run() {
        auto now = []() { return std::clock(); };
        clock_t t0 = now();
        if (autoTuned && n <= 65536 && cpuLimit >= 1.6) {
            directFloat();
            if (std::getenv("GALAXY_DEBUG"))
                std::fprintf(stderr, "N=%d direct float cpu=%.3f\n", n, double(std::clock() - t0) / CLOCKS_PER_SEC);
            return;
        }
        buildTree();
        clock_t t1 = now();
        upward();
        clock_t t2 = now();
        ax.assign(n, 0.0); ay.assign(n, 0.0); az.assign(n, 0.0);
        interact(0, 0);
        clock_t t3 = now();
        downward();
        clock_t t4 = now();
        evaluate();
        clock_t t5 = now();
        tBuild = double(t1 - t0) / CLOCKS_PER_SEC;
        tUp = double(t2 - t1) / CLOCKS_PER_SEC;
        tInteract = double(t3 - t2) / CLOCKS_PER_SEC;
        tDown = double(t4 - t3) / CLOCKS_PER_SEC;
        tEval = double(t5 - t4) / CLOCKS_PER_SEC;
        if (std::getenv("GALAXY_DEBUG")) {
            std::fprintf(stderr, "N=%d P=%d leaf=%d theta=%.3f nodes=%zu leaves=%zu m2l=%lld p2p=%lld\n",
                         n, P, leafMax, theta, nodes.size(), leaves.size(), m2lCount, p2pCount);
            std::fprintf(stderr, "cpu build=%.3f up=%.3f interact=%.3f down=%.3f eval=%.3f total=%.3f\n",
                         tBuild, tUp, tInteract, tDown, tEval, tBuild + tUp + tInteract + tDown + tEval);
#ifdef PROFILE
            std::fprintf(stderr, "profile deriv=%.3f mat=%.3f p2p=%.3f\n", tDeriv, tMat, tP2P);
#endif
        }
        std::vector<double>().swap(M);
        std::vector<double>().swap(L);
        std::vector<double>().swap(px);
        std::vector<double>().swap(py);
        std::vector<double>().swap(pz);
        std::vector<double>().swap(pm);
        std::vector<double>().swap(Wscratch);
        std::vector<float>().swap(Wfscratch);
        std::vector<double>().swap(derScratch);
        std::vector<Node>().swap(nodes);
        std::unordered_map<uint64_t, std::vector<double>>().swap(kcache);
    }

    void directFloat() {
        std::vector<float> x(n), y(n), z(n), m(n), axf(n, 0), ayf(n, 0), azf(n, 0);
        for (int i = 0; i < n; ++i) {
            x[i] = static_cast<float>(px[i]);
            y[i] = static_cast<float>(py[i]);
            z[i] = static_cast<float>(pz[i]);
            m[i] = static_cast<float>(pm[i]);
        }
        const __m256 eps = _mm256_set1_ps(1e-4f);
        const __m256 m0 = _mm256_set1_ps(static_cast<float>(mass0));
        for (int i = 0; i < n; ++i) {
            __m256 xi = _mm256_set1_ps(x[i]), yi = _mm256_set1_ps(y[i]), zi = _mm256_set1_ps(z[i]);
            __m256 axi = _mm256_setzero_ps(), ayi = _mm256_setzero_ps(), azi = _mm256_setzero_ps();
            int j = i + 1;
            for (; j + 8 <= n; j += 8) {
                __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(x.data() + j), xi);
                __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(y.data() + j), yi);
                __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(z.data() + j), zi);
                __m256 s2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, eps)));
                __m256 inv = _mm256_rsqrt_ps(s2);
                __m256 inv3 = _mm256_mul_ps(inv, _mm256_mul_ps(inv, inv));
                __m256 fx = _mm256_mul_ps(dx, inv3), fy = _mm256_mul_ps(dy, inv3), fz = _mm256_mul_ps(dz, inv3);
                axi = _mm256_fmadd_ps(m0, fx, axi);
                ayi = _mm256_fmadd_ps(m0, fy, ayi);
                azi = _mm256_fmadd_ps(m0, fz, azi);
                _mm256_storeu_ps(axf.data() + j, _mm256_fnmadd_ps(m0, fx, _mm256_loadu_ps(axf.data() + j)));
                _mm256_storeu_ps(ayf.data() + j, _mm256_fnmadd_ps(m0, fy, _mm256_loadu_ps(ayf.data() + j)));
                _mm256_storeu_ps(azf.data() + j, _mm256_fnmadd_ps(m0, fz, _mm256_loadu_ps(azf.data() + j)));
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, axi); float sx = 0; for (int q = 0; q < 8; ++q) sx += tmp[q]; axf[i] += sx;
            _mm256_store_ps(tmp, ayi); float sy = 0; for (int q = 0; q < 8; ++q) sy += tmp[q]; ayf[i] += sy;
            _mm256_store_ps(tmp, azi); float sz = 0; for (int q = 0; q < 8; ++q) sz += tmp[q]; azf[i] += sz;
            for (; j < n; ++j) {
                float dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
                float s2 = dx * dx + dy * dy + dz * dz + 1e-4f;
                float inv = 1.0f / std::sqrt(s2);
                float inv3 = inv * inv * inv;
                float fx = dx * inv3, fy = dy * inv3, fz = dz * inv3;
                float mf = static_cast<float>(mass0);
                axf[i] += mf * fx; ayf[i] += mf * fy; azf[i] += mf * fz;
                axf[j] -= mf * fx; ayf[j] -= mf * fy; azf[j] -= mf * fz;
            }
        }
        ax.resize(n); ay.resize(n); az.resize(n);
        for (int i = 0; i < n; ++i) {
            ax[i] = axf[i]; ay[i] = ayf[i]; az[i] = azf[i];
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: solve INPUT OUTPUT\n");
        return 2;
    }
    Solver solver;
    if (!solver.readInput(argv[1])) return 2;
    solver.configure();
    solver.run();
    if (!solver.writeOutput(argv[2])) return 3;
    return 0;
}
