#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>
#include <immintrin.h>
#include <unistd.h>

extern "C" __m256d _ZGVdN4v_expm1(__m256d);

namespace {

static_assert(std::endian::native == std::endian::little && sizeof(double) == 8);

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "%s\n", what);
    std::exit(1);
}

template<class T>
std::unique_ptr<T[]> array(std::size_t n) {
    return std::make_unique_for_overwrite<T[]>(n);
}

template<class T>
void read_all(T* dst, std::size_t count) {
    auto* p = reinterpret_cast<char*>(dst);
    std::size_t bytes = count * sizeof(T);
    while (bytes) {
        const auto got = read(STDIN_FILENO, p, bytes);
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            fail("incomplete input");
        }
        p += got;
        bytes -= got;
    }
}

void send(const void* data, std::size_t bytes) {
    auto* p = static_cast<const char*>(data);
    while (bytes) {
        const auto got = write(STDOUT_FILENO, p, bytes);
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            fail("incomplete output");
        }
        p += got;
        bytes -= got;
    }
}

struct Header {
    int n = 0, nnz = -1, requests = 0, version = 0;
    double t = 0, rtol = 0, atol = 0;
};

Header read_header() {
    char magic[8];
    std::uint32_t size;
    char json[4097];
    read_all(magic, 8);
    read_all(&size, 1);
    if (std::memcmp(magic, "FAMEXP2\n", 8) || size > 4096) fail("invalid header");
    read_all(json, size);
    json[size] = 0;

    // The protocol header is a flat object with string and numeric values.
    Header h;
    const char* p = json;
    auto ws = [&] {
        while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') ++p;
    };
    auto str = [&]() -> std::string_view {
        if (*p++ != '"') fail("expected JSON string");
        const auto* s = p;
        while (*p && *p != '"') {
            if (*p++ == '\\' && *p) ++p;
        }
        if (!*p) fail("unterminated JSON string");
        return {s, static_cast<std::size_t>(p++ - s)};
    };
    ws();
    if (*p++ != '{') fail("expected JSON object");
    while (true) {
        ws();
        if (*p == '}') break;
        const auto key = str();
        ws();
        if (*p++ != ':') fail("expected JSON colon");
        ws();
        if (*p == '"') {
            str();
        } else {
            char* end;
            const double v = std::strtod(p, &end);
            if (p == end) fail("expected JSON number");
            p = end;
            if (key == "version") h.version = static_cast<int>(v);
            else if (key == "n") h.n = static_cast<int>(v);
            else if (key == "nnz") h.nnz = static_cast<int>(v);
            else if (key == "requests") h.requests = static_cast<int>(v);
            else if (key == "t") h.t = v;
            else if (key == "rtol") h.rtol = v;
            else if (key == "atol") h.atol = v;
        }
        ws();
        if (*p == '}') break;
        if (*p++ != ',') fail("expected JSON comma");
    }
    if (h.version != 2 || h.n <= 0 || h.nnz < 0 || h.requests <= 0)
        fail("invalid metadata");
    return h;
}

struct CSR {
    const int n;
    const bool accurate;
    std::unique_ptr<std::uint64_t[]> row;
    std::unique_ptr<int[]> col;
    std::unique_ptr<double[]> val;
    std::unique_ptr<double[]> d;
    std::unique_ptr<int[]> mate;
    double upper = 0, row_upper = 0, row_mean = 0, lower = 0;
    bool small_blocks = true;
    bool use_diff = false;
    bool analysed_for_diff = false;

    explicit CSR(const Header& h)
        : n(h.n), accurate(h.rtol <= 1e-9), row(array<std::uint64_t>(n + 1)),
          col(array<int>(h.nnz)), val(array<double>(h.nnz)) {
        read_all(row.get(), n + 1);
        read_all(col.get(), h.nnz);
        read_all(val.get(), h.nnz);
        if (h.t == 0) return;
        analyze(h.t);
    }

    void analyze(double t) {
        for (int i = 0; i < n; ++i) {
            if (row[i+1] - row[i] > 2 ||
                (row[i+1] - row[i] == 2 && col[row[i]] != i && col[row[i]+1] != i)) {
                small_blocks = false;
                break;
            }
        }
        if (small_blocks) return;

        auto sum = array<double>(n);
        double total = 0;
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (auto p = row[i]; p < row[i+1]; ++p) s += std::abs(val[p]);
            upper = std::max(upper, s);
            sum[i] = s;
            total += s;
        }
        upper *= 1 + 2e-11;
        row_upper = upper;
        row_mean = total / n;
        if (t*upper >= 10.) {
            double lo = upper;
            for (int i = 0; i < n; ++i) {
                const double aii = diagonal_entry(i);
                lo = std::min(lo, 2*aii-sum[i]-upper*2e-11);
                if (t*lo < 10.) break;
            }
            if (t*lo >= 10.) lower = lo;
        }
        if (t * upper > 60 && upper * n > 1.35 * total) {
            // Each positive test vector gives an upper bound by diagonal
            // similarity of |L|, whether or not the power iterates converge.
            auto tmp = array<double>(n);
            for (int i = 0; i < n; ++i) sum[i] = std::max(0.025, sum[i] / upper);
            double bound = upper;
            for (int rep = 0; rep < 3; ++rep) {
                double u = 0;
                for (int i = 0; i < n; ++i) {
                    double s = 0;
                    for (auto p = row[i]; p < row[i+1]; ++p)
                        s += std::abs(val[p]) * sum[col[p]];
                    if (rep < 2) tmp[i] = std::max(0.025, s / upper);
                    u = std::max(u, s / sum[i]);
                }
                bound = std::min(bound, u * (1 + 2e-11));
                sum.swap(tmp);
            }
            upper = bound;
        }
    }

    // In a cancellation-prone row use the exact (to extended precision)
    // row sum on the diagonal and differences for the off-diagonal terms.
    // Else leave the row in ordinary CSR form.
    void prepare_diff() {
        if (analysed_for_diff) return;
        analysed_for_diff = true;
        auto diag = array<double>(n);
        auto stable = array<int>(n);
        auto offrow = array<std::uint64_t>(n + 1);
        int end = 0;
        int ns = 0;
        for (int i = 0; i < n; ++i) {
            long double sum = 0, abs_sum = 0;
            if (row[i+1]-row[i] > 24) {
                long double correction = 0;
                for (auto p = row[i]; p < row[i+1]; ++p) {
                    const long double q = (long double)val[p] - correction;
                    const long double v = sum + q;
                    correction = (v-sum) - q;
                    sum = v;
                    abs_sum += std::abs(val[p]);
                }
            } else {
                for (auto p = row[i]; p < row[i+1]; ++p) {
                    sum += val[p];
                    abs_sum += std::abs(val[p]);
                }
            }
            const bool b = std::abs(sum) <= 0.125L * abs_sum;
            stable[i] = b;
            diag[i] = b ? double(sum) : 0;
            ns += b;
            offrow[i] = end;
            for (auto p = row[i]; p < row[i+1]; ++p) {
                if (b && col[p] == i) continue;
                val[end] = val[p];
                col[end] = col[p];
                ++end;
            }
        }
        offrow[n] = end;
        use_diff = ns != 0;
        row.swap(offrow);
        d.swap(diag);
        mate.swap(stable);
    }

    template<bool diff, bool two, int mode, class T>
    void cheb_step(T* __restrict out, const T* __restrict x,
                   T* __restrict out2, const T* __restrict x2, T scale,
                   int from, int to) const {
        const auto* __restrict a = val.get();
        const auto* __restrict j = col.get();
        const auto* __restrict r = row.get();
        for (int i = from; i < to; ++i) {
            const T xi = x[i];
            const T yi = two ? x2[i] : T(0);
            T u = 0, v = 0;
            auto p = r[i];
            const auto e = r[i+1];
            const bool fix = diff && mate[i];
            if (fix) {
                u = T(d[i]) * xi;
                if constexpr (two) v = T(d[i]) * yi;
                for (; p < e; ++p) {
                    const auto c = j[p];
                    u += T(a[p]) * (x[c] - xi);
                    if constexpr (two) v += T(a[p]) * (x2[c] - yi);
                }
            } else {
                T u1 = 0, v1 = 0;
                for (; p + 1 < e; p += 2) {
                    const auto c0 = j[p], c1 = j[p+1];
                    u += T(a[p]) * x[c0];
                    u1 += T(a[p+1]) * x[c1];
                    if constexpr (two) {
                        v += T(a[p]) * x2[c0];
                        v1 += T(a[p+1]) * x2[c1];
                    }
                }
                if (p < e) {
                    u += T(a[p]) * x[j[p]];
                    if constexpr (two) v += T(a[p]) * x2[j[p]];
                }
                u += u1;
                if constexpr (two) v += v1;
            }
            if constexpr (mode == 2) {
                out[i] = scale * u;
                if constexpr (two) out2[i] = scale * v;
            } else if constexpr (mode == 1) {
                out[i] = xi - scale * u;
                if constexpr (two) out2[i] = yi - scale * v;
            } else {
                out[i] = xi + ((xi - out[i]) - scale * u);
                if constexpr (two) out2[i] = yi + ((yi - out2[i]) - scale * v);
            }
        }
    }

    long double row_sum(int i) const {
        long double s = use_diff ? d[i] : 0;
        if (!use_diff || !mate[i]) {
            long double correction = 0;
            for (auto p = row[i]; p < row[i+1]; ++p) {
                const long double q = (long double)val[p] - correction;
                const long double v = s + q;
                correction = (v-s) - q;
                s = v;
            }
        }
        return s;
    }

    double diagonal_entry(int i) const {
        if (use_diff && mate[i]) {
            long double s = d[i];
            for (auto p = row[i]; p < row[i+1]; ++p) s -= val[p];
            return double(s);
        }
        for (auto p = row[i]; p < row[i+1]; ++p)
            if (col[p] == i) return val[p];
        return 0;
    }

    void multiply(double* out, const double* x, double scale) const {
        if (use_diff)
            cheb_step<true,false,2,double>(out,x,nullptr,nullptr,scale,0,n);
        else
            cheb_step<false,false,2,double>(out,x,nullptr,nullptr,scale,0,n);
    }

    template<bool diff, bool first>
    void step_pair(double* __restrict old, const double* __restrict u,
                   double* __restrict y, double fac, double ew, double pw) const {
        const auto* __restrict a = val.get();
        const auto* __restrict j = col.get();
        const auto* __restrict r = row.get();
        const auto scaling = _mm_set1_pd(fac);
        const auto weights = _mm_set_pd(pw, ew);
        const auto zero = _mm_setzero_pd();
        for (int i = 0; i < n; ++i) {
            const auto uc = _mm_loadu_pd(u+2*i);
            const bool fix = diff && mate[i];
            const auto center = fix ? uc : zero;
            auto p = r[i];
            const auto end = r[i+1];
            auto v = fix ? _mm_mul_pd(uc,_mm_loaddup_pd(d.get()+i)) : zero;
            auto v1 = zero;
            for (; p+1 < end; p+=2) {
                auto x0 = _mm_loadu_pd(u+2*j[p]);
                auto x1 = _mm_loadu_pd(u+2*j[p+1]);
                if constexpr (diff) {
                    x0 = _mm_sub_pd(x0, center);
                    x1 = _mm_sub_pd(x1, center);
                }
                v = _mm_fmadd_pd(_mm_loaddup_pd(a+p), x0, v);
                v1 = _mm_fmadd_pd(_mm_loaddup_pd(a+p+1), x1, v1);
            }
            if (p < end) {
                auto x = _mm_loadu_pd(u+2*j[p]);
                if constexpr (diff) x = _mm_sub_pd(x, center);
                v = _mm_fmadd_pd(_mm_loaddup_pd(a+p), x, v);
            }
            v = _mm_add_pd(v,v1);
            __m128d q;
            if constexpr (first) q = _mm_fnmadd_pd(scaling,v,uc);
            else q = _mm_add_pd(uc, _mm_fnmadd_pd(scaling,v,_mm_sub_pd(uc,_mm_loadu_pd(old+2*i))));
            _mm_storeu_pd(old+2*i, q);
            auto value = _mm_mul_pd(weights,q);
            value = _mm_add_sd(value, _mm_unpackhi_pd(value,value));
            y[i] += _mm_cvtsd_f64(value);
        }
    }
};

// A row quartet can be evaluated with ordinary vector loads when all its
// column offsets belong to a short common list. Other rows retain CSR.
struct Stencil {
    const CSR& a;
    std::vector<int> offsets, locations;
    std::vector<double> values;
    int from = 0, to = 0;

    explicit Stencil(const CSR& a_) : a(a_) {
        const auto n = a.n;
        const auto nnz = a.row[n];
        std::vector<int> count(2*n-1);
        for (int i = 0; i < n; ++i)
            for (auto p = a.row[i]; p < a.row[i+1]; ++p) ++count[n-1 + a.col[p]-i];
        std::size_t coverage = 0;
        for (int d = 1-n; d<n; ++d) {
            if (4*count[n-1+d] >= n) {
                coverage += count[n-1+d];
                offsets.push_back(d);
            }
        }
        const int slots = offsets.size();
        if (!slots || slots > 22 || coverage < 0.82*nnz) return;
        from = (std::max(0, -offsets.front()) + 3) & ~3;
        to = std::min(n-3, n-offsets.back()-3);
        if (to-from < n/2) return;
        for (int j = 0; j < slots; ++j) count[n-1+offsets[j]] = -1-j;
        locations.resize((n+3)/4, -1);
        values.reserve(std::size_t(slots)*n);
        int approved = 0;
        for (int i = from; i < to; i+=4) {
            const auto base = values.size();
            values.resize(base + 4*slots, 0);
            bool ok = true;
            for (int l = 0; l < 4 && ok; ++l) {
                const auto r = i+l;
                for (auto p = a.row[r]; p < a.row[r+1]; ++p) {
                    auto d = -1-count[n-1+a.col[p]-r];
                    if (d<0) { ok=false; break; }
                    values[base+4*d+l] = a.val[p];
                }
            }
            if (ok) {
                locations[i/4] = base;
                ++approved;
            } else values.resize(base);
        }
        if (4*approved < n*0.64) {
            locations.clear();
            values.clear();
        }
    }

    template<bool diff, bool two, bool first>
    void step(double* __restrict out, const double* __restrict x,
              double* __restrict out2, const double* __restrict x2, double scale) const {
        const auto s = _mm256_set1_pd(scale);
        const auto zero = _mm256_setzero_pd();
        int k = 0;
        for (int i = from; i < to; i += 4) {
            const int at = locations[i/4];
            if (at < 0) continue;
            if (k < i) a.cheb_step<diff,two,first>(out,x,out2,x2,scale,k,i);
            k = i+4;
            const auto xi = _mm256_loadu_pd(x+i);
            const auto yi = two ? _mm256_loadu_pd(x2+i) : zero;
            __m256d xc = zero, yc = zero, u = zero, v = zero;
            __m256d u1 = zero, v1 = zero;
            if constexpr (diff) {
                const auto flags = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.mate.get()+i));
                const auto mask = _mm256_castsi256_pd(_mm256_cmpgt_epi64(
                    _mm256_cvtepi32_epi64(flags), _mm256_setzero_si256()));
                const auto d = _mm256_loadu_pd(a.d.get()+i);
                xc = _mm256_and_pd(xi, mask);
                u = _mm256_mul_pd(d, xi);
                if constexpr (two) {
                    yc = _mm256_and_pd(yi, mask);
                    v = _mm256_mul_pd(d, yi);
                }
            }
            const auto* p = values.data()+at;
            const auto* o = offsets.data();
            int z = 0, deg = offsets.size();
            const auto axpy = [](__m256d coeff, __m256d init, const double* arg, __m256d centre) {
                auto operand = _mm256_loadu_pd(arg);
                if constexpr (diff) operand = _mm256_sub_pd(operand,centre);
                return _mm256_fmadd_pd(coeff,operand,init);
            };
            for (; z+1<deg; z+=2,p+=8) {
                const auto a0 = _mm256_loadu_pd(p);
                const auto a1 = _mm256_loadu_pd(p+4);
                const int o0 = i+o[z], o1 = i+o[z+1];
                u = axpy(a0,u,x+o0,xc);
                u1 = axpy(a1,u1,x+o1,xc);
                if constexpr (two) {
                    v = axpy(a0,v,x2+o0,yc);
                    v1 = axpy(a1,v1,x2+o1,yc);
                }
            }
            if (z<deg) {
                const auto a0 = _mm256_loadu_pd(p);
                u = axpy(a0,u,x+i+o[z],xc);
                if constexpr (two) v = axpy(a0,v,x2+i+o[z],yc);
            }
            u = _mm256_add_pd(u,u1);
            if constexpr (two) v = _mm256_add_pd(v,v1);
            if constexpr (first) {
                _mm256_storeu_pd(out+i,_mm256_fnmadd_pd(s,u,xi));
                if constexpr (two) _mm256_storeu_pd(out2+i,_mm256_fnmadd_pd(s,v,yi));
            } else {
                const auto xd = _mm256_sub_pd(xi,_mm256_loadu_pd(out+i));
                _mm256_storeu_pd(out+i,_mm256_add_pd(xi,_mm256_fnmadd_pd(s,u,xd)));
                if constexpr (two) {
                    const auto yd = _mm256_sub_pd(yi,_mm256_loadu_pd(out2+i));
                    _mm256_storeu_pd(out2+i,_mm256_add_pd(yi,_mm256_fnmadd_pd(s,v,yd)));
                }
            }
        }
        if (k < a.n) a.cheb_step<diff,two,first>(out,x,out2,x2,scale,k,a.n);
    }
};

struct Coeffs {
    std::vector<long double> e, p, p2, etail, ptail;
    int maxj = 0;

    // Fourier coefficients of exp(-c + c cos(theta)), computed by
    // Miller ratios and normalization at theta=0. Integrating the
    // exponential uses a backwards double sum, without cancellation.
    Coeffs() = default;
    explicit Coeffs(long double c) {
        const int m = std::max(64, int(60 + std::sqrt(180 * c)));
        e.resize(m + 1);
        p.resize(m + 1);
        p2.resize(m + 1);
        etail.resize(m + 1);
        ptail.resize(m + 1);
        long double r = 0;
        for (int j = m; j >= 1; --j) {
            r = c / (2*j + c*r);
            e[j] = r;
        }
        e[0] = 1;
        long double s = 1;
        for (int j = 1; j <= m; ++j) {
            e[j] *= e[j - 1];
            s += 2 * e[j];
        }
        for (auto& v : e) v /= s;
        long double q = 0;
        for (int j = m; j >= 1; --j) {
            q += e[j];
            p[j-1] = p[j] + 2*q/c;
        }
        q = 0;
        for (int j = m; j >= 1; --j) {
            q += p[j];
            p2[j-1] = p2[j] + 2*q/c;
        }
        for (int j = m; j >= 1; --j) {
            e[j] *= 2;
            p[j] *= 2;
            p2[j] *= 2;
            etail[j-1] = etail[j] + e[j];
            ptail[j-1] = ptail[j] + p[j];
        }
        maxj = m;
        while (maxj > 0 && etail[maxj-1] + ptail[maxj-1] < 1e-25L) --maxj;
    }
};

long double integral(long double x, long double t) {
    return x != 0 ? t * (-std::expm1(-x) / x) : t;
}

struct WideBlocks {
    std::unique_ptr<int[]> partner;
    std::unique_ptr<long double[]> e0, p0, e1, p1;
    const int n;

    WideBlocks(const CSR& a, double t)
        : partner(array<int>(a.n)), e0(array<long double>(a.n)), p0(array<long double>(a.n)),
          e1(array<long double>(a.n)), p1(array<long double>(a.n)), n(a.n) {
        auto diagonal = array<double>(n);
        auto off = array<double>(n);
        for (int i = 0; i < n; ++i) {
            partner[i] = i;
            diagonal[i] = 0;
            off[i] = 0;
            for (auto p = a.row[i]; p < a.row[i+1]; ++p) {
                const int j = a.col[p];
                if (i == j) diagonal[i] = a.val[p];
                else if (a.val[p] != 0) {
                    off[i] = a.val[p];
                    partner[i] = j;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            const int j = partner[i];
            if (j == i) {
                const long double x = (long double)t * diagonal[i];
                e0[i] = std::exp(-x);
                p0[i] = integral(x, t);
                e1[i] = p1[i] = 0;
            } else if (j > i) {
                const long double u = diagonal[i], v = diagonal[j], w = off[i];
                const long double delta = (u - v) * 0.5L;
                const long double m = std::hypot(delta, w);
                const long double tau = w / (std::abs(delta) + m);
                const long double gap = std::abs(w * tau);
                const long double x = t * std::max(0.L, std::min(u, v) - gap);
                const long double z = t * (std::max(u, v) + gap);
                const long double r = 1 / (1 + tau*tau);
                const long double cw = r * tau*tau;
                const long double oe = std::exp(-x), ne = std::exp(-z);
                const long double op = integral(x, t), np = integral(z, t);
                const int hi = delta >= 0 ? i : j, lo = delta >= 0 ? j : i;
                e0[hi] = r * ne + cw * oe;
                e0[lo] = r * oe + cw * ne;
                p0[hi] = r * np + cw * op;
                p0[lo] = r * op + cw * np;
                e1[i] = e1[j] = r * tau * (ne - oe);
                p1[i] = p1[j] = r * tau * (np - op);
            }
        }
    }

    void solve(const double* x, const double* z, double* y) const {
        for (int i = 0; i < n; ++i) {
            const int j = partner[i];
            y[i] = (e0[i]*x[i] + e1[i]*x[j]) + (p0[i]*z[i] + p1[i]*z[j]);
        }
    }
};

struct Norms { double two, inf; };
Norms norms(const double* x, int n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, v = 0;
    int i = 0;
    for (; i+3 < n; i += 4) {
        const double a = x[i], b = x[i+1], c = x[i+2], d = x[i+3];
        s0 += a*a; s1 += b*b; s2 += c*c; s3 += d*d;
        v = std::max(v, std::max(std::max(std::abs(a), std::abs(b)),
                                 std::max(std::abs(c), std::abs(d))));
    }
    for (; i < n; ++i) {
        s0 += x[i]*x[i];
        v = std::max(v, std::abs(x[i]));
    }
    return {std::sqrt((s0+s1)+(s2+s3)), v};
}

template<class T> T max_abs(const T* v, int n) {
    T u = 0;
    int i = 0;
    if constexpr (sizeof(T) == sizeof(double)) {
        auto m0 = _mm256_setzero_pd(), m1 = m0, m2 = m0, m3 = m0;
        const auto sign = _mm256_set1_pd(-0.);
        for (; i+15 < n; i+=16) {
            m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign, _mm256_loadu_pd(v+i)));
            m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign, _mm256_loadu_pd(v+i+4)));
            m2 = _mm256_max_pd(m2, _mm256_andnot_pd(sign, _mm256_loadu_pd(v+i+8)));
            m3 = _mm256_max_pd(m3, _mm256_andnot_pd(sign, _mm256_loadu_pd(v+i+12)));
        }
        alignas(32) double f[4];
        _mm256_store_pd(f,_mm256_max_pd(_mm256_max_pd(m0,m1),_mm256_max_pd(m2,m3)));
        u = std::max(std::max(f[0], f[1]), std::max(f[2], f[3]));
    }
    for (; i < n; ++i) u = std::max(u, std::abs(v[i]));
    return u;
}

double inner(const double* a, const double* b, int n) {
    auto u0 = _mm256_setzero_pd(), u1 = u0, u2 = u0, u3 = u0;
    int i = 0;
    for (; i+15 < n; i += 16) {
        u0 = _mm256_fmadd_pd(_mm256_loadu_pd(a+i), _mm256_loadu_pd(b+i), u0);
        u1 = _mm256_fmadd_pd(_mm256_loadu_pd(a+i+4), _mm256_loadu_pd(b+i+4), u1);
        u2 = _mm256_fmadd_pd(_mm256_loadu_pd(a+i+8), _mm256_loadu_pd(b+i+8), u2);
        u3 = _mm256_fmadd_pd(_mm256_loadu_pd(a+i+12), _mm256_loadu_pd(b+i+12), u3);
    }
    alignas(32) double f[4];
    _mm256_store_pd(f, _mm256_add_pd(_mm256_add_pd(u0,u1), _mm256_add_pd(u2,u3)));
    double r = (f[0]+f[1])+(f[2]+f[3]);
    for (; i < n; ++i) r += a[i]*b[i];
    return r;
}

void axpy(double* __restrict y, const double* __restrict x, double a, int n) {
    for (int i = 0; i < n; ++i) y[i] += a*x[i];
}

struct ShortLanczos {
    const CSR& a;
    const Header& h;
    const Coeffs& coeff;
    std::unique_ptr<double[]> basis;
    int columns = 0;
    std::vector<double> alpha, beta, coef;
    std::vector<long double> prev, cur, out;

    ShortLanczos(const CSR& a_, const Header& h_, const Coeffs& c)
        : a(a_), h(h_), coeff(c) {}

    // Project exp or phi_1 and simultaneously compute the integrated last
    // coordinate. Its sign is fixed over the time interval for an exact
    // Jacobi matrix, so this scalar is the integral of the residual magnitude.
    double project(int k, bool exponential, double normalization) {
        const auto& main = exponential ? coeff.e : coeff.p;
        const auto& check = exponential ? coeff.p : coeff.p2;
        const long double scaling = 2 / ((long double)a.upper*h.t);
        prev.assign(k, 0.);
        cur.resize(k);
        out.assign(k, 0.);
        long double edge = (k == 1 ? check[0] : 0);
        prev[0] = 1;
        out[0] = main[0];
        for (int j = 1; j <= coeff.maxj; ++j) {
            for (int i = 0; i < k; ++i) {
                long double y = (long double)alpha[i]*prev[i];
                if (i > 0) y += (long double)beta[i-1]*prev[i-1];
                if (i+1 < k) y += (long double)beta[i]*prev[i+1];
                cur[i] = (j==1) ? prev[i]-scaling*y : prev[i]+((prev[i]-cur[i])-2*scaling*y);
                out[i] += main[j]*cur[i];
            }
            edge += check[j]*cur[k-1];
            prev.swap(cur);
        }
        for (int i = 0; i < k; ++i) coef[i] = double(normalization*out[i]);
        return double(normalization * beta[k-1] * (std::abs(edge) + 3e-19L));
    }

    bool apply(const double* input, const double* add, Norms norm,
               bool exponential, double weight, int maxk, double* y,
               double previous_error = 0., double* reported_error = nullptr) {
        const auto n = a.n;
        if (!norm.two) {
            if (add) std::copy_n(add, n, y);
            else std::fill_n(y, n, 0.);
            return true;
        }
        if (columns < maxk+1) {
            columns = maxk+1;
            basis = array<double>(std::size_t(columns)*n);
        }
        alpha.resize(maxk);
        beta.resize(maxk);
        coef.resize(maxk);
        auto* q = basis.get();
        const auto inverse = 1/norm.two;
        const auto normalization = norm.two*weight;
        for (int i = 0; i < n; ++i) q[i] = inverse*input[i];
        const double rmsn = std::sqrt(n);
        const double round = 5e-16*(2+std::sqrt(a.upper*h.t))*weight*norm.inf;
        const double hint_add = add ? 0.5*max_abs(add, n) : 0.;
        int checkpoint = 8;
        for (int k = 1; k <= maxk; ++k, q += n) {
            auto* r = q+n;
            a.multiply(r, q, h.t);
            if (k > 1) axpy(r, q-n, -beta[k-2], n);
            alpha[k-1] = inner(q,r,n);
            axpy(r, q, -alpha[k-1], n);
            const auto bn = std::sqrt(inner(r,r,n));
            beta[k-1] = bn;
            if (k == checkpoint || k == maxk || bn <= 1e-12*a.upper*h.t) {
                const auto error = project(k, exponential, normalization)+round+previous_error;
                const auto hint = std::sqrt(inner(coef.data(),coef.data(),k))/rmsn + hint_add;
                if (error <= 0.7*(h.atol+h.rtol*hint)) {
                    if (add) std::copy_n(add, n, y);
                    else std::fill_n(y, n, 0.);
                    for (int j = 0; j < k; ++j)
                        axpy(y, basis.get()+std::size_t(j)*n, coef[j], n);
                    if (error <= 0.5*(h.atol+h.rtol*max_abs(y,n))) {
                        if (reported_error) *reported_error = error;
                        return true;
                    }
                }
                checkpoint = std::min(maxk, k + std::max(6, k/4));
            }
            if (!(bn > 1e-250)) return false;
            const double sc = 1/bn;
            for (int i = 0; i < n; ++i) r[i] *= sc;
        }
        return false;
    }
};

struct Blocks {
    const CSR& a;
    const Header& h;
    const int n;
    std::unique_ptr<int[]> partner;
    std::unique_ptr<double[]> e0, p0, e1, p1;
    std::unique_ptr<WideBlocks> wide;
    bool diagonal = true;

    Blocks(const CSR& a_, const Header& h_)
        : a(a_), h(h_), n(h.n), partner(array<int>(n)), e0(array<double>(n)),
          p0(array<double>(n)), e1(array<double>(n)), p1(array<double>(n)) {
        const auto count = (n + 3) & ~3;
        auto x = array<double>(count);
        auto z = array<double>(n);
        auto cr = array<double>(n);
        auto wr = array<double>(n);
        for (int i = 0; i < n; ++i) {
            double u = 0, v = 0;
            int j = i;
            for (auto p = a.row[i]; p < a.row[i+1]; ++p) {
                if (a.col[p] == i) u = a.val[p];
                else if (a.val[p] != 0) {
                    j = a.col[p];
                    v = a.val[p];
                }
            }
            x[i] = u;
            z[i] = v;
            partner[i] = j;
            diagonal &= i == j;
        }
        if (diagonal) {
            for (int i = 0; i < n; ++i) x[i] *= h.t;
        } else {
            for (int i = 0; i < n; ++i) {
                const int j = partner[i];
                if (i == j) {
                    x[i] *= h.t;
                    wr[i] = cr[i] = 0;
                } else if (i < j) {
                    const double u = x[i], v = x[j], w = z[i];
                    const double delta = 0.5*(u-v);
                    const double m = std::sqrt(delta*delta + w*w);
                    const double tau = m > 0 ? w / (std::abs(delta) + m) : 0;
                    const double gap = std::abs(w*tau);
                    const double hi = std::max(u, v) + gap;
                    double lo = std::min(u, v) - gap;
                    if (hi > 1e-130 && lo < 0.05 * hi) {
                        const double w2 = w*w;
                        lo = (std::fma(u, v, -w2) + std::fma(-w, w, w2)) / hi;
                    }
                    const double r = 1/(1+tau*tau);
                    const int p = delta >= 0 ? i : j, q = delta >= 0 ? j : i;
                    x[p] = h.t*hi;
                    x[q] = h.t*std::max(0., lo);
                    cr[p] = r*tau;
                    cr[q] = -cr[p];
                    wr[p] = wr[q] = r*tau*tau;
                }
            }
        }
        for (int i = n; i < count; ++i) x[i] = 0;
        const auto one = _mm256_set1_pd(1);
        const auto zero = _mm256_setzero_pd();
        const auto ht = _mm256_set1_pd(h.t);
        const auto limit = _mm256_set1_pd(46);
        auto ee = diagonal ? nullptr : array<double>(count);
        auto pp = diagonal ? nullptr : array<double>(count);
        for (int i = 0; i < count; i += 4) {
            const auto v = _mm256_loadu_pd(x.get()+i);
            const auto vclamp = _mm256_min_pd(v, limit);
            const auto vv = _ZGVdN4v_expm1(_mm256_sub_pd(zero, vclamp));
            const auto ev = _mm256_add_pd(one, vv);
            const auto small = _mm256_cmp_pd(v, _mm256_set1_pd(1e-19), _CMP_LT_OQ);
            const auto dd = _mm256_blendv_pd(v, one, small);
            const auto pv = _mm256_mul_pd(ht, _mm256_blendv_pd(
                _mm256_div_pd(_mm256_sub_pd(zero, vv), dd), one, small));
            if (diagonal) {
                if (i+4 <= n) {
                    _mm256_storeu_pd(e0.get()+i, ev);
                    _mm256_storeu_pd(p0.get()+i, pv);
                } else {
                    alignas(32) double e[4], p[4];
                    _mm256_store_pd(e, ev);
                    _mm256_store_pd(p, pv);
                    for (int j = i; j < n; ++j) { e0[j] = e[j-i]; p0[j] = p[j-i]; }
                }
            } else {
                _mm256_storeu_pd(ee.get()+i, ev);
                _mm256_storeu_pd(pp.get()+i, pv);
            }
        }
        if (!diagonal) {
            for (int i = 0; i < n; ++i) {
                const int j = partner[i];
                const double de = ee[i] - ee[j], dp = pp[i] - pp[j];
                e0[i] = ee[i] - wr[i]*de;
                p0[i] = pp[i] - wr[i]*dp;
                e1[i] = cr[i]*de;
                p1[i] = cr[i]*dp;
            }
        }
    }

    void solve(const double* x, const double* z, double* y) {
        if (diagonal) {
            for (int i = 0; i < n; ++i) y[i] = e0[i]*x[i] + p0[i]*z[i];
        } else {
            for (int i = 0; i < n; ++i) {
                const int j = partner[i];
                y[i] = (e0[i]*x[i] + e1[i]*x[j]) + (p0[i]*z[i] + p1[i]*z[j]);
            }
        }
        if (h.rtol <= 1e-9 && h.t >= 20 && max_abs(y, n) < 0.2) {
            const auto scale = max_abs(x, n) + h.t * max_abs(z, n);
            if (h.atol + h.rtol*max_abs(y, n) < 4e-15 * scale) {
                if (!wide) wide = std::make_unique<WideBlocks>(a, h.t);
                wide->solve(x, z, y);
            }
        }
    }
};

struct Polynomial {
    const Header& h;
    CSR& a;
    const int n;
    const double eta;
    const Coeffs coefficients;
    std::unique_ptr<double[]> work;
    std::unique_ptr<long double[]> wide;
    std::unique_ptr<Stencil> stencil;
    std::unique_ptr<ShortLanczos> lanczos;
    std::unique_ptr<double[]> inv_diag;
    int krylov_failures[4] = {};
    int equilibrium_failures = 0;
    bool have_constant_mode = false;
    long double constant_e = 0, constant_p = 0, constant_residual = 0;

    Polynomial(const Header& h_, CSR& a_)
        : h(h_), a(a_), n(h.n), eta(a.upper*h.t),
          coefficients(eta > 2e-19 ? Coeffs(0.5L*a.upper*h.t) : Coeffs()),
          work(eta > 2e-19 ? array<double>(5*std::size_t(n)) : nullptr) {
        if (h.rtol <= 1e-9 && eta >= 80) a.prepare_diff();
        if (n >= 4096 && eta >= (h_.requests == 1 ? 30. : 7.) &&
            a.row[n] <= 24 * std::size_t(n)) {
            stencil = std::make_unique<Stencil>(a);
            if (stencil->locations.empty()) stencil.reset();
        }
    }

    template<class T, bool diff, bool two, bool first>
    void step(T* out, const T* x, T* out2, const T* x2, T scale) const {
        if constexpr (sizeof(T) == sizeof(double)) {
            if (stencil) {
                stencil->step<diff,two,first>(out,x,out2,x2,scale);
                return;
            }
        }
        a.cheb_step<diff,two,first>(out,x,out2,x2,scale,0,n);
    }

    template<class T, bool two, bool diff>
    double series(const double* b0, const double* b1, const Norms x, const Norms z,
                  double* y, T* scratch, T* wy, const double* base = nullptr) const {
        const bool primary_exp = two || x.two != 0;
        const auto* x0 = primary_exp ? b0 : b1;
        const auto& cp = primary_exp ? coefficients.e : coefficients.p;
        const auto& cr = coefficients.p;
        const auto fac = T(2) / T(a.upper);
        const auto phi_weight = base ? 1. : h.t;
        const auto w0 = primary_exp ? T(1) : T(phi_weight);
        const auto w1 = T(phi_weight);
        T* prv = scratch;
        T* cur = prv + n;
        T* prv2 = two ? cur + n : nullptr;
        T* cur2 = two ? prv2 + n : nullptr;
        for (int i = 0; i < n; ++i) {
            prv[i] = x0[i];
            if constexpr (two) prv2[i] = b1[i];
        }
        const auto tail = [&](int j) {
            return coefficients.etail[j] * x.two + phi_weight * coefficients.ptail[j] * z.two;
        };
        const auto term = [&](int j, const T* q, const T* r, bool init) {
            const T alpha = w0 * T(cp[j]);
            const T beta = w1 * T(cr[j]);
            if constexpr (two) {
                for (int i = 0; i < n; ++i)
                    wy[i] = (init ? T(0) : wy[i]) + (alpha*q[i] + beta*r[i]);
            } else {
                if (init) {
                    if (base)
                        for (int i = 0; i < n; ++i) wy[i] = T(base[i]) + alpha*q[i];
                    else
                        for (int i = 0; i < n; ++i) wy[i] = alpha*q[i];
                } else {
                    for (int i = 0; i < n; ++i) wy[i] += alpha*q[i];
                }
            }
        };
        term(0, prv, prv2, true);
        auto tol = [&](T peak) {
            return 0.65L * (h.atol + h.rtol * peak);
        };
        T peak = max_abs(wy, n);
        if (tail(0) > tol(peak)) {
            step<T,diff,two,true>(cur, prv, cur2, prv2, fac);
            term(1, cur, cur2, false);
            int j = 1;
            for (;;) {
                if (tail(j) < 1.1L * tol(peak) || j == 1 || j % 12 == 0)
                    peak = max_abs(wy, n);
                if (tail(j) <= tol(peak) || j == coefficients.maxj) break;
                step<T,diff,two,false>(prv, cur, prv2, cur2, 2*fac);
                std::swap(prv, cur);
                std::swap(prv2, cur2);
                term(++j, cur, cur2, false);
            }
        }
        if constexpr (sizeof(T) != sizeof(double))
            for (int i = 0; i < n; ++i) y[i] = double(wy[i]);
        return double(peak);
    }

    template<bool diff>
    double series_pair(const double* __restrict b0, const double* __restrict b1,
                       Norms x, Norms z, double* __restrict y) const {
        auto* prev = work.get();
        auto* cur = prev + 2*n;
        const double ve = coefficients.e[0], vp = h.t*coefficients.p[0];
        for (int i = 0; i < n; ++i) {
            const double u = b0[i], v = b1[i];
            prev[2*i] = u;
            prev[2*i+1] = v;
            y[i] = ve*u+vp*v;
        }
        double peak = max_abs(y,n);
        const auto tol = [&] {return 0.65L*(h.atol+h.rtol*peak);};
        const auto tail = [&](int j) {
            return coefficients.etail[j] * x.two + h.t * coefficients.ptail[j] * z.two;
        };
        const auto fac = 2/a.upper;
        if (tail(0) > tol()) {
            a.step_pair<diff,true>(cur,prev,y,fac,coefficients.e[1],h.t*coefficients.p[1]);
            for (int j = 1;;) {
                if (tail(j) < 1.1L * tol() || j == 1 || j % 12 == 0) peak = max_abs(y,n);
                if (tail(j) <= tol() || j == coefficients.maxj) break;
                ++j;
                a.step_pair<diff,false>(prev,cur,y,2*fac,coefficients.e[j],h.t*coefficients.p[j]);
                std::swap(prev,cur);
            }
        }
        return peak;
    }

    template<class T>
    double evaluate(const double* b0, const double* b1, const Norms x, const Norms z,
                    double* y, T* scratch, T* wy) const {
        if (x.two && z.two) {
            if constexpr (sizeof(T) == sizeof(double)) {
                if (!stencil && n >= 4096 && eta >= 16) {
                    return a.use_diff ? series_pair<true>(b0,b1,x,z,y) :
                        series_pair<false>(b0,b1,x,z,y);
                }
            }
            if (a.use_diff)
                return series<T, true, true>(b0, b1, x, z, y, scratch, wy);
            return series<T, true, false>(b0, b1, x, z, y, scratch, wy);
        }
        if (a.use_diff) return series<T, false, true>(b0, b1, x, z, y, scratch, wy);
        return series<T, false, false>(b0, b1, x, z, y, scratch, wy);
    }

    bool constant(const double* b0, const double* b1, double* y) {
        const auto x = b0[0], z = b1[0];
        for (int i = 1; i < n; ++i)
            if (b0[i] != x || b1[i] != z) return false;
        if (x == 0 && z == 0) {
            std::fill_n(y, n, 0.);
            return true;
        }
        if (!have_constant_mode) {
            long double sum = 0, err = 0;
            std::vector<long double> sums(n);
            for (int i = 0; i < n; ++i) {
                sums[i] = a.row_sum(i);
                sum += sums[i];
            }
            const auto anchor = std::max(0.L, sum/n);
            for (const auto s : sums) err += (s-anchor)*(s-anchor);
            constant_residual = h.t * std::sqrt(err);
            const auto xscaled = h.t * anchor;
            constant_e = std::exp(-xscaled);
            constant_p = integral(xscaled, h.t);
            have_constant_mode = true;
        }
        const auto c = constant_e*x + constant_p*z;
        const auto err = constant_residual * (std::abs(x) + 0.5L*h.t*std::abs(z));
        if (err > 0.55L*(h.atol + h.rtol*std::abs(c))) return false;
        std::fill_n(y, n, double(c));
        return true;
    }

    bool taylor(const double* b0, const double* b1, double* y) {
        // y = b0 + phi1(-t L) (t b1 - t L b0).
        const auto radius = h.t*a.row_upper;
        auto* cur = work.get();
        auto* tmp = cur + n;
        if (max_abs(b0, n) != 0) {
            a.multiply(cur, b0, -h.t);
            for (int i = 0; i < n; ++i) {
                cur[i] += h.t*b1[i];
                y[i] = b0[i] + cur[i];
            }
        } else {
            for (int i = 0; i < n; ++i) y[i] = cur[i] = h.t*b1[i];
        }
        for (int j = 0; j <= 35; ++j) {
            const auto peak = max_abs(y, n);
            const auto bound = max_abs(cur, n) * (radius/(j+2)) / (1 - radius/(j+3));
            if (bound <= 0.6*(h.atol + h.rtol*peak)) return true;
            a.multiply(tmp, cur, -h.t/(j+2));
            for (int i = 0; i < n; ++i) y[i] += tmp[i];
            std::swap(cur,tmp);
        }
        return false;
    }

    bool try_krylov(const double* b0, const double* b1, Norms x, Norms z, double* y) {
        if (stencil || n < 800 || eta < 65) return false;
        const bool high_variation = a.upper >= 3.5*a.row_mean;
        if (!high_variation) return false;
        const bool both = x.two && z.two;
        const bool split = both && h.rtol <= 1e-9 && eta > 160 && 0.06*eta*x.inf > h.t*z.inf;
        const int mode = (both ? (split ? 3 : 2) : (x.two ? 1 : 0));
        if (krylov_failures[mode] >= 2) return false;
        const bool want_exp = x.two && !z.two;
        const auto& tail = want_exp ? coefficients.etail : coefficients.ptail;
        const auto cutoff = 0.35*h.rtol/std::sqrt(n);
        int full_degree = 1;
        while (full_degree < coefficients.maxj && tail[full_degree] > cutoff) ++full_degree;
        const int k = std::min({n, split ? 120 : 172, int(full_degree * (split ? 0.32 : 0.48))});
        if (k < 11) return false;
        if (!lanczos) lanczos = std::make_unique<ShortLanczos>(a, h, coefficients);

        bool ok;
        if (split) {
            auto* first = work.get();
            double error = 0;
            ok = lanczos->apply(b0, nullptr, x, true, 1, k, first, 0., &error) &&
                 lanczos->apply(b1, first, z, false, h.t, k, y, error);
        } else if (both) {
            auto* arg = work.get();
            a.multiply(arg, b0, -h.t);
            for (int i = 0; i < n; ++i) arg[i] += h.t*b1[i];
            ok = lanczos->apply(arg, b0, norms(arg,n), false, 1, k, y);
        } else if (want_exp) ok = lanczos->apply(b0, nullptr, x, true, 1, k, y);
        else ok = lanczos->apply(b1, nullptr, z, false, h.t, k, y);
        if (!ok) ++krylov_failures[mode];
        return ok;
    }

    bool equilibrium(const double* b1, Norms x, Norms z, double* y) {
        const double lo = a.lower;
        if (h.t*lo < 10 || equilibrium_failures >= 2) return false;
        // Omitted term e^(-t L) (b0 - L^{-1} b1).
        const double omitted = std::exp(-h.t*lo) * (x.two + z.two/lo);
        const double lower_peak = z.inf/a.row_upper;
        if (omitted > 0.17*(h.atol + h.rtol*lower_peak)) return false;
        if (!z.two) {
            std::fill_n(y,n,0.);
            return true;
        }
        if (a.upper/lo > 900) return false;
        if (!inv_diag) {
            inv_diag = array<double>(n);
            for (int i = 0; i < n; ++i) inv_diag[i] = 1/a.diagonal_entry(i);
        }
        auto* r = work.get();
        auto* p = r+n;
        auto* b = p+n;
        auto* w = b+n;
        for (int i = 0; i < n; ++i) y[i] = b1[i]*inv_diag[i];
        a.multiply(b,y,1.);
        for (int i = 0; i < n; ++i) {
            r[i] = b1[i]-b[i];
            w[i] = p[i] = r[i]*inv_diag[i];
        }
        double rz = inner(r,w,n);
        const int max_iters = std::min(176, std::max(12, int(2*std::sqrt(eta))));
        for (int k = 0; k <= max_iters; ++k) {
            if (k==0 || k%4==0 || k==max_iters) {
                const double tolerance = 0.55*(h.atol+h.rtol*max_abs(y,n))-omitted;
                if (tolerance > 0 && std::sqrt(inner(r,r,n))/lo <= tolerance) {
                    a.multiply(b,y,1.);
                    for (int i = 0; i < n; ++i) b[i] -= b1[i];
                    if (std::sqrt(inner(b,b,n))/lo <= tolerance) return true;
                }
            }
            if (!(rz > 0) || k==max_iters) break;
            a.multiply(b,p,1.);
            const double denom = inner(p,b,n);
            if (!(denom > 0)) break;
            const double alpha = rz/denom;
            for (int i = 0; i < n; ++i) {
                y[i] += alpha*p[i];
                r[i] -= alpha*b[i];
                w[i] = r[i]*inv_diag[i];
            }
            const double next = inner(r,w,n);
            const double beta = next/rz;
            rz = next;
            for (int i = 0; i < n; ++i) p[i] = w[i]+beta*p[i];
        }
        ++equilibrium_failures;
        return false;
    }

    void solve(const double* b0, const double* b1, double* y) {
        if (!coefficients.maxj) {
            for (int i = 0; i < n; ++i) y[i] = b0[i] + h.t*b1[i];
            return;
        }
        if (constant(b0, b1, y)) return;
        if (h.t*a.row_upper <= 0.8 && taylor(b0, b1, y)) return;
        const auto x = norms(b0, n), z = norms(b1, n);
        if (equilibrium(b1,x,z,y)) return;
        if (h.rtol <= 1e-9 && n <= 256) {
            if (!wide) wide = array<long double>(5*std::size_t(n));
            evaluate(b0, b1, x, z, y, wide.get(), wide.get()+4*n);
            return;
        }
        if (try_krylov(b0,b1,x,z,y)) return;
        const double eta_limit = h.rtol >= 1e-5 ? 500. : (h.rtol >= 1e-8 ? 160. : 8.);
        if (x.two && z.two && h.t*a.row_upper <= eta_limit) {
            auto* arg = work.get()+4*n;
            a.multiply(arg, b0, -h.t);
            for (int i = 0; i < n; ++i) arg[i] += h.t*b1[i];
            const auto norm = norms(arg,n);
            const auto peak = a.use_diff ?
                series<double,false,true>(b0,arg,Norms{0,0},norm,y,work.get(),y,b0) :
                series<double,false,false>(b0,arg,Norms{0,0},norm,y,work.get(),y,b0);
            const auto roundoff = 7e-15*(1+eta)*std::sqrt(1+eta)*(x.inf+h.t*z.inf);
            if (roundoff <= 0.22*(h.atol+h.rtol*peak)) return;
        }
        const auto peak = evaluate(b0, b1, x, z, y, work.get(), y);
        if (h.rtol <= 1e-9 &&
            (x.inf + h.t*z.inf) > 1e6*(1e-3+peak) / std::sqrt(1 + eta)) {
            if (!wide) wide = array<long double>(5*std::size_t(n));
            evaluate(b0, b1, x, z, y, wide.get(), wide.get()+4*n);
        }
    }
};

} // namespace

int main() {
    send("READY\n", 6);
    const auto h = read_header();
    CSR a(h);
    auto b0 = array<double>(h.n), b1 = array<double>(h.n), y = array<double>(h.n);
    std::unique_ptr<Blocks> blocks;
    std::unique_ptr<Polynomial> poly;
    if (h.t != 0) {
        if (a.small_blocks) blocks = std::make_unique<Blocks>(a, h);
        else poly = std::make_unique<Polynomial>(h, a);
    }
    for (int request = 0; request < h.requests; ++request) {
        read_all(b0.get(), h.n);
        read_all(b1.get(), h.n);
        if (blocks) blocks->solve(b0.get(), b1.get(), y.get());
        if (poly) poly->solve(b0.get(), b1.get(), y.get());
        send(h.t == 0 ? b0.get() : y.get(), sizeof(double)*h.n);
    }
    // All protocol bytes were written directly; no stdio data are pending.
    _exit(0);
}
