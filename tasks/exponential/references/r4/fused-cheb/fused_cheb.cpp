// One vector-valued Clenshaw recurrence for exp(-tL)b0 + t phi1(-tL)b1.
// Mathematical basis, cost model and public search: ../SELECTION.md.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
using Vec = std::vector<double>;
using Wide = std::vector<long double>;

struct Options {
    double safety = 32, divisor = -1, endpoint = std::numeric_limits<double>::infinity();
    double occupancy = .5;
    int dia = 9, power = 4, pack = 16, slice = 8;
    bool trace = false, compact = true, cm = true, vector_rows = false;

    Options(int argc, char **argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::runtime_error("missing argument");
                return std::stod(argv[i]);
            };
            if (flag == "--safety") safety = value();
            else if (flag == "--divisor") divisor = value();
            else if (flag == "--endpoint") endpoint = value();
            else if (flag == "--occupancy") occupancy = value();
            else if (flag == "--dia") dia = int(value());
            else if (flag == "--power") power = int(value());
            else if (flag == "--pack") pack = int(value());
            else if (flag == "--slice") slice = int(value());
            else if (flag == "--cm") cm = true;
            else if (flag == "--no-cm") cm = false;
            else if (flag == "--compact") compact = true;
            else if (flag == "--full-dia") compact = false;
            else if (flag == "--vector-rows") vector_rows = true;
            else if (flag == "--serial-rows") vector_rows = false;
            else if (flag == "--trace") trace = true;
            else throw std::runtime_error("unknown parameter");
        }
        if (!(safety > 1 && (divisor == -1 || divisor >= 0) && endpoint >= 0 && occupancy > 0 && occupancy <= 1
              && dia >= 0 && dia <= 32 && power >= 0 && power <= 8 && pack >= 0
              && (slice == 0 || slice == 8 || slice == 16)))
            throw std::runtime_error("invalid parameters");
    }
};

template<class T> void receive(T *target, size_t count) {
    char *p = reinterpret_cast<char *>(target);
    for (size_t left = count * sizeof(T); left;) {
        const ssize_t got = ::read(STDIN_FILENO, p, left);
        if (got <= 0) throw std::runtime_error("incomplete input");
        p += got;
        left -= got;
    }
}

void send(const void *buf, size_t left) {
    const char *p = static_cast<const char *>(buf);
    while (left) {
        const ssize_t done = ::write(STDOUT_FILENO, p, left);
        if (done <= 0) throw std::runtime_error("incomplete output");
        p += done;
        left -= done;
    }
}

struct Session {
    int n, nnz, requests;
    double t, atol, rtol;
    std::unique_ptr<uint64_t[]> ptr;
    std::unique_ptr<int[]> col;
    std::unique_ptr<double[]> val;
    double bound = 0;
    bool diagonal = true;

    explicit Session(const Options &opt) {
        char magic[8];
        uint32_t len;
        receive(magic, 8);
        receive(&len, 1);
        if (std::memcmp(magic, "FAMEXP2\n", 8) || !len || len > 4096)
            throw std::runtime_error("invalid header");
        std::string text(len, ' ');
        receive(text.data(), len);
        auto field = [&](const std::string &key) {
            size_t pos = text.find('"' + key + '"');
            if (pos == std::string::npos || (pos = text.find(':', pos)) == std::string::npos)
                throw std::runtime_error("missing header field");
            return std::strtod(text.c_str() + pos + 1, nullptr);
        };
        n = int(field("n"));
        nnz = int(field("nnz"));
        requests = int(field("requests"));
        t = field("t");
        atol = field("atol");
        rtol = field("rtol");
        if (n < 1 || n > 120000 || nnz < 0 || nnz > 1000000 ||
            (requests != 1 && requests != 16)) throw std::runtime_error("invalid dimensions");
        ptr.reset(new uint64_t[n + 1]);
        col.reset(new int[nnz]);
        val.reset(new double[nnz]);
        receive(ptr.get(), n + 1);
        receive(col.get(), nnz);
        receive(val.get(), nnz);
        if (t == 0 || nnz == 0) return;

        int width = 0;
        Vec weights;
        if (opt.power) weights.resize(n);
        for (int i = 0; i < n; ++i) {
            const int end = int(ptr[i + 1]);
            width = std::max(width, end - int(ptr[i]));
            double sum = 0;
            for (int k = int(ptr[i]); k < end; ++k) sum += std::abs(val[k]);
            if (end - int(ptr[i]) > 1 || (end != int(ptr[i]) && col[end - 1] != i))
                diagonal = false;
            bound = std::max(bound, sum);
            if (opt.power) weights[i] = sum;
        }
        if (!bound || diagonal) return;

        // Componentwise positive weights, including isolated or zero rows.
        // max_i (|L| v)_i/v_i is an upper bound, unlike a Rayleigh quotient.
        if (opt.power && (t * bound >= 128 || (requests > 1 && t * bound >= 4))) {
            Vec next(n);
            const double scale = bound;
            for (int it = 0; it < opt.power; ++it) {
                for (double &v : weights) v = std::max(v / scale, 1e-12);
                double upper = 0;
                for (int i = 0; i < n; ++i) {
                    double s = 0;
                    for (int k = int(ptr[i]); k < int(ptr[i + 1]); ++k)
                        s += std::abs(val[k]) * weights[col[k]];
                    next[i] = s;
                    upper = std::max(upper, s / weights[i]);
                }
                if (upper > 0) bound = std::min(bound, upper);
                weights.swap(next);
            }
        }
        bound *= 1 + (4 * width + 32) * std::numeric_limits<double>::epsilon();
    }
};

// With M = I - 2L/U, a = t U/2, both functions have nonnegative
// coefficients in the *unprimed* T_k basis. Norms are of the unscaled RHSs.
struct Series {
    int top;
    Vec f, q;
    Wide ef, eq;

    Series(double t, double upper) {
        const long double a = .5L * t * upper;
        top = int(std::ceil(12 * std::sqrt(a + 1) + 128));
        Wide ratio(top + 1), e(top + 1), h(top + 1);
        // Miller recurrence for consecutive I_k ratios, normalized at x=1.
        for (int k = top; k > 0; --k) ratio[k - 1] = a / (2 * k + a * ratio[k]);
        e[0] = 1;
        long double sum = 1;
        for (int k = 1; k <= top; ++k) {
            e[k] = e[k - 1] * ratio[k - 1];
            sum += 2 * e[k];
        }
        e[0] /= sum;
        for (int k = 1; k <= top; ++k) e[k] *= 2 / sum;

        // a (1-x) Q = 1-F. Recur on h[k-1]-h[k] to avoid subtracting
        // neighboring positive coefficients at large a. k=1 has a T_0 term.
        long double diff = 0;
        for (int k = top; k >= 2; --k) {
            diff += 2 * e[k] / a;
            h[k - 1] = h[k] + diff;
        }
        h[0] = e[1] / a + h[1] - h[2] / 2;
        f.resize(top + 1);
        q.resize(top + 1);
        ef.resize(top + 2);
        eq.resize(top + 2);
        for (int k = top; k >= 0; --k) {
            f[k] = double(e[k]);
            q[k] = double(t * h[k]);
            ef[k] = ef[k + 1] + e[k];
            eq[k] = eq[k + 1] + t * h[k];
        }
    }

    long double tail(int degree, double n0, double n1) const {
        // Symmetric PSD and spec(M) subset [-1,1] imply ||T_k(M)||_2 <= 1.
        return ef[degree + 1] * n0 + eq[degree + 1] * n1;
    }

    int degree(double n0, double n1, double target) const {
        int lo = 0, hi = top;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (tail(mid, n0, n1) <= target) hi = mid;
            else lo = mid + 1;
        }
        return lo;
    }
};

struct Diagonals {
    std::vector<int> offset;
    std::vector<Vec> columns;
    std::vector<const double *> plane;
    int pad = 0;
    bool compact = false;

    // When values on opposite diagonals are exactly equal, store one
    // array and read it at two different offsets. Check before discarding.
    bool symmetric(const Session &s, const std::vector<int> &index) {
        for (int delta : offset) {
            if (delta < 0) continue;
            const int pos = index[s.n + delta], neg = index[s.n - delta];
            if (neg < 0) return false;
            columns[pos].assign(s.n + delta, 0.);
            plane[pos] = columns[pos].data() + delta;
            plane[neg] = columns[pos].data();
        }
        int unmatched = 0;
        for (int i = 0; i < s.n; ++i) {
            for (int k = int(s.ptr[i]); k < int(s.ptr[i + 1]); ++k) {
                const int delta = s.col[k] - i;
                const int slot = index[delta + s.n];
                if (delta >= 0) {
                    columns[slot][s.col[k]] = s.val[k];
                    unmatched += delta && s.val[k] != 0;
                } else {
                    if (!plane[slot] || plane[slot][i] != s.val[k]) return false;
                    unmatched -= s.val[k] != 0;
                }
            }
        }
        return unmatched == 0;
    }

    // Any matrix with a sufficiently compact set of offsets can use DIA.
    // All entries are inspected, including the edges; no boundary assumption.
    void try_pack(const Session &s, const Options &opt, int products) {
        if (!opt.dia || products < opt.pack) return;
        std::vector<int> index(2 * s.n, -1);
        for (int i = 0; i < s.n; ++i) {
            for (int k = int(s.ptr[i]); k < int(s.ptr[i + 1]); ++k) {
                const int delta = s.col[k] - i;
                int &slot = index[delta + s.n];
                if (slot == -1) {
                    slot = int(offset.size());
                    offset.push_back(delta);
                    if (slot >= opt.dia || s.nnz < opt.occupancy * s.n * (slot + 1)) {
                        offset.clear();
                        return;
                    }
                }
            }
        }
        for (int delta : offset) pad = std::max(pad, std::abs(delta));
        columns.resize(offset.size());
        plane.resize(offset.size());
        compact = opt.compact && symmetric(s, index);
        if (compact) return;
        for (size_t h = 0; h < offset.size(); ++h) {
            columns[h].assign(s.n, 0.);
            plane[h] = columns[h].data();
        }
        for (int i = 0; i < s.n; ++i)
            for (int k = int(s.ptr[i]); k < int(s.ptr[i + 1]); ++k)
                columns[index[s.n + s.col[k] - i]][i] = s.val[k];
    }
};

struct Slices {
    int width = 0, padded = 0;
    std::vector<int> order, ptr, col;
    Vec val, rhs0, rhs1, answer;

    void try_pack(const Session &s, const Options &opt, int products) {
        const int c = opt.slice, n = s.n;
        if (!c || products < std::max(64, opt.pack) || s.nnz > 16 * n || s.t * s.bound < 4)
            return;
        const auto shorter = [&](int i, int j) {
            return s.ptr[i + 1] - s.ptr[i] < s.ptr[j + 1] - s.ptr[j];
        };
        // Optional Cuthill-McKee traversal, starting a new component at
        // each unseen vertex. Reorder within a window by row length next.
        if (opt.cm) {
            order.reserve(n);
            std::vector<char> visited(n);
            for (int i = 0; i < n; ++i) {
                if (visited[i]) continue;
                size_t cursor = order.size();
                visited[i] = 1;
                order.push_back(i);
                while (cursor < order.size()) {
                    const int v = order[cursor++];
                    const size_t start = order.size();
                    for (int k = int(s.ptr[v]); k < int(s.ptr[v + 1]); ++k) {
                        const int u = s.col[k];
                        if (!visited[u]) {
                            visited[u] = 1;
                            order.push_back(u);
                        }
                    }
                    std::sort(order.begin() + start, order.end(), shorter);
                }
            }
        } else {
            order.resize(n);
            std::iota(order.begin(), order.end(), 0);
        }
        constexpr int sigma = 256;
        for (int i = 0; i < n; i += sigma)
            std::stable_sort(order.begin() + i, order.begin() + std::min(n, i + sigma),
                             [&](int a, int b) { return shorter(b, a); });
        ptr.push_back(0);
        for (int i = 0; i < n; i += c) {
            const int first = order[i];
            const int max_len = int(s.ptr[first + 1] - s.ptr[first]);
            ptr.push_back(ptr.back() + c * max_len);
        }
        if (ptr.back() > 1.5 * s.nnz) return; // hubs: avoid excessive padding
        width = c;
        padded = (n + c - 1) / c * c;
        col.resize(ptr.back());
        val.resize(ptr.back());
        rhs0.resize(padded);
        rhs1.resize(padded);
        answer.resize(n);
        std::vector<int> inverse(n);
        for (int i = 0; i < n; ++i) inverse[order[i]] = i;
        for (int i = 0; i < n; ++i) {
            const int row = order[i];
            int at = ptr[i / c] + i % c;
            for (int k = int(s.ptr[row]); k < int(s.ptr[row + 1]); ++k, at += c) {
                col[at] = inverse[s.col[k]];
                val[at] = s.val[k];
            }
        }
    }

    const double *original_order(const double *y) {
        if (!width) return y;
        for (int i = 0; i < int(order.size()); ++i) answer[order[i]] = y[i];
        return answer.data();
    }
};

class Action {
    const Session &s;
    const Options &opt;
    const int n;
    std::unique_ptr<Series> series;
    Diagonals dia;
    Slices sell;
    Vec w, v, diff;
    const double *b0 = nullptr, *b1 = nullptr;

    template<bool Endpoint>
    static inline void update(int i, double sum, double factor, double scale, double c0, double c1,
                              const double *x, double *out, double *d,
                              const double *rhs0, const double *rhs1) {
        const double z = c0 * rhs0[i] + c1 * rhs1[i];
        if constexpr (Endpoint) {
            // d_k = d_{k+1} + 2(M-I) w_{k+1} + z. At k=0 only the
            // difference, with (M-I) rather than 2(M-I), is the answer.
            d[i] = (d[i] + scale * sum) + z;
            out[i] = factor == 1 ? d[i] : x[i] + d[i];
        } else {
            out[i] = ((factor * x[i] - out[i]) + scale * sum) + z;
        }
    }

    template<bool Endpoint>
    void csr(const double *__restrict x, double *__restrict out, double *__restrict d,
             double factor, double scale, double c0, double c1) const {
        const auto *p = s.ptr.get();
        const auto *j = s.col.get();
        const auto *a = s.val.get();
        if (opt.vector_rows && s.nnz > 16 * n) {
            for (int i = 0; i < n; ++i) {
                double sum = 0;
                #pragma omp simd reduction(+:sum)
                for (int k = int(p[i]); k < int(p[i + 1]); ++k) sum += a[k] * x[j[k]];
                update<Endpoint>(i, sum, factor, scale, c0, c1, x, out, d, b0, b1);
            }
            return;
        }
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int k = int(p[i]); k < int(p[i + 1]); ++k) sum += a[k] * x[j[k]];
            update<Endpoint>(i, sum, factor, scale, c0, c1, x, out, d, b0, b1);
        }
    }

    template<bool Endpoint, int D>
    void diagonal_step(const double *__restrict x, double *__restrict out, double *__restrict d,
                       double factor, double scale, double c0, double c1) const {
        // Padded x covers all zero-filled fringe entries. Fixed widths let
        // the compiler vectorize across rows, including both RHS updates.
        const int width = D ? D : int(dia.offset.size());
        const double *a[D ? D : 32], *u[D ? D : 32];
        for (int h = 0; h < width; ++h) {
            a[h] = dia.plane[h];
            u[h] = x + dia.offset[h];
        }
        #pragma omp simd
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int h = 0; h < width; ++h) sum += a[h][i] * u[h][i];
            update<Endpoint>(i, sum, factor, scale, c0, c1, x, out, d, b0, b1);
        }
    }

    template<bool Endpoint, int C>
    void sliced_step(const double *__restrict x, double *__restrict out, double *__restrict d,
                     double factor, double scale, double c0, double c1) const {
        const int *j = sell.col.data(), *p = sell.ptr.data();
        const double *a = sell.val.data();
        for (int row = 0; row < n; row += C) {
            alignas(64) double sum[C] = {};
            for (int k = p[row / C]; k < p[row / C + 1]; k += C) {
                #pragma omp simd
                for (int lane = 0; lane < C; ++lane)
                    sum[lane] += a[k + lane] * x[j[k + lane]];
            }
            #pragma omp simd
            for (int lane = 0; lane < C; ++lane)
                update<Endpoint>(row + lane, sum[lane], factor, scale, c0, c1, x, out, d, b0, b1);
        }
    }

    template<bool Endpoint>
    double *clenshaw(int degree) {
        double *x = w.data() + dia.pad;
        double *out = v.data() + dia.pad;
        double *d = diff.data();
        const double f = series->f[degree], q = series->q[degree];
        for (int i = 0; i < n; ++i) x[i] = f * b0[i] + q * b1[i];
        if (!degree) return x;
        if constexpr (Endpoint) std::copy_n(x, n, d);
        else std::fill_n(out, n, 0.);
        for (int k = degree - 1; k >= 0; --k) {
            const double factor = k ? 2.0 : 1.0;
            const double scale = -2 * factor / s.bound;
            const double c0 = series->f[k], c1 = series->q[k];
            switch (dia.offset.size()) {
            case 0:
                if (sell.width == 8) sliced_step<Endpoint, 8>(x, out, d, factor, scale, c0, c1);
                else if (sell.width == 16) sliced_step<Endpoint, 16>(x, out, d, factor, scale, c0, c1);
                else csr<Endpoint>(x, out, d, factor, scale, c0, c1);
                break;
            case 3: diagonal_step<Endpoint, 3>(x, out, d, factor, scale, c0, c1); break;
            case 5: diagonal_step<Endpoint, 5>(x, out, d, factor, scale, c0, c1); break;
            case 7: diagonal_step<Endpoint, 7>(x, out, d, factor, scale, c0, c1); break;
            case 9: diagonal_step<Endpoint, 9>(x, out, d, factor, scale, c0, c1); break;
            default: diagonal_step<Endpoint, 0>(x, out, d, factor, scale, c0, c1); break;
            }
            std::swap(x, out);
        }
        return x;
    }

public:
    Action(const Session &s, const Options &opt) : s(s), opt(opt), n(s.n) {
        if (s.bound && !s.diagonal) {
            series = std::make_unique<Series>(s.t, s.bound);
            const int work = s.requests * series->degree(1, 1, s.rtol / opt.safety);
            dia.try_pack(s, opt, work);
            if (dia.offset.empty()) sell.try_pack(s, opt, work);
            v.resize(std::max(n + 2 * dia.pad, sell.padded));
            if (s.t * s.bound >= opt.endpoint) diff.resize(std::max(n, sell.padded));
        }
        w.resize(std::max(n + 2 * dia.pad, sell.padded));
        if (opt.trace) std::fprintf(stderr, "eta=%.8g dia=%zu compact=%d slice=%d endpoint=%d\n",
                                    s.t * s.bound, dia.offset.size(), dia.compact, sell.width, !diff.empty());
    }

    const double *apply(const double *rhs0, const double *rhs1) {
        b0 = rhs0;
        b1 = rhs1;
        if (!s.bound) {
            for (int i = 0; i < n; ++i) w[i] = b0[i] + s.t * b1[i];
            return w.data();
        }
        if (s.diagonal) {
            for (int i = 0; i < n; ++i) {
                const double z = s.ptr[i] == s.ptr[i + 1] ? 0 : s.t * s.val[s.ptr[i]];
                const double phi = z ? -std::expm1(-z) / z : 1;
                w[i] = std::exp(-z) * b0[i] + (s.t * phi) * b1[i];
            }
            return w.data();
        }

        if (sell.width) {
            for (int i = 0; i < n; ++i) {
                sell.rhs0[i] = b0[sell.order[i]];
                sell.rhs1[i] = b1[sell.order[i]];
            }
            b0 = sell.rhs0.data();
            b1 = sell.rhs1.data();
        }
        double n0 = 0, n1 = 0, m0 = 0, m1 = 0;
        #pragma omp simd reduction(+:n0,n1) reduction(max:m0,m1)
        for (int i = 0; i < n; ++i) {
            n0 += b0[i] * b0[i];
            n1 += b1[i] * b1[i];
            m0 = std::max(m0, std::abs(b0[i]));
            m1 = std::max(m1, std::abs(b1[i]));
        }
        n0 = std::sqrt(n0);
        n1 = std::sqrt(n1);
        // A dominant initial state can be strongly damped over long intervals.
        // Start at the absolute budget in that case to avoid a second pass.
        double divisor = opt.divisor;
        if (divisor < 0) {
            const double eta = s.t * s.bound;
            divisor = eta <= 1 ? 1 : eta <= 16 ? 4 : (m0 >= s.t * m1 ? 0 : 64);
        }
        const double scale = divisor ? std::max(m0, s.t * m1) / divisor : 0;
        int degree = series->degree(n0, n1, (s.atol + s.rtol * scale) / opt.safety);
        for (;;) {
            double *result = diff.empty() ? clenshaw<false>(degree) : clenshaw<true>(degree);
            if (opt.trace) std::fprintf(stderr, "degree=%d\n", degree);
            const double err = double(series->tail(degree, n0, n1));
            if (err * opt.safety <= s.atol) return sell.original_order(result);
            double mag = 0;
            #pragma omp simd reduction(max:mag)
            for (int i = 0; i < n; ++i) mag = std::max(mag, std::abs(result[i]));
            const double lower = std::max(0., mag - err);
            if (err * opt.safety <= s.atol + s.rtol * lower) return sell.original_order(result);
            // An unexpectedly damped/cancelling output needs a tighter degree.
            const int corrected = series->degree(n0, n1, s.atol / opt.safety);
            if (corrected <= degree) return sell.original_order(result);
            degree = corrected;
        }
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        const Options opt(argc, argv);
        send("READY\n", 6);
        const Session s(opt);
        Action solve(s, opt);
        std::unique_ptr<double[]> b0(new double[s.n]), b1(new double[s.n]);
        for (int j = 0; j < s.requests; ++j) {
            receive(b0.get(), s.n);
            receive(b1.get(), s.n);
            send(solve.apply(b0.get(), b1.get()), sizeof(double) * s.n);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "fused-cheb: %s\n", e.what());
        return 1;
    }
}
