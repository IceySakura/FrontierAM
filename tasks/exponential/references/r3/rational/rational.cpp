// Repeated-pole symmetric Lanczos for a constant-source propagation problem.
// The numerical method, identities and tuning protocol are in SELECTION.md.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::vector<double>;

// The exponential image ships SuiteSparse 5 runtime libraries without headers.
// Use the public CHOLMOD_INT / CHOLMOD_REAL / CHOLMOD_DOUBLE ABI as in the
// human candidate. Only the documented prefix of the symbolic factor is read.
extern "C" {
struct Sparse {
    size_t rows, cols, nzmax;
    void *p, *i, *nz, *x, *z;
    int stype, itype, xtype, dtype, sorted, packed;
};
struct Dense {
    size_t rows, cols, nzmax, d;
    void *x, *z;
    int xtype, dtype;
};
struct Factor {
    size_t n, minor;
    void *perm, *col_count;
};
int cholmod_start(void *);
int cholmod_finish(void *);
Factor *cholmod_analyze(Sparse *, void *);
int cholmod_factorize(Sparse *, Factor *, void *);
int cholmod_change_factor(int, int, int, int, int, Factor *, void *);
int cholmod_solve2(int, Factor *, Dense *, Sparse *, Dense **, Sparse **, Dense **, Dense **, void *);
int cholmod_free_factor(Factor **, void *);
int cholmod_free_dense(Dense **, void *);
void dstev_(const char *, const int *, double *, double *, double *, const int *, double *, int *);
}

struct Options {
    double shift = 12, iterative_shift = 64, short_interval = 128;
    double fill = 64, entries = 32e6, flops = 24e9;
    double stop = .01, inner = 1e-4, floor = 2e-15;
    int stride = 2, checks = 1, start = 4;
    bool simplicial = false, refine = false, trace = false;

    Options(int argc, char **argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            auto number = [&] {
                if (++i == argc) throw std::runtime_error("missing numerical option");
                return std::stod(argv[i]);
            };
            if (arg == "--shift") shift = number();
            else if (arg == "--iterative-shift") iterative_shift = number();
            else if (arg == "--short") short_interval = number();
            else if (arg == "--fill") fill = number();
            else if (arg == "--entries") entries = number();
            else if (arg == "--flops") flops = number();
            else if (arg == "--stop") stop = number();
            else if (arg == "--inner") inner = number();
            else if (arg == "--floor") floor = number();
            else if (arg == "--stride") stride = int(number());
            else if (arg == "--checks") checks = int(number());
            else if (arg == "--start") start = int(number());
            else if (arg == "--simplicial") simplicial = true;
            else if (arg == "--refine") refine = true;
            else if (arg == "--trace") trace = true;
            else throw std::runtime_error("unknown option: " + arg);
        }
        if (!(shift > 0 && iterative_shift > 0 && short_interval >= 0 && fill > 0
              && entries > 0 && flops > 0 && stop > 0 && inner > 0 && floor > 0
              && stride > 0 && checks > 0 && start > 0))
            throw std::runtime_error("invalid tuning parameters");
    }
};

template<class T> void read(T *buf, size_t n) {
    if (n && std::fread(buf, sizeof(T), n, stdin) != n)
        throw std::runtime_error("short input");
}

double field(const std::string &json, const std::string &key) {
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos || (pos = json.find(':', pos)) == std::string::npos)
        throw std::runtime_error("missing header field");
    return std::stod(json.substr(pos + 1));
}

double dot(const Vec &x, const Vec &y) {
    double s = 0;
    #pragma omp simd reduction(+:s)
    for (size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

double norm(const Vec &x) { return std::sqrt(dot(x, x)); }

struct Problem {
    int n, requests;
    double t, rtol, atol, eta = 0;
    std::vector<int> ptr, ind;
    Vec val, diag;
    bool diagonal = true;

    Problem() {
        char magic[8];
        uint32_t length;
        read(magic, 8);
        read(&length, 1);
        if (std::memcmp(magic, "FAMEXP2\n", 8) || !length || length > 4096)
            throw std::runtime_error("bad FAMEXP2 header");
        std::string json(length, '\0');
        read(json.data(), length);
        n = int(field(json, "n"));
        const int nnz = int(field(json, "nnz"));
        requests = int(field(json, "requests"));
        t = field(json, "t");
        rtol = field(json, "rtol");
        atol = field(json, "atol");
        std::vector<uint64_t> offsets(n + 1);
        ind.resize(nnz);
        val.resize(nnz);
        diag.resize(n);
        read(offsets.data(), offsets.size());
        read(ind.data(), nnz);
        read(val.data(), nnz);
        ptr.assign(offsets.begin(), offsets.end());
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
                s += std::abs(val[k]);
                if (ind[k] == i) diag[i] = val[k];
                else if (val[k] != 0) diagonal = false;
            }
            eta = std::max(eta, t * s);
        }
    }

    // y = a L x + b x. Keep original binary64 entries for residual checks.
    void multiply(const Vec &x, Vec &y, double a, double b) const {
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) s += val[k] * x[ind[k]];
            y[i] = a * s + b * x[i];
        }
    }
};

// One factor and solve workspace for the entire session. Avoid a numeric
// allocation until the symbolic fill and operation counts are affordable.
class Operator {
    const Problem &a;
    const Options &opt;
    alignas(std::max_align_t) unsigned char common[32768]{};
    Factor *factor = nullptr;
    Dense *sol = nullptr, *work = nullptr, *extra = nullptr;
    Vec inv_diag, r, p, ap, correction;
    double tol;

    void setup() {
        std::vector<int> col(a.n + 1), row;
        Vec val;
        row.reserve(a.val.size() / 2 + a.n);
        val.reserve(row.capacity());
        const double gamma = a.t / d;
        for (int j = 0; j < a.n; ++j) {
            // The upper triangle of a symmetric CSR is its lower CSC.
            row.push_back(j);
            val.push_back(std::fma(gamma, a.diag[j], 1.0));
            for (int k = a.ptr[j]; k < a.ptr[j + 1]; ++k) {
                if (a.ind[k] > j && a.val[k] != 0) {
                    row.push_back(a.ind[k]);
                    val.push_back(gamma * a.val[k]);
                }
            }
            col[j + 1] = int(row.size());
        }
        const auto n = size_t(a.n);
        Sparse mat{n, n, row.size(), col.data(), row.data(), nullptr, val.data(),
                   nullptr, -1, 0, 1, 0, 1, 1};
        factor = cholmod_analyze(&mat, common);
        if (!factor || !factor->col_count) throw std::runtime_error("symbolic Cholesky failed");
        const auto count = static_cast<const int *>(factor->col_count);
        double entries = 0, flops = 0;
        for (int i = 0; i < a.n; ++i) {
            entries += count[i];
            flops += double(count[i]) * count[i];
        }
        if (opt.trace) std::fprintf(stderr, "fill %.2f nnz %.0f work %.0f\n",
                                    entries / row.size(), entries, flops);
        if (entries > opt.fill * row.size() || entries > opt.entries || flops > opt.flops) {
            cholmod_free_factor(&factor, common);
            d = opt.iterative_shift;
            inv_diag.resize(a.n);
            p.resize(a.n);
            ap.resize(a.n);
            for (int i = 0; i < a.n; ++i) inv_diag[i] = 1 / (1 + (a.t / d) * a.diag[i]);
        } else {
            if (!cholmod_factorize(&mat, factor, common) || factor->minor != n)
                throw std::runtime_error("numeric Cholesky failed");
            if (opt.simplicial && !cholmod_change_factor(1, 1, 0, 1, 1, factor, common))
                throw std::runtime_error("factor conversion failed");
        }
    }

    void direct(const Vec &rhs, Vec &x) {
        const auto n = size_t(a.n);
        Dense b{n, 1, n, n, const_cast<double *>(rhs.data()), nullptr, 1, 0};
        if (!cholmod_solve2(0, factor, &b, nullptr, &sol, nullptr, &work, &extra, common))
            throw std::runtime_error("shifted solve failed");
        std::memcpy(x.data(), sol->x, n * sizeof(double));
    }

    // Compute b - (I+tL/d)x in extended precision, not from the CG recurrence
    // or a second copy of the already rounded entries of the shifted matrix.
    double residual(const Vec &rhs, const Vec &x) {
        const long double gamma = static_cast<long double>(a.t) / d;
        for (int i = 0; i < a.n; ++i) {
            long double sum = 0;
            for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k)
                sum += static_cast<long double>(a.val[k]) * x[a.ind[k]];
            r[i] = (static_cast<long double>(rhs[i]) - x[i]) - gamma * sum;
        }
        return norm(r);
    }

    void pcg(const Vec &rhs, Vec &x) {
        const double bound = tol * norm(rhs);
        std::fill(x.begin(), x.end(), 0.);
        if (bound == 0) return;
        r = rhs;
        double prev = 0;
        for (int j = 0; j < 1600; ++j) {
            double rz = 0;
            #pragma omp simd reduction(+:rz)
            for (int i = 0; i < a.n; ++i) rz += inv_diag[i] * r[i] * r[i];
            const double beta = prev == 0 ? 0 : rz / prev;
            for (int i = 0; i < a.n; ++i) p[i] = inv_diag[i] * r[i] + beta * p[i];
            a.multiply(p, ap, a.t / d, 1);
            const double pap = dot(p, ap);
            if (!(pap > 0)) throw std::runtime_error("CG breakdown");
            const double alpha = rz / pap;
            double rr = 0;
            #pragma omp simd reduction(+:rr)
            for (int i = 0; i < a.n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                rr += r[i] * r[i];
            }
            prev = rz;
            if (rr <= bound * bound) {
                if (residual(rhs, x) <= bound) return;
                prev = 0; // residual replacement: restart with the true residual
            }
        }
        throw std::runtime_error("shifted PCG did not converge");
    }

public:
    double d;
    Operator(const Problem &a, const Options &opt)
        : a(a), opt(opt), r(a.n), tol(std::max(opt.floor, opt.inner * a.rtol)),
          d(a.eta > opt.short_interval && !a.diagonal ? opt.shift : 0) {
        if (!cholmod_start(common)) throw std::runtime_error("CHOLMOD initialization failed");
        if (d) setup();
        if (opt.trace) std::fprintf(stderr, "eta %.6g d %.6g method %s\n",
                                    a.eta, d, !d ? "plain" : (factor ? "direct" : "pcg"));
    }
    Operator(const Operator &) = delete;
    Operator &operator=(const Operator &) = delete;
    ~Operator() {
        if (sol) cholmod_free_dense(&sol, common);
        if (work) cholmod_free_dense(&work, common);
        if (extra) cholmod_free_dense(&extra, common);
        if (factor) cholmod_free_factor(&factor, common);
        cholmod_finish(common);
    }

    void apply(const Vec &rhs, Vec &x) {
        if (!d) return a.multiply(rhs, x, a.t, 0);
        if (!factor) return pcg(rhs, x);
        direct(rhs, x);
        if (opt.refine && a.rtol <= 1e-10 && residual(rhs, x) > tol * norm(rhs)) {
            correction.resize(a.n);
            direct(r, correction);
            for (int i = 0; i < a.n; ++i) x[i] += correction[i];
        }
    }
};

double phi(double x) { return x == 0 ? 1 : -std::expm1(-x) / x; }

// With a finite pole, accumulate p + (h(Q)-I)(p-b0) rather than subtracting
// the heavily damped modes from b0. Stable at both ends of spec(Q) in [0,1].
double function(double theta, double d) {
    if (!d) return phi(std::max(theta, 0.));
    if (theta <= 0) return 0;
    if (theta >= 1) return d - 1;
    const double gap = 1 - theta;
    const double x = d * gap / theta;
    if (theta < .5) return (theta - std::exp(-x)) / gap;
    return -std::expm1(-x) / gap - 1;
}

Vec project(const Vec &alpha, const Vec &beta, double scale, double d) {
    const int m = int(alpha.size());
    Vec eig(alpha), off(beta), v(m * m), work(2 * m), coeff(m);
    int info;
    dstev_("V", &m, eig.data(), off.data(), v.data(), &m, work.data(), &info);
    if (info) throw std::runtime_error("tridiagonal eigensolve failed");
    for (int j = 0; j < m; ++j) {
        const double f = scale * v[j * m] * function(eig[j], d);
        for (int k = 0; k < m; ++k) coeff[k] += f * v[j * m + k];
    }
    return coeff;
}

Vec action(const Problem &a, Operator &op, const Options &opt, const Vec &b0, const Vec &b1) {
    if (!a.t) return b0;
    Vec base(a.n), q(a.n);
    if (a.diagonal) {
        for (int i = 0; i < a.n; ++i) {
            const double x = a.t * a.diag[i];
            base[i] = std::exp(-x) * b0[i] + a.t * phi(x) * b1[i];
        }
        return base;
    }
    if (op.d) {
        for (int i = 0; i < a.n; ++i) q[i] = b0[i] + (a.t / op.d) * b1[i];
        op.apply(q, base);
        for (int i = 0; i < a.n; ++i) q[i] = base[i] - b0[i];
    } else {
        base = b0;
        op.apply(b0, q);
        for (int i = 0; i < a.n; ++i) q[i] = a.t * b1[i] - q[i];
    }
    const double rho = norm(q);
    if (rho == 0) return base;
    for (double &x : q) x /= rho;
    std::vector<Vec> basis;
    basis.push_back(std::move(q));
    Vec alpha, beta, previous, y;
    int consecutive = 0;
    constexpr int max_m = 256;
    for (int j = 0; j < max_m; ++j) {
        const int m = j + 1;
        Vec z(a.n);
        const Vec &v = basis[j];
        op.apply(v, z);
        const double aj = dot(v, z);
        const double bj = j ? beta.back() : 0;
        const Vec &u = j ? basis[j - 1] : v;
        double zz = 0;
        #pragma omp simd reduction(+:zz)
        for (int i = 0; i < a.n; ++i) {
            z[i] -= aj * v[i] + bj * u[i];
            zz += z[i] * z[i];
        }
        const double next = std::sqrt(zz);
        alpha.push_back(aj);
        beta.push_back(next);
        const bool done = next <= 8 * std::numeric_limits<double>::epsilon()
                                  * std::max(1., std::abs(aj));
        if (done || (m >= opt.start && (m - opt.start) % opt.stride == 0)) {
            const Vec c = project(alpha, beta, rho, op.d);
            y = base;
            for (int k = 0; k < m; ++k) {
                const Vec &w = basis[k];
                #pragma omp simd
                for (int i = 0; i < a.n; ++i) y[i] += c[k] * w[i];
            }
            if (!previous.empty()) {
                double diff = 0, mag = 0;
                #pragma omp simd reduction(max:diff,mag)
                for (int i = 0; i < a.n; ++i) {
                    diff = std::max(diff, std::abs(y[i] - previous[i]));
                    mag = std::max(mag, std::abs(y[i]));
                }
                const double target = opt.stop * (a.atol + a.rtol * mag);
                consecutive = diff <= target ? consecutive + 1 : 0;
            }
            if (done || consecutive >= opt.checks) {
                if (opt.trace) std::fprintf(stderr, "m %d\n", m);
                return y;
            }
            previous.swap(y);
        }
        for (double &x : z) x /= next;
        basis.push_back(std::move(z));
    }
    throw std::runtime_error("projection did not converge");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const Options opt(argc, argv);
        std::puts("READY");
        std::fflush(stdout);
        const Problem a;
        Operator op(a, opt);
        Vec b0(a.n), b1(a.n);
        for (int j = 0; j < a.requests; ++j) {
            read(b0.data(), a.n);
            read(b1.data(), a.n);
            const Vec y = action(a, op, opt, b0, b1);
            if (std::fwrite(y.data(), sizeof(double), a.n, stdout) != size_t(a.n)
                || std::fflush(stdout)) throw std::runtime_error("output error");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "rational: %s\n", e.what());
        return 1;
    }
}
