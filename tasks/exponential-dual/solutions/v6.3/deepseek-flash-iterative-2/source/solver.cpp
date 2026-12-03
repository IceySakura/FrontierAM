#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <Eigen/Dense>

namespace {

bool read_exact(void* destination, size_t bytes) {
    auto* out = static_cast<unsigned char*>(destination);
    while (bytes != 0) {
        const ssize_t got = ::read(STDIN_FILENO, out, bytes);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        out += static_cast<size_t>(got);
        bytes -= static_cast<size_t>(got);
    }
    return true;
}

bool write_all(const void* source, size_t bytes) {
    const auto* in = static_cast<const unsigned char*>(source);
    while (bytes != 0) {
        const ssize_t put = ::write(STDOUT_FILENO, in, bytes);
        if (put < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (put == 0) return false;
        in += static_cast<size_t>(put);
        bytes -= static_cast<size_t>(put);
    }
    return true;
}

bool read_string(std::string& out, size_t bytes) {
    out.resize(bytes);
    return bytes == 0 || read_exact(out.data(), bytes);
}

template <class T>
bool read_vector(std::vector<T>& out, size_t count) {
    out.resize(count);
    return count == 0 || read_exact(out.data(), count * sizeof(T));
}

struct Metadata {
    uint32_t n = 0;
    uint64_t nnz = 0;
    uint32_t requests = 0;
    double t = 0.0;
    double rtol = 0.0;
    double atol = 0.0;
};

bool find_json_number(const std::string& json, const std::string& key, double& value) {
    const std::string needle = "\"" + key + "\"";
    size_t at = json.find(needle);
    if (at == std::string::npos) return false;
    at = json.find(':', at + needle.size());
    if (at == std::string::npos) return false;
    ++at;
    while (at < json.size() && (json[at] == ' ' || json[at] == '\t')) ++at;
    const char* first = json.data() + at;
    const char* last = json.data() + json.size();
    char* end = nullptr;
    errno = 0;
    value = std::strtod(first, &end);
    return end != first && end <= last && errno != ERANGE;
}

bool parse_metadata(const std::string& json, Metadata& meta) {
    double n = 0.0, nnz = 0.0, requests = 0.0;
    if (!find_json_number(json, "n", n) ||
        !find_json_number(json, "nnz", nnz) ||
        !find_json_number(json, "requests", requests) ||
        !find_json_number(json, "t", meta.t) ||
        !find_json_number(json, "rtol", meta.rtol) ||
        !find_json_number(json, "atol", meta.atol)) {
        return false;
    }
    if (!std::isfinite(n) || !std::isfinite(nnz) || !std::isfinite(requests) ||
        n < 1.0 || n > 120000.0 || nnz < 0.0 || nnz > 1000000.0 ||
        (requests != 1.0 && requests != 16.0) ||
        !std::isfinite(meta.t) || !std::isfinite(meta.rtol) ||
        !std::isfinite(meta.atol)) {
        return false;
    }
    meta.n = static_cast<uint32_t>(n);
    meta.nnz = static_cast<uint64_t>(nnz);
    meta.requests = static_cast<uint32_t>(requests);
    return true;
}

struct Csr {
    uint32_t n = 0;
    std::vector<uint64_t> indptr;
    std::vector<uint32_t> indices;
    std::vector<double> data;

    void multiply(const double* __restrict x, double* __restrict y) const {
        for (uint32_t row = 0; row < n; ++row) {
            const uint64_t begin = indptr[row];
            const uint64_t end = indptr[row + 1];
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            uint64_t p = begin;
            for (; p + 3 < end; p += 4) {
                s0 += data[p] * x[indices[p]];
                s1 += data[p + 1] * x[indices[p + 1]];
                s2 += data[p + 2] * x[indices[p + 2]];
                s3 += data[p + 3] * x[indices[p + 3]];
            }
            double sum = (s0 + s1) + (s2 + s3);
            for (; p < end; ++p) sum += data[p] * x[indices[p]];
            y[row] = sum;
        }
    }

    void multiply2(const double* __restrict x0, const double* __restrict x1,
                   double* __restrict y0, double* __restrict y1) const {
        for (uint32_t row = 0; row < n; ++row) {
            const uint64_t begin = indptr[row];
            const uint64_t end = indptr[row + 1];
            double a00 = 0.0, a01 = 0.0, a10 = 0.0, a11 = 0.0;
            double b00 = 0.0, b01 = 0.0, b10 = 0.0, b11 = 0.0;
            uint64_t p = begin;
            for (; p + 3 < end; p += 4) {
                const double d0 = data[p];
                const double d1 = data[p + 1];
                const double d2 = data[p + 2];
                const double d3 = data[p + 3];
                const uint32_t c0 = indices[p];
                const uint32_t c1 = indices[p + 1];
                const uint32_t c2 = indices[p + 2];
                const uint32_t c3 = indices[p + 3];
                a00 += d0 * x0[c0];
                a01 += d1 * x0[c1];
                a10 += d2 * x0[c2];
                a11 += d3 * x0[c3];
                b00 += d0 * x1[c0];
                b01 += d1 * x1[c1];
                b10 += d2 * x1[c2];
                b11 += d3 * x1[c3];
            }
            double sum0 = (a00 + a01) + (a10 + a11);
            double sum1 = (b00 + b01) + (b10 + b11);
            for (; p < end; ++p) {
                const double a = data[p];
                const uint32_t col = indices[p];
                sum0 += a * x0[col];
                sum1 += a * x1[col];
            }
            y0[row] = sum0;
            y1[row] = sum1;
        }
    }

};

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    long double sum = 0.0L;
    for (size_t i = 0; i < a.size(); ++i) sum += (long double)a[i] * b[i];
    return static_cast<double>(sum);
}

double dot_raw(const double* a, const double* b, uint32_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    double sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

double norm_raw(const double* a, uint32_t n) {
    return std::sqrt(std::max(0.0, dot_raw(a, a, n)));
}

long double exp_negative(long double x) {
    if (x > 11356.0L) return 0.0L;
    return std::exp(-x);
}

long double exp_target(long double t, long double x) {
    return exp_negative(t * x);
}

long double phi_target(long double t, long double x) {
    if (x == 0.0L) return t;
    const long double z = t * x;
    if (z > 11356.0L) return 1.0L / x;
    return -std::expm1(-z) / x;
}

std::vector<long double> chebyshev_coefficients(bool exponential,
                                                long double t,
                                                long double upper,
                                                uint32_t count) {
    std::vector<long double> theta(count), values(count);
    const long double pi = std::acos(-1.0L);
    for (uint32_t j = 0; j < count; ++j) {
        theta[j] = pi * (static_cast<long double>(j) + 0.5L) /
                   static_cast<long double>(count);
        const long double x = 0.5L * upper * (1.0L + std::cos(theta[j]));
        values[j] = exponential ? exp_target(t, x) : phi_target(t, x);
    }
    std::vector<long double> coeff(count, 0.0L);
    const long double scale = 2.0L / static_cast<long double>(count);
    for (uint32_t k = 0; k < count; ++k) {
        long double sum = 0.0L;
        for (uint32_t j = 0; j < count; ++j) {
            sum += values[j] *
                   std::cos(static_cast<long double>(k) * theta[j]);
        }
        coeff[k] = scale * sum;
    }
    coeff[0] *= 0.5L;
    return coeff;
}

long double eval_chebyshev(const std::vector<long double>& coeff, long double z) {
    long double b1 = 0.0L;
    long double b2 = 0.0L;
    for (size_t k = coeff.size(); k-- > 1;) {
        const long double b0 = 2.0L * z * b1 - b2 + coeff[k];
        b2 = b1;
        b1 = b0;
    }
    return z * b1 - b2 + coeff[0];
}

long double approximation_error(const std::vector<long double>& coeff,
                                bool exponential, long double t,
                                long double upper) {
    const uint32_t count = static_cast<uint32_t>(coeff.size());
    const uint32_t samples = std::max<uint32_t>(128, count * 8);
    const long double pi = std::acos(-1.0L);
    long double result = 0.0L;
    // Include both endpoints. Chebyshev interpolation errors can have a very
    // narrow endpoint oscillation that is invisible to midpoint-only checks;
    // here that endpoint is the nullspace and cannot be discarded.
    for (uint32_t j = 0; j <= samples; ++j) {
        const long double theta = pi * static_cast<long double>(j) /
                                  static_cast<long double>(samples);
        const long double z = std::cos(theta);
        const long double x = 0.5L * upper * (1.0L + z);
        const long double exact = exponential ? exp_target(t, x) : phi_target(t, x);
        result = std::max(result, std::abs(eval_chebyshev(coeff, z) - exact));
    }
    return result;
}

uint32_t next_polynomial_size(uint32_t current) {
    if (current < 4) return current + 1;
    if (current < 16) return current + 4;
    if (current < 32) return current + 8;
    if (current < 64) return current + 16;
    if (current < 128) return current + 32;
    if (current < 256) return current + 64;
    return current + std::max<uint32_t>(16, current / 8);
}

struct Block {
    size_t index_offset = 0;
    size_t vector_offset = 0;
    size_t eigenvalue_offset = 0;
    uint32_t size = 0;
};

bool jacobi_eigh(std::vector<double>& a, uint32_t dimension,
                 std::vector<double>& vectors, std::vector<double>& values) {
    vectors.assign(dimension * dimension, 0.0);
    for (uint32_t i = 0; i < dimension; ++i) vectors[i * dimension + i] = 1.0;
    for (uint32_t sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < dimension; ++p) {
            for (uint32_t q = p + 1; q < dimension; ++q) {
                off = std::max(off, std::abs(a[p * dimension + q]));
            }
        }
        if (off <= 2e-16) break;
        for (uint32_t p = 0; p < dimension; ++p) {
            for (uint32_t q = p + 1; q < dimension; ++q) {
                const double apq = a[p * dimension + q];
                if (std::abs(apq) <= 1e-18) continue;
                const double app = a[p * dimension + p];
                const double aqq = a[q * dimension + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) /
                                 (std::abs(tau) + std::hypot(1.0, tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t k = 0; k < dimension; ++k) {
                    const double akp = a[k * dimension + p];
                    const double akq = a[k * dimension + q];
                    a[k * dimension + p] = c * akp - s * akq;
                    a[k * dimension + q] = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < dimension; ++k) {
                    const double apk = a[p * dimension + k];
                    const double aqk = a[q * dimension + k];
                    a[p * dimension + k] = c * apk - s * aqk;
                    a[q * dimension + k] = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < dimension; ++k) {
                    const double vkp = vectors[k * dimension + p];
                    const double vkq = vectors[k * dimension + q];
                    vectors[k * dimension + p] = c * vkp - s * vkq;
                    vectors[k * dimension + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    values.resize(dimension);
    for (uint32_t i = 0; i < dimension; ++i) values[i] = a[i * dimension + i];
    return true;
}

struct Solver {
    Metadata meta;
    Csr matrix;
    bool direct_diagonal = false;
    bool direct_blocks = false;
    std::vector<Block> blocks;
    std::vector<uint32_t> block_indices;
    std::vector<double> block_vectors;
    std::vector<double> block_eigenvalues;
    std::vector<double> block_exp_weight;
    std::vector<double> block_phi_weight;
    std::vector<double> diagonal;
    std::vector<double> diagonal_exp;
    std::vector<double> diagonal_phi;
    double lambda_upper = 0.0;
    double lambda_bound = 0.0;

    uint32_t cached_size = 0;
    std::vector<double> cached_exp_coeff;
    std::vector<double> cached_phi_coeff;
    long double cached_exp_error = 0.0L;
    long double cached_phi_error = 0.0L;

    bool prepare() {
        if (matrix.n == 0) return false;
        if (meta.t == 0.0) return true;

        std::vector<size_t> parent(matrix.n);
        std::iota(parent.begin(), parent.end(), size_t{0});
        std::vector<uint32_t> component_size(matrix.n, 1);
        bool has_off_diagonal = false;
        auto root = [&](uint32_t x) {
            uint32_t r = x;
            while (parent[r] != r) r = static_cast<uint32_t>(parent[r]);
            while (parent[x] != x) {
                const uint32_t next = static_cast<uint32_t>(parent[x]);
                parent[x] = r;
                x = next;
            }
            return r;
        };
        auto unite = [&](uint32_t a, uint32_t b) {
            uint32_t ra = root(a), rb = root(b);
            if (ra == rb) return;
            if (component_size[ra] < component_size[rb]) std::swap(ra, rb);
            parent[rb] = ra;
            component_size[ra] += component_size[rb];
        };
        for (uint32_t row = 0; row < matrix.n; ++row) {
            for (uint64_t p = matrix.indptr[row]; p < matrix.indptr[row + 1]; ++p) {
                const uint32_t col = matrix.indices[p];
                if (col != row && matrix.data[p] != 0.0) {
                    has_off_diagonal = true;
                    unite(row, col);
                }
            }
        }

        if (!has_off_diagonal) {
            direct_diagonal = true;
            diagonal.assign(matrix.n, 0.0);
            diagonal_exp.resize(matrix.n);
            diagonal_phi.resize(matrix.n);
            for (uint32_t row = 0; row < matrix.n; ++row) {
                for (uint64_t p = matrix.indptr[row]; p < matrix.indptr[row + 1]; ++p) {
                    if (matrix.indices[p] == row) diagonal[row] += matrix.data[p];
                }
                const double value = std::max(0.0, diagonal[row]);
                diagonal_exp[row] = static_cast<double>(exp_target(meta.t, value));
                diagonal_phi[row] = static_cast<double>(phi_target(meta.t, value));
            }
            return true;
        }

        std::vector<int64_t> root_to_block(matrix.n, -1);
        uint32_t largest_component = 0;
        for (uint32_t i = 0; i < matrix.n; ++i) {
            const uint32_t r = root(i);
            if (root_to_block[r] < 0) {
                root_to_block[r] = static_cast<int64_t>(blocks.size());
                Block block;
                block.index_offset = block_indices.size();
                blocks.push_back(block);
            }
            Block& block = blocks[static_cast<size_t>(root_to_block[r])];
            block_indices.push_back(i);
            ++block.size;
            largest_component = std::max<uint32_t>(
                largest_component, component_size[r]);
        }

        if (largest_component <= 32 && blocks.size() > 1) {
            direct_blocks = true;
            for (Block& block : blocks) {
                const uint32_t m = block.size;
                std::vector<double> dense(m * m, 0.0);
                for (uint32_t j = 0; j < m; ++j) {
                    const uint32_t row = block_indices[block.index_offset + j];
                    for (uint64_t p = matrix.indptr[row]; p < matrix.indptr[row + 1]; ++p) {
                        const auto found = std::lower_bound(
                            block_indices.begin() + static_cast<std::ptrdiff_t>(block.index_offset),
                            block_indices.begin() + static_cast<std::ptrdiff_t>(block.index_offset + m),
                            matrix.indices[p]);
                        if (found != block_indices.begin() + static_cast<std::ptrdiff_t>(
                                          block.index_offset + m) &&
                            *found == matrix.indices[p]) {
                            const uint32_t local_col =
                                static_cast<uint32_t>(found -
                                    (block_indices.begin() +
                                     static_cast<std::ptrdiff_t>(block.index_offset)));
                            dense[j * m + local_col] += matrix.data[p];
                        }
                    }
                }
                block.vector_offset = block_vectors.size();
                block.eigenvalue_offset = block_eigenvalues.size();
                std::vector<double> eigenvectors, eigenvalues;
                jacobi_eigh(dense, m, eigenvectors, eigenvalues);
                block_vectors.insert(block_vectors.end(),
                                     eigenvectors.begin(), eigenvectors.end());
                for (uint32_t j = 0; j < m; ++j) {
                    const double value = std::max(0.0, eigenvalues[j]);
                    block_eigenvalues.push_back(value);
                    block_exp_weight.push_back(exp_target(meta.t, value));
                    block_phi_weight.push_back(phi_target(meta.t, value));
                }
            }
            return true;
        }

        std::vector<double> row_abs(matrix.n, 0.0);
        lambda_bound = 0.0;
        for (uint32_t row = 0; row < matrix.n; ++row) {
            long double sum = 0.0L;
            for (uint64_t p = matrix.indptr[row]; p < matrix.indptr[row + 1]; ++p) {
                sum += std::abs(matrix.data[p]);
            }
            row_abs[row] = static_cast<double>(sum);
            lambda_bound = std::max(lambda_bound, row_abs[row]);
        }
        // The row absolute-sum norm is a certificate that the entire spectrum
        // lies in the interpolation interval. A Ritz value alone is only a
        // lower bound; using it as the endpoint makes Chebyshev extrapolation
        // unstable for slowly converging extreme graph eigenvalues.
        lambda_upper = lambda_bound;
        return true;
    }

    bool build_polynomial(uint32_t count) {
        if (cached_size == count) return true;
        std::vector<long double> ce =
            chebyshev_coefficients(true, meta.t, lambda_upper, count);
        std::vector<long double> cp =
            chebyshev_coefficients(false, meta.t, lambda_upper, count);
        cached_exp_error = approximation_error(ce, true, meta.t, lambda_upper);
        cached_phi_error = approximation_error(cp, false, meta.t, lambda_upper);
        cached_exp_coeff.resize(count);
        cached_phi_coeff.resize(count);
        for (uint32_t j = 0; j < count; ++j) {
            cached_exp_coeff[j] = static_cast<double>(ce[j]);
            cached_phi_coeff[j] = static_cast<double>(cp[j]);
        }
        cached_size = count;
        return true;
    }

    static void clenshaw_two(const Csr& a, double upper,
                             const double* exp_coeff, const double* phi_coeff,
                             uint32_t count, const std::vector<double>& b0,
                             const std::vector<double>& b1,
                             std::vector<double>& result) {
        const uint32_t n = a.n;
        std::vector<double> e1(n, 0.0), e2(n, 0.0);
        std::vector<double> p1(n, 0.0), p2(n, 0.0);
        std::vector<double> ae(n), ap(n), ae2(n), ap2(n);
        const double s = 2.0 / upper;
        for (uint32_t k = count; k-- > 1;) {
            a.multiply2(e1.data(), p1.data(), ae.data(), ap.data());
            for (uint32_t i = 0; i < n; ++i) {
                ae2[i] = (2.0 * s) * ae[i] - 2.0 * e1[i] - e2[i]
                         + exp_coeff[k] * b0[i];
                ap2[i] = (2.0 * s) * ap[i] - 2.0 * p1[i] - p2[i]
                         + phi_coeff[k] * b1[i];
            }
            e2.swap(e1);
            e1.swap(ae2);
            p2.swap(p1);
            p1.swap(ap2);
        }
        a.multiply2(e1.data(), p1.data(), ae.data(), ap.data());
        result.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            const double ze = s * ae[i] - e1[i] - e2[i] + exp_coeff[0] * b0[i];
            const double zp = s * ap[i] - p1[i] - p2[i] + phi_coeff[0] * b1[i];
            result[i] = ze + zp;
        }
    }

    static void clenshaw_one(const Csr& a, double upper,
                             const double* coeff, uint32_t count,
                             const std::vector<double>& input,
                             std::vector<double>& result) {
        const uint32_t n = a.n;
        std::vector<double> t1(n, 0.0), t2(n, 0.0), at(n), next(n);
        const double s = 2.0 / upper;
        for (uint32_t k = count; k-- > 1;) {
            a.multiply(t1.data(), at.data());
            for (uint32_t i = 0; i < n; ++i) {
                next[i] = (2.0 * s) * at[i] - 2.0 * t1[i] - t2[i]
                          + coeff[k] * input[i];
            }
            t2.swap(t1);
            t1.swap(next);
        }
        a.multiply(t1.data(), at.data());
        result.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            result[i] = s * at[i] - t1[i] - t2[i] + coeff[0] * input[i];
        }
    }

    std::vector<double> evaluate_lanczos(
            const std::vector<std::vector<double>>& basis0,
            const std::vector<std::vector<double>>& basis1,
            const std::vector<double>& alpha,
            const std::vector<double>& beta,
            double b0norm, double b1norm) const {
        const uint32_t k = static_cast<uint32_t>(alpha.size());
        Eigen::MatrixXd tridiagonal = Eigen::MatrixXd::Zero(k, k);
        for (uint32_t i = 0; i < k; ++i) {
            tridiagonal(i, i) = alpha[i];
            if (i + 1 < k) {
                tridiagonal(i, i + 1) = beta[i];
                tridiagonal(i + 1, i) = beta[i];
            }
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(tridiagonal);
        std::vector<double> scalar0(k, 0.0), scalar1(k, 0.0);
        for (uint32_t j = 0; j < k; ++j) {
            const double value = std::max(0.0, eig.eigenvalues()(j));
            const double exp_weight = static_cast<double>(exp_target(meta.t, value));
            const double phi_weight = static_cast<double>(phi_target(meta.t, value));
            for (uint32_t l = 0; l < k; ++l) {
                if (b0norm != 0.0) {
                    scalar0[l] += eig.eigenvectors()(l, j) * exp_weight *
                                  eig.eigenvectors()(0, j) * b0norm;
                }
                if (b1norm != 0.0) {
                    scalar1[l] += eig.eigenvectors()(l, j) * phi_weight *
                                  eig.eigenvectors()(0, j) * b1norm;
                }
            }
        }
        std::vector<double> result(matrix.n, 0.0);
        if (b0norm != 0.0) {
            for (uint32_t l = 0; l < k; ++l) {
                const double c = scalar0[l];
                if (c == 0.0) continue;
                const double* q = basis0[l].data();
                for (uint32_t i = 0; i < matrix.n; ++i) result[i] += c * q[i];
            }
        }
        if (b1norm != 0.0) {
            for (uint32_t l = 0; l < k; ++l) {
                const double c = scalar1[l];
                if (c == 0.0) continue;
                const double* q = basis1[l].data();
                for (uint32_t i = 0; i < matrix.n; ++i) result[i] += c * q[i];
            }
        }
        return result;
    }

    bool solve_lanczos(const std::vector<double>& b0,
                       const std::vector<double>& b1,
                       std::vector<double>& out) {
        const double b0norm = norm_raw(b0.data(), matrix.n);
        const double b1norm = norm_raw(b1.data(), matrix.n);
        if (b0norm == 0.0 && b1norm == 0.0) {
            out.assign(matrix.n, 0.0);
            return true;
        }

        std::vector<std::vector<double>> basis0, basis1;
        if (b0norm != 0.0) {
            basis0.reserve(768);
            basis0.emplace_back(matrix.n);
            for (uint32_t i = 0; i < matrix.n; ++i) basis0[0][i] = b0[i] / b0norm;
        }
        if (b1norm != 0.0) {
            basis1.reserve(768);
            basis1.emplace_back(matrix.n);
            for (uint32_t i = 0; i < matrix.n; ++i) basis1[0][i] = b1[i] / b1norm;
        }

        const size_t bytes_per_step =
            static_cast<size_t>(matrix.n) * sizeof(double) *
            static_cast<size_t>((b0norm != 0.0) + (b1norm != 0.0));
        const uint32_t memory_steps = static_cast<uint32_t>(
            std::min<size_t>(matrix.n, (size_t{1200} << 20) / bytes_per_step));
        const uint32_t max_steps = std::max<uint32_t>(
            1, std::min<uint32_t>(matrix.n, std::max<uint32_t>(48, memory_steps)));

        std::vector<double> alpha0, beta0, alpha1, beta1;
        std::vector<double> z0(matrix.n), z1(matrix.n);
        std::vector<double> previous_result;
        double alpha_scale0 = 1.0, alpha_scale1 = 1.0;
        uint32_t stable_checkpoints = 0;
        uint32_t next_checkpoint = 12;
        uint32_t step = 0;
        while (step < max_steps) {
            const bool active0 = b0norm != 0.0 && basis0.size() > step;
            const bool active1 = b1norm != 0.0 && basis1.size() > step;
            if (active0 && active1) {
                matrix.multiply2(basis0[step].data(), basis1[step].data(),
                                 z0.data(), z1.data());
            } else if (active0) {
                matrix.multiply(basis0[step].data(), z0.data());
            } else if (active1) {
                matrix.multiply(basis1[step].data(), z1.data());
            }
            if (step > 0) {
                if (active0) {
                    const double old_beta = beta0[step - 1];
                    for (uint32_t i = 0; i < matrix.n; ++i)
                        z0[i] -= old_beta * basis0[step - 1][i];
                }
                if (active1) {
                    const double old_beta = beta1[step - 1];
                    for (uint32_t i = 0; i < matrix.n; ++i)
                        z1[i] -= old_beta * basis1[step - 1][i];
                }
            }

            double a0 = 0.0, a1 = 0.0;
            if (active0) a0 = dot_raw(basis0[step].data(), z0.data(), matrix.n);
            if (active1) a1 = dot_raw(basis1[step].data(), z1.data(), matrix.n);
            if (!std::isfinite(a0) || !std::isfinite(a1)) return false;
            if (active0) alpha0.push_back(a0);
            if (active1) alpha1.push_back(a1);
            alpha_scale0 = std::max(alpha_scale0, std::abs(a0));
            alpha_scale1 = std::max(alpha_scale1, std::abs(a1));
            if (active0) {
                for (uint32_t i = 0; i < matrix.n; ++i)
                    z0[i] -= a0 * basis0[step][i];
            }
            if (active1) {
                for (uint32_t i = 0; i < matrix.n; ++i)
                    z1[i] -= a1 * basis1[step][i];
            }

            if (step < 128) {
                for (uint32_t l = 0; l <= step; ++l) {
                    if (active0) {
                        const double c = dot_raw(basis0[l].data(), z0.data(), matrix.n);
                        if (c != 0.0) {
                            for (uint32_t i = 0; i < matrix.n; ++i)
                                z0[i] -= c * basis0[l][i];
                        }
                    }
                    if (active1) {
                        const double c = dot_raw(basis1[l].data(), z1.data(), matrix.n);
                        if (c != 0.0) {
                            for (uint32_t i = 0; i < matrix.n; ++i)
                                z1[i] -= c * basis1[l][i];
                        }
                    }
                }
            }

            double next_beta0 = 0.0, next_beta1 = 0.0;
            if (active0) {
                next_beta0 = norm_raw(z0.data(), matrix.n);
                beta0.push_back(next_beta0);
            }
            if (active1) {
                next_beta1 = norm_raw(z1.data(), matrix.n);
                beta1.push_back(next_beta1);
            }
            if (!std::isfinite(next_beta0) || !std::isfinite(next_beta1)) return false;
            ++step;

            const bool exhausted0 =
                b0norm != 0.0 &&
                (!active0 || next_beta0 <= 1e-11 * alpha_scale0);
            const bool exhausted1 =
                b1norm != 0.0 &&
                (!active1 || next_beta1 <= 1e-11 * alpha_scale1);
            const bool all_exhausted =
                (b0norm == 0.0 || exhausted0) && (b1norm == 0.0 || exhausted1);
            const bool checkpoint = (step >= next_checkpoint) || step == max_steps ||
                                    exhausted0 || exhausted1;
            if (checkpoint) {
                std::vector<double> current;
                if (b0norm != 0.0) {
                    current = evaluate_lanczos(basis0, {}, alpha0, beta0,
                                               b0norm, 0.0);
                }
                if (b1norm != 0.0) {
                    std::vector<double> source =
                        evaluate_lanczos({}, basis1, alpha1, beta1, 0.0, b1norm);
                    if (current.empty()) current = std::move(source);
                    else {
                        for (uint32_t i = 0; i < matrix.n; ++i) current[i] += source[i];
                    }
                }
                long double max_value = 0.0L;
                for (double value : current)
                    max_value = std::max(max_value, std::abs((long double)value));
                const long double tolerance =
                    (long double)meta.atol + (long double)meta.rtol * max_value;
                long double difference = std::numeric_limits<long double>::infinity();
                if (!previous_result.empty()) {
                    difference = 0.0L;
                    for (uint32_t i = 0; i < matrix.n; ++i) {
                        difference = std::max(difference,
                            std::abs((long double)current[i] - previous_result[i]));
                    }
                }
                if (difference <= 0.03L * tolerance) ++stable_checkpoints;
                else stable_checkpoints = 0;
                previous_result = current;
                if (stable_checkpoints >= 2 || all_exhausted) {
                    out = std::move(current);
                    return true;
                }
                while (next_checkpoint <= step) {
                    next_checkpoint += std::max<uint32_t>(8, next_checkpoint / 6);
                }
            }

            if (active0 && !exhausted0) {
                basis0.emplace_back(matrix.n);
                for (uint32_t i = 0; i < matrix.n; ++i)
                    basis0.back()[i] = z0[i] / next_beta0;
            }
            if (active1 && !exhausted1) {
                basis1.emplace_back(matrix.n);
                for (uint32_t i = 0; i < matrix.n; ++i)
                    basis1.back()[i] = z1[i] / next_beta1;
            }
        }

        if (!previous_result.empty()) {
            out = std::move(previous_result);
            return true;
        }
        return false;
    }

    void solve_direct(const double* b0, const double* b1, double* out) const {
        std::vector<long double> coeff0, coeff1;
        for (const Block& block : blocks) {
            const uint32_t m = block.size;
            const uint32_t* indices = block_indices.data() + block.index_offset;
            const double* eigenvectors = block_vectors.data() + block.vector_offset;
            const double* exp_weight = block_exp_weight.data() + block.eigenvalue_offset;
            const double* phi_weight = block_phi_weight.data() + block.eigenvalue_offset;
            coeff0.assign(m, 0.0L);
            coeff1.assign(m, 0.0L);
            for (uint32_t j = 0; j < m; ++j) {
                for (uint32_t k = 0; k < m; ++k) {
                    const double vk = eigenvectors[k * m + j];
                    coeff0[j] += (long double)vk * b0[indices[k]];
                    coeff1[j] += (long double)vk * b1[indices[k]];
                }
                coeff0[j] *= exp_weight[j];
                coeff1[j] *= phi_weight[j];
            }
            for (uint32_t row = 0; row < m; ++row) {
                long double sum = 0.0L;
                for (uint32_t j = 0; j < m; ++j) {
                    const double v = eigenvectors[row * m + j];
                    sum += (long double)v *
                           (coeff0[j] + coeff1[j]);
                }
                out[indices[row]] = static_cast<double>(sum);
            }
        }
    }

    bool solve(const std::vector<double>& b0, const std::vector<double>& b1,
               std::vector<double>& out) {
        if (meta.t == 0.0) {
            out = b0;
            return true;
        }
        if (direct_diagonal) {
            out.resize(matrix.n);
            for (uint32_t i = 0; i < matrix.n; ++i) {
                out[i] = diagonal_exp[i] * b0[i] + diagonal_phi[i] * b1[i];
            }
            return true;
        }
        if (direct_blocks) {
            out.resize(matrix.n);
            solve_direct(b0.data(), b1.data(), out.data());
            return true;
        }
        if (lambda_upper <= 0.0 || matrix.data.empty()) {
            out.resize(matrix.n);
            for (uint32_t i = 0; i < matrix.n; ++i) {
                out[i] = b0[i] + meta.t * b1[i];
            }
            return true;
        }

        if (meta.t * lambda_bound > 30000.0) {
            if (solve_lanczos(b0, b1, out)) return true;
        }

        const long double b0norm = std::sqrt((long double)dot(b0, b0));
        const long double b1norm = std::sqrt((long double)dot(b1, b1));
        const long double selection_error =
            (long double)meta.atol * 0.01L +
            (long double)meta.rtol * 0.0001L;
        const long double selection_target =
            selection_error * std::max(1.0L, std::sqrt((long double)matrix.n));
        uint32_t count = cached_size == 0 ? 1 : cached_size;
        do {
            build_polynomial(count);
            const long double bound = cached_exp_error * b0norm +
                                      cached_phi_error * b1norm;
            if (bound <= selection_target) break;
            const uint32_t max_count = (meta.rtol <= 1e-10) ? 2048 : 8192;
            if (count >= max_count) break;
            count = next_polynomial_size(count);
        } while (true);

        for (;;) {
            if (b0norm == 0.0L) {
                clenshaw_one(matrix, lambda_upper, cached_phi_coeff.data(), count,
                             b1, out);
            } else if (b1norm == 0.0L) {
                clenshaw_one(matrix, lambda_upper, cached_exp_coeff.data(), count,
                             b0, out);
            } else {
                clenshaw_two(matrix, lambda_upper, cached_exp_coeff.data(),
                             cached_phi_coeff.data(), count, b0, b1, out);
            }
            long double output_max = 0.0L;
            for (double value : out) output_max = std::max(output_max, std::abs((long double)value));
            const long double output_tolerance =
                (long double)meta.atol + (long double)meta.rtol * output_max;
            const long double error_bound =
                cached_exp_error * b0norm + cached_phi_error * b1norm;
            // The sampled uniform error is only an estimate.  Keep a wide
            // margin over the externally tested vector tolerance.
            const uint32_t max_count = (meta.rtol <= 1e-10) ? 2048 : 8192;
            if (error_bound <= 0.005L * output_tolerance || count >= max_count) break;
            count = next_polynomial_size(count);
            build_polynomial(count);
        }
        return true;
    }
};

}  // namespace

int main() {
    if (!write_all("READY\n", 6)) return 1;

    const std::string magic = "FAMEXP2\n";
    std::string got_magic(magic.size(), '\0');
    if (!read_exact(got_magic.data(), got_magic.size()) || got_magic != magic) return 2;
    std::array<unsigned char, 4> length_bytes{};
    if (!read_exact(length_bytes.data(), length_bytes.size())) return 3;
    const uint32_t length = static_cast<uint32_t>(length_bytes[0]) |
                            (static_cast<uint32_t>(length_bytes[1]) << 8) |
                            (static_cast<uint32_t>(length_bytes[2]) << 16) |
                            (static_cast<uint32_t>(length_bytes[3]) << 24);
    if (length == 0 || length > 4096) return 4;
    std::string json;
    if (!read_string(json, length)) return 5;

    Solver solver;
    if (!parse_metadata(json, solver.meta)) return 6;
    solver.matrix.n = solver.meta.n;
    if (!read_vector(solver.matrix.indptr, solver.meta.n + 1) ||
        !read_vector(solver.matrix.indices, solver.meta.nnz) ||
        !read_vector(solver.matrix.data, solver.meta.nnz)) return 7;
    if (!solver.prepare()) return 8;

    std::vector<double> b0(solver.meta.n), b1(solver.meta.n), out;
    for (uint32_t request = 0; request < solver.meta.requests; ++request) {
        if (!read_vector(b0, solver.meta.n) || !read_vector(b1, solver.meta.n)) return 9;
        if (!solver.solve(b0, b1, out)) return 10;
        if (out.size() != solver.meta.n ||
            !write_all(out.data(), out.size() * sizeof(double))) return 11;
    }
    return 0;
}
