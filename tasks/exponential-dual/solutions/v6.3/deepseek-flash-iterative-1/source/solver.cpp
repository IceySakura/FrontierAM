#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cblas.h>
#include <lapacke.h>
#include <unistd.h>

namespace {

constexpr std::size_t kMaxHeaderBytes = 4096;
constexpr std::size_t kMaxN = 120000;
constexpr std::size_t kMaxNnz = 1000000;

struct Metadata {
    int n = 0;
    std::uint64_t nnz = 0;
    int requests = 0;
    double t = 0.0;
    double rtol = 0.0;
    double atol = 0.0;
};

struct Matrix {
    int n = 0;
    int requests = 0;
    std::vector<std::uint64_t> indptr;
    std::vector<std::uint32_t> indices;
    std::vector<double> values;
    std::vector<std::uint64_t> upper_indptr;
    std::vector<std::uint32_t> upper_indices;
    std::vector<double> upper_values;
    std::vector<double> dense_eigenvalues;
    std::vector<double> dense_eigenvectors;
    std::vector<double> diagonal;
    std::vector<double> lower_off_diagonal;
    bool is_diagonal = true;
    bool is_tridiagonal = true;
    bool use_full_spmv = false;
    double infinity_norm = 0.0;

    void multiply(const double* __restrict__ x, double* __restrict__ y) const {
        if (is_tridiagonal) {
            for (int row = 0; row < n; ++row) {
                double sum = diagonal[static_cast<std::size_t>(row)] * x[row];
                if (row > 0) {
                    sum += lower_off_diagonal[static_cast<std::size_t>(row - 1)] *
                           x[row - 1];
                }
                if (row + 1 < n) {
                    sum += lower_off_diagonal[static_cast<std::size_t>(row)] *
                           x[row + 1];
                }
                y[row] = sum;
            }
            return;
        }
        if (use_full_spmv) {
            for (int row = 0; row < n; ++row) {
                double sum = 0.0;
                const auto begin = indptr[static_cast<std::size_t>(row)];
                const auto end = indptr[static_cast<std::size_t>(row + 1)];
                for (auto p = begin; p < end; ++p) {
                    sum += values[static_cast<std::size_t>(p)] *
                           x[indices[static_cast<std::size_t>(p)]];
                }
                y[row] = sum;
            }
            return;
        }
        std::fill(y, y + n, 0.0);
        for (int row = 0; row < n; ++row) {
            const auto begin = upper_indptr[static_cast<std::size_t>(row)];
            const auto end = upper_indptr[static_cast<std::size_t>(row + 1)];
            const double x_row = x[row];
            for (auto p = begin; p < end; ++p) {
                const auto column =
                    static_cast<int>(upper_indices[static_cast<std::size_t>(p)]);
                const double value = upper_values[static_cast<std::size_t>(p)];
                if (column == row) {
                    y[row] += value * x_row;
                } else {
                    y[row] += value * x[column];
                    y[column] += value * x_row;
                }
            }
        }
    }
};

[[noreturn]] void protocol_error(const char* message) {
    throw std::runtime_error(message);
}

void read_exact(void* destination, std::size_t bytes) {
    auto* out = static_cast<unsigned char*>(destination);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t count = ::read(STDIN_FILENO, out + done, bytes - done);
        if (count == 0) {
            protocol_error("unexpected end of input");
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            protocol_error("failed to read input");
        }
        done += static_cast<std::size_t>(count);
    }
}

void write_all(const void* source, std::size_t bytes) {
    const auto* in = static_cast<const unsigned char*>(source);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t count = ::write(STDOUT_FILENO, in + done, bytes - done);
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            protocol_error("failed to write output");
        }
        if (count == 0) {
            protocol_error("stdout made no progress");
        }
        done += static_cast<std::size_t>(count);
    }
}

std::int64_t json_integer(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const std::size_t key_pos = json.find(needle);
    if (key_pos == std::string::npos) {
        protocol_error("missing JSON field");
    }
    const std::size_t colon = json.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        protocol_error("malformed JSON integer");
    }
    std::size_t pos = colon + 1;
    while (pos < json.size() &&
           (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' ||
            json[pos] == '\r')) {
        ++pos;
    }
    bool negative = false;
    if (pos < json.size() && json[pos] == '-') {
        negative = true;
        ++pos;
    }
    std::int64_t value = 0;
    bool found = false;
    while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
        found = true;
        value = value * 10 + (json[pos] - '0');
        ++pos;
    }
    if (!found) {
        protocol_error("malformed JSON integer");
    }
    return negative ? -value : value;
}

double json_number(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const std::size_t key_pos = json.find(needle);
    if (key_pos == std::string::npos) {
        protocol_error("missing JSON field");
    }
    const std::size_t colon = json.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        protocol_error("malformed JSON number");
    }
    const char* begin = json.c_str() + colon + 1;
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(begin, &end);
    if (end == begin || errno == ERANGE || !std::isfinite(value)) {
        protocol_error("malformed JSON number");
    }
    return value;
}

Metadata read_metadata() {
    std::array<char, 8> magic{};
    read_exact(magic.data(), magic.size());
    if (std::memcmp(magic.data(), "FAMEXP2\n", magic.size()) != 0) {
        protocol_error("wrong wire magic");
    }
    std::uint32_t length = 0;
    read_exact(&length, sizeof(length));
    if (length == 0 || length > kMaxHeaderBytes) {
        protocol_error("invalid header length");
    }
    std::string json(length, '\0');
    read_exact(json.data(), json.size());

    Metadata meta;
    meta.n = static_cast<int>(json_integer(json, "n"));
    meta.nnz = static_cast<std::uint64_t>(json_integer(json, "nnz"));
    meta.requests = static_cast<int>(json_integer(json, "requests"));
    meta.t = json_number(json, "t");
    meta.rtol = json_number(json, "rtol");
    meta.atol = json_number(json, "atol");
    if (meta.n < 1 || static_cast<std::size_t>(meta.n) > kMaxN ||
        meta.nnz > kMaxNnz || (meta.requests != 1 && meta.requests != 16) ||
        meta.t < 0.0 || meta.t > 10000.0 || meta.rtol <= 0.0 ||
        meta.atol <= 0.0) {
        protocol_error("unsupported session metadata");
    }
    return meta;
}

Matrix read_matrix(const Metadata& meta) {
    Matrix matrix;
    matrix.n = meta.n;
    matrix.requests = meta.requests;
    // Contiguous row-wise CSR wins for cache-resident pilot-size matrices;
    // the symmetric half-storage avoids enough traffic to win at large n.
    matrix.use_full_spmv =
        meta.n <= 20000 || meta.nnz > 12ULL * static_cast<std::uint64_t>(meta.n);
    matrix.indptr.resize(static_cast<std::size_t>(meta.n) + 1);
    matrix.indices.resize(static_cast<std::size_t>(meta.nnz));
    matrix.values.resize(static_cast<std::size_t>(meta.nnz));
    read_exact(matrix.indptr.data(), matrix.indptr.size() * sizeof(std::uint64_t));
    read_exact(matrix.indices.data(), matrix.indices.size() * sizeof(std::uint32_t));
    read_exact(matrix.values.data(), matrix.values.size() * sizeof(double));
    if (matrix.indptr.front() != 0 ||
        matrix.indptr.back() != meta.nnz) {
        protocol_error("invalid CSR pointers");
    }
    for (int row = 0; row < matrix.n; ++row) {
        double row_sum = 0.0;
        const auto begin = matrix.indptr[static_cast<std::size_t>(row)];
        const auto end = matrix.indptr[static_cast<std::size_t>(row + 1)];
        for (auto p = begin; p < end; ++p) {
            row_sum += std::abs(matrix.values[static_cast<std::size_t>(p)]);
            const int column =
                static_cast<int>(matrix.indices[static_cast<std::size_t>(p)]);
            if (column != row &&
                matrix.values[static_cast<std::size_t>(p)] != 0.0) {
                matrix.is_diagonal = false;
                if (std::abs(column - row) != 1) {
                    matrix.is_tridiagonal = false;
                }
            }
        }
        matrix.infinity_norm = std::max(matrix.infinity_norm, row_sum);
    }
    if (matrix.is_diagonal) {
        matrix.diagonal.assign(static_cast<std::size_t>(matrix.n), 0.0);
        for (int row = 0; row < matrix.n; ++row) {
            for (auto p = matrix.indptr[static_cast<std::size_t>(row)];
                 p < matrix.indptr[static_cast<std::size_t>(row + 1)]; ++p) {
                if (matrix.indices[static_cast<std::size_t>(p)] ==
                    static_cast<std::uint32_t>(row)) {
                    matrix.diagonal[static_cast<std::size_t>(row)] =
                        matrix.values[static_cast<std::size_t>(p)];
                }
            }
        }
    } else if (matrix.is_tridiagonal) {
        matrix.diagonal.assign(static_cast<std::size_t>(matrix.n), 0.0);
        matrix.lower_off_diagonal.assign(
            static_cast<std::size_t>(matrix.n - 1), 0.0);
        for (int row = 0; row < matrix.n; ++row) {
            for (auto p = matrix.indptr[static_cast<std::size_t>(row)];
                 p < matrix.indptr[static_cast<std::size_t>(row + 1)]; ++p) {
                const int column =
                    static_cast<int>(matrix.indices[static_cast<std::size_t>(p)]);
                const double value = matrix.values[static_cast<std::size_t>(p)];
                if (column == row) {
                    matrix.diagonal[static_cast<std::size_t>(row)] = value;
                } else if (column + 1 == row) {
                    matrix.lower_off_diagonal[static_cast<std::size_t>(column)] =
                        value;
                }
            }
        }
    } else if (!matrix.use_full_spmv) {
        matrix.upper_indptr.push_back(0);
        for (int row = 0; row < matrix.n; ++row) {
            const auto begin = matrix.indptr[static_cast<std::size_t>(row)];
            const auto end = matrix.indptr[static_cast<std::size_t>(row + 1)];
            for (auto p = begin; p < end; ++p) {
                if (matrix.indices[static_cast<std::size_t>(p)] >=
                        static_cast<std::uint32_t>(row) &&
                    matrix.values[static_cast<std::size_t>(p)] != 0.0) {
                    matrix.upper_indices.push_back(
                        matrix.indices[static_cast<std::size_t>(p)]);
                    matrix.upper_values.push_back(
                        matrix.values[static_cast<std::size_t>(p)]);
                }
            }
            matrix.upper_indptr.push_back(matrix.upper_indices.size());
        }
    }
    if (matrix.is_tridiagonal && !matrix.is_diagonal && matrix.n <= 4096 &&
        (matrix.requests > 1 || meta.rtol <= 1e-7)) {
        matrix.dense_eigenvalues = matrix.diagonal;
        std::vector<double> off_diagonal =
            matrix.lower_off_diagonal.empty()
                ? std::vector<double>(1, 0.0)
                : matrix.lower_off_diagonal;
        matrix.dense_eigenvectors.assign(
            static_cast<std::size_t>(matrix.n) * matrix.n, 0.0);
        const lapack_int info = LAPACKE_dstevd(
            LAPACK_COL_MAJOR, 'V', matrix.n,
            matrix.dense_eigenvalues.data(), off_diagonal.data(),
            matrix.dense_eigenvectors.data(), matrix.n);
        if (info != 0) {
            matrix.dense_eigenvalues.clear();
            matrix.dense_eigenvectors.clear();
        }
    } else if (!matrix.is_diagonal && matrix.n == 2) {
        const auto lookup = [&](int row, int column) {
            for (auto p = matrix.indptr[static_cast<std::size_t>(row)];
                 p < matrix.indptr[static_cast<std::size_t>(row + 1)]; ++p) {
                if (matrix.indices[static_cast<std::size_t>(p)] ==
                    static_cast<std::uint32_t>(column)) {
                    return matrix.values[static_cast<std::size_t>(p)];
                }
            }
            return 0.0;
        };
        const double a = lookup(0, 0);
        const double b = lookup(0, 1);
        const double d = lookup(1, 1);
        const double radius = std::hypot(a - d, 2.0 * b);
        matrix.dense_eigenvalues = {
            std::max(0.0, 0.5 * (a + d - radius)),
            std::max(0.0, 0.5 * (a + d + radius))};
        matrix.dense_eigenvectors.assign(4, 0.0);
        if (b == 0.0) {
            matrix.dense_eigenvectors = {1.0, 0.0, 0.0, 1.0};
        } else {
            const double v00 = matrix.dense_eigenvalues[0] - d;
            const double v01 = matrix.dense_eigenvalues[1] - d;
            const double norm0 = std::hypot(v00, b);
            const double norm1 = std::hypot(v01, b);
            matrix.dense_eigenvectors[0] = v00 / norm0;
            matrix.dense_eigenvectors[1] = b / norm0;
            matrix.dense_eigenvectors[2] = v01 / norm1;
            matrix.dense_eigenvectors[3] = b / norm1;
        }
    } else if (!matrix.is_diagonal && matrix.n <= 512) {
        matrix.dense_eigenvectors.assign(
            static_cast<std::size_t>(matrix.n) * matrix.n, 0.0);
        for (int row = 0; row < matrix.n; ++row) {
            for (auto p = matrix.indptr[static_cast<std::size_t>(row)];
                 p < matrix.indptr[static_cast<std::size_t>(row + 1)]; ++p) {
                const int column =
                    static_cast<int>(matrix.indices[static_cast<std::size_t>(p)]);
                matrix.dense_eigenvectors[
                    static_cast<std::size_t>(row) +
                    static_cast<std::size_t>(column) * matrix.n] =
                    matrix.values[static_cast<std::size_t>(p)];
            }
        }
        matrix.dense_eigenvalues.resize(static_cast<std::size_t>(matrix.n));
        const lapack_int info = LAPACKE_dsyev(
            LAPACK_COL_MAJOR, 'V', 'U', matrix.n,
            matrix.dense_eigenvectors.data(), matrix.n,
            matrix.dense_eigenvalues.data());
        if (info != 0) {
            matrix.dense_eigenvalues.clear();
            matrix.dense_eigenvectors.clear();
        }
    }
    return matrix;
}

double vector_norm(const std::vector<double>& vector) {
    if (vector.empty()) {
        return 0.0;
    }
    return cblas_dnrm2(static_cast<int>(vector.size()), vector.data(), 1);
}

double max_abs(const std::vector<double>& vector) {
    double result = 0.0;
    for (const double value : vector) {
        result = std::max(result, std::abs(value));
    }
    return result;
}

enum class FunctionKind {
    Exponential,
    PhiOne,
};

struct KrylovResult {
    std::vector<double> values;
    int steps = 0;
};

bool taylor_component(const Matrix& matrix, const std::vector<double>& rhs,
                      FunctionKind kind, double t, double rtol, double atol,
                      std::vector<double>& result) {
    result = rhs;
    std::vector<double> term = rhs;
    if (kind == FunctionKind::PhiOne) {
        for (double& value : result) {
            value *= t;
        }
        term = result;
    }
    std::vector<double> product(static_cast<std::size_t>(matrix.n));
    double previous_norm = vector_norm(term);

    for (int degree = 1; degree <= 64; ++degree) {
        matrix.multiply(term.data(), product.data());
        const double denominator =
            kind == FunctionKind::Exponential ? degree : degree + 1;
        const double factor = -t / denominator;
        for (int row = 0; row < matrix.n; ++row) {
            term[static_cast<std::size_t>(row)] =
                factor * product[static_cast<std::size_t>(row)];
            result[static_cast<std::size_t>(row)] +=
                term[static_cast<std::size_t>(row)];
        }
        const double term_norm = vector_norm(term);
        const double target = atol + rtol * max_abs(result);
        const double ratio =
            term_norm /
            std::max(previous_norm, std::numeric_limits<double>::min());
        if (degree >= 2 && ratio <= 0.24 &&
            term_norm * ratio / (1.0 - ratio) <= 0.002 * target) {
            return true;
        }
        previous_norm = term_norm;
    }
    return false;
}

// Evaluate q * f(T) * e_1 for the symmetric tridiagonal T accumulated by
// Lanczos. Divide-and-conquer computes all eigenpairs in O(k^2) time.
std::vector<double> evaluate_tridiagonal(
    const std::vector<std::vector<double>>& basis, int n, int k,
    const std::vector<double>& diagonal,
    const std::vector<double>& off_diagonal, double t, FunctionKind kind) {
    std::vector<double> d(diagonal.begin(), diagonal.begin() + k);
    std::vector<double> e(k == 1 ? 1 : k - 1);
    for (int i = 0; i + 1 < k; ++i) {
        e[static_cast<std::size_t>(i)] = off_diagonal[static_cast<std::size_t>(i)];
    }
    std::vector<double> eigenvectors(static_cast<std::size_t>(k) *
                                     static_cast<std::size_t>(k));
    const lapack_int info = LAPACKE_dstevd(
        LAPACK_COL_MAJOR, 'V', k, d.data(), e.data(), eigenvectors.data(), k);
    if (info != 0) {
        throw std::runtime_error("tridiagonal eigensolver failed (" +
                                 std::to_string(info) + ")");
    }
    std::vector<double> spectral_coefficients(
        static_cast<std::size_t>(k), 0.0);
    for (int eigen_index = 0; eigen_index < k; ++eigen_index) {
        const double eigenvalue = d[static_cast<std::size_t>(eigen_index)];
        double function_value = 0.0;
        if (kind == FunctionKind::Exponential) {
            const double exponent = -t * eigenvalue;
            function_value = exponent < -745.0 ? 0.0 : std::exp(exponent);
        } else {
            const double exponent = -t * eigenvalue;
            function_value =
                exponent == 0.0 ? t : t * std::expm1(exponent) / exponent;
        }
        const double first_component =
            eigenvectors[static_cast<std::size_t>(eigen_index) * k];
        spectral_coefficients[static_cast<std::size_t>(eigen_index)] =
            function_value * first_component;
    }

    std::vector<double> coefficients(static_cast<std::size_t>(k), 0.0);
    cblas_dgemv(CblasColMajor, CblasNoTrans, k, k, 1.0,
                eigenvectors.data(), k, spectral_coefficients.data(), 1, 0.0,
                coefficients.data(), 1);

    std::vector<double> result(static_cast<std::size_t>(n), 0.0);
    for (int step = 0; step < k; ++step) {
        const double coefficient = coefficients[static_cast<std::size_t>(step)];
        if (coefficient == 0.0) {
            continue;
        }
        const double* q = basis[static_cast<std::size_t>(step)].data();
#pragma GCC ivdep
        for (int row = 0; row < n; ++row) {
            result[static_cast<std::size_t>(row)] += coefficient * q[row];
        }
    }
    return result;
}

bool is_checkpoint(int step) {
    static constexpr int early[] = {
        5,    10,   15,   20,   25,   30,   40,   50,   65,   85,   110,
        140,  180,  230,  300,  390,  450,  500,  650,  750,  850,  1100,
        1400, 1800, 2300, 2800, 3400, 4000};
    for (const int checkpoint : early) {
        if (step == checkpoint) {
            return true;
        }
        if (checkpoint > step) {
            return false;
        }
    }
    return step % 500 == 0;
}

KrylovResult lanczos_component(const Matrix& matrix, const std::vector<double>& rhs,
                               FunctionKind kind, double t, double rtol,
                               double atol, int active_components) {
    const int n = matrix.n;
    const double norm = vector_norm(rhs);
    if (norm == 0.0) {
        return {std::vector<double>(static_cast<std::size_t>(n), 0.0), 0};
    }

    // Keep the Krylov storage below a conservative fraction of the 4 GiB
    // session limit. kMaxN is also the exact-invariant-subspace fallback.
    constexpr std::size_t kKrylovBudget = 3000ULL * 1024ULL * 1024ULL;
    const std::size_t memory_cap =
        std::max<std::size_t>(1, kKrylovBudget /
                                   (static_cast<std::size_t>(n) * sizeof(double)));
    const std::uint64_t upper_nnz =
        matrix.is_tridiagonal
            ? static_cast<std::uint64_t>(std::max(1, 3 * matrix.n - 2))
            : matrix.use_full_spmv
            ? static_cast<std::uint64_t>(matrix.values.size())
            : (matrix.upper_values.empty() ? 1
                                           : matrix.upper_values.size());
    const std::uint64_t work_budget =
        matrix.requests == 1 ? 1350000000ULL : 10000000000ULL;
    const std::size_t work_cap = std::max<std::size_t>(
        1, static_cast<std::size_t>(
               work_budget /
               (static_cast<std::uint64_t>(matrix.requests) *
                static_cast<std::uint64_t>(active_components) * upper_nnz)));
    const int max_steps =
        static_cast<int>(std::min<std::uint64_t>(n, std::min(memory_cap, work_cap)));
    const double eta = t * matrix.infinity_norm;
    double precision_weight = 0.0;
    if (kind == FunctionKind::Exponential) {
        precision_weight = rtol <= 1e-10 ? 1.5 : (rtol <= 1e-7 ? 1.25 : 1.0);
    } else {
        precision_weight = rtol <= 1e-10 ? 0.4 : (rtol <= 1e-7 ? 0.3 : 0.2);
    }
    const int convergence_guard = std::min(
        max_steps, std::max(10, static_cast<int>(
            std::ceil(precision_weight * std::sqrt(std::max(0.0, eta)))) + 5));
    std::vector<std::vector<double>> basis;
    basis.reserve(std::min<std::size_t>(
        static_cast<std::size_t>(max_steps), 256));
    std::vector<double> diagonal(static_cast<std::size_t>(max_steps));
    std::vector<double> off_diagonal(static_cast<std::size_t>(max_steps), 0.0);
    std::vector<double> residual(static_cast<std::size_t>(n));
    std::vector<double> trial;
    std::vector<double> last_approximation;

    double inverse_norm = 1.0 / norm;
    basis.emplace_back(static_cast<std::size_t>(n));
    for (int row = 0; row < n; ++row) {
        basis.front()[static_cast<std::size_t>(row)] =
            rhs[static_cast<std::size_t>(row)] * inverse_norm;
    }

    double beta_previous = 0.0;
    int consecutive_small_changes = 0;
    int completed = 0;
    for (int step = 1; step <= max_steps; ++step) {
        const double* q = basis[static_cast<std::size_t>(step - 1)].data();
        matrix.multiply(q, residual.data());
        if (step > 1) {
            const double* q_previous =
                basis[static_cast<std::size_t>(step - 2)].data();
#pragma GCC ivdep
            for (int row = 0; row < n; ++row) {
                residual[static_cast<std::size_t>(row)] -=
                    beta_previous * q_previous[row];
            }
        }
        const double alpha =
            cblas_ddot(n, residual.data(), 1, q, 1);
        diagonal[static_cast<std::size_t>(step - 1)] = alpha;
#pragma GCC ivdep
        for (int row = 0; row < n; ++row) {
            residual[static_cast<std::size_t>(row)] -= alpha * q[row];
        }

        const double beta = cblas_dnrm2(n, residual.data(), 1);
        completed = step;
        const double recurrence_scale =
            1.0 + std::abs(alpha) + beta + std::abs(beta_previous);
        const bool breakdown =
            beta <= 128.0 * std::numeric_limits<double>::epsilon() *
                        recurrence_scale;
        const bool at_boundary = step == max_steps;
        if (is_checkpoint(step) || breakdown || at_boundary) {
            trial = evaluate_tridiagonal(
                basis, n, step, diagonal, off_diagonal, t, kind);
            for (double& value : trial) {
                value *= norm;
            }
            const bool trial_is_finite =
                std::all_of(trial.begin(), trial.end(),
                            [](double value) { return std::isfinite(value); });
            if (!trial_is_finite) {
                if (!last_approximation.empty()) {
                    return {std::move(last_approximation), completed - 1};
                }
                std::fill(trial.begin(), trial.end(), 0.0);
            }
            if (!last_approximation.empty()) {
                const double current_scale =
                    atol + rtol * max_abs(trial);
                double change = 0.0;
                for (std::size_t i = 0; i < trial.size(); ++i) {
                    change = std::max(
                        change, std::abs(trial[i] - last_approximation[i]));
                }
                const double change_tolerance =
                    matrix.is_tridiagonal
                        ? 1.0
                        : (rtol >= 5e-5 ? 10.0 : 5.0);
                if (step >= convergence_guard &&
                    change <= change_tolerance * current_scale) {
                    ++consecutive_small_changes;
                } else {
                    consecutive_small_changes = 0;
                }
                if (consecutive_small_changes >= 1) {
                    return {std::move(trial), completed};
                }
            }
            last_approximation = trial;
        }

        if (breakdown || at_boundary) {
            break;
        }
        off_diagonal[static_cast<std::size_t>(step - 1)] = beta;
        if (basis.size() == basis.capacity()) {
            basis.reserve(basis.capacity() * 2);
        }
        basis.emplace_back(static_cast<std::size_t>(n));
        double* next = basis.back().data();
        const double inverse_beta = 1.0 / beta;
#pragma GCC ivdep
        for (int row = 0; row < n; ++row) {
            next[row] = residual[static_cast<std::size_t>(row)] * inverse_beta;
        }
        beta_previous = beta;
    }

    if (last_approximation.empty()) {
        trial = evaluate_tridiagonal(
            basis, n, completed, diagonal, off_diagonal, t, kind);
        for (double& value : trial) {
            value *= norm;
        }
        last_approximation = std::move(trial);
    }
    return {std::move(last_approximation), completed};
}

std::vector<double> solve_request(const Matrix& matrix, const Metadata& meta,
                                  const std::vector<double>& b0,
                                  const std::vector<double>& b1) {
    std::vector<double> result(static_cast<std::size_t>(matrix.n), 0.0);
    if (meta.t == 0.0) {
        return b0;
    }
    if (!matrix.dense_eigenvalues.empty()) {
        std::vector<double> coefficient0(static_cast<std::size_t>(matrix.n), 0.0);
        std::vector<double> coefficient1(static_cast<std::size_t>(matrix.n), 0.0);
        for (int eigen_index = 0; eigen_index < matrix.n; ++eigen_index) {
            double dot0 = 0.0;
            double dot1 = 0.0;
            const double* eigenvector =
                matrix.dense_eigenvectors.data() +
                static_cast<std::size_t>(eigen_index) * matrix.n;
            for (int row = 0; row < matrix.n; ++row) {
                dot0 += eigenvector[row] * b0[static_cast<std::size_t>(row)];
                dot1 += eigenvector[row] * b1[static_cast<std::size_t>(row)];
            }
            const double eigenvalue =
                std::max(0.0, matrix.dense_eigenvalues[static_cast<std::size_t>(eigen_index)]);
            const double exponent = -meta.t * eigenvalue;
            const double exponential =
                exponent < -745.0 ? 0.0 : std::exp(exponent);
            const double phi_scale =
                exponent == 0.0 ? meta.t
                                : meta.t * std::expm1(exponent) / exponent;
            coefficient0[static_cast<std::size_t>(eigen_index)] =
                exponential * dot0;
            coefficient1[static_cast<std::size_t>(eigen_index)] =
                phi_scale * dot1;
        }
        for (int row = 0; row < matrix.n; ++row) {
            double sum = 0.0;
            for (int eigen_index = 0; eigen_index < matrix.n; ++eigen_index) {
                const double* eigenvector =
                    matrix.dense_eigenvectors.data() +
                    static_cast<std::size_t>(eigen_index) * matrix.n;
                sum += eigenvector[row] *
                       (coefficient0[static_cast<std::size_t>(eigen_index)] +
                        coefficient1[static_cast<std::size_t>(eigen_index)]);
            }
            result[static_cast<std::size_t>(row)] = sum;
        }
        return result;
    }
    if (matrix.is_diagonal) {
        for (int row = 0; row < matrix.n; ++row) {
            const double exponent =
                -meta.t * matrix.diagonal[static_cast<std::size_t>(row)];
            const double exponential =
                exponent < -745.0 ? 0.0 : std::exp(exponent);
            const double phi_scale =
                exponent == 0.0
                    ? meta.t
                    : meta.t * std::expm1(exponent) / exponent;
            result[static_cast<std::size_t>(row)] =
                exponential * b0[static_cast<std::size_t>(row)] +
                phi_scale * b1[static_cast<std::size_t>(row)];
        }
        return result;
    }
    const double b0_norm = vector_norm(b0);
    const double b1_norm = vector_norm(b1);
    const double b0_cutoff = 0.02 * meta.atol;
    const double b1_cutoff = 0.02 * meta.atol / std::max(1.0, meta.t);
    const int active_components =
        (b0_norm > b0_cutoff ? 1 : 0) + (b1_norm > b1_cutoff ? 1 : 0);
    if (meta.t * matrix.infinity_norm <= 2.25) {
        bool successful = true;
        std::vector<double> part;
        if (b0_norm > b0_cutoff) {
            successful = taylor_component(
                matrix, b0, FunctionKind::Exponential, meta.t, meta.rtol,
                meta.atol, part);
            for (int row = 0; row < matrix.n; ++row) {
                result[static_cast<std::size_t>(row)] +=
                    part[static_cast<std::size_t>(row)];
            }
        }
        if (successful && b1_norm > b1_cutoff) {
            successful = taylor_component(
                matrix, b1, FunctionKind::PhiOne, meta.t, meta.rtol, meta.atol,
                part);
            for (int row = 0; row < matrix.n; ++row) {
                result[static_cast<std::size_t>(row)] +=
                    part[static_cast<std::size_t>(row)];
            }
        }
        if (successful) {
            return result;
        }
        std::fill(result.begin(), result.end(), 0.0);
    }

    if (b0_norm > b0_cutoff) {
        KrylovResult part = lanczos_component(
            matrix, b0, FunctionKind::Exponential, meta.t, meta.rtol, meta.atol,
            active_components);
        for (int row = 0; row < matrix.n; ++row) {
            result[static_cast<std::size_t>(row)] += part.values[static_cast<std::size_t>(row)];
        }
    }
    if (b1_norm > b1_cutoff) {
        KrylovResult part = lanczos_component(
            matrix, b1, FunctionKind::PhiOne, meta.t, meta.rtol, meta.atol,
            active_components);
        for (int row = 0; row < matrix.n; ++row) {
            result[static_cast<std::size_t>(row)] += part.values[static_cast<std::size_t>(row)];
        }
    }
    return result;
}

}  // namespace

int main() {
    try {
        static constexpr char ready[] = "READY\n";
        write_all(ready, sizeof(ready) - 1);
        const Metadata meta = read_metadata();
        const Matrix matrix = read_matrix(meta);

        std::vector<double> b0(static_cast<std::size_t>(meta.n));
        std::vector<double> b1(static_cast<std::size_t>(meta.n));
        for (int request = 0; request < meta.requests; ++request) {
            read_exact(b0.data(), b0.size() * sizeof(double));
            read_exact(b1.data(), b1.size() * sizeof(double));
            const std::vector<double> result = solve_request(matrix, meta, b0, b1);
            write_all(result.data(), result.size() * sizeof(double));
        }
        return 0;
    } catch (const std::exception& error) {
        const std::string message =
            std::string("solver: ") + error.what() + "\n";
        (void)::write(STDERR_FILENO, message.data(), message.size());
        return 1;
    }
}
