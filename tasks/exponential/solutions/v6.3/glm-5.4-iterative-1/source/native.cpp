#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

#include <cblas.h>
#include <lapacke.h>

namespace {

constexpr double safety_zero = 1e-3;
constexpr double safety_one = 2e-2;
constexpr double difference_limit = 0.75;
constexpr int late_checkpoint = 20;

struct Matrix {
    int n = 0;
    std::vector<uint64_t> indptr;
    std::vector<uint32_t> indices;
    std::vector<double> data;
    bool use_band = false;
    std::vector<int> band_offsets;
    std::vector<double> band_values;
    bool use_ell = false;
    int ell_width = 0;
    std::vector<uint32_t> ell_indices;
    std::vector<double> ell_values;
};

void read_exact(void* destination, size_t bytes) {
    auto* out = static_cast<unsigned char*>(destination);
    while (bytes != 0) {
        const ssize_t got = read(STDIN_FILENO, out, bytes);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::perror("FAMEXP2: read");
            std::_Exit(1);
        }
        if (got == 0) {
            std::fputs("FAMEXP2: unexpected end of input\n", stderr);
            std::_Exit(1);
        }
        out += got;
        bytes -= static_cast<size_t>(got);
    }
}

void write_all(const void* data, size_t bytes) {
    const auto* out = static_cast<const unsigned char*>(data);
    while (bytes != 0) {
        const ssize_t written = write(STDOUT_FILENO, out, bytes);
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::perror("FAMEXP2: write");
            std::_Exit(3);
        }
        out += written;
        bytes -= static_cast<size_t>(written);
    }
}

double number_field(const std::string& text, const char* key) {
    std::string needle = std::string("\"") + key + "\":";
    size_t at = text.find(needle);
    if (at == std::string::npos) {
        std::fprintf(stderr, "FAMEXP2: missing header field %s\n", key);
        std::exit(1);
    }
    at += needle.size();
    while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at]))) {
        ++at;
    }
    char* end = nullptr;
    double value = std::strtod(text.c_str() + at, &end);
    if (end == text.c_str() + at) {
        std::fprintf(stderr, "FAMEXP2: invalid header field %s\n", key);
        std::exit(1);
    }
    return value;
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv_ell(const Matrix& matrix, const double* x, double* y) {
    const int n = matrix.n;
    const int width = matrix.ell_width;
    std::fill(y, y + n, 0.0);
    for (int k = 0; k < width; ++k) {
#pragma GCC ivdep
        for (int i = 0; i < n; ++i) {
            const int at = i * width + k;
            y[i] += matrix.ell_values[at] * x[matrix.ell_indices[at]];
        }
    }
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv_band(const Matrix& matrix, const double* x, double* y) {
    const int n = matrix.n;
    const int offsets = static_cast<int>(matrix.band_offsets.size());
    std::fill(y, y + n, 0.0);
    for (int k = 0; k < offsets; ++k) {
        const int offset = matrix.band_offsets[k];
        const int begin = std::max(0, -offset);
        const int end = std::min(n, n - offset);
        const double* values = matrix.band_values.data() + static_cast<size_t>(k) * n;
        for (int i = begin; i < end; ++i) {
            y[i] += values[i] * x[i + offset];
        }
    }
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv(const Matrix& matrix, const double* x, double* y) {
    if (matrix.use_band) {
        spmv_band(matrix, x, y);
        return;
    }
    if (matrix.use_ell) {
        spmv_ell(matrix, x, y);
        return;
    }
    const int n = matrix.n;
    for (int i = 0; i < n; ++i) {
        const uint64_t end = matrix.indptr[i + 1];
        double sum = 0.0;
        for (uint64_t k = matrix.indptr[i]; k < end; ++k) {
            sum += matrix.data[k] * x[matrix.indices[k]];
        }
        y[i] = sum;
    }
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv2_ell(const Matrix& matrix, const double* x0, const double* x1,
                double* y0, double* y1) {
    const int n = matrix.n;
    const int width = matrix.ell_width;
    std::fill(y0, y0 + n, 0.0);
    std::fill(y1, y1 + n, 0.0);
    for (int k = 0; k < width; ++k) {
#pragma GCC ivdep
        for (int i = 0; i < n; ++i) {
            const int at = i * width + k;
            const double value = matrix.ell_values[at];
            const int column = static_cast<int>(matrix.ell_indices[at]);
            y0[i] += value * x0[column];
            y1[i] += value * x1[column];
        }
    }
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv2_band(const Matrix& matrix, const double* x0, const double* x1,
                double* y0, double* y1) {
    const int n = matrix.n;
    const int offsets = static_cast<int>(matrix.band_offsets.size());
    std::fill(y0, y0 + n, 0.0);
    std::fill(y1, y1 + n, 0.0);
    for (int k = 0; k < offsets; ++k) {
        const int offset = matrix.band_offsets[k];
        const int begin = std::max(0, -offset);
        const int end = std::min(n, n - offset);
        const double* values = matrix.band_values.data() + static_cast<size_t>(k) * n;
        for (int i = begin; i < end; ++i) {
            const double value = values[i];
            const int column = i + offset;
            y0[i] += value * x0[column];
            y1[i] += value * x1[column];
        }
    }
}

__attribute__((target_clones("arch=haswell", "default")))
void spmv2(const Matrix& matrix, const double* x0, const double* x1,
           double* y0, double* y1) {
    if (matrix.use_band) {
        spmv2_band(matrix, x0, x1, y0, y1);
        return;
    }
    if (matrix.use_ell) {
        spmv2_ell(matrix, x0, x1, y0, y1);
        return;
    }
    const int n = matrix.n;
    for (int i = 0; i < n; ++i) {
        const uint64_t end = matrix.indptr[i + 1];
        double sum0 = 0.0;
        double sum1 = 0.0;
        for (uint64_t k = matrix.indptr[i]; k < end; ++k) {
            const double a = matrix.data[k];
            const auto column = matrix.indices[k];
            sum0 += a * x0[column];
            sum1 += a * x1[column];
        }
        y0[i] = sum0;
        y1[i] = sum1;
    }
}

double norm2(const double* x, int n) {
    return cblas_dnrm2(n, x, 1);
}

double inf_norm(const double* x, int n) {
    double result = 0.0;
    for (int i = 0; i < n; ++i) {
        result = std::max(result, std::abs(x[i]));
    }
    return result;
}

void fft_in_place(std::vector<std::complex<double>>& values) {
    const size_t n = values.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }
    for (size_t length = 2; length <= n; length <<= 1) {
        for (size_t start = 0; start < n; start += length) {
            for (size_t j = 0; j < length / 2; ++j) {
                const size_t a = start + j;
                const size_t b = a + length / 2;
                const double angle = -2.0 * M_PI * static_cast<double>(j)
                                     / static_cast<double>(length);
                const std::complex<double> twist(std::cos(angle), std::sin(angle));
                const std::complex<double> even = values[a];
                const std::complex<double> odd = values[b] * twist;
                values[a] = even + odd;
                values[b] = even - odd;
            }
        }
    }
}

void direct_chebyshev_coefficients(int size, double norm, double time,
                                   std::vector<double>& c0, std::vector<double>& c1) {
    const long double pi = std::acos(-1.0L);
    std::vector<long double> nodes(size + 1), f0(size + 1), f1(size + 1);
    for (int j = 0; j <= size; ++j) {
        nodes[j] = std::cos(pi * j / size);
        const long double lambda = 0.5L * norm * (1.0L + nodes[j]);
        f0[j] = std::exp(-static_cast<long double>(time) * lambda);
        f1[j] = lambda == 0.0L
                    ? time
                    : -std::expm1(-static_cast<long double>(time) * lambda) / lambda;
    }
    c0.assign(size + 1, 0.0);
    c1.assign(size + 1, 0.0);
    for (int k = 0; k <= size; ++k) {
        const long double cosine = nodes[k];
        const long double endpoint = (k % 2 == 0) ? 1.0L : -1.0L;
        long double sum0 = 0.5L * (f0[0] + endpoint * f0[size]);
        long double sum1 = 0.5L * (f1[0] + endpoint * f1[size]);
        long double previous = 1.0L;
        long double current = cosine;
        for (int j = 1; j < size; ++j) {
            sum0 += f0[j] * current;
            sum1 += f1[j] * current;
            const long double next = 2.0L * cosine * current - previous;
            previous = current;
            current = next;
        }
        const long double factor = (k == 0 || k == size) ? 1.0L : 2.0L;
        c0[k] = static_cast<double>(factor * sum0 / size);
        c1[k] = static_cast<double>(factor * sum1 / size);
    }
}

void prepare_band_matrix(Matrix& matrix) {
    const int n = matrix.n;
    const size_t nnz = matrix.data.size();
    std::set<int> offset_set;
    for (int i = 0; i < n; ++i) {
        for (uint64_t k = matrix.indptr[i]; k < matrix.indptr[i + 1]; ++k) {
            const int offset = static_cast<int>(matrix.indices[k]) - i;
            offset_set.insert(offset);
            if (offset_set.size() > 256) {
                return;
            }
        }
    }
    std::vector<int> offsets(offset_set.begin(), offset_set.end());
    std::sort(offsets.begin(), offsets.end());
    if (offsets.size() * static_cast<size_t>(n) > 4 * nnz) {
        return;
    }
    matrix.band_values.assign(offsets.size() * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (uint64_t k = matrix.indptr[i]; k < matrix.indptr[i + 1]; ++k) {
            const int offset = static_cast<int>(matrix.indices[k]) - i;
            const int diagonal = static_cast<int>(
                std::lower_bound(offsets.begin(), offsets.end(), offset) - offsets.begin());
            matrix.band_values[static_cast<size_t>(diagonal) * n + i] = matrix.data[k];
        }
    }
    matrix.band_offsets = std::move(offsets);
    matrix.use_band = true;
}

void prepare_ell_matrix(Matrix& matrix) {
    if (matrix.use_band || matrix.n > 5000) {
        return;
    }
    const int n = matrix.n;
    const size_t nnz = matrix.data.size();
    int width = 0;
    for (int i = 0; i < n; ++i) {
        width = std::max(width,
                         static_cast<int>(matrix.indptr[i + 1] - matrix.indptr[i]));
    }
    if (width > 64 || static_cast<size_t>(width) * n > 4 * nnz) {
        return;
    }
    matrix.ell_values.assign(static_cast<size_t>(width) * n, 0.0);
    matrix.ell_indices.assign(static_cast<size_t>(width) * n, 0);
    matrix.ell_width = width;
    for (int i = 0; i < n; ++i) {
        int slot = 0;
        for (uint64_t k = matrix.indptr[i]; k < matrix.indptr[i + 1]; ++k) {
            const int at = i * width + slot++;
            matrix.ell_values[at] = matrix.data[k];
            matrix.ell_indices[at] = matrix.indices[k];
        }
    }
    matrix.use_ell = true;
}

class Solver {
public:
    Solver(Matrix matrix, double t, double rtol, double atol, int requests, bool diagonal)
        : matrix_(std::move(matrix)), t_(t), rtol_(rtol), atol_(atol) {
        if (t_ == 0.0 || matrix_.indptr.back() == 0) {
            return;
        }
        if (diagonal) {
            is_diagonal_ = true;
            return;
        }
        norm_inf_ = 0.0;
        double squared_values = 0.0;
        for (int i = 0; i < matrix_.n; ++i) {
            double sum = 0.0;
            for (uint64_t k = matrix_.indptr[i]; k < matrix_.indptr[i + 1]; ++k) {
                sum += std::abs(matrix_.data[k]);
                squared_values += matrix_.data[k] * matrix_.data[k];
            }
            norm_inf_ = std::max(norm_inf_, sum);
        }
        spectral_bound_ = std::min(norm_inf_, std::sqrt(squared_values));
        spectral_bound_ = std::nextafter(spectral_bound_, INFINITY);
        int bandwidth = 0;
        uint64_t positive_off_diagonal = 0;
        uint64_t off_diagonal_count = 0;
        for (int i = 0; i < matrix_.n; ++i) {
            for (uint64_t k = matrix_.indptr[i]; k < matrix_.indptr[i + 1]; ++k) {
                const int column = static_cast<int>(matrix_.indices[k]);
                bandwidth = std::max(bandwidth, std::abs(column - i));
                if (column != i) {
                    ++off_diagonal_count;
                    positive_off_diagonal += matrix_.data[k] > 0.0 ? 1 : 0;
                }
            }
        }
        const bool signed_operator = positive_off_diagonal * 10 > off_diagonal_count;
        chebyshev_safety_ = bandwidth <= 1 ? 0.005 : 0.2;
        if (requests > 1
            && ((matrix_.n <= 256
                 && (rtol_ <= 1e-7 || bandwidth <= matrix_.n / 4
                     || t_ * norm_inf_ > 500.0))
                || (matrix_.n <= 512 && rtol_ <= 1e-7
                    && t_ * norm_inf_ > 500.0))) {
            prepare_dense_eigensystem();
        }
        if (!dense_ready_ && t_ * norm_inf_ > 1.5) {
            prepare_band_matrix(matrix_);
            prepare_ell_matrix(matrix_);
        }
        use_chebyshev_ = (bandwidth <= std::min(512, matrix_.n / 4)
                          && t_ * norm_inf_ > 500.0)
                         || (matrix_.n <= 5000 && rtol_ > 1e-7
                             && !signed_operator
                             && t_ * norm_inf_ > 3000.0);
    }

    std::vector<double> solve(const double* b0, const double* b1) {
        const int n = matrix_.n;
        if (t_ == 0.0) {
            std::vector<double> result(n);
            std::memcpy(result.data(), b0, static_cast<size_t>(n) * sizeof(double));
            return result;
        }
        if (is_diagonal_) {
            std::vector<double> result(n);
            if (!diagonal_ready_) {
                diagonal_.assign(n, 0.0);
                for (int i = 0; i < n; ++i) {
                    for (uint64_t k = matrix_.indptr[i]; k < matrix_.indptr[i + 1]; ++k) {
                        if (matrix_.indices[k] == static_cast<uint32_t>(i)) {
                            diagonal_[i] = matrix_.data[k];
                        }
                    }
                }
                diagonal_ready_ = true;
            }
            for (int i = 0; i < n; ++i) {
                const double value = diagonal_[i];
                const double decay = std::exp(-t_ * value);
                const double phi = value == 0.0 ? t_ : -std::expm1(-t_ * value) / value;
                result[i] = decay * b0[i] + phi * b1[i];
            }
            return result;
        }
        if (dense_ready_) {
            return dense_apply(b0, b1);
        }
        const double eta = t_ * norm_inf_;
        if (eta <= 1.5) {
            return taylor(b0, b1);
        }
        if (use_chebyshev_) {
            return chebyshev(b0, b1);
        }
        need_chebyshev_fallback_ = false;
        std::vector<double> krylov_result = lanczos(b0, b1);
        if (need_chebyshev_fallback_) {
            return chebyshev(b0, b1);
        }
        return krylov_result;
    }

private:
    void prepare_dense_eigensystem() {
        const int n = matrix_.n;
        dense_vectors_.assign(static_cast<size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (uint64_t k = matrix_.indptr[i]; k < matrix_.indptr[i + 1]; ++k) {
                dense_vectors_[i + static_cast<size_t>(matrix_.indices[k]) * n] =
                    matrix_.data[k];
            }
        }
        dense_values_.assign(n, 0.0);
        const int info = LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'U', n,
                                        dense_vectors_.data(), n, dense_values_.data());
        if (info != 0) {
            std::fputs("FAMEXP2: dense eigensolve failed\n", stderr);
            std::_Exit(2);
        }
        dense_ready_ = true;
    }

    std::vector<double> dense_apply(const double* b0, const double* b1) {
        const int n = matrix_.n;
        std::vector<double> c0(n), c1(n), scaled0(n), scaled1(n), result(n);
        cblas_dgemv(CblasColMajor, CblasTrans, n, n, 1.0, dense_vectors_.data(), n,
                    b0, 1, 0.0, c0.data(), 1);
        cblas_dgemv(CblasColMajor, CblasTrans, n, n, 1.0, dense_vectors_.data(), n,
                    b1, 1, 0.0, c1.data(), 1);
        for (int j = 0; j < n; ++j) {
            const double lambda = dense_values_[j];
            scaled0[j] = std::exp(-t_ * lambda) * c0[j];
            const double phi = lambda == 0.0 ? t_ : -std::expm1(-t_ * lambda) / lambda;
            scaled1[j] = phi * c1[j];
        }
        cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1.0, dense_vectors_.data(), n,
                    scaled0.data(), 1, 0.0, result.data(), 1);
        cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1.0, dense_vectors_.data(), n,
                    scaled1.data(), 1, 1.0, result.data(), 1);
        return result;
    }

    void prepare_chebyshev() {
        if (chebyshev_ready_) {
            return;
        }
        int size = 1024;
        const double target0 = 1e-10;
        const double target1 = 1e-12 * std::max(1.0, t_);
        std::vector<double> c0, c1, tail0, tail1;
        for (;;) {
            if (size <= 4096 && rtol_ <= 1e-7
                && (size > 1024 || matrix_.n > 5000)) {
                direct_chebyshev_coefficients(size, spectral_bound_, t_, c0, c1);
            } else {
                const int length = 2 * size;
                std::vector<std::complex<double>> values(length);
                for (int j = 0; j <= size; ++j) {
                    const double x = std::cos(M_PI * j / size);
                    const double lambda = spectral_bound_ * 0.5 * (1.0 + x);
                    const double exponential = std::exp(-t_ * lambda);
                    const double phi = lambda == 0.0 ? t_ : -std::expm1(-t_ * lambda) / lambda;
                    if (j < size) {
                        values[j] = std::complex<double>(exponential, phi);
                        if (j > 0) {
                            values[length - j] = values[j];
                        }
                    } else {
                        values[size] = std::complex<double>(exponential, phi);
                    }
                }
                fft_in_place(values);
                c0.assign(size + 1, 0.0);
                c1.assign(size + 1, 0.0);
                for (int k = 0; k <= size; ++k) {
                    const double denominator = (k == 0 || k == size) ? length : size;
                    c0[k] = values[k].real() / denominator;
                    c1[k] = values[k].imag() / denominator;
                }
            }
            auto make_tail = [](const std::vector<double>& coefficients) {
                std::vector<double> tail(coefficients.size(), 0.0);
                for (int k = static_cast<int>(coefficients.size()) - 2; k >= 0; --k) {
                    tail[k] = tail[k + 1] + std::abs(coefficients[k + 1]);
                }
                return tail;
            };
            tail0 = make_tail(c0);
            tail1 = make_tail(c1);
            if ((tail0[size / 2] <= target0 && tail1[size / 2] <= target1)
                || size >= 131072) {
                break;
            }
            size <<= 1;
        }
        coefficients0_ = std::move(c0);
        coefficients1_ = std::move(c1);
        tails0_ = std::move(tail0);
        tails1_ = std::move(tail1);
        chebyshev_size_ = size;
        chebyshev_ready_ = true;
    }

    int chebyshev_degree(const std::vector<double>& tail, double norm, double output_scale) const {
        if (norm == 0.0) {
            return 0;
        }
        const double limit = chebyshev_safety_ * (atol_ + rtol_ * output_scale) / norm;
        for (int degree = 0; degree <= chebyshev_size_; ++degree) {
            if (tail[degree] <= limit) {
                return degree;
            }
        }
        return chebyshev_size_;
    }

    std::vector<double> chebyshev_apply(const double* b0, const double* b1,
                                        int degree0, int degree1) {
        const int n = matrix_.n;
        const int maximum_degree = std::max(degree0, degree1);
        std::vector<double> storage[2][3];
        double* u1[2] = {nullptr, nullptr};
        double* u2[2] = {nullptr, nullptr};
        double* scratch[2] = {nullptr, nullptr};
        const double* input[2] = {b0, b1};
        const int degrees[2] = {degree0, degree1};
        for (int a = 0; a < 2; ++a) {
            for (int j = 0; j < 3; ++j) {
                storage[a][j].assign(n, 0.0);
            }
            u1[a] = storage[a][0].data();
            u2[a] = storage[a][1].data();
            scratch[a] = storage[a][2].data();
            if (degrees[a] > 0) {
                const double coefficient = a == 0 ? coefficients0_[degrees[a]]
                                                  : coefficients1_[degrees[a]];
                for (int i = 0; i < n; ++i) {
                    u1[a][i] = coefficient * input[a][i];
                }
            }
        }
        const double scale = 4.0 / spectral_bound_;
        for (int k = maximum_degree - 1; k >= 1; --k) {
            const bool active0 = k < degree0;
            const bool active1 = k < degree1;
            if (!active0 && !active1) {
                continue;
            }
            if (active0 && active1) {
                spmv2(matrix_, u1[0], u1[1], scratch[0], scratch[1]);
            } else {
                const int a = active0 ? 0 : 1;
                spmv(matrix_, u1[a], scratch[a]);
            }
            for (int a = 0; a < 2; ++a) {
                if ((a == 0 && !active0) || (a == 1 && !active1)) {
                    continue;
                }
                const double coefficient =
                    a == 0 ? coefficients0_[k] : coefficients1_[k];
                for (int i = 0; i < n; ++i) {
                    scratch[a][i] = coefficient * input[a][i]
                                    + scale * scratch[a][i] - 2.0 * u1[a][i]
                                    - u2[a][i];
                }
                double* temporary = scratch[a];
                scratch[a] = u2[a];
                u2[a] = u1[a];
                u1[a] = temporary;
            }
        }
        std::vector<double> result(n, 0.0);
        const bool active0 = degree0 > 0;
        const bool active1 = degree1 > 0;
        if (active0 && active1) {
            spmv2(matrix_, u1[0], u1[1], scratch[0], scratch[1]);
        } else {
            for (int a = 0; a < 2; ++a) {
                if ((a == 0 && active0) || (a == 1 && active1)) {
                    spmv(matrix_, u1[a], scratch[a]);
                }
            }
        }
        for (int a = 0; a < 2; ++a) {
            const double* coefficients = a == 0 ? coefficients0_.data() : coefficients1_.data();
            if (degrees[a] == 0) {
                for (int i = 0; i < n; ++i) {
                    result[i] += coefficients[0] * input[a][i];
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    result[i] += coefficients[0] * input[a][i]
                                 + 0.5 * scale * scratch[a][i] - u1[a][i] - u2[a][i];
                }
            }
        }
        return result;
    }

    std::vector<double> chebyshev(const double* b0, const double* b1) {
        prepare_chebyshev();
        const int n = matrix_.n;
        const double norm0 = norm2(b0, n);
        const double norm1 = norm2(b1, n);
        int degree0 = norm0 == 0.0 ? 0 : std::min(256, chebyshev_size_);
        int degree1 = norm1 == 0.0 ? 0 : std::min(256, chebyshev_size_);
        std::vector<double> result = chebyshev_apply(b0, b1, degree0, degree1);
        for (int pass = 0; pass < 4; ++pass) {
            const double scale = inf_norm(result.data(), n);
            const int required0 = chebyshev_degree(tails0_, norm0, scale);
            const int required1 = chebyshev_degree(tails1_, norm1, scale);
            if (required0 <= degree0 && required1 <= degree1) {
                break;
            }
            degree0 = std::max(degree0, required0);
            degree1 = std::max(degree1, required1);
            result = chebyshev_apply(b0, b1, degree0, degree1);
        }
        return result;
    }

    struct Sequence {
        int n = 0;
        int capacity = 0;
        int m = 0;
        int function = 0;
        bool active = true;
        bool had_previous = false;
        bool breakdown = false;
        double initial_norm = 0.0;
        double beta = 0.0;
        double estimate = 0.0;
        double companion_estimate = 0.0;
        double difference = 0.0;
        std::unique_ptr<double[]> storage;
        double* q = nullptr;
        double* w = nullptr;
        double* q_basis = nullptr;
        std::vector<double> diagonal;
        std::vector<double> off_diagonal;
        std::vector<double> y;
        std::vector<double> previous;
    };

    std::vector<double> taylor(const double* b0, const double* b1) {
        const int n = matrix_.n;
        std::vector<double> p(n), q(n), wp(n), wq(n), result(n);
        std::memcpy(p.data(), b0, static_cast<size_t>(n) * sizeof(double));
        for (int i = 0; i < n; ++i) {
            q[i] = t_ * b1[i];
            result[i] = p[i] + q[i];
        }
        const double eta = t_ * norm_inf_;
        for (int k = 0; k < 160; ++k) {
            const double pn = norm2(p.data(), n);
            const double qn = norm2(q.data(), n);
            const double r0 = eta / (k + 1.0);
            const double r1 = eta / (k + 2.0);
            if (r0 < 0.45 && r1 < 0.45) {
                const double tail = pn * r0 / (1.0 - r0) + qn * r1 / (1.0 - r1);
                const double threshold = atol_ + rtol_ * inf_norm(result.data(), n);
                if (tail <= 0.01 * threshold) {
                    break;
                }
            }
            if (pn == 0.0 && qn == 0.0) {
                break;
            }
            if (pn != 0.0 && qn != 0.0) {
                spmv2(matrix_, p.data(), q.data(), wp.data(), wq.data());
            } else if (pn != 0.0) {
                spmv(matrix_, p.data(), wp.data());
            } else {
                spmv(matrix_, q.data(), wq.data());
            }
            const double scale0 = -t_ / (k + 1.0);
            const double scale1 = -t_ / (k + 2.0);
            for (int i = 0; i < n; ++i) {
                if (pn != 0.0) {
                    p[i] = scale0 * wp[i];
                    result[i] += p[i];
                }
                if (qn != 0.0) {
                    q[i] = scale1 * wq[i];
                    result[i] += q[i];
                }
            }
        }
        return result;
    }

    void initialize_sequence(Sequence& sequence, const double* b, int function,
                             int capacity) {
        const int n = matrix_.n;
        sequence.n = n;
        sequence.capacity = capacity;
        sequence.function = function;
        sequence.initial_norm = norm2(b, n);
        sequence.active = sequence.initial_norm != 0.0;
        sequence.diagonal.assign(capacity, 0.0);
        sequence.off_diagonal.assign(capacity, 0.0);
        sequence.y.assign(n, 0.0);
        sequence.previous.assign(n, 0.0);
        if (!sequence.active) {
            return;
        }
        sequence.storage.reset(new double[(static_cast<size_t>(capacity) + 3) * n]);
        sequence.q = sequence.storage.get();
        sequence.w = sequence.q + n;
        sequence.q_basis = sequence.w + n;
        for (int i = 0; i < n; ++i) {
            sequence.q[i] = b[i] / sequence.initial_norm;
        }
        std::memcpy(sequence.q_basis, sequence.q, static_cast<size_t>(n) * sizeof(double));
    }

    void evaluate_sequence(Sequence& sequence) {
        const int m = sequence.m;
        std::vector<double> d(sequence.diagonal.begin(), sequence.diagonal.begin() + m);
        std::vector<double> e(sequence.off_diagonal.begin(),
                              sequence.off_diagonal.begin() + (m > 1 ? m - 1 : 0));
        std::vector<double> z(static_cast<size_t>(m) * m);
        const int info = LAPACKE_dstevd(LAPACK_COL_MAJOR, 'V', m, d.data(), e.data(),
                                        z.data(), m);
        if (info != 0) {
            std::fputs("FAMEXP2: tridiagonal eigensolve failed\n", stderr);
            std::exit(2);
        }
        std::vector<double> f(m), other_f(m), coefficients(m), u(m, 0.0);
        for (int j = 0; j < m; ++j) {
            double lambda = d[j];
            if (lambda < 0.0 && lambda > -1e-11 * std::max(1.0, norm_inf_)) {
                lambda = 0.0;
            }
            const double exponential = std::exp(-t_ * lambda);
            const double phi = lambda == 0.0 ? t_ : -std::expm1(-t_ * lambda) / lambda;
            f[j] = sequence.function == 0 ? exponential : phi;
            other_f[j] = sequence.function == 0 ? phi : exponential;
            coefficients[j] = sequence.initial_norm * z[j * m];
        }
        for (int j = 0; j < m; ++j) {
            const double value = f[j] * coefficients[j];
            const double* column = z.data() + static_cast<size_t>(j) * m;
            for (int i = 0; i < m; ++i) {
                u[i] += value * column[i];
            }
        }
        double last = 0.0;
        double other_last = 0.0;
        for (int j = 0; j < m; ++j) {
            const double z_last = z[(m - 1) + static_cast<size_t>(j) * m];
            last += z_last * f[j] * coefficients[j];
            other_last += z_last * other_f[j] * coefficients[j];
        }
        sequence.estimate = sequence.beta * std::abs(last);
        sequence.companion_estimate = sequence.beta * std::abs(other_last);

        if (sequence.had_previous) {
            std::swap(sequence.y, sequence.previous);
        }
        std::fill(sequence.y.begin(), sequence.y.end(), 0.0);
        for (int j = 0; j < m; ++j) {
            if (u[j] != 0.0) {
                cblas_daxpy(sequence.n, u[j],
                            sequence.q_basis + static_cast<size_t>(j) * sequence.n,
                            1, sequence.y.data(), 1);
            }
        }
        sequence.had_previous = true;
        sequence.difference = 0.0;
        if (sequence.had_previous) {
            for (int i = 0; i < sequence.n; ++i) {
                sequence.difference = std::max(
                    sequence.difference, std::abs(sequence.y[i] - sequence.previous[i]));
            }
        }
    }

    std::vector<double> lanczos(const double* b0, const double* b1) {
        const int n = matrix_.n;
        const double norm0 = norm2(b0, n);
        const double norm1 = norm2(b1, n);
        const int active_count = (norm0 != 0.0) + (norm1 != 0.0);
        const int memory_capacity = 250;
        const int capacity = std::min(n, memory_capacity);
        Sequence sequences[2];
        initialize_sequence(sequences[0], b0, 0, capacity);
        initialize_sequence(sequences[1], b1, 1, capacity);
        if (active_count == 0) {
            return std::vector<double>(n, 0.0);
        }

        const double breakdown_scale = 1e-13 * std::max(norm_inf_, 1e-300);
        for (int m = 1; m <= capacity; ++m) {
            if (sequences[0].active && sequences[1].active) {
                spmv2(matrix_, sequences[0].q, sequences[1].q,
                      sequences[0].w, sequences[1].w);
            } else {
                for (int a = 0; a < 2; ++a) {
                    if (sequences[a].active) {
                        spmv(matrix_, sequences[a].q, sequences[a].w);
                    }
                }
            }
            for (int a = 0; a < 2; ++a) {
                Sequence& s = sequences[a];
                if (!s.active) {
                    continue;
                }
                s.m = m;
                const double alpha = cblas_ddot(n, s.q, 1, s.w, 1);
                if (m > 1) {
                    cblas_daxpy(n, -s.beta, s.q_basis + static_cast<size_t>(m - 2) * n,
                                1, s.w, 1);
                }
                cblas_daxpy(n, -alpha, s.q, 1, s.w, 1);
                s.diagonal[m - 1] = alpha;
                s.beta = norm2(s.w, n);
                s.off_diagonal[m - 1] = s.beta;
                if (s.beta <= breakdown_scale) {
                    s.breakdown = true;
                } else {
                    const double inverse = 1.0 / s.beta;
                    for (int i = 0; i < n; ++i) {
                        s.q[i] = s.w[i] * inverse;
                    }
                    std::memcpy(s.q_basis + static_cast<size_t>(m) * n, s.q,
                                static_cast<size_t>(n) * sizeof(double));
                }
            }

            const bool checkpoint = m == 10 || m % late_checkpoint == 0 || m == capacity
                                    || sequences[0].breakdown || sequences[1].breakdown;
            if (!checkpoint) {
                continue;
            }
            for (int a = 0; a < 2; ++a) {
                if (sequences[a].active) {
                    evaluate_sequence(sequences[a]);
                }
            }
            std::vector<double> combined(n, 0.0);
            for (int a = 0; a < 2; ++a) {
                for (int i = 0; i < n; ++i) {
                    combined[i] += sequences[a].y[i];
                }
            }
            const double threshold = atol_ + rtol_ * inf_norm(combined.data(), n);
            bool any_active = false;
            for (int a = 0; a < 2; ++a) {
                Sequence& s = sequences[a];
                if (!s.active) {
                    continue;
                }
                const double safety = a == 0 ? safety_zero : safety_one;
                const bool stable = !s.had_previous || s.difference <= difference_limit * threshold;
                const bool companion_ok = a == 1
                                              || s.companion_estimate <= safety_one * threshold;
                if ((s.estimate <= safety * threshold && stable && companion_ok)
                    || s.breakdown) {
                    s.active = false;
                } else {
                    any_active = true;
                }
            }
            if (!any_active) {
                break;
            }
        }

        std::vector<double> result(n);
        for (int i = 0; i < n; ++i) {
            result[i] = sequences[0].y[i] + sequences[1].y[i];
        }
        for (int a = 0; a < 2; ++a) {
            if (sequences[a].active) {
                std::fputs("FAMEXP2: Lanczos capacity reached before convergence\n", stderr);
                need_chebyshev_fallback_ = true;
            }
        }
        return result;
    }

    Matrix matrix_;
    double t_;
    double rtol_;
    double atol_;
    double norm_inf_ = 0.0;
    double spectral_bound_ = 0.0;
    bool is_diagonal_ = false;
    bool diagonal_ready_ = false;
    std::vector<double> diagonal_;
    bool use_chebyshev_ = false;
    double chebyshev_safety_ = 0.05;
    bool chebyshev_ready_ = false;
    bool need_chebyshev_fallback_ = false;
    int chebyshev_size_ = 0;
    std::vector<double> coefficients0_;
    std::vector<double> coefficients1_;
    std::vector<double> tails0_;
    std::vector<double> tails1_;
    bool dense_ready_ = false;
    std::vector<double> dense_values_;
    std::vector<double> dense_vectors_;
};

bool detect_diagonal(const Matrix& matrix) {
    if (matrix.indptr.back() == 0) {
        return true;
    }
    for (int i = 0; i < matrix.n; ++i) {
        for (uint64_t k = matrix.indptr[i]; k < matrix.indptr[i + 1]; ++k) {
            if (matrix.indices[k] != static_cast<uint32_t>(i)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    std::fputs("READY\n", stdout);
    std::fflush(stdout);
    char magic[8];
    read_exact(magic, sizeof(magic));
    if (std::memcmp(magic, "FAMEXP2\n", 8) != 0) {
        return 2;
    }
    uint32_t header_size = 0;
    read_exact(&header_size, sizeof(header_size));
    std::string header(header_size, '\0');
    read_exact(header.data(), header_size);
    Matrix matrix;
    matrix.n = static_cast<int>(number_field(header, "n"));
    const int nnz = static_cast<int>(number_field(header, "nnz"));
    const int requests = static_cast<int>(number_field(header, "requests"));
    const double t = number_field(header, "t");
    const double rtol = number_field(header, "rtol");
    const double atol = number_field(header, "atol");
    matrix.indptr.resize(matrix.n + 1);
    matrix.indices.resize(nnz);
    matrix.data.resize(nnz);
    read_exact(matrix.indptr.data(), static_cast<size_t>(matrix.n + 1) * sizeof(uint64_t));
    read_exact(matrix.indices.data(), static_cast<size_t>(nnz) * sizeof(uint32_t));
    read_exact(matrix.data.data(), static_cast<size_t>(nnz) * sizeof(double));
    if (t == 0.0 || nnz == 0) {
        std::vector<double> b0(matrix.n), b1(matrix.n);
        for (int request = 0; request < requests; ++request) {
            read_exact(b0.data(), static_cast<size_t>(matrix.n) * sizeof(double));
            read_exact(b1.data(), static_cast<size_t>(matrix.n) * sizeof(double));
            if (t != 0.0) {
                for (int i = 0; i < matrix.n; ++i) {
                    b0[i] += t * b1[i];
                }
            }
            write_all(b0.data(), b0.size() * sizeof(double));
        }
        std::_Exit(0);
    }
    const bool diagonal = detect_diagonal(matrix);
    Solver solver(std::move(matrix), t, rtol, atol, requests, diagonal);

    std::vector<double> b0(matrix.n), b1(matrix.n);
    for (int request = 0; request < requests; ++request) {
        read_exact(b0.data(), static_cast<size_t>(matrix.n) * sizeof(double));
        read_exact(b1.data(), static_cast<size_t>(matrix.n) * sizeof(double));
        std::vector<double> result = solver.solve(b0.data(), b1.data());
        for (double value : result) {
            if (!std::isfinite(value)) {
                std::fputs("FAMEXP2: nonfinite result\n", stderr);
                return 4;
            }
        }
        write_all(result.data(), result.size() * sizeof(double));
    }
    std::_Exit(0);
}
