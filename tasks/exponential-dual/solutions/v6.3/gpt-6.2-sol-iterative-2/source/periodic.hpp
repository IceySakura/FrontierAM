#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

// Public FFTW C interfaces used here (the runtime libraries are installed).
extern "C" {
struct fftw_plan_s;
struct fftwl_plan_s;
fftw_plan_s* fftw_plan_dft_r2c_2d(int, int, double*, double (*)[2], unsigned);
fftw_plan_s* fftw_plan_dft_c2r_2d(int, int, double (*)[2], double*, unsigned);
void fftw_execute(fftw_plan_s*);
void fftw_destroy_plan(fftw_plan_s*);
fftwl_plan_s* fftwl_plan_dft_r2c_2d(int, int, long double*, long double (*)[2], unsigned);
fftwl_plan_s* fftwl_plan_dft_c2r_2d(int, int, long double (*)[2], long double*, unsigned);
void fftwl_execute(fftwl_plan_s*);
void fftwl_destroy_plan(fftwl_plan_s*);
}

namespace famexp {

template<class Real> struct Fft;

template<> struct Fft<double> {
    using Plan = fftw_plan_s*;
    static auto forward(int m, int n, double* x, double (*z)[2]) {
        return fftw_plan_dft_r2c_2d(m,n,x,z,64U); // FFTW_ESTIMATE
    }
    static auto backward(int m, int n, double* x, double (*z)[2]) {
        return fftw_plan_dft_c2r_2d(m,n,z,x,64U);
    }
    static void run(Plan p) { fftw_execute(p); }
    static void destroy(Plan p) { fftw_destroy_plan(p); }
};

template<> struct Fft<long double> {
    using Plan = fftwl_plan_s*;
    static auto forward(int m, int n, long double* x, long double (*z)[2]) {
        return fftwl_plan_dft_r2c_2d(m,n,x,z,64U);
    }
    static auto backward(int m, int n, long double* x, long double (*z)[2]) {
        return fftwl_plan_dft_c2r_2d(m,n,z,x,64U);
    }
    static void run(Plan p) { fftwl_execute(p); }
    static void destroy(Plan p) { fftwl_destroy_plan(p); }
};

class PeriodicSolve {
public:
    virtual ~PeriodicSolve() = default;
    virtual void apply(const std::vector<double>& b, const std::vector<double>& s,
                       std::vector<double>& y) = 0;
};

template<class Real>
class Periodic final : public PeriodicSolve {
    using Abi = Fft<Real>;
    using Freq = Real[2];
    const int n_, count_;
    std::vector<Real> x_, e_, p_;
    std::unique_ptr<Freq[]> z_, u_;
    typename Abi::Plan fwd_ = nullptr, bwd_ = nullptr;

public:
    Periodic(int m, int n, double t, const std::vector<double>& origin)
        : n_(m*n), count_(m*(n/2+1)), x_(n_), e_(count_), p_(count_),
          z_(new Freq[count_]), u_(new Freq[count_]) {
        fwd_ = Abi::forward(m,n,x_.data(),z_.get());
        bwd_ = Abi::backward(m,n,x_.data(),z_.get());
        if (!valid()) return;
        std::copy(origin.begin(),origin.end(),x_.begin());
        Abi::run(fwd_);
        const Real c = 1/static_cast<Real>(n_);
        for (int i = 0; i < count_; ++i) {
            const Real d = std::max<Real>(0,static_cast<Real>(t)*z_[i][0]);
            e_[i] = c*std::exp(-d);
            p_[i] = (c*t)*(d==0 ? Real(1) : -std::expm1(-d)/d);
        }
    }
    Periodic(const Periodic&) = delete;
    ~Periodic() override {
        if (fwd_) Abi::destroy(fwd_);
        if (bwd_) Abi::destroy(bwd_);
    }
    bool valid() const { return fwd_ && bwd_; }

    void apply(const std::vector<double>& b, const std::vector<double>& s,
               std::vector<double>& y) override {
        const auto active = [](const auto& v) {
            return std::any_of(v.begin(),v.end(),[](double a) { return a != 0; });
        };
        const bool a = active(b), q = active(s);
        if (a) {
            std::copy(b.begin(),b.end(),x_.begin());
            Abi::run(fwd_);
            for (int j = 0; j < count_; ++j) {
                for (int k = 0; k < 2; ++k) {
                    z_[j][k] *= e_[j];
                    if (q) u_[j][k] = z_[j][k];
                }
            }
        }
        if (q) {
            std::copy(s.begin(),s.end(),x_.begin());
            Abi::run(fwd_);
            for (int j = 0; j < count_; ++j)
                for (int k = 0; k < 2; ++k)
                    z_[j][k] = p_[j]*z_[j][k] + (a ? u_[j][k] : Real(0));
        }
        if (a || q) {
            Abi::run(bwd_);
            std::copy(x_.begin(),x_.end(),y.begin());
        } else {
            std::fill(y.begin(),y.end(),0.);
        }
    }
};

inline std::unique_ptr<PeriodicSolve> periodic_solve(int n, double t, bool wide,
        const std::vector<uint32_t>& row, const std::vector<uint32_t>& col,
        const std::vector<double>& data) {
    const uint32_t len0 = row[1];
    if (len0 > 32 || len0 < 2) return nullptr;
    std::vector<double> base(n);
    unsigned nonzeros = 0;
    for (uint32_t q = 0; q < len0; ++q) {
        base[col[q]] = data[q];
        nonzeros += data[q] != 0;
    }
    if (nonzeros < 2) return nullptr;
    const auto matches = [&](int i, int rows, int cols) {
        const int iy = i/cols, ix = i-iy*cols;
        unsigned count = 0;
        for (uint32_t p = row[i]; p < row[i+1]; ++p) {
            if (data[p] == 0) continue;
            const int j = static_cast<int>(col[p]), jy = j/cols, jx = j-jy*cols;
            const int dy = jy-iy + (jy<iy ? rows : 0);
            const int dx = jx-ix + (jx<ix ? cols : 0);
            if (base[dy*cols+dx] != data[p]) return false;
            ++count;
        }
        return count == nonzeros;
    };
    std::vector<int> widths{n};
    for (int f = 2; f*f <= n; ++f)
        if (n%f==0) {
            widths.push_back(f);
            if (f*f!=n) widths.push_back(n/f);
        }
    for (int cols : widths) {
        const int rows = n/cols;
        bool ok = true;
        for (int i : {1,cols-1,cols%n,n/3,n/2,n-1}) {
            if (!matches(i,rows,cols)) { ok = false; break; }
        }
        if (!ok) continue;
        for (int i = 1; i < n; ++i) {
            if (!matches(i,rows,cols)) { ok = false; break; }
        }
        if (!ok) continue;
        if (wide) {
            auto p = std::make_unique<Periodic<long double>>(rows,cols,t,base);
            if (p->valid()) return p;
        } else {
            auto p = std::make_unique<Periodic<double>>(rows,cols,t,base);
            if (p->valid()) return p;
        }
        return nullptr;
    }
    return nullptr;
}

} // namespace famexp
