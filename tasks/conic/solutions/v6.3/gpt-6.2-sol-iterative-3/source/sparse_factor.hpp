#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace conic {

using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
inline Time deadline(double seconds) {
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(std::min(3600., seconds)));
}

// A fixed upper-triangular CSC pattern. The diagonal is explicit.
class SymFactor {
public:
    int n;
    const int *p, *i;
    int64_t range = 0, work = 0;
    int modified = 0, tail = 0;
    bool dense = false, ready = false;
    std::vector<int> perm, pos;
    std::vector<double> scales;

    SymFactor(int n, const int *p, const int *i, const double *sign, Time end, int ordering=0,
              const std::vector<int> *hint=nullptr);
    bool factor(const double *v, double reg, Time end);
    void linear(const double *b, double *x);
    double solve(const double *b, double *x, int refine=3);
    void mul(const double *x, double *y) const;

private:
    const double *values = nullptr;
    int chol_sign = 0;
    std::vector<double> sgn, mat, workbuf, sy, invd, lx, update_p, update_m;
    std::vector<int> diag, cp, ci, src, lp, li, up, ui, curs, pivot, lend;
    std::vector<double> temp, residual, step, candidate, check;
    void make_dense();
    bool symbolize(Time end);
    bool dense_factor(int dim, const double *sign);
    void dense_solve(int dim, double *out);
};

} // namespace conic
