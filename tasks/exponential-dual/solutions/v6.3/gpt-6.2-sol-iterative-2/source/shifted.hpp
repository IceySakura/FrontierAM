#pragma once

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace famexp {

using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

class CappedLDLT : public Eigen::SimplicialLDLT<Sparse, Eigen::Upper> {
public:
    bool compute_capped(const Sparse& a, size_t cap, double flop_cap) {
        Sparse permuted(a.rows(), a.cols());
        const Sparse* p = nullptr;
        ordering(a, p, permuted);

        // Symbolic elimination-tree reachability, with a running fill cap.
        // A reached earlier column in row k contributes one entry of L.
        const int n = a.rows();
        std::vector<int> ancestor(n, -1), visited(n, -1), counts(n, 0);
        size_t fill = 0;
        for (int k = 0; k < n; ++k) {
            visited[k] = k;
            for (Sparse::InnerIterator ent(*p,k); ent; ++ent) {
                int i = ent.row();
                if (i >= k) break;
                while (visited[i] != k) {
                    visited[i] = k;
                    if (++fill > cap) return false;
                    ++counts[i];
                    if (ancestor[i] < 0) ancestor[i] = k;
                    i = ancestor[i];
                }
            }
        }
        double work = 0;
        for (int count : counts) work += static_cast<double>(count)*(count+1);
        if (work > flop_cap) return false;
#ifdef FAMEXP_DIAGNOSTIC
        std::fprintf(stderr, "shifted factor n=%d fill=%zu work=%g\n", n, fill, work);
#endif
        analyzePattern_preordered(*p, true);
        factorize_preordered<true>(*p);
        if (info() != Eigen::Success) return false;
        return (vectorD().array() > 0).all() && vectorD().allFinite();
    }
};

class ShiftedInverse {
public:
    static constexpr double shift = 16.;
    bool valid = false;

    bool prepare(int n, double t, const std::vector<uint32_t>& row,
                 const std::vector<uint32_t>& col, const std::vector<double>& data,
                 const std::vector<double>& diag, size_t cap, double flop_cap) {
        n_ = n;
        const double alpha = t / shift;
        scale_.resize(n);
        for (int i = 0; i < n; ++i)
            scale_[i] = 1.0 / std::sqrt(1.0+alpha*diag[i]);
        Sparse mat(n,n);
        mat.reserve(row.back()/2 + n);
        for (int i = 0; i < n; ++i) {
            mat.startVec(i);
            for (uint32_t j = row[i]; j < row[i+1] && col[j] < static_cast<uint32_t>(i); ++j) {
                if (data[j] != 0)
                    mat.insertBack(col[j],i) = alpha*data[j]*scale_[i]*scale_[col[j]];
            }
            mat.insertBack(i,i) = 1.;
        }
        mat.finalize();
        valid = factor_.compute_capped(mat, cap, flop_cap);
        if (!valid) return false;
        rhs_.resize(n);
        work_.resize(n);
        return true;
    }

    void apply(const double* input, double* output) {
        for (int i = 0; i < n_; ++i) rhs_[i] = scale_[i]*input[i];
        work_ = factor_.solve(rhs_);
        for (int i = 0; i < n_; ++i) output[i] = scale_[i]*work_[i];
    }

private:
    int n_ = 0;
    CappedLDLT factor_;
    Eigen::VectorXd rhs_, work_, scale_;
};

} // namespace famexp
