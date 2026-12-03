#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

extern "C" void gs(const int n, const int* rp, const int* ci, const double* a,
                   const int* order, const double* inv, const double* rhs,
                   double* x, const int sweeps, const int backwards) {
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int k = 0; k < n; ++k) {
            int i = order[backwards ? n - 1 - k : k];
            double v = rhs[i];
            for (int p = rp[i]; p < rp[i+1]; ++p)
                v -= a[p] * x[ci[p]];
            x[i] += inv[i] * v;
        }
    }
}

// Error propagation on a row-major panel, used only to generate test vectors.
extern "C" void gs_panel(const int n, const int m, const int* rp, const int* ci,
                         const double* a, const int* order, const double* inv,
                         double* x, const int sweeps) {
    std::vector<double> v(m);
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int k = 0; k < n; ++k) {
            int i = order[k];
            std::fill(v.begin(), v.end(), 0.);
            for (int p = rp[i]; p < rp[i+1]; ++p) {
                const double* y = x + ci[p]*m;
                double aij = a[p];
                for (int t = 0; t < m; ++t) v[t] += aij * y[t];
            }
            double* y = x + i*m;
            for (int t = 0; t < m; ++t) y[t] -= inv[i]*v[t];
        }
    }
}

// In-place minimization of the interpolation energy, with a fixed row support,
// fixed row sums, and optional non-negativity. A singleton support is fixed.
extern "C" void energy(const int n, const int nc, const int* rp, const int* ci,
                       const double* a, const double* inv, const int* order,
                       const int* pp, const int* pc, double* p, const double* sum,
                       const int sweeps, const double nonneg) {
    std::vector<int> where(nc, -1);
    std::vector<double> q, sorted;
    for (int s = 0; s < sweeps; ++s) {
        for (int k = 0; k < n; ++k) {
            const int i = order[(s & 1) ? n-1-k : k];
            const int start = pp[i], len = pp[i+1]-start;
            if (len <= 1) continue;
            q.assign(len, 0.);
            for (int j = 0; j < len; ++j) where[pc[start+j]] = j;
            for (int t = rp[i]; t < rp[i+1]; ++t) {
                const int j = ci[t];
                if (j == i) continue;
                const double w = -a[t]*inv[i];
                for (int h = pp[j]; h < pp[j+1]; ++h) {
                    int loc = where[pc[h]];
                    if (loc >= 0) q[loc] += w*p[h];
                }
            }
            double shift = (sum[i] - std::accumulate(q.begin(),q.end(),0.))/len;
            if (nonneg > 0 && *std::min_element(q.begin(),q.end()) + shift < 0) {
                sorted = q;
                std::sort(sorted.begin(),sorted.end(),std::greater<double>());
                double r = sum[i];
                for (int j = 0; j < len; ++j) {
                    r -= sorted[j];
                    shift = r/(j+1);
                    if (j+1 == len || sorted[j+1]+shift <= 0) break;
                }
            }
            for (int j = 0; j < len; ++j) {
                p[start+j] = nonneg > 0 ? std::max(0.,q[j]+shift) : q[j]+shift;
                where[pc[start+j]] = -1;
            }
        }
    }
}

// Weighted greedy matching, taking sparsity and current aggregate sizes into account.
extern "C" int matching(const int n, const int* rp, const int* ci, const double* v,
                        const int* order, const int* sizes, const int cap,
                        const double threshold, const int attach, int* result) {
    std::fill(result,result+n,-1);
    std::vector<int> load;
    load.reserve(n);
    int nc = 0;
    for (int k = 0; k < n; ++k) {
        const int u = order[k];
        if (result[u] >= 0) continue;
        int best = -1;
        double quality = threshold;
        for (int p = rp[u]; p < rp[u+1]; ++p) {
            const int j = ci[p];
            if (j != u && result[j] < 0 && sizes[u] + sizes[j] <= cap && v[p] > quality) {
                best = j;
                quality = v[p];
            }
        }
        if (best >= 0) {
            result[u] = result[best] = nc++;
            load.push_back(sizes[u] + sizes[best]);
        }
    }
    for (int k = 0; k < n; ++k) {
        const int u = order[k];
        if (result[u] >= 0) continue;
        int best = -1;
        double quality = threshold;
        if (attach) {
            for (int p = rp[u]; p < rp[u+1]; ++p) {
                const int c = result[ci[p]];
                if (c < 0 || load[c]+sizes[u]>cap || v[p]<=quality) continue;
                best = c;
                quality = v[p];
            }
        }
        if (best >= 0) {
            result[u] = best;
            load[best] += sizes[u];
        } else {
            result[u] = nc++;
            load.push_back(sizes[u]);
        }
    }
    return nc;
}

// Relocate one vertex at a time to balance its weighted earlier/later
// neighborhoods. A relocation only changes edges incident to that vertex.
extern "C" void balanced_order(const int n, const int* rp, const int* ci, const double* a,
                              const double* inv, const int* initial, double theta,
                              const int passes, int* result) {
    std::vector<double> pos(n), tail(n,0.);
    std::copy(initial, initial+n, result);
    std::vector<int> edges;
    for (int s = 0; s < passes; ++s) {
        for (int j = 0; j < n; ++j) pos[result[j]] = j;
        for (int i = 0; i < n; ++i) {
            tail[i] = 0.;
            for (int k = rp[i]; k < rp[i+1]; ++k)
                if (a[k]<0 && pos[ci[k]]>pos[i]) tail[i] -= a[k]*inv[i];
        }
        for (int t = 0; t < n; ++t) {
            int i = result[(s & 1) ? n-1-t : t];
            edges.clear();
            double cur = 0., val = 0.;
            for (int k = rp[i]; k < rp[i+1]; ++k) {
                if (a[k]>=0 || ci[k]==i) continue;
                const int j = ci[k];
                cur -= a[k]*inv[i];
                edges.push_back(k);
                if (pos[j] < pos[i]) {
                    double dw = a[k]*inv[j];
                    val += dw*(2*(tail[j]-theta)+dw);
                }
            }
            if (edges.size() < 2) continue;
            const double start = val;
            double best = 0., base = (tail[i]-theta)*(tail[i]-theta);
            int choose = -1;
            std::sort(edges.begin(),edges.end(),[&](int k,int l){
                return pos[ci[k]] < pos[ci[l]];
            });
            for (int k = 0; k <= int(edges.size()); ++k) {
                if (k>0) {
                    int e = edges[k-1], j = ci[e];
                    double y = -a[e]*inv[j];
                    cur += a[e]*inv[i];
                    // Previous candidate places i before j; the next places i after.
                    double old = tail[j]-theta-(pos[j]<pos[i] ? y : 0.);
                    val += y*(2*old+y);
                } else {
                    val = start;
                }
                if (k>0 && k<int(edges.size()) &&
                    pos[ci[edges[k-1]]] == pos[ci[edges[k]]]) continue;
                double newval = val + (cur-theta)*(cur-theta) - base;
                if (newval < best-1.e-13) {
                    best = newval;
                    choose = k;
                }
            }
            if (choose<0) continue;
            const double lo = choose>0 ? pos[ci[edges[choose-1]]] : pos[ci[edges[0]]]-1.;
            const double hi = choose<int(edges.size()) ? pos[ci[edges[choose]]] : lo+1.;
            const double p = .5*(lo+hi);
            if (p==lo || p==hi) continue;
            for (int e : edges) {
                const int j = ci[e];
                if ((pos[j]<pos[i]) != (pos[j]<p)) {
                    const double sign = pos[j]<p ? 1. : -1.;
                    tail[j] -= sign*a[e]*inv[j];
                    tail[i] += sign*a[e]*inv[i];
                }
            }
            pos[i] = p;
        }
        std::stable_sort(result,result+n,[&](int i,int j){return pos[i]<pos[j];});
    }
}

struct SparseView {
    int rows, cols;
    const int *ptr, *ind;
    const double *val;
};

struct CycleView {
    SparseView a, p, pt;
    int kind, nu, gamma;
    const int *perm;
    const double *parameters;
};

namespace {
struct Workspace {
    std::vector<double> r, b, e, b2, e2;
    explicit Workspace(const CycleView& c) : r(c.a.rows), b(c.p.cols), e(c.p.cols),
                                              b2(c.p.cols), e2(c.p.cols) {}
};

inline void sparse(const SparseView& a, const double* x, double* y, const double* base,
                   double sign) {
    for (int i = 0; i < a.rows; ++i) {
        double s = 0.;
        for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) s += a.val[k]*x[a.ind[k]];
        y[i] = base ? base[i] + sign*s : s;
    }
}

void smooth(const CycleView& c, const double* b, double* x, double* r, bool reverse) {
    if (c.kind == 0) {
        gs(c.a.rows, c.a.ptr, c.a.ind, c.a.val, c.perm, c.parameters, b, x, c.nu, reverse);
        return;
    }
    for (int k = 0; k < c.nu; ++k) {
        int j = reverse ? c.nu-1-k : k;
        const double* d = c.parameters + c.a.rows*j;
        sparse(c.a, x, r, b, -1.);
        for (int i = 0; i < c.a.rows; ++i) x[i] += d[i]*r[i];
    }
}

void apply_cycle(const CycleView* views, int level, int depth, int n_bottom,
                 const double* bottom, Workspace* work, const double* b, double* x) {
    if (level == depth) {
        for (int i = 0; i < n_bottom; ++i) {
            double r = 0.;
            for (int j = 0; j < n_bottom; ++j) r += bottom[i*n_bottom+j]*b[j];
            x[i] = r;
        }
        return;
    }
    const auto& v = views[level];
    auto& t = work[level];
    const int n = v.a.rows;
    std::fill(x, x+n, 0.);
    smooth(v, b, x, t.r.data(), false);
    sparse(v.a, x, t.r.data(), b, -1.);
    sparse(v.pt, t.r.data(), t.b.data(), nullptr, 1.);
    apply_cycle(views, level+1, depth, n_bottom, bottom, work, t.b.data(), t.e.data());
    if (v.gamma == 2 && level+1 < depth) {
        sparse(views[level+1].a, t.e.data(), t.b2.data(), t.b.data(), -1.);
        apply_cycle(views, level+1, depth, n_bottom, bottom, work, t.b2.data(), t.e2.data());
        for (int i = 0; i < v.p.cols; ++i) t.e[i] += t.e2[i];
    }
    sparse(v.p, t.e.data(), x, x, 1.);
    smooth(v, b, x, t.r.data(), true);
}

inline double inner(const double* x, const double* y, int n) {
    double r = 0.;
    for (int i = 0; i < n; ++i) r += x[i]*y[i];
    return r;
}
}

extern "C" int amg_lanczos(const CycleView* views, int depth, int n_bottom,
                            const double* bottom, const double* start,
                            int steps, int full, double* alphas, double* betas) {
    const SparseView& a = views[0].a;
    const int n = a.rows;
    std::vector<Workspace> work;
    work.reserve(depth);
    for (int i = 0; i < depth; ++i) work.emplace_back(views[i]);
    std::vector<double> u(start,start+n), au(n), previous(n,0.), z(n), az(n);
    std::vector<double> basis(full ? n*steps : 0), abasis(full ? n*steps : 0);
    sparse(a, u.data(), au.data(), nullptr, 1.);
    double norm = inner(u.data(),au.data(),n);
    if (!std::isfinite(norm) || norm <= 0.) return 0;
    norm = 1./std::sqrt(norm);
    for (int i = 0; i < n; ++i) {
        u[i] *= norm;
        au[i] *= norm;
    }
    double last = 0.;
    for (int j = 0; j < steps; ++j) {
        apply_cycle(views, 0, depth, n_bottom, bottom, work.data(), au.data(), z.data());
        const double alpha = inner(au.data(), z.data(), n);
        if (!std::isfinite(alpha)) return 0;
        alphas[j] = alpha;
        if (j+1 == steps) return steps;
        for (int i = 0; i < n; ++i) z[i] -= alpha*u[i] + last*previous[i];
        if (full) {
            std::copy(u.begin(),u.end(),basis.data()+j*n);
            std::copy(au.begin(),au.end(),abasis.data()+j*n);
            for (int k = 0; k <= j; ++k) {
                const double c = inner(abasis.data()+k*n,z.data(),n);
                const double* t = basis.data()+k*n;
                for (int i = 0; i < n; ++i) z[i] -= c*t[i];
            }
        }
        sparse(a, z.data(), az.data(), nullptr, 1.);
        const double bn = inner(z.data(),az.data(),n);
        if (bn < 2.e-25) return j+1;
        if (!std::isfinite(bn)) return 0;
        last = betas[j] = std::sqrt(bn);
        const double inv = 1./last;
        previous.swap(u);
        for (int i = 0; i < n; ++i) {
            u[i] = inv*z[i];
            au[i] = inv*az[i];
        }
    }
    return steps;
}
