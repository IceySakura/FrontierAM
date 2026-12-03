#include <algorithm>
#include <cmath>
#include <vector>

// Minimize .5 x'Hx - b'x over x >= 0, starting from a feasible warm start.
extern "C" void bundle_qp(int n, const double* h, const double* b, double* x) {
    std::vector<int> p;
    std::vector<unsigned char> active(n, 0);
    std::vector<double> l(n*n), y(n), diag(n);
    double bscale = 0, xscale = 0;
    for (int i = 0; i < n; ++i) {
        bscale = std::max(bscale, std::abs(b[i]));
        xscale = std::max(xscale, x[i]);
        diag[i] = 1.0 / std::sqrt(h[i*n+i]);
    }
    for (int i = 0; i < n; ++i) {
        if (x[i] > xscale * 1e-10) {
            p.push_back(i);
            active[i] = 1;
        } else {
            x[i] = 0;
        }
    }
    const double tol = 2e-11 * bscale + 1e-18;
    int factored = 0;
    for (int it = 0; it < 5*n + 15; ++it) {
        const int k = static_cast<int>(p.size());
        for (int i = factored; i < k; ++i) {
            double* li = &l[i*n];
            const double* hi = &h[p[i]*n];
            for (int j = 0; j < i; ++j) {
                const double* lj = &l[j*n];
                double z = hi[p[j]];
                for (int s = 0; s < j; ++s) z -= li[s] * lj[s];
                li[j] = z / lj[j];
            }
            double z = hi[p[i]];
            for (int j = 0; j < i; ++j) z -= li[j] * li[j];
            li[i] = std::sqrt(std::max(z, 1e-16 * hi[p[i]]));
        }
        factored = k;
        for (int i = 0; i < k; ++i) {
            double z = b[p[i]];
            const double* li = &l[i*n];
            for (int j = 0; j < i; ++j) z -= li[j] * y[j];
            y[i] = z / li[i];
        }
        for (int i = k - 1; i >= 0; --i) {
            double z = y[i];
            for (int j = i+1; j < k; ++j) z -= l[j*n+i] * y[j];
            y[i] = z / l[i*n+i];
        }
        int drop = -1;
        double fraction = 1;
        for (int i = 0; i < k; ++i) {
            if (y[i] <= 0) {
                double f = (x[p[i]] > 0) ? x[p[i]] / (x[p[i]] - y[i]) : 0;
                if (f <= fraction) {
                    fraction = f;
                    drop = i;
                }
            }
        }
        if (drop >= 0) {
            for (int i = 0; i < k; ++i)
                x[p[i]] = std::max(0.0, x[p[i]] + fraction * (y[i] - x[p[i]]));
            x[p[drop]] = 0;
            active[p[drop]] = 0;
            p.erase(p.begin()+drop);
            factored = drop;
            continue;
        }
        for (int i = 0; i < k; ++i) x[p[i]] = y[i];
        double mx = 0;
        int enter = -1;
        for (int i = 0; i < n; ++i) {
            if (active[i]) continue;
            double residual = b[i];
            for (const int j : p) residual -= h[i*n+j] * x[j];
            if (residual > tol && residual * diag[i] > mx) {
                mx = residual * diag[i];
                enter = i;
            }
        }
        if (enter < 0) return;
        p.push_back(enter);
        active[enter] = 1;
    }
}
