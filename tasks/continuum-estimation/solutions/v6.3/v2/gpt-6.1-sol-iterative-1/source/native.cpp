#include <algorithm>
#include <cmath>
#include <limits>

namespace {
using Real = long double;
constexpr int MaxN = 8;
constexpr int MaxM = 48;

struct Result {
    double evidence, estimate, scale;
};

Real logsum(Real a, Real b) {
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

void divided(int n, const Real* x, const Real* value, Real* out) {
    Real a[MaxN];
    std::copy(value, value + n, a);
    out[0] = a[0];
    for (int k = 1; k < n; ++k) {
        for (int i = 0; i < n - k; ++i)
            a[i] = (a[i + 1] - a[i]) / (x[i + k] - x[i]);
        out[k] = a[0];
    }
}

bool solve(int n, const Real matrix[MaxN][MaxN], const Real* rhs,
           Real* solution, Real& logdet) {
    Real a[MaxN][MaxN], b[MaxN];
    for (int i = 0; i < n; ++i) {
        b[i] = rhs[i];
        for (int j = 0; j < n; ++j)
            a[i][j] = matrix[i][j];
    }
    logdet = 0;
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(a[i][k]) > std::abs(a[pivot][k])) pivot = i;
        if (!(std::abs(a[pivot][k]) > 1e-100L)) return false;
        std::swap(b[k], b[pivot]);
        for (int j = k; j < n; ++j) std::swap(a[k][j], a[pivot][j]);
        logdet += std::log(std::abs(a[k][k]));
        for (int i = k + 1; i < n; ++i) {
            Real f = a[i][k] / a[k][k];
            b[i] -= f * b[k];
            for (int j = k + 1; j < n; ++j)
                a[i][j] -= f * a[k][j];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        Real v = b[i];
        for (int j = i + 1; j < n; ++j) v -= a[i][j] * solution[j];
        solution[i] = v / a[i][i];
    }
    return true;
}

struct SparseFit {
    int n, d;
    Real x[MaxN], lx[MaxN], y[MaxN], dy[MaxN], norm, noise, dominance;

    SparseFit(int count, const double* xx, const double* yy, double nn, double dom = 0) {
        n = count; d = n - 1; noise = nn; dominance = dom;
        for (int i = 0; i < n; ++i) {
            x[i] = xx[i]; lx[i] = std::log(x[i]); y[i] = yy[i];
        }
        divided(n, x, y, dy);
        norm = 0;
        for (int i = 1; i < n; ++i) norm += dy[i] * dy[i];
        norm = std::sqrt(norm);
    }

    bool moments(Real p, Real q, Real& a, Real& b, Real* residual,
                 Real jac[2][2], bool arithmetic) const {
        Real f[MaxN], g[MaxN], df[MaxN], dg[MaxN];
        Real fp[MaxN], gp[MaxN], dfp[MaxN], dgp[MaxN];
        for (int i = 0; i < n; ++i) {
            f[i] = std::exp(p * lx[i]); g[i] = std::exp(q * lx[i]);
            df[i] = f[i] * lx[i]; dg[i] = g[i] * lx[i];
        }
        divided(n, x, f, fp); divided(n, x, g, gp);
        divided(n, x, df, dfp); divided(n, x, dg, dgp);
        Real det = fp[1] * gp[2] - fp[2] * gp[1];
        if (!(std::abs(det) > 1e-50L)) return false;
        a = (dy[1] * gp[2] - dy[2] * gp[1]) / det;
        b = (fp[1] * dy[2] - fp[2] * dy[1]) / det;
        Real ap = -a * (dfp[1] * gp[2] - dfp[2] * gp[1]) / det;
        Real bp = -a * (fp[1] * dfp[2] - fp[2] * dfp[1]) / det;
        Real aq = -b * (dgp[1] * gp[2] - dgp[2] * gp[1]) / det;
        Real bq = -b * (fp[1] * dgp[2] - fp[2] * dgp[1]) / det;
        for (int i = 3; i < n; ++i) {
            residual[i - 3] = (a * fp[i] + b * gp[i] - dy[i]) / norm;
            jac[i - 3][0] = (ap * fp[i] + bp * gp[i] + a * dfp[i]) / norm;
            jac[i - 3][1] = (aq * fp[i] + bq * gp[i] + b * dgp[i]) / norm;
            if (arithmetic) jac[i - 3][0] += jac[i - 3][1];
        }
        return std::isfinite(a) && std::isfinite(b);
    }

    bool output(Real p, Real q, bool arithmetic, Real prior, double* out) const {
        Real a, b, residual[2], jac[2][2];
        if (!moments(p, q, a, b, residual, jac, arithmetic)) return false;
        if (std::abs(residual[0]) > 1e-9L ||
            (!arithmetic && std::abs(residual[1]) > 1e-9L)) return false;
        Real f[MaxN], g[MaxN], df[MaxN], dg[MaxN];
        for (int i = 0; i < n; ++i) {
            f[i] = std::exp(p * lx[i]); g[i] = std::exp(q * lx[i]);
            df[i] = f[i] * lx[i]; dg[i] = g[i] * lx[i];
        }
        Real matrix[MaxN][MaxN] = {}, endpoint[MaxN], lambda[MaxN], logdet;
        for (int i = 0; i < d; ++i) {
            matrix[0][i] = f[i + 1] - f[0];
            matrix[1][i] = g[i + 1] - g[0];
            matrix[2][i] = a * (df[i + 1] - df[0]);
            if (arithmetic)
                matrix[2][i] += b * (dg[i + 1] - dg[0]);
            else
                matrix[3][i] = b * (dg[i + 1] - dg[0]);
        }
        endpoint[0] = f[0]; endpoint[1] = g[0];
        endpoint[2] = a * df[0];
        if (arithmetic) endpoint[2] += b * dg[0];
        else endpoint[3] = b * dg[0];
        if (!solve(d, matrix, endpoint, lambda, logdet)) return false;
        Real w0 = 1, variance = 0;
        for (int i = 0; i < d; ++i) {
            w0 += lambda[i];
            variance += lambda[i] * lambda[i];
        }
        variance += w0 * w0;
        Real coefficient = -1e100L;
        for (Real ratio : {.05L, .1L, .2L, .4L, .8L, 1.6L, 3.2L}) {
            Real qq = a * a + b * b / (ratio * ratio);
            Real value = -std::log(ratio) - std::log(qq);
            coefficient = logsum(coefficient, value);
        }
        coefficient -= std::log(7.L);
        const Real pscale = 1.5L;
        const Real pn = (1 + .06L / pscale) * std::exp(-.06L / pscale)
            - (1 + 7.5L / pscale) * std::exp(-7.5L / pscale);
        Real param = std::log(p) - 2 * std::log(pscale) - p / pscale - std::log(pn);
        if (!arithmetic) {
            Real delta = q - p;
            Real dn = 1.05L * std::exp(-.05L) - 13 * std::exp(-12.L);
            param += std::log(delta) - delta - std::log(dn);
        }
        Real constant = arithmetic ? std::log(2.L) : std::log(std::acos(-1.L));
        Real evidence = std::log(prior) + constant + coefficient + param - logdet;
        if (dominance > 0) {
            Real logratio = std::log(std::max(std::abs(a), 1e-300L))
                - std::log(std::max(std::abs(b), 1e-300L)) + (p - q) * lx[0];
            evidence += dominance * std::min(0.L, logratio);
        }
        Real pred = y[0] - a * f[0] - b * g[0];
        Real scale = noise * std::sqrt(variance);
        if (!std::isfinite(evidence) || !std::isfinite(pred) || !std::isfinite(scale))
            return false;
        out[0] = evidence; out[1] = pred; out[2] = scale;
        out[3] = p; out[4] = q; out[5] = arithmetic ? 1 : 2;
        return true;
    }

    int find(double* out) const {
        int count = 0;
        if (n == 4) {
            const Real steps[] = {.5L, 1.L, 2.L, 3.L};
            const Real priors[] = {.01L, .06L, .05L, .01L};
            for (int st = 0; st < 4; ++st) {
                Real step = steps[st], previous = 0, previousp = .06L;
                bool valid = false;
                for (int i = 0; i <= 400; ++i) {
                    Real p = .06L + (7.5L - .06L) * i / 400;
                    Real a, b, res[2], jac[2][2];
                    bool ok = moments(p, p + step, a, b, res, jac, true);
                    if (ok && valid && res[0] * previous < 0) {
                        Real lo = previousp, hi = p, flo = previous;
                        for (int it = 0; it < 60; ++it) {
                            Real mid = (lo + hi) / 2;
                            if (!moments(mid, mid + step, a, b, res, jac, true)) break;
                            if (res[0] * flo > 0) {lo = mid; flo = res[0];}
                            else hi = mid;
                        }
                        Real root = (lo + hi) / 2;
                        if (count < 30 && output(root, root + step, true, priors[st], out + count * 6))
                            ++count;
                    }
                    valid = ok;
                    if (ok) {
                        moments(p, p + step, a, b, res, jac, true);
                        previous = res[0]; previousp = p;
                    }
                }
            }
        } else if (n == 5) {
            for (Real p0 : {.12L, .3L, .6L, 1.L, 1.5L, 2.L, 3.L, 4.5L, 6.L}) {
                for (Real delta : {.15L, .5L, 1.L, 2.L, 4.L, 7.L}) {
                    Real p = p0, q = p0 + delta, a, b, res[2], jac[2][2];
                    Real error = 1e100L;
                    bool ok = false;
                    for (int it = 0; it < 75; ++it) {
                        if (!moments(p, q, a, b, res, jac, false)) break;
                        error = std::hypot(res[0], res[1]);
                        if (error < 5e-17L) {ok = true; break;}
                        Real det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                        if (!(std::abs(det) > 1e-35L)) break;
                        Real dp = (res[0] * jac[1][1] - res[1] * jac[0][1]) / det;
                        Real dq = (jac[0][0] * res[1] - jac[1][0] * res[0]) / det;
                        bool moved = false;
                        Real fraction = 1;
                        for (int back = 0; back < 28; ++back, fraction /= 2) {
                            Real pp = p - fraction * dp, qq = q - fraction * dq;
                            if (!(pp > .06L && pp < 7.5L && qq - pp > .05L && qq - pp < 12)) continue;
                            Real aa, bb, rr[2], jj[2][2];
                            if (!moments(pp, qq, aa, bb, rr, jj, false)) continue;
                            if (std::hypot(rr[0], rr[1]) < error) {
                                p = pp; q = qq; moved = true; break;
                            }
                        }
                        if (!moved) {ok = error < 1e-10L; break;}
                    }
                    if (!ok && error < 1e-10L) ok = true;
                    if (!ok) continue;
                    bool duplicate = false;
                    for (int i = 0; i < count; ++i)
                        if (std::hypot(p - out[6 * i + 3], q - out[6 * i + 4]) < 1e-4L)
                            duplicate = true;
                    if (!duplicate && count < 30 && output(p, q, false, .12L, out + count * 6))
                        ++count;
                }
            }
        }
        return count;
    }
};

struct SmallQR {
    int n, m;
    Real a[MaxN][MaxN] = {}, h[MaxN][MaxN] = {}, tau[MaxN] = {};
    Real logvolume = 0;
    bool valid = true;
    SmallQR(int nn, int mm, const Real f[MaxN][MaxN]) : n(nn), m(mm) {
        if (n < 1 || n > MaxN || m < 1 || m > n) {valid = false; return;}
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) a[i][j] = f[i][j];
        for (int col = 0; col < m; ++col) {
            Real s = 0;
            for (int i = col; i < n; ++i) s += a[i][col] * a[i][col];
            Real diagonal = -std::copysign(std::sqrt(s), a[col][col]);
            if (!(std::abs(diagonal) > 1e-100L)) {valid = false; return;}
            for (int i = col; i < n; ++i) h[col][i] = a[i][col];
            h[col][col] -= diagonal;
            Real hh = 0;
            for (int i = col; i < n; ++i) hh += h[col][i] * h[col][i];
            tau[col] = 2 / hh;
            for (int j = col + 1; j < m; ++j) {
                Real dot = 0;
                for (int i = col; i < n; ++i) dot += h[col][i] * a[i][j];
                dot *= tau[col];
                for (int i = col; i < n; ++i) a[i][j] -= h[col][i] * dot;
            }
            a[col][col] = diagonal;
            for (int i = col + 1; i < n; ++i) a[i][col] = 0;
            logvolume += std::log(std::abs(diagonal));
        }
    }
    void transform(const Real* input, Real* out) const {
        for (int i = 0; i < n; ++i) out[i] = input[i];
        for (int col = 0; col < m; ++col) {
            Real dot = 0;
            for (int i = col; i < n; ++i) dot += h[col][i] * out[i];
            dot *= tau[col];
            for (int i = col; i < n; ++i) out[i] -= h[col][i] * dot;
        }
    }
    void coefficients(const Real* y, Real* c) const {
        Real yy[MaxN];
        transform(y, yy);
        for (int i = m - 1; i >= 0; --i) {
            Real v = yy[i];
            for (int j = i + 1; j < m; ++j) v -= a[i][j] * c[j];
            c[i] = v / a[i][i];
        }
    }
    Real intercept_norm() const {
        Real v[MaxN], norm = 0;
        for (int i = 0; i < m; ++i) {
            Real rhs = i == 0 ? 1 : 0;
            for (int j = 0; j < i; ++j) rhs -= a[j][i] * v[j];
            v[i] = rhs / a[i][i];
            norm += v[i] * v[i];
        }
        return std::sqrt(norm);
    }
};

struct ExactFit {
    int n;
    Real x[MaxN], lx[MaxN], y[MaxN], noise;
    ExactFit(int count, const double* xx, const double* yy, double nn) {
        n = count; noise = nn;
        for (int i = 0; i < n; ++i) {
            x[i] = xx[i]; lx[i] = std::log(x[i]); y[i] = yy[i];
        }
    }

    Real objective(Real p, int k, bool logarithm, Real step,
                   Real& change, Real* coefficients = nullptr, Real* gradient = nullptr) const {
        change = 0;
        Real f[MaxN][MaxN] = {}, deriv[MaxN][MaxN] = {};
        for (int i = 0; i < n; ++i) {
            f[i][0] = 1;
            f[i][1] = std::exp(p * lx[i]);
            deriv[i][1] = f[i][1] * lx[i];
            if (k == 2) {
                f[i][2] = logarithm ? f[i][1] * lx[i] : std::exp((p + step) * lx[i]);
                deriv[i][2] = f[i][2] * lx[i];
            }
        }
        SmallQR qr(n, k + 1, f);
        if (!qr.valid) return 1e100L;
        Real c[MaxN], yy[MaxN], g[MaxN] = {}, gg[MaxN];
        qr.coefficients(y, c);
        qr.transform(y, yy);
        for (int i = 0; i < n; ++i)
            for (int j = 1; j <= k; ++j) g[i] += c[j] * deriv[i][j];
        qr.transform(g, gg);
        Real rss = 0, cross = 0, variance = 0;
        for (int i = k + 1; i < n; ++i) {
            rss += yy[i] * yy[i];
            cross += yy[i] * gg[i];
            variance += gg[i] * gg[i];
        }
        change = variance > 1e-100L ? cross / variance : 0;
        if (coefficients) std::copy(c, c + k + 1, coefficients);
        if (gradient) std::copy(g, g + n, gradient);
        return rss;
    }

    bool output(Real p, int k, bool logarithm, Real step, bool unknown,
                Real prior, double* out) const {
        Real dp, c[MaxN], g[MaxN];
        Real rss = objective(p, k, logarithm, step, dp, c, g);
        if (!(rss < 100 * n * noise * noise)) return false;
        int m = k + 1 + (unknown ? 1 : 0);
        Real f[MaxN][MaxN] = {};
        for (int i = 0; i < n; ++i) {
            f[i][0] = 1; f[i][1] = std::exp(p * lx[i]);
            if (k == 2) f[i][2] = logarithm ? f[i][1] * lx[i] : std::exp((p + step) * lx[i]);
            if (unknown) f[i][k + 1] = g[i];
        }
        SmallQR qr(n, m, f);
        if (!qr.valid) return false;
        Real coefficient;
        if (k == 1) coefficient = -std::log(std::abs(c[1]));
        else {
            coefficient = -1e100L;
            for (Real ratio : {.05L, .1L, .2L, .4L, .8L, 1.6L, 3.2L}) {
                Real qq = c[1] * c[1] + c[2] * c[2] / (ratio * ratio);
                coefficient = logsum(coefficient, -std::log(ratio) - std::log(qq));
            }
            coefficient -= std::log(7.L) + std::log(std::acos(-1.L));
        }
        Real param = 0;
        if (unknown) {
            const Real pscale = 1.5L;
            const Real pn = (1 + .06L / pscale) * std::exp(-.06L / pscale)
                - (1 + 7.5L / pscale) * std::exp(-7.5L / pscale);
            param = std::log(p) - 2 * std::log(pscale) - p / pscale - std::log(pn);
        }
        Real pi = std::acos(-1.L);
        Real logCd = std::lgamma(static_cast<Real>(n - 1) / 2)
            - static_cast<Real>(n - 1) / 2 * std::log(pi);
        Real evidence = std::log(prior) + coefficient + param - logCd - qr.logvolume
            - static_cast<Real>(n - m) * (std::log(noise) + .5L * std::log(2 * pi))
            - rss / (2 * noise * noise);
        Real scale = noise * qr.intercept_norm();
        if (!std::isfinite(evidence) || !std::isfinite(c[0]) || !std::isfinite(scale))
            return false;
        out[0] = evidence; out[1] = c[0]; out[2] = scale; out[3] = p;
        out[4] = logarithm ? p : p + step; out[5] = 3 + k + (logarithm ? 2 : 0);
        return true;
    }

    int find(double* out) const {
        int count = 0;
        for (int pattern = 0; pattern < 6; ++pattern) {
            int k = pattern == 0 ? 1 : 2;
            bool log = pattern == 5;
            if (n <= k + 2) continue;
            Real steps[] = {1, .5L, 1, 2, 3, 1};
            Real priors[] = {.08L, .005L, .03L, .025L, .005L, .025L};
            Real step = steps[pattern];
            Real vals[101];
            for (int i = 0; i <= 100; ++i) {
                Real change;
                vals[i] = objective(.06L + 7.44L * i / 100, k, log, step, change);
            }
            for (int i = 1; i < 100; ++i) {
                if (!(vals[i] <= vals[i - 1] && vals[i] <= vals[i + 1])) continue;
                Real p = .06L + 7.44L * i / 100;
                for (int it = 0; it < 60; ++it) {
                    Real change;
                    Real rss = objective(p, k, log, step, change);
                    if (std::abs(change) < 2e-16L) break;
                    bool moved = false;
                    for (Real fraction = 1; fraction > 1e-8L; fraction /= 2) {
                        Real pp = p + fraction * change, c;
                        if (!(pp > .06L && pp < 7.5L)) continue;
                        if (objective(pp, k, log, step, c) < rss) {
                            p = pp; moved = true; break;
                        }
                    }
                    if (!moved) break;
                }
                if (count < 30 && output(p, k, log, step, true, priors[pattern], out + count * 6))
                    ++count;
            }
        }
        for (Real p : {.5L, 1.L, 1.5L, 2.L, 2.5L, 3.L, 4.L}) {
            if (count < 30 && output(p, 2, true, 1, false, .004L, out + count * 6))
                ++count;
        }
        return count;
    }
};

struct CanonicalFit {
    int n, d, k;
    Real x[MaxN], lx[MaxN], y[MaxN], dy[MaxN], norm, noise;
    CanonicalFit(int count, const double* xx, const double* yy, double nn) {
        n = count; d = n - 1; k = n - 2; noise = nn;
        for (int i = 0; i < n; ++i) {
            x[i] = xx[i]; lx[i] = std::log(x[i]); y[i] = yy[i];
        }
        divided(n, x, y, dy);
        norm = 0;
        for (int i = 1; i < n; ++i) norm += dy[i] * dy[i];
        norm = std::sqrt(norm);
    }

    void features(Real p, int type, Real step, Real base,
                  Real f[MaxN][MaxN], Real df[MaxN][MaxN]) const {
        for (int j = 0; j < k; ++j) {
            Real power = p;
            int logarithm = 0;
            bool variable = true;
            if (type == 0) power = p + j * step;
            else if (type == 1) logarithm = j;
            else if (type == 2) {
                if (j == 1) logarithm = 1;
                if (j == 2) power = p + step;
            } else if (type == 3 && j > 0) {
                power = base + (j - 1) * step;
                variable = false;
            }
            for (int i = 0; i < n; ++i) {
                Real v = std::exp(power * lx[i]);
                for (int l = 0; l < logarithm; ++l) v *= lx[i];
                f[i][j] = v;
                df[i][j] = variable ? v * lx[i] : 0;
            }
        }
    }

    bool moments(Real p, int type, Real step, Real base, Real* c,
                 Real& value, Real& derivative) const {
        Real f[MaxN][MaxN], df[MaxN][MaxN], dd[MaxN][MaxN], dp[MaxN][MaxN];
        features(p, type, step, base, f, df);
        for (int j = 0; j < k; ++j) {
            Real v[MaxN], vv[MaxN], dv[MaxN], dvv[MaxN];
            for (int i = 0; i < n; ++i) {v[i] = f[i][j]; dv[i] = df[i][j];}
            divided(n, x, v, vv); divided(n, x, dv, dvv);
            for (int i = 0; i < n; ++i) {dd[i][j] = vv[i]; dp[i][j] = dvv[i];}
        }
        Real matrix[MaxN][MaxN] = {}, rhs[MaxN], logdet;
        for (int i = 0; i < k; ++i) {
            rhs[i] = dy[i + 1];
            for (int j = 0; j < k; ++j) matrix[i][j] = dd[i + 1][j];
        }
        if (!solve(k, matrix, rhs, c, logdet)) return false;
        Real drhs[MaxN] = {}, dc[MaxN];
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) drhs[i] -= dp[i + 1][j] * c[j];
        if (!solve(k, matrix, drhs, dc, logdet)) return false;
        value = -dy[d]; derivative = 0;
        for (int j = 0; j < k; ++j) {
            value += dd[d][j] * c[j];
            derivative += dp[d][j] * c[j] + dd[d][j] * dc[j];
        }
        value /= norm; derivative /= norm;
        return std::isfinite(value) && std::isfinite(derivative);
    }

    bool output(Real p, int type, Real step, Real base, Real prior, int tag, double* out) const {
        Real c[MaxN], value, derivative;
        if (!moments(p, type, step, base, c, value, derivative) || std::abs(value) > 1e-9L)
            return false;
        Real f[MaxN][MaxN], df[MaxN][MaxN], jt[MaxN][MaxN] = {}, endpoint[MaxN] = {};
        features(p, type, step, base, f, df);
        for (int j = 0; j < k; ++j) {
            endpoint[j] = f[0][j];
            endpoint[k] += c[j] * df[0][j];
            for (int i = 0; i < d; ++i) {
                jt[j][i] = f[i + 1][j] - f[0][j];
                jt[k][i] += c[j] * (df[i + 1][j] - df[0][j]);
            }
        }
        Real lambda[MaxN], logdet;
        if (!solve(d, jt, endpoint, lambda, logdet)) return false;
        Real w0 = 1, variance = 0;
        for (int i = 0; i < d; ++i) {
            w0 += lambda[i];
            variance += lambda[i] * lambda[i];
        }
        variance += w0 * w0;
        Real coefficient = -1e100L;
        const int nr = 13;
        for (int ir = 0; ir < nr; ++ir) {
            Real r = std::exp(std::log(.025L) + std::log(120.L) * ir / (nr - 1));
            Real q = 0, logstd = 0;
            for (int j = 0; j < k; ++j) {
                Real sd = 1;
                if (type == 0) {
                    sd = std::pow(r, j);
                    if (j == 2) sd /= std::sqrt(2.L);
                } else if (k == 2) {
                    if (j == 1) sd = r;
                } else if (type != 1 && j == 2) sd = r;
                q += c[j] * c[j] / (sd * sd);
                logstd += std::log(sd);
            }
            coefficient = logsum(coefficient, -logstd - static_cast<Real>(k) / 2 * std::log(q));
        }
        coefficient -= std::log(static_cast<Real>(nr));
        Real pi = std::acos(-1.L);
        Real constant = std::lgamma(static_cast<Real>(k) / 2) - std::lgamma(static_cast<Real>(d) / 2)
            + static_cast<Real>(d - k) / 2 * std::log(pi);
        const Real pscale = 1.5L;
        const Real pn = (1 + .06L / pscale) * std::exp(-.06L / pscale)
            - (1 + 7.5L / pscale) * std::exp(-7.5L / pscale);
        Real param = std::log(p) - 2 * std::log(pscale) - p / pscale - std::log(pn);
        Real evidence = std::log(prior) + constant + coefficient + param - logdet;
        Real prediction = y[0];
        for (int j = 0; j < k; ++j) prediction -= c[j] * f[0][j];
        Real scale = noise * std::sqrt(variance);
        if (!std::isfinite(evidence) || !std::isfinite(prediction) || !std::isfinite(scale))
            return false;
        out[0] = evidence; out[1] = prediction; out[2] = scale;
        out[3] = p; out[4] = base; out[5] = tag;
        return true;
    }

    int find(double* out) const {
        struct Pattern {int type; Real step, base, prior;};
        Pattern patterns[12];
        int np = 0;
        if (n == 4) {
            patterns[np++] = {1, 1, 0, .025L};
            patterns[np++] = {3, 1, 1, .025L};
            patterns[np++] = {3, 1, 2, .04L};
            patterns[np++] = {3, 1, 3, .01L};
            patterns[np++] = {3, 1, 4, .02L};
        } else {
            patterns[np++] = {0, 1, 0, .025L};
            patterns[np++] = {0, 2, 0, .025L};
            patterns[np++] = {1, 1, 0, .015L};
            patterns[np++] = {2, 1, 0, .02L};
            patterns[np++] = {2, 2, 0, .01L};
            patterns[np++] = {3, 2, 2, .04L};
            patterns[np++] = {3, 1, 1, .025L};
            patterns[np++] = {3, 1, 3, .01L};
            patterns[np++] = {3, 1, 4, .015L};
        }
        int count = 0;
        for (int pattern = 0; pattern < np; ++pattern) {
            auto config = patterns[pattern];
            Real previousp = 0, previous = 0;
            bool previousok = false;
            for (int i = 0; i <= 320; ++i) {
                Real p = .06L + 7.44L * i / 320, c[MaxN], value = 0, derivative = 0;
                bool ok = moments(p, config.type, config.step, config.base, c, value, derivative);
                bool crossing = false;
                if (config.type == 3) {
                    for (int j = 0; j < k - 1; ++j) {
                        Real fixed = config.base + j * config.step;
                        if (previousp <= fixed && p >= fixed) crossing = true;
                    }
                }
                if (ok && previousok && !crossing && value * previous < 0) {
                    Real lo = previousp, hi = p, vlo = previous;
                    for (int it = 0; it < 58; ++it) {
                        Real mid = (lo + hi) / 2, v, dv;
                        if (!moments(mid, config.type, config.step, config.base, c, v, dv)) break;
                        if (v * vlo > 0) {lo = mid; vlo = v;} else hi = mid;
                    }
                    Real root = (lo + hi) / 2;
                    bool duplicate = false;
                    for (int j = 0; j < count; ++j)
                        if (out[j * 6 + 5] == pattern && std::abs(out[j * 6 + 3] - root) < 1e-5L)
                            duplicate = true;
                    if (!duplicate && count < 40 &&
                        output(root, config.type, config.step, config.base, config.prior,
                               pattern, out + count * 6))
                        ++count;
                }
                previousok = ok; previousp = p;
                if (ok) previous = value;
            }
        }
        return count;
    }
};

int real_polynomial_roots(Real* c, int degree, Real* roots) {
    Real size = 0;
    for (int i = 0; i <= degree; ++i) size = std::max(size, std::abs(c[i]));
    if (!(size > 0)) return 0;
    while (degree > 0 && std::abs(c[degree]) < 1e-18L * size) --degree;
    int count = 0;
    if (degree == 1) roots[count++] = -c[0] / c[1];
    else if (degree == 2) {
        Real discriminant = c[1] * c[1] - 4 * c[2] * c[0];
        if (discriminant >= 0) {
            Real v = -.5L * (c[1] + std::copysign(std::sqrt(discriminant), c[1]));
            roots[count++] = v / c[2];
            if (v != 0 && discriminant > 1e-28L * size * size)
                roots[count++] = c[0] / v;
        }
    } else if (degree == 3) {
        Real a = c[2] / c[3], b = c[1] / c[3], e = c[0] / c[3];
        Real p = b - a * a / 3;
        Real q = 2 * a * a * a / 27 - a * b / 3 + e;
        Real disc = q * q / 4 + p * p * p / 27;
        if (disc > 0) {
            Real s = std::sqrt(disc);
            roots[count++] = std::cbrt(-q / 2 + s) + std::cbrt(-q / 2 - s) - a / 3;
        } else if (p < 0) {
            Real arg = -q / (2 * std::sqrt(-p * p * p / 27));
            arg = std::max(-1.L, std::min(1.L, arg));
            Real angle = std::acos(arg) / 3;
            Real radius = 2 * std::sqrt(-p / 3);
            Real pi = std::acos(-1.L);
            for (int j = 0; j < 3; ++j)
                roots[count++] = radius * std::cos(angle + 2 * pi * j / 3) - a / 3;
        } else roots[count++] = -a / 3;
    }
    for (int i = 0; i < count; ++i) {
        for (int it = 0; it < 6; ++it) {
            Real f = c[degree], df = 0;
            for (int j = degree - 1; j >= 0; --j) {
                df = df * roots[i] + f;
                f = f * roots[i] + c[j];
            }
            if (df == 0) break;
            Real change = f / df;
            roots[i] -= change;
            if (std::abs(change) < 1e-17L * (1 + std::abs(roots[i]))) break;
        }
    }
    return count;
}

struct PadeFit {
    int n, d;
    Real x[MaxN], lx[MaxN], y[MaxN], noise;
    PadeFit(int count, const double* xx, const double* yy, double nn) {
        n = count; d = n - 1; noise = nn;
        for (int i = 0; i < n; ++i) {x[i] = xx[i]; lx[i] = std::log(x[i]); y[i] = yy[i];}
    }

    int models(Real p, Real step, int denominator, Real prior, int tag, double* out) const {
        int k = n - denominator - 1, m = denominator + 1;
        Real f[MaxN][MaxN] = {}, u[MaxN][MaxN] = {};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) f[i][j] = std::exp((p + step * j) * lx[i]);
            for (int j = 0; j < m; ++j) u[i][j] = std::exp((step * j) * lx[i]);
        }
        SmallQR numerator(n, k, f);
        if (!numerator.valid) return 0;
        Real a[MaxN][MaxN] = {}, b[MaxN][MaxN] = {};
        for (int j = 0; j < m; ++j) {
            Real v[MaxN], yy[MaxN], du[MaxN];
            for (int i = 0; i < n; ++i) {v[i] = u[i][j]; yy[i] = y[i] * v[i];}
            numerator.transform(v, du); numerator.transform(yy, v);
            bool overlap = false;
            for (int l = 0; l < k; ++l)
                if (std::abs(step * j - (p + step * l)) < 1e-12L) overlap = true;
            for (int i = 0; i < m; ++i) {
                a[i][j] = v[k + i];
                b[i][j] = overlap ? 0 : du[k + i];
            }
        }
        Real polynomial[4] = {};
        int permutation[3] = {0, 1, 2};
        do {
            int inversions = 0;
            for (int i = 0; i < m; ++i)
                for (int j = i + 1; j < m; ++j)
                    if (permutation[i] > permutation[j]) ++inversions;
            Real term[4] = {1, 0, 0, 0};
            for (int i = 0; i < m; ++i) {
                Real next[4] = {};
                for (int j = 0; j <= i; ++j) {
                    next[j] += term[j] * a[i][permutation[i]];
                    next[j + 1] -= term[j] * b[i][permutation[i]];
                }
                std::copy(next, next + 4, term);
            }
            for (int j = 0; j <= m; ++j)
                polynomial[j] += inversions % 2 ? -term[j] : term[j];
        } while (std::next_permutation(permutation, permutation + m));
        Real roots[3];
        int nr = real_polynomial_roots(polynomial, m, roots), count = 0;
        for (int root = 0; root < nr; ++root) {
            Real t = roots[root];
            if (!std::isfinite(t) || std::abs(t) > 1e5L) continue;
            Real matrix[MaxN][MaxN] = {}, rhs[MaxN], c[MaxN] = {};
            for (int i = 0; i < n; ++i) {
                rhs[i] = y[i] - t;
                for (int j = 0; j < k; ++j) matrix[i][j] = f[i][j];
                for (int j = 1; j < m; ++j) matrix[i][k + j - 1] = -rhs[i] * u[i][j];
            }
            SmallQR linear(n, d, matrix);
            if (!linear.valid) continue;
            linear.coefficients(rhs, c);
            Real jac[MaxN][MaxN] = {};
            bool valid = true;
            for (int it = 0; it < 4; ++it) {
                for (int i = 0; i < n; ++i) {
                    Real q = 1, pp = 0;
                    for (int j = 0; j < k; ++j) pp += c[j] * f[i][j];
                    for (int j = 1; j < m; ++j) q += c[k + j - 1] * u[i][j];
                    if (!(std::abs(q) > 1e-12L)) {valid = false; break;}
                    rhs[i] = y[i] - t - pp / q;
                    jac[i][0] = 1;
                    for (int j = 0; j < k; ++j) jac[i][1 + j] = f[i][j] / q;
                    for (int j = 1; j < m; ++j) jac[i][k + j] = -pp * u[i][j] / (q * q);
                }
                if (!valid) break;
                SmallQR qr(n, n, jac);
                if (!qr.valid) {valid = false; break;}
                Real change[MaxN];
                qr.coefficients(rhs, change);
                t += change[0];
                for (int j = 0; j < d; ++j) c[j] += change[1 + j];
            }
            if (!valid) continue;
            Real minimum = 1, q1 = 1;
            for (int j = 1; j < m; ++j) q1 += c[k + j - 1];
            minimum = std::min(minimum, q1);
            if (denominator == 2 && c[k + 1] > 0) {
                Real vertex = -c[k] / (2 * c[k + 1]);
                if (vertex > 0 && vertex < 1)
                    minimum = std::min(minimum, 1 + c[k] * vertex + c[k + 1] * vertex * vertex);
            }
            if (!(minimum > .01L)) continue;
            Real residual2 = 0;
            for (int i = 0; i < n; ++i) {
                Real q = 1, pp = 0;
                for (int j = 0; j < k; ++j) pp += c[j] * f[i][j];
                for (int j = 1; j < m; ++j) q += c[k + j - 1] * u[i][j];
                Real error = y[i] - t - pp / q;
                residual2 += error * error;
                jac[i][0] = 1;
                for (int j = 0; j < k; ++j) jac[i][1 + j] = f[i][j] / q;
                for (int j = 1; j < m; ++j) jac[i][k + j] = -pp * u[i][j] / (q * q);
            }
            if (residual2 > 100 * n * noise * noise) continue;
            SmallQR qr(n, n, jac);
            if (!qr.valid) continue;
            Real coefficient = -1e100L, denominator_prior = -1e100L;
            for (int ir = 0; ir < 13; ++ir) {
                Real r = std::exp(std::log(.025L) + std::log(120.L) * ir / 12);
                Real q = 0, logstd = 0;
                for (int j = 0; j < k; ++j) {
                    Real sd = std::pow(r, j);
                    if (j == 2) sd /= std::sqrt(2.L);
                    q += c[j] * c[j] / (sd * sd);
                    logstd += std::log(sd);
                }
                coefficient = logsum(coefficient, -logstd - static_cast<Real>(k) / 2 * std::log(q));
                q = 0; logstd = 0;
                for (int j = 1; j < m; ++j) {
                    Real sd = std::pow(r, j);
                    q += c[k + j - 1] * c[k + j - 1] / (sd * sd);
                    logstd += std::log(sd);
                }
                denominator_prior = logsum(denominator_prior, -logstd - q / 2);
            }
            Real pi = std::acos(-1.L);
            coefficient -= std::log(13.L);
            denominator_prior -= std::log(13.L) + static_cast<Real>(denominator) / 2 * std::log(2 * pi);
            Real constant = std::lgamma(static_cast<Real>(k) / 2) - std::lgamma(static_cast<Real>(d) / 2)
                + static_cast<Real>(d - k) / 2 * std::log(pi);
            Real evidence = std::log(prior) + coefficient + denominator_prior + constant - qr.logvolume;
            Real scale = noise * qr.intercept_norm();
            if (!std::isfinite(evidence) || !std::isfinite(t) || !std::isfinite(scale)) continue;
            out[count * 6] = evidence;
            out[count * 6 + 1] = t;
            out[count * 6 + 2] = scale;
            out[count * 6 + 3] = p;
            out[count * 6 + 4] = step;
            out[count * 6 + 5] = tag * 2 + denominator - 1;
            ++count;
        }
        return count;
    }

    int find(double* out) const {
        struct Config {Real p, step, prior;};
        Config configs[] = {
            {1, 1, .03L}, {2, 1, .015L}, {2, 2, .03L}, {4, 1, .02L},
            {4, 2, .01L}, {.5L, 1, .003L}, {1.5L, 1, .003L}, {3, 1, .003L},
            {1, 2, .006L}
        };
        int count = 0;
        for (int i = 0; i < static_cast<int>(sizeof(configs) / sizeof(configs[0])); ++i) {
            for (int denominator = 1; denominator <= 2; ++denominator) {
                Real weight = n == 5 ? (denominator == 2 ? .6L : .4L)
                                    : (denominator == 1 ? .6L : .4L);
                if (count <= 44)
                    count += models(configs[i].p, configs[i].step, denominator,
                                    configs[i].prior * weight, i, out + count * 6);
            }
        }
        return count;
    }
};

Result evaluate(int n, const double* xin, const double* yin, double noise0,
                double p0, double step0, double r0, int family0, double alpha0) {
    const int d = n - 1;
    if (n < 2 || n > MaxN || !(r0 > 0))
        return {-1e300, 0, 1e100};
    Real x[MaxN], lx[MaxN], phi[MaxN][MaxM] = {};
    Real degree[MaxM] = {};
    const Real p = p0, step = step0, r = r0, alpha = alpha0;
    const Real noise = noise0;
    int family = family0;
    int k = 16, taildegree = -1;
    Real tailpower = 0;
    if (family == 6 || family == 7 || family == 8 || family == 9) {
        k = family == 6 ? 1 : 2;
        taildegree = family == 7 ? 2 : 1;
        tailpower = family == 9 ? 4 : p + step * taildegree;
    } else if (family == 2 || family == 3 || family == 15) {
        k = 17;
    } else if (family == 5 || family == 16) {
        k = 18;
    }
    for (int j = 0; j < k; ++j) {
        if (family == 13)
            degree[j] = j < 2 ? j : 2 * j - 2;
        else if (family == 14)
            degree[j] = j == 0 ? 0 : 2 * j - 1;
        else if (family == 1 || family == 17 || family == 18)
            degree[j] = j / (family == 1 ? 2 : (family == 17 ? 3 : 4));
        else if (family == 4)
            degree[j] = j ? j - 1 : 0;
        else if (family == 2 || family == 3 || family == 15 || family == 16)
            degree[j] = j ? j - 1 : 0;
        else if (family == 5)
            degree[j] = j >= 2 ? j - 2 : 0;
        else if (family == 8 || family == 9)
            degree[j] = 0;
        else
            degree[j] = j;
    }
    Real weights[MaxM];
    int previous = 0;
    Real weight = 1;
    for (int j = 0; j < k; ++j) {
        const int deg = static_cast<int>(degree[j]);
        while (previous < deg) {
            ++previous;
            if (alpha == .5L) weight *= r / std::sqrt(static_cast<Real>(previous));
            else if (alpha == 0) weight *= r;
            else weight *= r / std::pow(static_cast<Real>(previous), alpha);
        }
        weights[j] = weight;
    }
    for (int i = 0; i < n; ++i) {
        x[i] = xin[i];
        lx[i] = std::log(x[i]);
        Real leading = std::exp(p * lx[i]);
        const Real increment = std::exp(step * lx[i]);
        if (family >= 10 && family <= 12) {
            const int power = family == 10 ? 1 : (family == 11 ? 2 : 4);
            leading = std::exp(power * lx[i]) /
                (1 + std::expm1(p) * increment);
        }
        if (family == 13 || family == 14) {
            for (int j = 0; j < k; ++j)
                phi[i][j] = leading * std::exp(step * degree[j] * lx[i]);
        } else if (family == 16) {
            phi[i][0] = leading;
            phi[i][1] = x[i];
            Real inc = x[i] * x[i], term = inc;
            for (int j = 2; j < k; ++j) {phi[i][j] = term; term *= inc;}
        } else if (family == 1 || family == 17 || family == 18) {
            const int count = family == 1 ? 2 : (family == 17 ? 3 : 4);
            Real term = leading;
            for (int j = 0; j < k; j += count) {
                Real logpower = 1;
                for (int l = 0; l < count && j + l < k; ++l) {
                    phi[i][j + l] = term * logpower;
                    logpower *= lx[i];
                }
                term *= increment;
            }
        } else if (family == 4) {
            phi[i][0] = leading;
            phi[i][1] = leading * lx[i];
            Real term = leading * increment;
            for (int j = 2; j < k; ++j) {
                phi[i][j] = term;
                term *= increment;
            }
        } else if (family == 2 || family == 3 || family == 5 || family == 9 || family == 15) {
            phi[i][0] = leading;
            int start = 1;
            if (family == 5) {
                phi[i][1] = leading * lx[i];
                start = 2;
            }
            const Real inc = family == 3 ? x[i] : x[i] * x[i];
            Real term = family == 15 ? inc * inc : inc;
            for (int j = start; j < k; ++j) {
                phi[i][j] = term;
                term *= inc;
            }
        } else if (family == 8) {
            phi[i][0] = leading;
            phi[i][1] = leading * lx[i];
        } else {
            Real term = leading;
            for (int j = 0; j < k; ++j) {
                phi[i][j] = term;
                term *= increment;
            }
        }
        for (int j = 0; j < k; ++j)
            phi[i][j] *= weights[j];
    }
    int m = k;
    if (taildegree >= 0) {
        Real fac = 1;
        for (int j = 1; j <= taildegree; ++j)
            fac *= j;
        const Real weight = std::pow(r, taildegree) / std::pow(fac, alpha);
        for (int i = 0; i < n; ++i)
            phi[i][m + i] = weight * std::exp(tailpower * lx[i]);
        m += n;
    }
    for (int i = 0; i < n; ++i)
        phi[i][m + i] = noise;
    m += n;

    // Householder QR of the transposed differenced feature matrix. Applying
    // the same reflectors to the endpoint feature vector yields both its
    // projection and its orthogonal residual without squaring the condition.
    Real a[MaxM][MaxN] = {}, v[MaxM] = {};
    for (int j = 0; j < m; ++j) {
        v[j] = phi[0][j];
        for (int i = 0; i < d; ++i)
            a[j][i] = phi[i + 1][j] - phi[0][j];
    }
    Real logdet = 0;
    for (int col = 0; col < d; ++col) {
        Real norm2 = 0;
        for (int j = col; j < m; ++j)
            norm2 += a[j][col] * a[j][col];
        Real norm = std::sqrt(norm2);
        if (!(norm > 0))
            return {-1e300, 0, 1e100};
        Real diagonal = -std::copysign(norm, a[col][col]);
        Real h[MaxM] = {};
        for (int j = col; j < m; ++j)
            h[j] = a[j][col];
        h[col] -= diagonal;
        Real hh = 0;
        for (int j = col; j < m; ++j)
            hh += h[j] * h[j];
        const Real tau = 2 / hh;
        for (int c = col + 1; c < d; ++c) {
            Real dot = 0;
            for (int j = col; j < m; ++j)
                dot += h[j] * a[j][c];
            dot *= tau;
            for (int j = col; j < m; ++j)
                a[j][c] -= h[j] * dot;
        }
        Real dot = 0;
        for (int j = col; j < m; ++j)
            dot += h[j] * v[j];
        dot *= tau;
        for (int j = col; j < m; ++j)
            v[j] -= h[j] * dot;
        a[col][col] = diagonal;
        for (int j = col + 1; j < m; ++j)
            a[j][col] = 0;
        logdet += std::log(std::abs(diagonal));
    }
    Real z[MaxN], q = 0, correction = 0;
    for (int i = 0; i < d; ++i) {
        Real b = static_cast<Real>(yin[i + 1]) - yin[0];
        for (int j = 0; j < i; ++j)
            b -= a[j][i] * z[j];
        z[i] = b / a[i][i];
        q += z[i] * z[i];
        correction += v[i] * z[i];
    }
    Real residual2 = 0;
    for (int j = d; j < m; ++j)
        residual2 += v[j] * v[j];
    const Real evidence = -logdet - static_cast<Real>(d) / 2 * std::log(q);
    const Real prediction = yin[0] - correction;
    const Real scale = std::sqrt(residual2 * q / d);
    if (!std::isfinite(evidence) || !std::isfinite(prediction) || !std::isfinite(scale))
        return {-1e300, 0, 1e100};
    return {static_cast<double>(evidence), static_cast<double>(prediction), static_cast<double>(scale)};
}
}

extern "C" {
double continuum_evidence(int n, const double* x, const double* y, double noise,
                         double p, double step, double r, int family, double alpha) {
    return evaluate(n, x, y, noise, p, step, r, family, alpha).evidence;
}

void continuum_batch(int n, const double* x, const double* y, double noise,
                     int count, const double* p, const double* r, double step,
                     int family, double alpha, double* evidence, double* prediction, double* scale) {
    for (int i = 0; i < count; ++i) {
        Result z = evaluate(n, x, y, noise, p[i], step, r[i], family, alpha);
        evidence[i] = z.evidence;
        prediction[i] = z.estimate;
        scale[i] = z.scale;
    }
}

int continuum_sparse(int n, const double* x, const double* y, double noise, double* out) {
    if (n != 4 && n != 5) return 0;
    return SparseFit(n, x, y, noise).find(out);
}

int continuum_sparse_dominant(int n, const double* x, const double* y, double noise,
                              double dominance, double* out) {
    if (n != 4 && n != 5) return 0;
    return SparseFit(n, x, y, noise, dominance).find(out);
}

int continuum_exact(int n, const double* x, const double* y, double noise, double* out) {
    if (n != 4 && n != 5) return 0;
    return ExactFit(n, x, y, noise).find(out);
}

int continuum_canonical(int n, const double* x, const double* y, double noise, double* out) {
    if (n != 4 && n != 5) return 0;
    return CanonicalFit(n, x, y, noise).find(out);
}

int continuum_pade(int n, const double* x, const double* y, double noise, double* out) {
    if (n != 4 && n != 5) return 0;
    return PadeFit(n, x, y, noise).find(out);
}
}
