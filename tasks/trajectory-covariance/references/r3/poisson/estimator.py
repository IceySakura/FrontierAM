"""Pair-moment Poisson approximations for the covariance of a time average.

All sufficient statistics, including the noise estimates and any indicator
dictionary, are local to one trajectory. No I/O or data-dependent model names.
"""
from functools import cached_property

import numpy as np


def _sym(a):
    return (a + a.T) * 0.5


def _psd(a):
    values, u = np.linalg.eigh(_sym(a))
    h = (u * np.maximum(values, 0.0)) @ u.T
    return np.ascontiguousarray(_sym(h), dtype="<f8")


def _center(x):
    # Stationary empirical measure of the path with each edge reversed too.
    x = x - x[0]
    return x - (x.sum(axis=0) - 0.5 * x[-1]) / (len(x) - 1)


def _pair(x, y):
    return (x[:-1].T @ y[:-1] + x[1:].T @ y[1:]) / (2 * (len(x) - 1))


def _fluctuations(blocks):
    # Sum of squared rows estimates the variance of the block average.
    a = np.asarray(blocks)
    return (a - a.mean(axis=0)) / np.sqrt(len(a) * (len(a) - 1))


def _revisits(x, cap=768):
    """Find an economical indicator basis, excluding mere repeated holds."""
    changes = np.flatnonzero(np.any(x[:-1] != x[1:], axis=1)) + 1
    runs = np.r_[0, changes]
    if len(runs) > cap and len(np.unique(x[runs[:cap + 1]], axis=0)) > cap:
        return None
    _, first, labels = np.unique(x[runs], axis=0, return_index=True, return_inverse=True)
    if len(first) > cap or len(runs) < 2 * len(first):
        return None
    return runs[first], np.repeat(labels.ravel(), np.diff(np.r_[runs, len(x)]))


class Projection:
    """One trajectory. Lazy properties allow sharing work in public tuning."""

    def __init__(self, x):
        self.m, self.d = len(x) - 1, x.shape[1]
        self.indicators = _revisits(x)
        self.regime = "recurrent" if self.indicators is not None else "smooth"
        centered = _center(x)
        values, u = np.linalg.eigh(_sym(_pair(centered, centered)))
        keep = values > max(0.0, values[-1] * 1e-14)
        self.rank = int(keep.sum())
        if not self.rank:
            return
        scales = np.sqrt(values[keep])
        z = centered @ (u[:, keep] / scales)
        step = np.diff(z, axis=0)
        q, rotation = np.linalg.eigh(step.T @ step / (2 * self.m))
        # In these coordinates the pair covariance is I, the Dirichlet
        # matrix is diag(q), and the reversible linear LRV is diag(2/q - 1).
        self.back = (u[:, keep] * scales) @ rotation
        self.y = z @ rotation
        self.q = np.clip(q, 1e-9, 2 - 1e-9)
        self.h = (2 - self.q) / self.q
        self._linear_moments()
        self._graphs = {}

    def _linear_moments(self):
        m, q, y = self.m, self.q, self.y
        count = int(np.clip(m / (8 + 8 / q.min()), 16, 96))
        cuts = np.linspace(0, m, min(count, m) + 1, dtype=int)
        self.blocks = list(zip(cuts[:-1], cuts[1:]))
        c, d, a = [], [], []
        for lo, hi in self.blocks:
            x = y[lo:hi + 1]
            lag = x[:-1].T @ x[1:] / (hi - lo)
            c.append(_pair(x, x))
            d.append(c[-1] - _sym(lag))
            a.append((lag - lag.T) * 0.5)
        dc, dd, da = map(_fluctuations, (c, d, a))
        lag = y[:-1].T @ y[1:] / m
        skew = (lag - lag.T) * 0.5
        qq = np.outer(q, q)
        power = np.sum(skew**2 / qq)
        noise = np.sum(da**2 / qq)
        ratio = power / max(noise, 1e-30)
        self.reversible = np.clip((5.0 - ratio) / 3.0, 0.0, 1.0)
        retain = np.clip(1.0 - noise / max(power, 1e-30), 0.0, 1.0)
        self.operator = np.diag(q) - retain * skew
        g = np.linalg.inv(self.operator)
        self.linear = g + g.T - np.eye(self.rank)

        # Delta method at C=I, D=diag(q) for 2 C D^-1 C - C.
        # z measures fluctuations in log(D) - log(2C-D) in relative
        # coordinates. A large common-speed signal must survive this noise.
        dh = (2 / q[:, None] + 2 / q - 1) * dc - 2 * dd / qq
        relative = dh / np.sqrt(np.outer(self.h, self.h))
        self.risk = np.sum(relative**2, axis=(0, 2))
        self.speed_noise = dd / np.sqrt(qq) - (2 * dc - dd) / np.sqrt(np.outer(2 - q, 2 - q))
        self.relative = relative

    @cached_property
    def pooling(self):
        z = self.speed_noise.copy()
        idx = np.arange(self.rank)
        z[:, idx, idx] -= z[:, idx, idx].mean(axis=1, keepdims=True)
        variance = np.sum(z**2, axis=0)
        noise = variance.sum()
        gain = np.clip(-np.sum(self.relative * z) / max(noise, 1e-30), 0.0, 2.0)
        s = -np.log(self.h)
        dev = s - s.mean()
        fraction = noise / max(dev @ dev, 1e-30)
        # Regularize the inverse-gap correction at the noise scale to
        # avoid singularities and exchanging far-separated eigenvalues.
        gap = s[:, None] - s
        local = np.sum(2 * variance * gap / (gap**2 + self.rank * variance + 1e-30), axis=1)
        tied = np.clip((fraction - 0.4) / 0.3, 0.0, 1.0)
        corrections = {
            "none": 0.0,
            "global": min(1.0, fraction) * dev,
            "local": local,
            "hybrid": tied * dev + (1 - tied) * local,
        }
        return {k: np.exp(0.5 * self.reversible * gain * np.clip(v, -0.6, 0.6))
                for k, v in corrections.items()}

    @cached_property
    def graph_moments(self):
        rows, labels = self.indicators
        k = len(rows)
        counts = np.bincount(k * labels[:-1] + labels[1:], minlength=k*k)
        edges = _sym(counts.reshape(k, k))
        degree = edges.sum(axis=1)
        f = self.y[rows]
        f = f - degree @ f / self.m
        weighted = degree[:, None] * f
        # Fix the constant null space by a rank-one term. Every observed
        # state is connected in the undirected graph of this single path.
        lap = np.diag(degree) - edges + np.outer(degree, degree) / self.m
        return lap, degree, weighted, f.T @ weighted / self.m

    def graph(self, restart):
        if restart not in self._graphs:
            lap, degree, weighted, marginal = self.graph_moments
            a = restart / self.m
            # P'=(P+a*1*pi')/(1+a), on mean-zero functions.
            u = np.linalg.solve(lap + np.diag(a * degree), weighted)
            h = 2 * (1 + a) * (weighted.T @ u) / self.m - marginal
            self._graphs[restart] = _sym(h)
        return self._graphs[restart]

    @cached_property
    def galerkin(self):
        """Extra Poisson energy from nonlinear features residualized on y."""
        y, q = self.y, self.q
        i, j = np.triu_indices(self.rank)
        radial = y * (y**2).sum(axis=1, keepdims=True)
        z = _center(np.column_stack((y[:, i] * y[:, j], radial)))
        z -= y @ _pair(y, z)
        dz = np.diff(z, axis=0)
        dy = np.diff(y, axis=0)
        operator = dz.T @ dz / (2 * self.m) + _pair(z, z) / self.m
        w, v = np.linalg.eigh(_sym(operator))
        invroot = v / np.sqrt(np.maximum(w, max(1e-12, w[-1] * 1e-10)))
        cross = dy.T @ dz / (2 * self.m)
        t = (cross @ invroot) / np.sqrt(q[:, None])
        eigen, axes = np.linalg.eigh(_sym(t @ t.T))
        axes = axes / np.sqrt(q[:, None])

        # Variation in the empirical orthogonalization also affects J.
        pieces = []
        for lo, hi in self.blocks:
            j = dy[lo:hi].T @ dz[lo:hi] / (2 * (hi - lo))
            j -= q[:, None] * _pair(y[lo:hi+1], z[lo:hi+1])
            pieces.append((j @ invroot) / np.sqrt(q[:, None]))
        noise = np.sum(_fluctuations(pieces)**2)
        retain = np.clip(1 - noise / max(np.sum(t**2), 1e-30), 0.0, 1.0)
        extras = {}
        for name, weight in (("adjusted", retain), ("half", 0.5), ("full", 1.0)):
            # (D - weight * J Dz^-1 J')^-1 - D^-1, via a small Schur complement.
            r = np.clip(weight * eigen, 0, 0.8)
            extras[name] = (axes * (2 * r / (1 - r))) @ axes.T
        return extras

    @cached_property
    def qs(self):
        """QS off-zero residual lag sum; FFT implements a Toeplitz product."""
        y, m = self.y, self.m
        residual = np.diff(y, axis=0) + y[:-1] @ self.operator
        residual -= residual.mean(axis=0)
        residual = np.linalg.solve(self.operator.T, residual.T).T
        residual /= np.sqrt(self.h)
        bw = min((m + 1) / 10, 1.3221 * (m + 1)**0.2 * max(1, np.median(self.h))**0.8)
        k = np.arange(1, m)
        arg = (6 * np.pi / (5 * bw)) * k
        w = 3 * (np.sin(arg) / arg - np.cos(arg)) / arg**2
        nfft = 1 << (2*m - 1).bit_length()
        kernel = np.zeros(nfft)
        kernel[k] = kernel[-k] = w
        spectrum = np.fft.rfft(residual, n=nfft, axis=0)
        spectrum *= np.fft.rfft(kernel).real[:, None]
        convolved = np.fft.irfft(spectrum, n=nfft, axis=0)[:m]
        excess = _sym(residual.T @ convolved / m)
        variance = (2 / m) * ((1 - k / m) @ (w**2))
        eigen, u = np.linalg.eigh(excess)
        mean = eigen.mean()
        trace = np.clip(mean - 2 * variance / (self.rank * max(mean, 1e-30)), 0, 2)
        shrink = np.clip(eigen - (self.rank + 1) * variance / np.maximum(eigen, 1e-30), 0, 2)
        axes = u * np.sqrt(self.h[:, None])
        return {"spectrum": (axes * shrink) @ axes.T, "trace": np.diag(trace * self.h)}

    def predict(self, config):
        if not self.rank:
            return np.zeros((self.d, self.d), dtype="<f8")
        h = self.linear
        scale = 1.0 / np.sqrt(1 + config[2] * self.risk)
        if self.regime == "recurrent":
            weight, restart, _ = config
            if weight:
                h = h + self.reversible * weight * (self.graph(restart) - h)
        else:
            tail, pool, _ = config
            if pool != "none":
                scale *= self.pooling[pool]
            if tail != "linear" and self.reversible > 0:
                extra = self.qs if tail in ("spectrum", "trace") else self.galerkin
                h = h + self.reversible * extra[tail]
        transform = self.back * scale
        return _psd(transform @ h @ transform.T)


def estimate(x, settings):
    fit = Projection(np.asarray(x, dtype=float))
    return fit.predict(settings[fit.regime])
