"""Noise and consistency steps inlined into the r4-fast graph by assemble.py."""
import numpy as np


def project_noise(a, s):
    a = float(np.clip(a, 1 / 200, 1 / 12))
    return a, max(s, 0.003, 0.6 * a)


def difference3(x, middle):
    # HHH residual (middle=-2) or its squared filter (middle=4).
    for axis in range(3):
        v = x.swapaxes(0, axis)
        x = (v[:-2] + middle * v[1:-1] + v[2:]).swapaxes(0, axis)
    return x[1:-1, 1:-1, 1:-1].ravel()


def shell_guide(y):
    # Disjoint from the 3^3 high-pass support to avoid binning on its noise.
    def box(x, w):
        for axis in range(3):
            v = x.swapaxes(0, axis)
            p = v.cumsum(0)
            x = (p[w - 1:] - p[:1 - w] + v[:1 - w]).swapaxes(0, axis)
        return x

    return (box(y, 5) - box(y, 3)[1:-1, 1:-1, 1:-1]).ravel()


def negative_moments(z, a, s, normal_cdf):
    """Match the zero rate to a Poisson mixture of truncated Gaussians.

    Only the negative tail is needed. Truncate at count k with k*a >= 7*s;
    the omitted zero probability is bounded by Phi(-7). No intensity LUT.
    """
    rho = min(s / a, 48.0)
    k = np.arange(int(np.ceil(7 * rho)) + 1, dtype=np.float64)
    u = k / rho
    prob = normal_cdf(-u)
    phi = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    first = np.maximum(phi - u * prob, 0)
    second = np.maximum(prob - u * first, 0)

    def mixture(rate):
        p = rate[:, None] / np.maximum(k, 1)
        p[:, 0] = np.exp(-rate)
        return np.cumprod(p, axis=1)

    lo, hi = np.zeros_like(z), np.full_like(z, 24.0 + 9.0 * rho)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        low_rate = mixture(mid) @ prob > z
        lo, hi = np.where(low_rate, mid, lo), np.where(low_rate, hi, mid)
    rate = 0.5 * (lo + hi)
    p = mixture(rate)
    return rate * a, s * (p @ first), s * s * (p @ second)


def moment_fit(y, old, normal_cdf):
    """Robust local pilot for E[variance] after readout censoring."""
    order = np.argsort(shell_guide(y))
    bins = np.array_split(order, 12)

    def grouped(v):
        return np.asarray([v[indices].mean() for indices in bins])

    mean = grouped(difference3(y, 4.0) / 216.0)
    zero = grouped(difference3((y == 0).astype(np.float64), 4.0) / 216.0)
    var = grouped(difference3(y, -2.0) ** 2 / 216.0)
    a, s = project_noise(*old)
    for _ in range(5):
        # For mixed-brightness bins use the effective mean at the zero rate
        # in the small E[mu*b] correction, not the (often much larger) bin mean.
        mu, b, q = negative_moments(zero, a, s, normal_cdf)
        m = np.maximum(mean - b, 0.0)
        target = var + q + (2 * mu + b) * b
        approx = a * m + s * s
        weight = 1 / (approx * np.maximum(approx, 5 * np.abs(target - approx)))
        wm = weight @ m / weight.sum()
        wt = weight @ target / weight.sum()
        slope = weight @ ((m - wm) * (target - wt)) / max(weight @ (m - wm) ** 2, 1e-12)
        slope = float(np.clip(slope, 1 / 200, 1 / 12))
        intercept = max(wt - slope * wm, (0.6 * slope) ** 2, 0.003 ** 2)
        slope = weight @ (m * (target - intercept)) / max(weight @ (m * m), 1e-12)
        a, s = project_noise(0.25 * a + 0.75 * slope, np.sqrt(0.25 * s * s + 0.75 * intercept))
    return a, s


def adapt_noise(y, old, cfg, normal_cdf):
    a, s = old
    if cfg['noise'] != 'original':
        fit = project_noise(a, s) if cfg['noise'] == 'project' else moment_fit(y, old, normal_cdf)
        t = cfg['mix']
        a, s = (1 - t) * a + t * fit[0], (1 - t) * s + t * fit[1]
    return cfg['shot'] * a, cfg['read'] * s


def relax(first, last, t):
    return np.maximum((1 - t) * first + t * last, 0.0)


def censored_residual(y, mu, a, s, kind, cdf, mills):
    r = y - mu
    mask = y == 0
    if kind == 'raw' or not mask.any():
        return r
    m = mu[mask]
    if kind == 'tobit':
        std = np.sqrt(a * m + s * s)
        r[mask] = -std * mills(m / std)
    else:
        # E[X | X<=0, mu] = - E[(-X)+ | mu] / P(X<=0 | mu).
        # Common exp(-mu/a) cancels in the ratio. The clipped rate keeps
        # intermediate powers finite even on implausible zero observations.
        rate = np.minimum(m / a, 500.0)
        k = np.arange(int(np.ceil(7 * min(s / a, 48.0))) + 1)
        u = a / s * k
        prob = cdf(-u)
        tail = np.maximum(np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi) - u * prob, 0)
        p = np.ones_like(m)
        denom, first = prob[0] * p, tail[0] * p
        for i in range(1, len(k)):
            p *= rate / i
            denom += p * prob[i]
            first += p * tail[i]
        r[mask] -= s * (first / denom)
    return r


def data_update(x, y, fe, data, cdf, mills):
    ops = fe['ops']
    if data.get('sensor'):
        a, s = fe['sensor']  # Before the learned prior's noise multiplier.
    else:
        a, s = project_noise(fe['alpha'] * fe['scale'], fe['sigma'] * fe['scale'])
    mu = np.maximum(ops.fwd(x), 0.)
    r = censored_residual(y, mu, a, s, data['censor'], cdf, mills)
    w = (s * s + a * mu.mean()) / (s * s + a * mu) if data['weighted'] else 1.
    # The dimensionless mobility damps the update in dim regions.
    d = 1.
    if data['mobile']:
        d = x / max(x.mean(), 1e-10)
        if data.get('exponent', 1.) != 1.:
            d **= data['exponent']
        np.clip(d, 0.05, data.get('cap', 20.), out=d)
    back = ops.adj(w * r)
    if data['steps'] == 0:
        return d * back / np.maximum(fe['feats'][10], 0.05)

    root = np.sqrt(d)
    r = root * back
    p, rr, u = r, np.sum(r * r), np.zeros_like(r)
    for _ in range(data['steps']):
        if rr < 1e-24:
            break
        ap = root * ops.adj(w * ops.fwd(root * p)) + data['ridge'] * p
        step = rr / max(np.sum(p * ap), 1e-24)
        u += step * p
        r = r - step * ap
        new = np.sum(r * r)
        p = r + (new / rr) * p
        rr = new
    return root * u


def details(x, smooth):
    z = np.pad(x, ((1, 1), (0, 0), (0, 0)), mode='edge')
    low_z = 0.25 * (z[:-2] + z[2:]) + 0.5 * x
    return x - low_z, low_z - smooth(x)


def postprocess(x, y, fe, cfg, cdf, mills, smooth):
    out = x.copy()
    if cfg.get('amount'):
        out += cfg['amount'] * data_update(x, y, fe, cfg['data'], cdf, mills)
    if cfg.get('axial') or cfg.get('lateral'):
        axial, lateral = details(x, smooth)
        out += cfg.get('axial', 0.) * axial + cfg.get('lateral', 0.) * lateral
    np.maximum(out, 0., out=out)
    if cfg.get('power', 1.) != 1.:
        rms = max(np.sqrt(np.mean(x * x)), 1e-10)
        out = rms * (out / rms) ** cfg['power']
    return out * cfg.get('gain', 1.) * (1 + cfg.get('edge', 0.) * (1 - fe['feats'][10]))
