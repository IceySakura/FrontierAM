"""Power-series probabilistic Richardson extrapolation with model averaging."""

import json
import math
import sys
from pathlib import Path

import numpy as np


H = np.r_[2.0 ** np.arange(-10, 1), 1.4]
SCALE_PRIOR = {
    "flat": np.ones_like(H),
    "sqrt": np.sqrt(H),
    "central": np.exp(-0.5 * (np.log2(H / 0.125) / 2) ** 2),
}
CLASSIC = np.array([[4, 1, 1, 3, 0.25, 0.25], [1, 4, 0.5, 2, 0.25, 1]])
I1, I2, F1, F2, EVEN, PAIR, LOG_I, LOG_F = range(8)
GROUP = np.array([0, 0, 1, 1, 2, 2, 3, 3])
ETA = (1e-11, 1e-6, 1e-3)
TAIL_MIX = {"em": (1.0, 0.0), "shift": (0.0, 1.0), "both": (0.5, 0.5)}


def _basis(u, noise):
    """F(p) = u**p * a + b. Cache all terms not depending on p."""
    n = len(u)
    a = np.zeros((8, len(H), n, 10 + n))
    b = np.zeros_like(a)
    a[..., 0] = 1
    powers = np.arange(1, 9)
    one = (H[:, None, None] * u[None, :, None]) ** powers
    two = (H[:, None, None] * u[None, :, None] ** 2) ** powers
    a[[I1, F1, LOG_I, LOG_F], :, :, 1:9] = one
    a[[I2, F2], :, :, 1:9] = two
    a[[LOG_I, LOG_F], :, :, 9] = 0.5 * np.log(u)
    b[EVEN, :, :, 1:9] = two
    a[PAIR, :, :, 1:5] = one[..., :4]
    b[PAIR, :, :, 5:9] = two[..., :4]
    b[..., 10:] = noise * np.eye(n)
    return a.reshape(-1, n, 10 + n), b.reshape(-1, n, 10 + n)


def _conditional(f, d):
    """Log evidence, location relative to y_min_x, Student scale.

    Let V be F expressed as the adjacent differences followed by its first
    row. V.T = QR, so R.T is a square root of the covariance in these
    coordinates. This avoids ever squaring a poorly conditioned basis.
    """
    nu = len(d)
    v = np.concatenate((np.diff(f, axis=1), f[:, :1]), axis=1)
    r = np.linalg.qr(v.transpose(0, 2, 1), mode="r")
    z = np.empty((len(r), nu))
    for j in range(nu):
        z[:, j] = (d[j] - (z[:, :j] * r[:, :j, j]).sum(1)) / r[:, j, j]
    ss = (z * z).sum(1)
    diag = np.abs(r.diagonal(axis1=1, axis2=2))
    log_evidence = -np.log(diag[:, :-1]).sum(1) - (nu / 2) * np.log(ss)
    location = -(z * r[:, :-1, -1]).sum(1)
    scale = diag[:, -1] * np.sqrt(ss / nu)
    return log_evidence, location, scale


def _shape(u, p, s, kind):
    """Smooth shape, allowing complex arguments for accurate derivatives."""
    p, z = np.asarray(p)[..., None], np.asarray(s)[..., None] * u
    if kind == "shift":
        return (u / (1 + z / 2)) ** p
    # B_k (p)_k z^k / k!, Euler–Maclaurin to order eight.
    term = p * z
    poly = 1 - term / 2
    for k, bernoulli in ((2, 1/6), (4, -1/30), (6, 1/42), (8, -1/30)):
        term = term * (p + k - 1) * z / k
        poly += bernoulli * term
        term = term * (p + k) * z / (k + 1)
    return (u ** p) * poly


def _tangent(u, d, kind):
    """Variable projection with a bounded two-dimensional Gauss–Newton step."""
    weight = 1 / np.maximum(np.abs(d), 1e-6)
    target = weight * d

    def residual(params):
        basis = weight * np.diff(_shape(u, *params.T, kind))
        # Analytic extension, deliberately no conjugation for complex steps.
        norm2 = (basis * basis).sum(-1)
        # Some powers can round to a constant on very closely spaced levels.
        amplitude = (basis @ target) / np.where(norm2 == 0, 1.0, norm2)
        return amplitude[..., None] * basis - target

    lower, upper = np.array([0.125, -0.5]), np.array([5.125, 0.5])
    grid = np.array(np.meshgrid(np.linspace(0.125, 5.125, 41),
                                np.linspace(-0.5, 0.5, 17))).reshape(2, -1).T
    theta = grid[(residual(grid) ** 2).sum(1).argmin()]
    step = 1e-20j * np.eye(2)
    fractions = 0.5 ** np.arange(8)[:, None]
    for _ in range(16):
        r = residual(theta)
        jac = residual(theta + step).imag.T / 1e-20
        if not np.isfinite(jac).all():
            break
        delta = np.linalg.lstsq(jac, -r, rcond=1e-12)[0]
        trial = np.clip(theta + fractions * delta, lower, upper)
        errors = (residual(trial) ** 2).sum(1)
        best = errors.argmin()
        if errors[best] >= r @ r or np.max(np.abs(theta - trial[best])) < 1e-14:
            break
        theta = trial[best]

    p, s = theta
    g = _shape(u, p, s, kind)
    gp, gs = _shape(u, *(theta + step).T, kind).imag / 1e-20
    remainder = np.zeros_like(u)
    if kind == "em":
        coeff = (5/66) * np.prod(p + np.arange(10)) / math.factorial(10)
        remainder = coeff * (s * u) ** 10 * u ** p
    return p, np.stack([g, 5 * gp / math.sqrt(2 * math.pi), gs / math.sqrt(2 * math.pi), remainder], axis=1)


def _local(u, d, noise):
    """Linearized shape hypotheses, each with several discrepancy scales."""
    f = np.zeros((2, len(ETA), len(u), 5 + len(u)))
    for i, kind in enumerate(("em", "shift")):
        exponent, basis = _tangent(u, d, kind)
        f[i, :, :, :4] = basis
        f[i, :, :, 4] = np.array(ETA)[:, None] * u ** (exponent + 3)
    f[..., 5:] = noise * np.eye(len(u))
    return _conditional(f.reshape(-1, len(u), f.shape[-1]), d)


def _hypotheses(u, d, noise, local):
    """Return model outputs and quadrature weights in location order."""
    a, b = _basis(u, noise)

    def evaluate(kinds, p):
        # One row per (basis, h); columns are exponents.
        ids = (np.array(kinds)[:, None] * len(H) + np.arange(len(H))).ravel()
        index = np.repeat(ids, p.shape[1])
        leading = u[None, :] ** p.reshape(-1, 1)
        f = leading[..., None] * a[index] + b[index]
        ell, loc, scale = _conditional(f, d)
        return np.stack((index, ell, loc, scale), axis=1).reshape(*p.shape, 4)

    # Discrete orders are atoms, not cells of the continuous integration.
    integer = [I1, I2, LOG_I]
    p = np.broadcast_to(np.arange(1, 7), (len(integer) * len(H), 6))
    blocks = [evaluate(integer, p).reshape(-1, 4)]
    uniform = [np.full(p.size, 1 / 12)]
    prior = np.vstack((CLASSIC / CLASSIC.sum(), CLASSIC[0] / (2 * CLASSIC[0].sum())))
    classical = [np.repeat(prior, len(H), axis=0).ravel()]

    # Refine only around high-density exponents. Retain all unsplit cells
    # with their original measure, including those left behind at coarse scales.
    continuous = [F1, F2, EVEN, PAIR, LOG_F]
    width = 5 / 80
    p = np.broadcast_to(0.125 + width * (0.5 + np.arange(80)), (len(continuous) * len(H), 80))
    rows = np.arange(len(p))[:, None]
    for depth in range(7):
        block = evaluate(continuous, p)
        if depth < 6:
            ids = np.argpartition(block[:, :, 1], -8, axis=1)
            p = (p[rows, ids[:, -8:]][:, :, None] + (np.arange(8) - 3.5) * (width / 8)).reshape(len(p), -1)
            block = block[rows, ids[:, :-8]]
        blocks.append(block.reshape(-1, 4))
        mass = np.full(len(blocks[-1]), width / (2 * 5))
        uniform.append(mass)
        classical.append(mass)
        width /= 8

    index, ell, loc, scale = np.concatenate(blocks).T
    basis, h = np.divmod(index.astype(int), len(H))
    group = GROUP[basis]
    if local:
        local_ell, local_loc, local_scale = _local(u, d, noise)
        ell, loc, scale = np.r_[ell, local_ell], np.r_[loc, local_loc], np.r_[scale, local_scale]
        group = np.r_[group, 4 + np.arange(len(local_loc))]
        h = np.r_[h, np.zeros(len(local_loc), dtype=int)]
        uniform.append(np.ones_like(local_loc))
        classical.append(np.ones_like(local_loc))
    order = np.argsort(loc, kind="stable")
    weights = {"flat": np.concatenate(uniform)[order], "classic": np.concatenate(classical)[order]}
    return group[order], h[order], weights, ell[order], loc[order], scale[order]


def _log_action(loc, scale, cdf, floor):
    """Approximate E[log |prediction - truth|] by a smoothed mixture loss.

    A Cauchy component of width b contributes 0.5 log((z-m)^2+b^2).
    Compress by deterministic stratification; use five starts since this
    objective is not convex. The conditional Student scale sets b.
    """
    idx = np.searchsorted(cdf, cdf[-1] * ((np.arange(513) + 0.5) / 513))
    m = loc[idx]
    b2 = np.maximum(0.5 * scale[idx], floor) ** 2
    z = m[[25, 128, 256, 384, 487]]
    for _ in range(12):
        w = 1 / ((z[:, None] - m) ** 2 + b2)
        z = (w * m).sum(1) / w.sum(1)
    return z[np.log((z[:, None] - m) ** 2 + b2).sum(1).argmin()]


def _decisions(bank, floor, configs):
    groups, h, prior, ell, loc, scale = bank
    local = np.flatnonzero(groups >= 4)
    likelihood = {}
    previous = None
    for cfg in configs:
        beta = cfg["beta"]
        if beta not in likelihood:
            likelihood[beta] = np.exp(beta * (ell - ell.max()))
        key = (beta, tuple(cfg["mix"]), cfg["integer"], cfg["scale"],
               cfg.get("tail"), cfg.get("eta"), cfg.get("odds"))
        if key != previous:
            mass = np.zeros(4 + len(local))
            mass[:4] = cfg["mix"]
            scale_mass = SCALE_PRIOR[cfg["scale"]]
            w = mass[groups] * prior[cfg["integer"]]
            if "tail" in cfg:
                w *= scale_mass[h]
                extra = np.zeros((2, len(ETA)))
                extra[:, ETA.index(cfg["eta"])] = TAIL_MIX[cfg["tail"]]
                odds = cfg["odds"] * mass.sum() * scale_mass.sum()
                w[local] = odds * extra.ravel()[groups[local] - 4]
                w *= likelihood[beta]
            else:
                w *= scale_mass[h] * likelihood[beta]
            previous, cdf = key, None
        if cfg["action"] == "mean":
            yield (w @ loc) / w.sum()
        else:
            if cdf is None:
                cdf = np.cumsum(w)
            if cfg["action"] == "median":
                yield loc[np.searchsorted(cdf, 0.5 * cdf[-1])]
            elif cfg["action"] == "log":
                yield _log_action(loc, scale, cdf, floor)
            else:
                raise ValueError("Unknown action")


def predict_many(x, y, configs):
    """One fitted bank per input. Inference uses exactly one global config."""
    indices = np.argsort(x)
    x = np.asarray(x, dtype=float)[indices]
    y = np.asarray(y, dtype=float)[indices]
    finest = float(y[0])
    size = max(1.0, float(np.abs(y).max()))
    span = float(y.max()) - float(y.min())
    if span <= 8e-15 * size or not math.isfinite(span):
        return [finest] * len(configs)
    u = x / x[-1]
    if u[0] <= 0 or np.any(np.diff(u) <= 0):
        return [finest] * len(configs)
    noise = max(1e-14, 2e-15 * size / span)
    floor = max(1e-14, 1e-12 * max(1.0, abs(finest)) / span)
    bank = _hypotheses(u, np.diff(y) / span, noise, any("tail" in c for c in configs))
    values = [finest + span * float(z) for z in _decisions(bank, floor, configs)]
    return [v if math.isfinite(v) else finest for v in values]


def estimate(x, y, config=None):
    if config is None:
        config = json.loads(Path(__file__).with_name("config.json").read_text())
    return predict_many(x, y, [config])[0]


def main():
    path, out = map(Path, sys.argv[1:])
    obj = json.loads(path.read_text())
    result = {"estimate": estimate(obj["x"], obj["y"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
