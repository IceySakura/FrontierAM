"""Exact zero-boundary 3D fluorescence physics front-end in pure NumPy (zero SciPy dependency).

Implements:
1. De-censored Foi et al. (IEEE TIP 2008) Poisson-Gaussian noise estimation accounting for zero-clipping.
2. Exact Tobit E-step imputation (Tobin 1958; Dempster, Laird & Rubin 1977) removing zero-clipping read-noise bias.
3. Exact zero-boundary 3D linear convolution A and adjoint A^T via 40x40x40 rfftn.
4. Shifted Conjugate Gradient (Jegerlehner 1996; Frommer 2003) solving (A^T A + lam_m I) x_m = A^T y_tobit0
   for multiple regularization scales simultaneously (exact zero-boundary adaptation of Deep Wiener Deconvolution,
   Dong, Roth & Schiele, NeurIPS 2020).
5. 16-dim global PSF & noise conditioning descriptor and exact 16-fold 3D symmetry transformations.
"""
from __future__ import annotations

import numpy as np


LAMBDAS_DEFAULT = (0.005, 0.025, 0.12, 0.50, 2.0)


def _phi(u: np.ndarray | float) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)


def _Phi(u: np.ndarray | float) -> np.ndarray:
    """Normal CDF via Abramowitz & Stegun 7.1.26 erf approximation (pure NumPy, max err 1.5e-7)."""
    x = np.asarray(u, dtype=np.float64) / np.sqrt(2.0)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_x = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf_x)


def inv_mills_neg(u: np.ndarray | float) -> np.ndarray:
    """Computes phi(u) / Phi(-u) stably for all u (Laplace continued fraction for u > 3)."""
    u = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u)
    hi = u > 3.0
    if np.any(~hi):
        uh = u[~hi]
        out[~hi] = _phi(uh) / np.maximum(_Phi(-uh), 1e-15)
    if np.any(hi):
        uh = u[hi]
        out[hi] = uh + 1.0 / (uh + 2.0 / (uh + 3.0 / (uh + 4.0 / (uh + 5.0 / uh))))
    return out


def _u_from_p0(p0: float) -> float:
    p0 = float(np.clip(p0, 1e-6, 0.4999))
    u = float(np.sqrt(-2.0 * np.log(2.0 * p0)) * 0.85)
    for _ in range(6):
        f = float(_Phi(-u)) - p0
        df = -float(_phi(u))
        u = float(np.clip(u - f / min(df, -1e-12), 0.0, 5.0))
    return u


def estimate_pg_decensored(obs: np.ndarray) -> tuple[float, float]:
    """Blind Poisson-Gaussian noise estimator (Foi et al. 2008 with analytical zero-censoring correction).
    Returns (alpha = 1/G, sigma_read) in the units of obs.
    Works for any 3D shape (uses largest multiples of 4 along each axis).
    """
    y = np.asarray(obs, dtype=np.float64)
    D, H, W = y.shape
    D4, H4, W4 = (D // 4) * 4, (H // 4) * 4, (W // 4) * 4
    yc = y[:D4, :H4, :W4]
    n2z, n2y, n2x = D4 // 2, H4 // 2, W4 // 2
    n4z, n4y, n4x = D4 // 4, H4 // 4, W4 // 4
    n_blk = n4z * n4y * n4x

    b2 = yc.reshape(n2z, 2, n2y, 2, n2x, 2)
    d_hhh = (b2[:, 0, :, 0, :, 0] - b2[:, 0, :, 0, :, 1]
             - b2[:, 0, :, 1, :, 0] + b2[:, 0, :, 1, :, 1]
             - b2[:, 1, :, 0, :, 0] + b2[:, 1, :, 0, :, 1]
             + b2[:, 1, :, 1, :, 0] - b2[:, 1, :, 1, :, 1]) / np.sqrt(8.0)

    b4 = yc.reshape(n4z, 4, n4y, 4, n4x, 4)
    m4 = b4.mean(axis=(1, 3, 5)).ravel()
    sq4 = (b4 * b4).mean(axis=(1, 3, 5)).ravel()
    z4 = (b4 == 0.0).mean(axis=(1, 3, 5)).ravel()
    d4 = d_hhh.reshape(n4z, 2, n4y, 2, n4x, 2).transpose(0, 2, 4, 1, 3, 5).reshape(n_blk, 8)

    dark_idx = np.where(z4 >= 0.42)[0]
    sigma_dark = None
    if len(dark_idx) >= 6:
        order_d = dark_idx[np.argsort(m4[dark_idx])]
        sel = order_d[:max(6, len(order_d) // 2)]
        sigma_dark = float(np.median(np.sqrt(2.0 * sq4[sel])))

    order = np.argsort(m4)
    n_bins = min(12, max(4, n_blk // 20))
    bins = np.array_split(order, n_bins)
    mu_list, var_list = [], []
    for sp in bins:
        p0 = float(np.mean(z4[sp]))
        m_obs = float(np.mean(m4[sp]))
        dh = d4[sp].ravel()
        v_obs = (float(np.median(np.abs(dh))) / 0.6745) ** 2
        if p0 < 0.005:
            g_u = 1.0
            bias_ratio = 0.0
        else:
            u = _u_from_p0(min(p0, 0.495))
            Pu = float(_Phi(u))
            pu = float(_phi(u))
            mt = u * Pu + pu
            g_u = max((u * u + 1.0) * Pu + u * pu - mt * mt, 0.3408)
            bias_ratio = max(mt - u, 0.0)
        v_uncl = v_obs / g_u
        mu_unb = max(m_obs - np.sqrt(v_uncl) * bias_ratio, 0.0)
        mu_list.append(mu_unb)
        var_list.append(v_uncl)

    mu_a = np.array(mu_list, dtype=np.float64)
    var_a = np.array(var_list, dtype=np.float64)
    if sigma_dark is not None:
        mu_a = np.append(mu_a, 0.0)
        var_a = np.append(var_a, sigma_dark * sigma_dark)

    w = np.ones_like(mu_a)
    if sigma_dark is not None:
        w[-1] = 4.0
    alpha, sig2 = 0.0, 0.0
    for _ in range(5):
        sw = np.sqrt(w)
        X = np.vstack([mu_a, np.ones_like(mu_a)]).T * sw[:, None]
        sol = np.linalg.lstsq(X, var_a * sw, rcond=None)[0]
        alpha, sig2 = float(sol[0]), float(sol[1])
        if alpha < 0.0:
            alpha = 0.0
            sig2 = max(float(np.sum(w * var_a) / max(float(np.sum(w)), 1e-12)), 0.0)
        if sig2 < 0.0:
            sig2 = 0.0
            alpha = max(float(np.sum(w * mu_a * var_a) / max(float(np.sum(w * mu_a * mu_a)), 1e-12)), 0.0)
        pred = alpha * mu_a + sig2
        res = np.abs(var_a - pred)
        scale = max(float(np.median(res)), 1e-8)
        w = 1.0 / np.maximum(1.0, res / (1.5 * scale)) / (pred + 1e-7)
        if sigma_dark is not None:
            w[-1] = 4.0 / (sigma_dark * sigma_dark + 1e-7)

    return float(max(alpha, 0.0)), float(np.sqrt(max(sig2, 0.0)))


def _smooth3_binomial(x: np.ndarray) -> np.ndarray:
    """Separable 3x3x3 [0.25, 0.5, 0.25] binomial smooth with replicate edge padding (pure NumPy)."""
    out = x
    for ax in range(3):
        p = np.pad(out, tuple((1, 1) if i == ax else (0, 0) for i in range(3)), mode='edge')
        s0 = [slice(None)] * 3; s0[ax] = slice(0, -2)
        s1 = [slice(None)] * 3; s1[ax] = slice(1, -1)
        s2 = [slice(None)] * 3; s2[ax] = slice(2, None)
        out = 0.25 * p[tuple(s0)] + 0.5 * p[tuple(s1)] + 0.25 * p[tuple(s2)]
    return out


class ZeroBoundaryOps:
    """Exact zero-boundary 3D linear convolution A and adjoint A^T via padded rfftn."""
    def __init__(self, shape: tuple[int, int, int], psf: np.ndarray):
        self.shape = shape
        self.kernel = psf.shape
        self.full = tuple(s + k - 1 for s, k in zip(shape, self.kernel))
        self.offset = tuple((k - 1) // 2 for k in self.kernel)
        self.same = tuple(slice(o, o + s) for o, s in zip(self.offset, shape))
        self.inner = tuple(slice(0, s) for s in shape)
        self.H = np.fft.rfftn(psf.astype(np.float64), self.full, axes=(0, 1, 2))
        self.Hc = np.conj(self.H)
        self._buf = np.zeros(self.full, dtype=np.float64)

    def fwd(self, x: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(np.fft.rfftn(x, self.full, axes=(0, 1, 2)) * self.H, self.full, axes=(0, 1, 2))[self.same]

    def adj(self, r: np.ndarray) -> np.ndarray:
        self._buf.fill(0.0)
        self._buf[self.same] = r
        return np.fft.irfftn(np.fft.rfftn(self._buf, axes=(0, 1, 2)) * self.Hc, self.full, axes=(0, 1, 2))[self.inner]


def multi_shift_cg(obs_rhs: np.ndarray, ops: ZeroBoundaryOps, lambdas=LAMBDAS_DEFAULT, iters: int = 10):
    """Exact Shifted Conjugate Gradient (Jegerlehner 1996; Frommer 2003) solving
    (A^T A + lam_m I) x_m = A^T obs_rhs simultaneously for all lam_m >= lam_0.
    Returns (xs_list, b = A^T obs_rhs).
    """
    b = ops.adj(obs_rhs)
    lams = sorted(float(lm) for lm in lambdas)
    lam0 = lams[0]
    shifts = [lm - lam0 for lm in lams]
    M = len(lams)

    x0 = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = float(np.sum(r * r))

    xs = [np.zeros_like(b) for _ in range(M)]
    ps = [b.copy() for _ in range(M)]
    zeta_cur = np.ones(M, dtype=np.float64)
    zeta_old = np.ones(M, dtype=np.float64)
    alpha_old = 1.0
    beta_old = 0.0

    for k in range(iters):
        if rr < 1e-24:
            break
        Ap = ops.adj(ops.fwd(p)) + lam0 * p
        pAp = float(np.sum(p * Ap))
        if pAp <= 1e-24:
            break
        alpha = rr / pAp
        x0 = x0 + alpha * p
        r_new = r - alpha * Ap
        rr_new = float(np.sum(r_new * r_new))
        beta = rr_new / max(rr, 1e-24)

        xs[0] = x0
        for m in range(1, M):
            sig = shifts[m]
            zc = zeta_cur[m]
            zo = zeta_old[m]
            if k == 0:
                z_new = 1.0 / (1.0 + alpha * sig)
            else:
                denom = alpha_old * zo * (1.0 + alpha * sig) + alpha * beta_old * (zo - zc)
                z_new = (zc * zo * alpha_old) / max(denom, 1e-30)
            ratio = z_new / max(zc, 1e-30)
            alpha_m = alpha * ratio
            beta_m = beta * (ratio * ratio)
            xs[m] = xs[m] + alpha_m * ps[m]
            ps[m] = z_new * r_new + beta_m * ps[m]
            zeta_old[m] = zc
            zeta_cur[m] = z_new

        r = r_new
        p = r + beta * p
        rr = rr_new
        alpha_old = alpha
        beta_old = beta

    return xs, b


def psf_noise_descriptor(y_norm: np.ndarray, psf: np.ndarray, alpha_norm: float, sigma_norm: float) -> np.ndarray:
    """16-dim global physics descriptor for FiLM conditioning (exact symmetry rules known)."""
    p = np.asarray(psf, dtype=np.float64)
    kz, ky, kx = p.shape
    cz0, cy0, cx0 = kz // 2, ky // 2, kx // 2
    zz, yy, xx = np.mgrid[-cz0:cz0+1, -cy0:cy0+1, -cx0:cx0+1].astype(np.float64)
    com_z = float(np.sum(p * zz))
    com_y = float(np.sum(p * yy))
    com_x = float(np.sum(p * xx))
    dz, dy, dx = zz - com_z, yy - com_y, xx - com_x
    cov_zz = float(np.sum(p * dz * dz))
    cov_yy = float(np.sum(p * dy * dy))
    cov_xx = float(np.sum(p * dx * dx))
    cov_zy = float(np.sum(p * dz * dy))
    cov_zx = float(np.sum(p * dz * dx))
    cov_yx = float(np.sum(p * dy * dx))
    sym_z = float(np.sum(np.abs(p - p[::-1, :, :])))
    p_center = float(p[cz0, cy0, cx0])

    # OTF mid/high frequency energy on 16^3 full grid (exact symmetry invariance under Y<->X)
    otf = np.abs(np.fft.fftn(p, (16, 16, 16)))
    f16 = np.fft.fftfreq(16)
    gz, gy, gx = np.meshgrid(f16, f16, f16, indexing='ij')
    kr = np.sqrt(gz * gz + gy * gy + gx * gx)
    otf_mid = float(otf[(kr >= 0.12) & (kr < 0.30)].mean())
    otf_hi = float(otf[kr >= 0.30].mean())

    desc = np.array([
        np.log(alpha_norm + 1e-4),
        np.log(sigma_norm + 1e-4),
        float(np.mean(y_norm == 0.0)),
        float(np.mean(y_norm)),
        p_center,
        np.log(p_center + 1e-5),
        com_z,
        sym_z,
        np.sqrt(max(cov_zz, 0.0)),
        np.sqrt(max(cov_yy, 0.0)),
        np.sqrt(max(cov_xx, 0.0)),
        cov_zy,
        cov_zx,
        cov_yx,
        otf_mid,
        otf_hi,
    ], dtype=np.float32)
    return desc


def build_frontend(observed: np.ndarray, psf: np.ndarray, lambdas=LAMBDAS_DEFAULT, cg_iters: int = 10) -> dict:
    """Compute scale-normalized 11-channel physics front-end + 16-dim descriptor + ops.
    All returned tensors are float32 and 100% equivariant under Z-flip x D4(XY) joint symmetries.
    """
    obs64 = np.asarray(observed, dtype=np.float64)
    psf64 = np.asarray(psf, dtype=np.float64)
    scale = float(max(np.sqrt(np.mean(obs64 * obs64)), 1e-6))
    y = obs64 / scale

    alpha_raw, sigma_raw = estimate_pg_decensored(obs64)
    alpha = alpha_raw / scale
    sigma = sigma_raw / scale

    ops = ZeroBoundaryOps(y.shape, psf64)
    ones = np.ones(y.shape, dtype=np.float64)
    F1 = ops.fwd(ones)
    S = ops.adj(ones)

    # Initial Tobit E-step debiasing on zero-clipped voxels
    is_zero = (y == 0.0)
    mu0 = _smooth3_binomial(y)
    p0_loc = _smooth3_binomial(is_zero.astype(np.float64))
    mu0_unb = np.maximum(mu0 - sigma * 0.3989 * np.clip(2.0 * p0_loc, 0.0, 1.0), 0.0)
    v0 = np.maximum(alpha * mu0_unb + sigma * sigma, 1e-10)
    sd0 = np.sqrt(v0)

    y_tobit0 = y.copy()
    if np.any(is_zero):
        u_z = mu0_unb[is_zero] / sd0[is_zero]
        y_tobit0[is_zero] = mu0_unb[is_zero] - sd0[is_zero] * inv_mills_neg(u_z)

    # Multi-Shift CG on Tobit-debiased observation
    xs_cg, b_adj = multi_shift_cg(y_tobit0, ops, lambdas=lambdas, iters=cg_iters)
    x_mf = b_adj / np.maximum(S, 0.05)

    # 12-channel tensor (12, D, H, W) float32
    feats = np.stack([
        y,
        y_tobit0,
        is_zero.astype(np.float64),
        np.clip(xs_cg[0], -20.0, 30.0),
        np.clip(xs_cg[1], -20.0, 30.0),
        np.clip(xs_cg[2], -20.0, 30.0),
        np.clip(xs_cg[3], -20.0, 30.0),
        np.clip(xs_cg[4], -20.0, 30.0),
        x_mf,
        F1,
        S,
        sd0,
    ], axis=0).astype(np.float32)

    cond = psf_noise_descriptor(y, psf64, alpha, sigma)
    return {
        'feats': feats,
        'cond': cond,
        'scale': scale,
        'alpha': float(alpha),
        'sigma': float(sigma),
        'y_norm': y.astype(np.float32),
        'ops': ops,
    }


def apply_symmetry(arr: np.ndarray, sym_id: int, is_cond: bool = False) -> np.ndarray:
    """Apply one of the 16 exact Z-flip x D4(XY) symmetries (sym_id in 0..15).
    Bit 0: flip Z, Bit 1: flip Y, Bit 2: flip X, Bit 3: swap Y <-> X.
    Works for (..., Z, Y, X) arrays or 16-dim cond vectors (when is_cond=True).
    """
    fz = (sym_id >> 0) & 1
    fy = (sym_id >> 1) & 1
    fx = (sym_id >> 2) & 1
    sw = (sym_id >> 3) & 1

    if is_cond:
        c = arr.copy()
        # Apply flips first, then swap Y<->X (matching spatial order below!)
        # Indices: 6:com_z, 9:sy, 10:sx, 11:cov_zy, 12:cov_zx, 13:cov_yx
        if fz:
            c[6] = -c[6]; c[11] = -c[11]; c[12] = -c[12]
        if fy:
            c[11] = -c[11]; c[13] = -c[13]
        if fx:
            c[12] = -c[12]; c[13] = -c[13]
        if sw:
            c[9], c[10] = c[10], c[9]
            c[11], c[12] = c[12], c[11]
        return c

    out = arr
    if fz:
        out = np.flip(out, axis=-3)
    if fy:
        out = np.flip(out, axis=-2)
    if fx:
        out = np.flip(out, axis=-1)
    if sw:
        out = np.swapaxes(out, -2, -1)
    return np.ascontiguousarray(out)


def invert_symmetry(arr: np.ndarray, sym_id: int) -> np.ndarray:
    """Exact inverse of apply_symmetry for (..., Z, Y, X) arrays."""
    fz = (sym_id >> 0) & 1
    fy = (sym_id >> 1) & 1
    fx = (sym_id >> 2) & 1
    sw = (sym_id >> 3) & 1
    out = arr
    if sw:
        out = np.swapaxes(out, -2, -1)
    if fx:
        out = np.flip(out, axis=-1)
    if fy:
        out = np.flip(out, axis=-2)
    if fz:
        out = np.flip(out, axis=-3)
    return np.ascontiguousarray(out)
