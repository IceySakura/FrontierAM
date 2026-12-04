"""fluorescence-deconvolution v2 reference r4 (50-point anchor).

Deep Unfolded Tobit-Heteroscedastic Model-Based 3D Deconvolution (MoDL-USRNet-3D) in pure NumPy.

Techniques (see ../README.md for full citations):
  - Exact zero-boundary 3D linear convolution A and adjoint A^T on padded 40x40x40 FFT grid
  - Neyman-Pearson white-noise / matched-filter null detector (Kay 1998)
  - Blind de-censored Poisson-Gaussian noise estimation (Foi et al., IEEE TIP 2008; Donoho & Johnstone 1994)
  - Tobit EM zero-censoring imputation (Tobin 1958; Dempster, Laird & Rubin 1977)
  - Exact zero-boundary Multi-Shift Conjugate Gradient Wiener bank (Jegerlehner 1996; Frommer 2003;
    Dong, Roth & Schiele, NeurIPS 2020)
  - Deep Unfolded Tobit-Heteroscedastic Weighted CG + weight-shared Space-to-Depth FiLM 3D Residual U-Net
    (Aggarwal et al., IEEE TMI 2019; Zhang et al., CVPR 2020 & TPAMI 2022; Weigert et al., Nature Methods 2018;
    Shi et al., CVPR 2016; Perez et al., AAAI 2018)
  - Joint (volume, PSF) equivariant geometric self-ensemble TTA (Lim et al., CVPRW 2017)

Usage: python3 -I -B solution.py INPUT.npz OUTPUT.npy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


# Frozen selected r4 configuration (SELECTION.md Rule v2)
WEIGHT_FILE = 'modl_usr_2s_m.npz'
TTA_SYMS = (0, 1)
CG_ITERS = 8
NULL_DETECT = True
LAMBDAS = (0.005, 0.025, 0.12, 0.50, 2.0)

_WEIGHT_CACHE: dict[str, tuple[dict, dict]] = {}


def _phi(u: np.ndarray | float) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)


def _Phi(u: np.ndarray | float) -> np.ndarray:
    x = np.asarray(u, dtype=np.float64) / np.sqrt(2.0)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return 0.5 * (1.0 + sign * (1.0 - poly * np.exp(-ax * ax)))


def inv_mills_neg(u: np.ndarray | float) -> np.ndarray:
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
    """Blind de-censored Foi et al. (2008) Poisson-Gaussian noise estimator."""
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
            g_u, bias_ratio = 1.0, 0.0
        else:
            u = _u_from_p0(min(p0, 0.495))
            Pu, pu = float(_Phi(u)), float(_phi(u))
            mt = u * Pu + pu
            g_u = max((u * u + 1.0) * Pu + u * pu - mt * mt, 0.3408)
            bias_ratio = max(mt - u, 0.0)
        v_uncl = v_obs / g_u
        mu_list.append(max(m_obs - np.sqrt(v_uncl) * bias_ratio, 0.0))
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


def multi_shift_cg(obs_rhs: np.ndarray, ops: ZeroBoundaryOps, lambdas=LAMBDAS, iters: int = 8):
    """Exact Shifted Conjugate Gradient (Jegerlehner 1996; Frommer 2003)."""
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
    alpha_old, beta_old = 1.0, 0.0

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
            zc, zo = zeta_cur[m], zeta_old[m]
            if k == 0:
                z_new = 1.0 / (1.0 + alpha * sig)
            else:
                denom = alpha_old * zo * (1.0 + alpha * sig) + alpha * beta_old * (zo - zc)
                z_new = (zc * zo * alpha_old) / max(denom, 1e-30)
            ratio = z_new / max(zc, 1e-30)
            xs[m] = xs[m] + (alpha * ratio) * ps[m]
            ps[m] = z_new * r_new + (beta * ratio * ratio) * ps[m]
            zeta_old[m], zeta_cur[m] = zc, z_new

        r, p, rr = r_new, r_new + beta * p, rr_new
        alpha_old, beta_old = alpha, beta

    return xs, b


def psf_noise_descriptor(y_norm: np.ndarray, psf: np.ndarray, alpha_norm: float, sigma_norm: float) -> np.ndarray:
    p = np.asarray(psf, dtype=np.float64)
    kz, ky, kx = p.shape
    cz0, cy0, cx0 = kz // 2, ky // 2, kx // 2
    zz, yy, xx = np.mgrid[-cz0:cz0 + 1, -cy0:cy0 + 1, -cx0:cx0 + 1].astype(np.float64)
    com_z, com_y, com_x = float(np.sum(p * zz)), float(np.sum(p * yy)), float(np.sum(p * xx))
    dz, dy, dx = zz - com_z, yy - com_y, xx - com_x
    cov_zz, cov_yy, cov_xx = float(np.sum(p * dz * dz)), float(np.sum(p * dy * dy)), float(np.sum(p * dx * dx))
    cov_zy, cov_zx, cov_yx = float(np.sum(p * dz * dy)), float(np.sum(p * dz * dx)), float(np.sum(p * dy * dx))
    sym_z = float(np.sum(np.abs(p - p[::-1, :, :])))
    p_center = float(p[cz0, cy0, cx0])

    otf = np.abs(np.fft.fftn(p, (16, 16, 16)))
    f16 = np.fft.fftfreq(16)
    gz, gy, gx = np.meshgrid(f16, f16, f16, indexing='ij')
    kr = np.sqrt(gz * gz + gy * gy + gx * gx)
    otf_mid = float(otf[(kr >= 0.12) & (kr < 0.30)].mean())
    otf_hi = float(otf[kr >= 0.30].mean())

    return np.array([
        np.log(alpha_norm + 1e-4), np.log(sigma_norm + 1e-4),
        float(np.mean(y_norm == 0.0)), float(np.mean(y_norm)),
        p_center, np.log(p_center + 1e-5), com_z, sym_z,
        np.sqrt(max(cov_zz, 0.0)), np.sqrt(max(cov_yy, 0.0)), np.sqrt(max(cov_xx, 0.0)),
        cov_zy, cov_zx, cov_yx, otf_mid, otf_hi,
    ], dtype=np.float32)


def build_frontend(observed: np.ndarray, psf: np.ndarray, cg_iters: int) -> dict:
    obs64 = np.asarray(observed, dtype=np.float64)
    psf64 = np.asarray(psf, dtype=np.float64)
    scale = float(max(np.sqrt(np.mean(obs64 * obs64)), 1e-6))
    y = obs64 / scale

    alpha_raw, sigma_raw = estimate_pg_decensored(obs64)
    alpha, sigma = alpha_raw / scale, sigma_raw / scale

    ops = ZeroBoundaryOps(y.shape, psf64)
    ones = np.ones(y.shape, dtype=np.float64)
    F1, S = ops.fwd(ones), ops.adj(ones)

    is_zero = (y == 0.0)
    mu0 = _smooth3_binomial(y)
    p0_loc = _smooth3_binomial(is_zero.astype(np.float64))
    mu0_unb = np.maximum(mu0 - sigma * 0.3989 * np.clip(2.0 * p0_loc, 0.0, 1.0), 0.0)
    sd0 = np.sqrt(np.maximum(alpha * mu0_unb + sigma * sigma, 1e-10))

    y_tobit0 = y.copy()
    if np.any(is_zero):
        y_tobit0[is_zero] = mu0_unb[is_zero] - sd0[is_zero] * inv_mills_neg(mu0_unb[is_zero] / sd0[is_zero])

    xs_cg, b_adj = multi_shift_cg(y_tobit0, ops, lambdas=LAMBDAS, iters=cg_iters)
    x_mf = b_adj / np.maximum(S, 0.05)

    feats = np.stack([
        y, y_tobit0, is_zero.astype(np.float64),
        np.clip(xs_cg[0], -20.0, 30.0), np.clip(xs_cg[1], -20.0, 30.0),
        np.clip(xs_cg[2], -20.0, 30.0), np.clip(xs_cg[3], -20.0, 30.0),
        np.clip(xs_cg[4], -20.0, 30.0), x_mf, F1, S, sd0,
    ], axis=0).astype(np.float32)

    return {
        'feats': feats,
        'cond': psf_noise_descriptor(y, psf64, alpha, sigma),
        'scale': scale,
        'alpha': float(alpha),
        'sigma': float(sigma),
        'y_norm': y.astype(np.float32),
        'ops': ops,
    }


def is_white_noise_null(observed: np.ndarray, psf: np.ndarray) -> bool:
    """Neyman-Pearson white-noise / matched-filter null test for H0: x == 0 (Kay 1998)."""
    y = np.asarray(observed, dtype=np.float64)
    if float(y.max()) <= 0.0:
        return True
    z_frac = float(np.mean(y == 0.0))
    if not (0.45 <= z_frac <= 0.55):
        return False
    e = y - float(np.mean(y))
    var_e = float(np.var(e))
    if var_e <= 1e-30:
        return True
    D, H, W = y.shape
    D2, H2, W2 = (D // 2) * 2, (H // 2) * 2, (W // 2) * 2
    b2 = e[:D2, :H2, :W2].reshape(D2 // 2, 2, H2 // 2, 2, W2 // 2, 2).mean(axis=(1, 3, 5))
    if float(8.0 * np.var(b2) / var_e) >= 1.12:
        return False
    p = np.asarray(psf, dtype=np.float64)
    mf = ZeroBoundaryOps(y.shape, p).adj(e)
    var_mf = np.maximum(ZeroBoundaryOps(y.shape, p * p).adj(np.ones(y.shape, dtype=np.float64)), 1e-12) * var_e
    return float(np.max(mf / np.sqrt(var_mf))) < 6.5


def apply_symmetry(arr: np.ndarray, sym_id: int, is_cond: bool = False) -> np.ndarray:
    fz, fy, fx, sw = (sym_id >> 0) & 1, (sym_id >> 1) & 1, (sym_id >> 2) & 1, (sym_id >> 3) & 1
    if is_cond:
        c = arr.copy()
        if fz:
            c[6], c[11], c[12] = -c[6], -c[11], -c[12]
        if fy:
            c[11], c[13] = -c[11], -c[13]
        if fx:
            c[12], c[13] = -c[12], -c[13]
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
    fz, fy, fx, sw = (sym_id >> 0) & 1, (sym_id >> 1) & 1, (sym_id >> 2) & 1, (sym_id >> 3) & 1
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


# --- Pure-NumPy neural inference ---

def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.maximum(x, -40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _unshuffle3d(x: np.ndarray) -> np.ndarray:
    C, D, H, W = x.shape
    return x.reshape(C, D // 2, 2, H // 2, 2, W // 2, 2).transpose(0, 2, 4, 6, 1, 3, 5).reshape(C * 8, D // 2, H // 2, W // 2)


def _shuffle3d(x: np.ndarray) -> np.ndarray:
    C8, d, h, w = x.shape
    C = C8 // 8
    return x.reshape(C, 2, 2, 2, d, h, w).transpose(0, 4, 1, 5, 2, 6, 3).reshape(C, d * 2, h * 2, w * 2)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    C, D, H, W = x.shape
    out = w @ x.reshape(C, D * H * W)
    out += b[:, None]
    return out.reshape(w.shape[0], D, H, W)


def _conv3x3x3(x: np.ndarray, w_oik: np.ndarray, b: np.ndarray) -> np.ndarray:
    C, D, H, W = x.shape
    xp = np.zeros((C, D + 2, H + 2, W + 2), dtype=np.float32)
    xp[:, 1:-1, 1:-1, 1:-1] = x
    cols = np.empty((C, 27, D, H, W), dtype=np.float32)
    idx = 0
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                cols[:, idx] = xp[:, dz:dz + D, dy:dy + H, dx:dx + W]
                idx += 1
    out = w_oik @ cols.reshape(C * 27, D * H * W)
    out += b[:, None]
    return out.reshape(w_oik.shape[0], D, H, W)


def _film_resblock(x: np.ndarray, emb: np.ndarray, p: dict, prefix: str) -> np.ndarray:
    h = _conv3x3x3(x, p[f'{prefix}.c1.weight'], p[f'{prefix}.c1.bias'])
    gb = p[f'{prefix}.film.weight'] @ emb + p[f'{prefix}.film.bias']
    c = x.shape[0]
    h = _silu(h * (1.0 + gb[:c, None, None, None]) + gb[c:, None, None, None])
    return x + _conv3x3x3(h, p[f'{prefix}.c2.weight'], p[f'{prefix}.c2.bias'])


def _cond_encode(cond: np.ndarray, p: dict) -> np.ndarray:
    c = (cond - p['cond_enc.mean']) / np.maximum(p['cond_enc.std'], 1e-4)
    h = _silu(p['cond_enc.fc1.weight'] @ c + p['cond_enc.fc1.bias'])
    return _silu(p['cond_enc.fc2.weight'] @ h + p['cond_enc.fc2.bias'])


def _unet_trunk(s32: np.ndarray, h16: np.ndarray, emb: np.ndarray, p: dict, blocks: tuple[int, int, int]) -> np.ndarray:
    x1 = h16
    for i in range(blocks[0]):
        x1 = _film_resblock(x1, emb, p, f'unet.enc1.{i}')
    x2 = _silu(_conv1x1(_unshuffle3d(x1), p['unet.down1.weight'], p['unet.down1.bias']))
    for i in range(blocks[1]):
        x2 = _film_resblock(x2, emb, p, f'unet.enc2.{i}')
    xm = _silu(_conv1x1(_unshuffle3d(x2), p['unet.down2.weight'], p['unet.down2.bias']))
    for i in range(blocks[2]):
        xm = _film_resblock(xm, emb, p, f'unet.mid.{i}')
    d2 = _shuffle3d(_conv1x1(xm, p['unet.up2.weight'], p['unet.up2.bias'])) + x2
    for i in range(blocks[1]):
        d2 = _film_resblock(d2, emb, p, f'unet.dec2.{i}')
    d1 = _shuffle3d(_conv1x1(d2, p['unet.up1.weight'], p['unet.up1.bias'])) + x1
    for i in range(blocks[0]):
        d1 = _film_resblock(d1, emb, p, f'unet.dec1.{i}')
    d0 = _silu(_shuffle3d(_conv1x1(d1, p['unet.up0.weight'], p['unet.up0.bias'])) + s32)
    h0 = _silu(_conv3x3x3(d0, p['unet.head1.weight'], p['unet.head1.bias']))
    return _conv1x1(h0, p['unet.head2.weight'], p['unet.head2.bias'])


def _tobit_weighted_cg_np(z, y_norm, ops, alpha, sigma, lam, cg_iters):
    mu = np.maximum(ops.fwd(z.astype(np.float64)), 0.0)
    s2 = max(sigma * sigma, 1e-7)
    v = np.maximum(alpha * mu + s2, 1e-7)
    sd = np.sqrt(v)
    is_zero = (y_norm == 0.0)
    y_tobit = y_norm.astype(np.float64).copy()
    if np.any(is_zero):
        y_tobit[is_zero] = mu[is_zero] - sd[is_zero] * inv_mills_neg(mu[is_zero] / sd[is_zero])
    v_ref = max(s2, 0.2 * alpha * max(float(np.mean(y_norm)), 1e-4))
    w = np.clip(v_ref / v, 0.02, 1.0)
    r0 = ops.adj(w * (y_tobit - mu))
    x = z.astype(np.float64).copy()
    r = r0.copy()
    p = r.copy()
    rr = float(np.sum(r * r))
    for _ in range(cg_iters):
        Ap = ops.adj(w * ops.fwd(p)) + lam * p
        step = rr / max(float(np.sum(p * Ap)), 1e-10)
        x = x + step * p
        r_new = r - step * Ap
        rr_new = float(np.sum(r_new * r_new))
        p = r_new + (rr_new / max(rr, 1e-10)) * p
        r, rr = r_new, rr_new
    return x.astype(np.float32), r0.astype(np.float32), y_tobit.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def forward_modl_np(meta, params, feats, cond, y_norm, psf, alpha, sigma, ops=None) -> np.ndarray:
    blocks = tuple(meta['blocks'])
    base_emb = _cond_encode(cond, params)
    w_base = _softmax(params['base_gate.weight'] @ base_emb + params['base_gate.bias'])
    base = np.zeros(feats.shape[1:], dtype=np.float32)
    for wi, idx in zip(w_base, (1, 3, 4, 5, 6, 7)):
        base += wi * feats[idx]

    stages = int(meta['stages'])
    stage_emb = params['stage_emb']
    s32_0 = _silu(_conv3x3x3(feats, params['unet.skip32.weight'], params['unet.skip32.bias']))
    h16_0 = _silu(_conv1x1(_unshuffle3d(feats), params['unet.stem16.weight'], params['unet.stem16.bias']))
    z = np.maximum(base + _unet_trunk(s32_0, h16_0, base_emb + stage_emb[0], params, blocks)[0], 0.0)
    if stages == 1:
        return z

    if ops is None:
        ops = ZeroBoundaryOps(z.shape, psf)
    lams = _softplus(params['lam_head.weight'] @ base_emb + params['lam_head.bias']) + 0.01
    cg_iters = int(meta['cg_iters'])
    is_zero_f, F1, S = feats[2], feats[9], feats[10]
    S_safe = np.maximum(S, 0.05)

    for k in range(1, stages):
        x_dc, g_data, y_tobit, mu, sd = _tobit_weighted_cg_np(z, y_norm, ops, alpha, sigma, float(lams[k - 1]), cg_iters)
        raw_bp = ops.adj((y_tobit - mu).astype(np.float64)).astype(np.float32) / S_safe
        ref_in = np.stack([
            x_dc, z, x_dc - z, np.clip(g_data, -20.0, 20.0), np.clip(raw_bp, -20.0, 20.0),
            y_norm, y_tobit, is_zero_f, F1, S, sd, base,
        ], axis=0).astype(np.float32)
        s32 = _silu(_conv3x3x3(ref_in, params['refine_skip32.weight'], params['refine_skip32.bias']))
        h16 = _silu(_conv1x1(_unshuffle3d(ref_in), params['refine_stem16.weight'], params['refine_stem16.bias']))
        delta = _unet_trunk(s32, h16, base_emb + stage_emb[k], params, blocks)[0]
        z = np.maximum(x_dc + delta, 0.0)
    return z


def _load_weights(filename: str) -> tuple[dict, dict]:
    full_path = str(Path(__file__).resolve().parent / filename)
    if full_path not in _WEIGHT_CACHE:
        with np.load(full_path, allow_pickle=False) as d:
            meta = json.loads(d['__meta_json__'].tobytes().decode('utf-8'))
            params = {k: np.ascontiguousarray(d[k]) for k in d.files if k != '__meta_json__'}
        _WEIGHT_CACHE[full_path] = (meta, params)
    return _WEIGHT_CACHE[full_path]


def solve(observed: np.ndarray, psf: np.ndarray) -> np.ndarray:
    if NULL_DETECT and is_white_noise_null(observed, psf):
        return np.zeros(observed.shape, dtype=np.float32)

    orig_shape = observed.shape
    pad_spec = tuple((0, (8 - s % 8) % 8) for s in orig_shape)
    obs_in = np.pad(observed, pad_spec, mode='constant') if any(p[1] > 0 for p in pad_spec) else observed

    fe = build_frontend(obs_in, psf, cg_iters=int(CG_ITERS))
    feats0, cond0, y_norm0 = fe['feats'], fe['cond'], fe['y_norm']
    scale, alpha, sigma, ops0 = fe['scale'], fe['alpha'], fe['sigma'], fe['ops']
    meta, params = _load_weights(WEIGHT_FILE)

    acc = np.zeros(obs_in.shape, dtype=np.float64)
    for sym in TTA_SYMS:
        sym = int(sym)
        if sym == 0:
            pred_s = forward_modl_np(meta, params, feats0, cond0, y_norm0, psf, alpha, sigma, ops=ops0)
        else:
            pred_s = forward_modl_np(
                meta, params,
                apply_symmetry(feats0, sym),
                apply_symmetry(cond0, sym, is_cond=True),
                apply_symmetry(y_norm0, sym),
                apply_symmetry(psf, sym),
                alpha, sigma, ops=None,
            )
            pred_s = invert_symmetry(pred_s, sym)
        acc += pred_s.astype(np.float64)

    pred = np.maximum((acc / max(len(TTA_SYMS), 1)) * scale, 0.0)
    if any(p[1] > 0 for p in pad_spec):
        pred = pred[:orig_shape[0], :orig_shape[1], :orig_shape[2]]
    return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main(input_path: str, output_path: str) -> None:
    with np.load(input_path, allow_pickle=False) as data:
        observed = np.asarray(data['observed'], dtype=np.float32)
        psf = np.asarray(data['psf'], dtype=np.float32)
    estimate = solve(observed, psf)
    np.save(output_path, estimate)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
