"""Polarization mosaic -> four intensity images (0, 45, 90, 135 deg).

Model
-----
With z = 2*raw the mosaic obeys, at every pixel,

    z = S_A + s_A * Q          on the {90,0} lattice  (s_A = -1 at 90deg, +1 at 0deg)
    z = S_B + s_B * U          on the {45,135} lattice (s_B = +1 at 45deg, -1 at 135deg)

with S_A = I0+I90, S_B = I45+I135, Q = I0-I90, U = I45-I135.  Hence, for a
pixel whose observation is plane k,

    I_j = y + (D_j - n) / 2 ,   n = s_A*Q + s_B*U ,

where D_j is +Q, +U, -Q, -U for j = 0,45,90,135.  The observed plane is
reproduced exactly and the remaining work is to estimate the smooth fields
Q, U and E = S_A - S_B, plus a per-plane registration offset between the
four captures (the four reference planes are not always co-registered).
"""
import numpy as np

# ---------------------------------------------------------------- primitives

def _binom(a, m):
    """m passes of the separable [1,2,1]/4 kernel (sigma = 0.707*sqrt(m) px)."""
    for _ in range(m):
        for ax in (0, 1):
            a = np.moveaxis(a, ax, 0)
            p = np.pad(a, ((1, 1), (0, 0)), mode='edge')
            a = np.moveaxis(0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:], 0, ax)
    return a


def _smooth(a, m):
    """Binomial smoothing with a possibly fractional number of passes."""
    m0 = int(np.floor(m))
    f = m - m0
    s0 = _binom(a, m0)
    if f == 0.0:
        return s0
    return s0 * np.float32(1.0 - f) + _binom(s0, 1) * np.float32(f)


def _block2(a):
    """Sum over 2x2 blocks -> half resolution."""
    h, w = a.shape
    return a.reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))


def _up2lin(a):
    """Cell-centred bilinear upsampling by 2."""
    p = np.pad(a, 1, mode='edge')
    c = p[1:-1, 1:-1]
    t = np.empty((2 * a.shape[0], a.shape[1]), np.float32)
    t[0::2] = 0.75 * c + 0.25 * p[:-2, 1:-1]
    t[1::2] = 0.75 * c + 0.25 * p[2:, 1:-1]
    t2 = np.pad(t, ((0, 0), (1, 1)), mode='edge')
    out = np.empty((2 * a.shape[0], 2 * a.shape[1]), np.float32)
    out[:, 0::2] = 0.75 * t2[:, 1:-1] + 0.25 * t2[:, :-2]
    out[:, 1::2] = 0.75 * t2[:, 1:-1] + 0.25 * t2[:, 2:]
    return out


def _up2lat(a, phr, phc):
    """Bilinear upsampling of a half-resolution lattice sampled at
    (phr + 2i, phc + 2j) onto the full grid."""
    h, w = a.shape
    t = np.empty((2 * h, w), np.float32)
    t[phr::2] = a
    pv = np.pad(a, ((1, 1), (0, 0)), mode='edge')
    if phr == 0:
        t[1::2] = 0.5 * (pv[1:-1] + pv[2:])
    else:
        t[0] = a[0]
        t[2::2] = 0.5 * (pv[1:-2] + pv[2:-1])
    out = np.empty((2 * h, 2 * w), np.float32)
    out[:, phc::2] = t
    ph = np.pad(t, ((0, 0), (1, 1)), mode='edge')
    if phc == 0:
        out[:, 1::2] = 0.5 * (ph[:, 1:-1] + ph[:, 2:])
    else:
        out[:, 0] = t[:, 0]
        out[:, 2::2] = 0.5 * (ph[:, 1:-2] + ph[:, 2:-1])
    return out


def _s_est(z):
    """Polarisation-free estimate of the pair sum at every pixel.

    4-neighbour mean (0.3125) plus the 8 next-ring samples (-0.03125) of the
    *other* lattice: the modulation of that lattice cancels to first order and
    the Laplacian of the signal cancels as well (4th-order accurate).
    """
    p = np.pad(z, 2, mode='reflect')
    s = (p[1:-3, 2:-2] + p[3:-1, 2:-2] + p[2:-2, 1:-3] + p[2:-2, 3:-1])
    r = (p[:-4, 1:-3] + p[:-4, 3:-1] + p[4:, 1:-3] + p[4:, 3:-1]
         + p[1:-3, :-4] + p[1:-3, 4:] + p[3:-1, :-4] + p[3:-1, 4:])
    return s * np.float32(0.3125) - r * np.float32(0.03125)


def _cubic1(a, t, axis):
    """out[i] = a(i - t) with a Catmull-Rom kernel, t in [0,1)."""
    if t == 0.0:
        return a
    s = 1.0 - t
    s2 = s * s
    s3 = s2 * s
    w0 = -0.5 * s + s2 - 0.5 * s3
    w1 = 1.0 - 2.5 * s2 + 1.5 * s3
    w2 = 0.5 * s + 2.0 * s2 - 1.5 * s3
    w3 = -0.5 * s2 + 0.5 * s3
    a = np.moveaxis(a, axis, 0)
    out = w2 * a + w1 * np.roll(a, 1, 0) + w3 * np.roll(a, -1, 0) + w0 * np.roll(a, 2, 0)
    return np.moveaxis(out, 0, axis)


def _cubic_shift(a, fy, fx):
    """out[i,j] = a(i - fy, j - fx), Catmull-Rom, any real shift, edge-clamped."""
    h, w = a.shape
    iy, ix = int(np.floor(fy)), int(np.floor(fx))
    ty, tx = fy - iy, fx - ix
    py, px = 2 + abs(iy), 2 + abs(ix)
    p = np.pad(a, ((py, py), (0, 0)), mode='edge')
    if ty != 0.0:
        p = _cubic1(p, ty, 0)
    o0 = min(max(py - iy, 0), p.shape[0] - h)
    p = np.pad(p[o0:o0 + h], ((0, 0), (px, px)), mode='edge')
    if tx != 0.0:
        p = _cubic1(p, tx, 1)
    o1 = min(max(px - ix, 0), p.shape[1] - w)
    return np.ascontiguousarray(p[:, o1:o1 + w])


# ---------------------------------------------------------------- registration

_PHASE = ((1, 1), (0, 1), (0, 0), (1, 0))   # (row, col) phase of planes 0,45,90,135


def _hp(a, k=5):
    """a - box_k(a): band-pass used for registration."""
    r = k // 2
    p = np.pad(a, r, mode='reflect')
    c = np.cumsum(np.cumsum(p, 0, dtype=np.float32), 1, dtype=np.float32)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) * np.float32(1.0 / (k * k))
    return a - s


def _est_shifts(y, rng=2):
    """Relative shifts (dy, dx) of the four planes w.r.t. their mean frame,
    in full-resolution pixels.  Returns a (4,2) float32 array."""
    b = []
    for pr, pc in _PHASE:
        d = _hp(_block2(y[pr::2, pc::2]) * np.float32(0.25), 5)
        b.append(d / (np.sqrt(np.mean(d * d)) + 1e-9))
    h, w = b[0].shape
    out = np.zeros((4, 2), np.float32)
    m = (slice(4, -4), slice(4, -4))
    for k in (1, 2, 3):
        ref, bb = b[0], b[k]
        best, dy, dx = -1e18, 0, 0
        for iy in range(-rng, rng + 1):
            for ix in range(-rng, rng + 1):
                if iy >= 0:
                    a1, c1 = ref[iy:, :], bb[:h - iy, :]
                else:
                    a1, c1 = ref[:h + iy, :], bb[-iy:, :]
                if ix >= 0:
                    a2, c2 = a1[:, ix:], c1[:, :w - ix]
                else:
                    a2, c2 = a1[:, :w + ix], c1[:, -ix:]
                v = float(np.mean(a2 * c2))
                if v > best:
                    best, dy, dx = v, iy, ix
        if best < 0.2:
            continue
        fy, fx = float(dy), float(dx)
        for _ in range(8):
            b2 = _cubic_shift(bb, fy, fx)
            gy = np.zeros_like(b2)
            gx = np.zeros_like(b2)
            gy[1:-1] = (b2[2:] - b2[:-2]) * 0.5
            gx[:, 1:-1] = (b2[:, 2:] - b2[:, :-2]) * 0.5
            d = b2 - ref
            gxx = float(np.sum(gx[m] ** 2))
            gyy = float(np.sum(gy[m] ** 2))
            gxy = float(np.sum(gx[m] * gy[m]))
            bx = float(np.sum(gx[m] * d[m]))
            by = float(np.sum(gy[m] * d[m]))
            det = gxx * gyy - gxy * gxy
            if abs(det) < 1e-12:
                break
            sx = (bx * gyy - by * gxy) / det
            sy = (by * gxx - bx * gxy) / det
            fx += 0.5 * sx
            fy += 0.5 * sy
            if abs(sx) < 2e-3 and abs(sy) < 2e-3:
                break
        if abs(fx - dx) > 1.5 or abs(fy - dy) > 1.5:
            fy, fx = float(dy), float(dx)
        p0, pk = _PHASE[0], _PHASE[k]
        out[k, 0] = 4.0 * fy + (p0[0] - pk[0])
        out[k, 1] = 4.0 * fx + (p0[1] - pk[1])
    out -= out.mean(axis=0, keepdims=True)
    return out


def _best_frame(sh):
    """Pick the common frame that minimises the interpolation blur of the
    lattice resampling (shift/2) and of the output resampling (shift)."""
    g = np.arange(-1.0, 1.0001, 0.0625)
    oy, ox = np.meshgrid(g, g, indexing='ij')
    o = np.stack([oy.ravel(), ox.ravel()], 1).astype(np.float32)
    d = sh[None, :, :] - o[:, None, :]
    f1 = 0.5 * d - np.floor(0.5 * d)
    f2 = d - np.floor(d)
    c = (f1 * (1.0 - f1) + f2 * (1.0 - f2)).sum(axis=(1, 2))
    return sh - o[int(np.argmin(c))]


# ---------------------------------------------------------------- main routine

def _core(y, mq=3.5, me=3):
    """Four planes in the frame of the mosaic that was given."""
    h, w = y.shape
    z = y * np.float32(2.0)
    s4 = _s_est(z)
    d = z - s4
    ii = np.arange(h)[:, None]
    jj = np.arange(w)[None, :]
    er = (ii % 2 == 0)
    ec = (jj % 2 == 0)
    a90 = er & ec
    a0 = (~er) & (~ec)
    b45 = er & (~ec)
    b135 = (~er) & ec
    # Q is measured on the A lattice, U on the B lattice; smoothing a
    # half-density lattice field with a unit-sum kernel needs the factor 2.
    qd = np.where(a0, d, np.float32(0.0)) - np.where(a90, d, np.float32(0.0))
    ud = np.where(b45, d, np.float32(0.0)) - np.where(b135, d, np.float32(0.0))
    q = _smooth(qd, mq) * np.float32(2.0)
    u = _smooth(ud, mq) * np.float32(2.0)
    # E = S_A - S_B : the 4-neighbour field is ~S_B on A pixels and ~S_A on B pixels
    e = _up2lin(_binom(_block2(np.where(b45 | b135, s4, np.float32(0.0))) * np.float32(0.5), me)
                - _binom(_block2(np.where(a0 | a90, s4, np.float32(0.0))) * np.float32(0.5), me))
    n = np.zeros((h, w), np.float32)
    n[a0] = q[a0]
    n[a90] = -q[a90]
    n[b45] = u[b45]
    n[b135] = -u[b135]
    eh = e * np.float32(0.5)
    mA = a0 | a90
    mB = b45 | b135
    out = np.empty((4, h, w), np.float32)
    out[0] = y + (q - n) * np.float32(0.5) + eh * mB
    out[1] = y + (u - n) * np.float32(0.5) - eh * mA
    out[2] = y + (-q - n) * np.float32(0.5) + eh * mB
    out[3] = y + (-u - n) * np.float32(0.5) - eh * mA
    # second opinion: pair sum taken from the smoothed stencil field instead of
    # from the observed sample (independent error, used for blending)
    sa = s4 + np.where(mB, e, np.float32(0.0))
    sb = sa - e
    alt = np.empty((4, h, w), np.float32)
    alt[0] = (sa + q) * np.float32(0.5)
    alt[1] = (sb + u) * np.float32(0.5)
    alt[2] = (sa - q) * np.float32(0.5)
    alt[3] = (sb - u) * np.float32(0.5)
    # polarisation-free intensity estimate (used to measure image detail)
    dem = (z - n) * np.float32(0.5)
    return out, alt, dem


def reconstruct(raw):
    y = np.ascontiguousarray(raw, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError("expected a 2-D mosaic")
    h, w = y.shape
    ph, pw = (-h) % 4, (-w) % 4
    if ph or pw:
        out = reconstruct(np.pad(y, ((0, ph), (0, pw)), mode='edge'))
        return np.ascontiguousarray(out[:, :h, :w])
    sh = _est_shifts(y)
    if float(np.abs(sh).max()) < 0.35:
        out, alt, dem = _core(y)
    else:
        sh = _best_frame(sh)
        reg = np.empty_like(y)
        for k, (pr, pc) in enumerate(_PHASE):
            reg[pr::2, pc::2] = _cubic_shift(y[pr::2, pc::2], 0.5 * sh[k, 0], 0.5 * sh[k, 1])
        out, alt, dem = _core(reg)
        for k, (pr, pc) in enumerate(_PHASE):
            out[k] = _cubic_shift(out[k], -float(sh[k, 0]), -float(sh[k, 1]))
            out[k][pr::2, pc::2] = y[pr::2, pc::2]
            alt[k] = _cubic_shift(alt[k], -float(sh[k, 0]), -float(sh[k, 1]))
            alt[k][pr::2, pc::2] = y[pr::2, pc::2]
    # blend with two independent alternatives where the image detail is below
    # the noise level: the plain per-lattice interpolation and the estimate
    # that takes the pair sum from the smoothed stencil field
    b = np.empty((4, h, w), np.float32)
    for k, (pr, pc) in enumerate(_PHASE):
        b[k] = _up2lat(y[pr::2, pc::2], pr, pc)
    b = b * np.float32(0.65) + alt * np.float32(0.35)
    hf = _binom((dem - _up2lin(_block2(dem) * np.float32(0.25))) ** 2, 4)
    sig2 = np.float32(max(float(np.percentile(hf, 5)), 1e-6))
    den = hf + np.float32(24.0) * sig2
    wt = np.where(den > 0, hf / np.maximum(den, 1e-12), np.float32(1.0))
    wt = np.clip(wt, np.float32(0.5), np.float32(1.0))
    res = wt * out + (np.float32(1.0) - wt) * b
    for k, (pr, pc) in enumerate(_PHASE):
        res[k][pr::2, pc::2] = y[pr::2, pc::2]
    return np.nan_to_num(res, nan=0.0, posinf=255.0, neginf=0.0)
