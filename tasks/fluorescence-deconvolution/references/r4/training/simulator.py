"""Synthetic 3D fluorescence microscopy simulator built strictly from the public v2 problem specification.

Generates 32x32x32 clean specimens (curved/branching filaments with varying width and brightness,
oriented/clustered puncta, membrane-like curved sheets, textured cell bodies, smooth background,
touching/crossing boundaries), 9x9x9 PSFs across the four specified families (Gaussian, tilted
Gaussian, aberrated widefield diffraction via Born-Wolf/Gibson-Lanni pupil quadrature, and
confocal), exact zero-boundary linear convolution, and Poisson + Gaussian noise clipped at zero.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import j0


# Precomputed Gauss-Legendre quadrature nodes on [0, 1] for fast Born-Wolf PSF evaluation
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)
_RHO = 0.5 * (_GL_NODES + 1.0)
_W_RHO = 0.5 * _GL_WEIGHTS * _RHO
_RHO2 = _RHO ** 2
_Z40 = 6.0 * (_RHO ** 4) - 6.0 * _RHO2 + 1.0  # Zernike primary spherical aberration

_PSF_GRID = np.mgrid[-4:5, -4:5, -4:5].astype(np.float64)
_PSF_COORDS = np.stack(_PSF_GRID, axis=-1).reshape(-1, 3)  # (729, 3)
_PSF_RR = np.sqrt(_PSF_GRID[1] ** 2 + _PSF_GRID[2] ** 2)
_PSF_R_UNIQUE, _PSF_R_INV = np.unique(_PSF_RR, return_inverse=True)
_PSF_R_IDX = _PSF_R_INV.reshape(9, 9, 9)
_PSF_Z_VALS = np.arange(-4, 5, dtype=np.float64)

_VOL_Z, _VOL_Y, _VOL_X = np.mgrid[0:32, 0:32, 0:32].astype(np.float32)


def same_conv_zero(x: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Exact 3D same-size linear convolution with zero extension outside x."""
    shape, kernel = x.shape, psf.shape
    full = tuple(s + k - 1 for s, k in zip(shape, kernel))
    offset = tuple((k - 1) // 2 for k in kernel)
    same = tuple(slice(o, o + s) for o, s in zip(offset, shape))
    H = np.fft.rfftn(psf.astype(np.float64), full)
    X = np.fft.rfftn(x.astype(np.float64), full)
    return np.fft.irfftn(X * H, full)[same]


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _born_wolf_psf(kr: float, kz: float, sph: float, z_shift: float = 0.0, power: float = 1.0) -> np.ndarray:
    J = j0(kr * _PSF_R_UNIQUE[:, None] * _RHO[None, :])
    phase = kz * (_PSF_Z_VALS[:, None] + z_shift) * _RHO2[None, :] + sph * _Z40[None, :]
    ew = np.exp(1j * phase) * _W_RHO[None, :]
    I_zr = np.abs(ew @ J.T) ** 2
    psf = np.empty((9, 9, 9), dtype=np.float64)
    for iz in range(9):
        psf[iz] = I_zr[iz, _PSF_R_IDX[iz]]
    if power != 1.0:
        psf = np.maximum(psf, 0.0) ** power
    s = psf.sum()
    if s <= 0 or not np.isfinite(s):
        psf = np.zeros((9, 9, 9), dtype=np.float64)
        psf[4, 4, 4] = 1.0
    else:
        psf /= s
    return psf.astype(np.float32)


def sample_psf(rng: np.random.Generator, kind: int | None = None) -> tuple[np.ndarray, int]:
    """Sample a 9x9x9 PSF from one of the four microscopy PSF families.
    kind: 0=Gaussian, 1=Tilted Gaussian, 2=Widefield diffraction+aberration, 3=Confocal.
    """
    if kind is None:
        kind = int(rng.integers(0, 4))

    if kind == 0:
        # Axis-aligned anisotropic 3D Gaussian
        s_lat = float(rng.uniform(0.65, 2.0))
        aniso_xy = float(rng.uniform(0.75, 1.35))
        sy = s_lat * np.sqrt(aniso_xy)
        sx = s_lat / np.sqrt(aniso_xy)
        # Axial elongation varies broadly (occasionally close to or slightly below lateral)
        sz = float(np.clip(s_lat * rng.uniform(0.75, 2.3), 0.75, 3.2))
        q = ((_PSF_GRID[0] / sz) ** 2 + (_PSF_GRID[1] / sy) ** 2 + (_PSF_GRID[2] / sx) ** 2)
        psf = np.exp(-0.5 * q)
        psf /= psf.sum()
        return psf.astype(np.float32), kind

    if kind == 1:
        # Tilted 3D Gaussian
        s_lat = float(rng.uniform(0.75, 2.1))
        aniso_xy = float(rng.uniform(0.82, 1.22))
        sy = s_lat * np.sqrt(aniso_xy)
        sx = s_lat / np.sqrt(aniso_xy)
        sz = float(np.clip(s_lat * rng.uniform(1.1, 2.5), 1.1, 3.5))
        # Tilt polar angle theta from z-axis + random azimuth + in-plane rotation
        theta = float(rng.uniform(0.15, 0.85))  # ~8.5 to 49 deg
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        psi = float(rng.uniform(0.0, 2.0 * np.pi))
        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)
        cs, ss = np.cos(psi), np.sin(psi)
        Rz1 = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        Ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
        Rz2 = np.array([[1.0, 0.0, 0.0], [0.0, cs, -ss], [0.0, ss, cs]])
        R = Rz1 @ Ry @ Rz2
        inv_D = np.diag([1.0 / (sz ** 2), 1.0 / (sy ** 2), 1.0 / (sx ** 2)])
        P = R @ inv_D @ R.T
        q = np.einsum('ni,ij,nj->n', _PSF_COORDS, P, _PSF_COORDS).reshape(9, 9, 9)
        psf = np.exp(-0.5 * q)
        psf /= psf.sum()
        return psf.astype(np.float32), kind

    if kind == 2:
        # Widefield diffraction with spherical aberration (and occasional mild non-axisymmetric aberration)
        kr = float(rng.uniform(1.15, 3.0))
        kz = float(rng.uniform(0.75, 2.5))
        # Spherical aberration sign & strength
        sph = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 2.2))
        z_shift = float(rng.uniform(-0.25, 0.25))
        psf = _born_wolf_psf(kr=kr, kz=kz, sph=sph, z_shift=z_shift, power=1.0)
        return psf, kind

    # kind == 3: Confocal diffraction (squared / pinhole-modulated aberrated diffraction PSF)
    kr = float(rng.uniform(1.05, 3.1))
    kz = float(rng.uniform(0.95, 3.5))
    sph = float(rng.uniform(-1.3, 1.3))
    z_shift = float(rng.uniform(-0.2, 0.2))
    power = float(rng.uniform(1.75, 2.15))
    psf = _born_wolf_psf(kr=kr, kz=kz, sph=sph, z_shift=z_shift, power=power)
    return psf, kind


def _paint_polyline(vol: np.ndarray, pts: np.ndarray, radii: np.ndarray, amps: np.ndarray, sharp: float = 2.0) -> None:
    """Paint a 3D curve with smoothly varying radius and amplitude onto vol using bounding boxes."""
    # Accumulate via max or soft-add per curve so overlapping samples along the curve don't double-count!
    curve = np.zeros_like(vol)
    for i in range(len(pts)):
        cz, cy, cx = pts[i]
        r = float(radii[i])
        a = float(amps[i])
        rad_win = int(np.ceil(3.0 * r)) + 1
        z0 = max(0, int(np.floor(cz)) - rad_win)
        z1 = min(32, int(np.ceil(cz)) + rad_win + 1)
        y0 = max(0, int(np.floor(cy)) - rad_win)
        y1 = min(32, int(np.ceil(cy)) + rad_win + 1)
        x0 = max(0, int(np.floor(cx)) - rad_win)
        x1 = min(32, int(np.ceil(cx)) + rad_win + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        dz = _VOL_Z[z0:z1, y0:y1, x0:x1] - cz
        dy = _VOL_Y[z0:z1, y0:y1, x0:x1] - cy
        dx = _VOL_X[z0:z1, y0:y1, x0:x1] - cx
        d2 = (dz * dz + dy * dy + dx * dx) / (r * r + 1e-6)
        if sharp == 2.0:
            val = a * np.exp(-0.5 * d2)
        else:
            val = a * np.exp(-0.5 * (d2 ** (0.5 * sharp)))
        np.maximum(curve[z0:z1, y0:y1, x0:x1], val, out=curve[z0:z1, y0:y1, x0:x1])
    vol += curve


def _add_filament_tree(vol: np.ndarray, rng: np.random.Generator, scale_amp: float = 1.0) -> None:
    """Generate a curved, optionally branching 3D filament with varying width and brightness."""
    # Start point may be near or slightly outside boundary
    p = rng.uniform(-3.0, 34.0, size=3)
    # Direction biased slightly toward volume center if started outside
    to_center = np.array([15.5, 15.5, 15.5]) - p
    if np.linalg.norm(to_center) > 1e-3:
        to_center /= np.linalg.norm(to_center)
    v = rng.normal(size=3)
    v /= max(np.linalg.norm(v), 1e-6)
    if (p < 0).any() or (p > 31).any():
        v = 0.6 * to_center + 0.4 * v
        v /= max(np.linalg.norm(v), 1e-6)

    n_steps = int(rng.integers(18, 65))
    step_len = 0.75
    curv = float(rng.uniform(0.08, 0.35))
    # Base radius: mix of very thin crisp fibers (0.45-0.9) and thicker tubes (1.0-2.4)
    if rng.random() < 0.55:
        r_base = float(rng.uniform(0.45, 0.95))
    else:
        r_base = float(rng.uniform(0.95, 2.3))
    a_base = float(rng.uniform(0.18, 0.85)) * scale_amp
    sharp = 2.0 if rng.random() < 0.7 else float(rng.uniform(2.2, 3.0))

    def trace_branch(p0, v0, steps, r0, a0):
        pts = np.empty((steps, 3), dtype=np.float32)
        cur_p = p0.copy()
        cur_v = v0.copy()
        drift = rng.normal(scale=curv * 0.4, size=3)
        for i in range(steps):
            pts[i] = cur_p
            drift = 0.82 * drift + rng.normal(scale=curv * 0.55, size=3)
            cur_v = cur_v + drift
            cur_v /= max(np.linalg.norm(cur_v), 1e-6)
            cur_p = cur_p + step_len * cur_v
        t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        # Smooth width and brightness variation along length
        w_freq = float(rng.uniform(0.5, 2.5))
        w_phase = float(rng.uniform(0, 2 * np.pi))
        w_mod = 1.0 + float(rng.uniform(0.15, 0.50)) * np.sin(2 * np.pi * w_freq * t + w_phase)
        r_taper = np.linspace(float(rng.uniform(0.7, 1.2)), float(rng.uniform(0.5, 1.1)), steps)
        radii = np.clip(r0 * w_mod * r_taper, 0.40, 2.8).astype(np.float32)

        a_freq = float(rng.uniform(0.5, 3.0))
        a_phase = float(rng.uniform(0, 2 * np.pi))
        a_mod = 1.0 + float(rng.uniform(0.2, 0.55)) * np.sin(2 * np.pi * a_freq * t + a_phase)
        # Smooth end taper or bright nodes
        amps = np.clip(a0 * a_mod, 0.05, 1.2).astype(np.float32)
        if rng.random() < 0.35:
            # Add 1-3 localized bright spots along the filament
            for _ in range(int(rng.integers(1, 4))):
                c = float(rng.uniform(0.1, 0.9))
                amps += float(rng.uniform(0.15, 0.45)) * a0 * np.exp(-0.5 * ((t - c) / 0.07) ** 2)
        _paint_polyline(vol, pts, radii, amps, sharp=sharp)
        return pts, radii, amps

    pts, radii, amps = trace_branch(p, v, n_steps, r_base, a_base)

    # Branching
    n_branches = int(rng.integers(0, 4)) if rng.random() < 0.7 else 0
    for _ in range(n_branches):
        idx = int(rng.integers(max(2, n_steps // 6), max(3, 5 * n_steps // 6)))
        p_b = pts[idx].astype(np.float64)
        tan = pts[min(idx + 1, n_steps - 1)] - pts[max(idx - 1, 0)]
        tan = tan.astype(np.float64)
        tan /= max(np.linalg.norm(tan), 1e-6)
        perp = rng.normal(size=3)
        perp -= np.dot(perp, tan) * tan
        perp /= max(np.linalg.norm(perp), 1e-6)
        ang = float(rng.uniform(0.45, 1.35))
        v_b = np.cos(ang) * tan + np.sin(ang) * perp
        b_steps = int(rng.integers(10, max(12, int(n_steps * 0.7))))
        r_b = float(radii[idx] * rng.uniform(0.55, 0.95))
        a_b = float(amps[idx] * rng.uniform(0.6, 1.05))
        trace_branch(p_b, v_b, b_steps, r_b, a_b)


def _add_puncta(vol: np.ndarray, rng: np.random.Generator, n_puncta: int) -> None:
    """Add oriented 3D ellipsoidal puncta (scattered and optionally clustered)."""
    # Decide cluster centers if clustering
    centers = []
    if n_puncta >= 6 and rng.random() < 0.55:
        n_cl = int(rng.integers(1, 4))
        cl_centers = rng.uniform(2.0, 29.0, size=(n_cl, 3))
        for i in range(n_puncta):
            if rng.random() < 0.65:
                c = cl_centers[i % n_cl] + rng.normal(scale=rng.uniform(1.8, 4.5), size=3)
            else:
                c = rng.uniform(-1.5, 32.5, size=3)
            centers.append(c)
    else:
        for _ in range(n_puncta):
            centers.append(rng.uniform(-1.5, 32.5, size=3))

    for c in centers:
        cz, cy, cx = float(c[0]), float(c[1]), float(c[2])
        # Size and elongation (beads + rice-grain ellipsoids)
        base_s = float(np.exp(rng.uniform(np.log(0.45), np.log(1.8))))
        elong = float(rng.uniform(1.0, 3.2)) if rng.random() < 0.65 else float(rng.uniform(1.0, 1.4))
        s1 = base_s * elong
        s2 = base_s * float(rng.uniform(0.75, 1.25))
        s3 = base_s
        R = _random_rotation_matrix(rng)
        P = (R @ np.diag([1.0 / (s1 ** 2), 1.0 / (s2 ** 2), 1.0 / (s3 ** 2)]) @ R.T).astype(np.float32)
        amp = float(rng.uniform(0.18, 0.95))
        max_r = int(np.ceil(3.0 * max(s1, s2, s3))) + 1
        z0 = max(0, int(np.floor(cz)) - max_r); z1 = min(32, int(np.ceil(cz)) + max_r + 1)
        y0 = max(0, int(np.floor(cy)) - max_r); y1 = min(32, int(np.ceil(cy)) + max_r + 1)
        x0 = max(0, int(np.floor(cx)) - max_r); x1 = min(32, int(np.ceil(cx)) + max_r + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        dz = _VOL_Z[z0:z1, y0:y1, x0:x1] - cz
        dy = _VOL_Y[z0:z1, y0:y1, x0:x1] - cy
        dx = _VOL_X[z0:z1, y0:y1, x0:x1] - cx
        q = (P[0, 0] * dz * dz + P[1, 1] * dy * dy + P[2, 2] * dx * dx
             + 2.0 * (P[0, 1] * dz * dy + P[0, 2] * dz * dx + P[1, 2] * dy * dx))
        vol[z0:z1, y0:y1, x0:x1] += amp * np.exp(-0.5 * q)


def _add_membrane_sheet(vol: np.ndarray, rng: np.random.Generator) -> None:
    """Add a curved membrane-like sheet (folded height-field sheet or partial curved shell)."""
    amp = float(rng.uniform(0.18, 0.65))
    thickness = float(rng.uniform(0.65, 1.55))

    if rng.random() < 0.72:
        # Rotated height-field surface w = g(u, v) with Euclidean normal correction
        R = _random_rotation_matrix(rng).astype(np.float32)
        c = rng.uniform(6.0, 25.0, size=3).astype(np.float32)
        dz = _VOL_Z - c[0]; dy = _VOL_Y - c[1]; dx = _VOL_X - c[2]
        u = R[0, 0] * dz + R[0, 1] * dy + R[0, 2] * dx
        v = R[1, 0] * dz + R[1, 1] * dy + R[1, 2] * dx
        w = R[2, 0] * dz + R[2, 1] * dy + R[2, 2] * dx

        # Smooth folded surface g(u, v): low-freq sinusoids + Gaussian bump/fold
        g = np.zeros_like(u)
        gu = np.zeros_like(u)
        gv = np.zeros_like(u)
        for _ in range(int(rng.integers(2, 5))):
            ku = float(rng.uniform(-0.18, 0.18))
            kv = float(rng.uniform(-0.18, 0.18))
            ph = float(rng.uniform(0, 2 * np.pi))
            a = float(rng.uniform(1.0, 5.5))
            arg = ku * u + kv * v + ph
            g += a * np.sin(arg)
            ca = a * np.cos(arg)
            gu += ca * ku
            gv += ca * kv
        if rng.random() < 0.5:
            # Localized dome/fold
            u0 = float(rng.uniform(-10, 10)); v0 = float(rng.uniform(-10, 10))
            sig = float(rng.uniform(5.0, 12.0))
            a = float(rng.uniform(-7.0, 7.0))
            e = a * np.exp(-0.5 * ((u - u0) ** 2 + (v - v0) ** 2) / (sig ** 2))
            g += e
            gu += e * (-(u - u0) / (sig ** 2))
            gv += e * (-(v - v0) / (sig ** 2))

        dist = np.abs(w - g) / np.sqrt(1.0 + gu * gu + gv * gv)
        sheet = np.exp(-0.5 * (dist / thickness) ** 2)

        # Optional smooth lateral extent mask (either spans whole volume or finite patch)
        if rng.random() < 0.45:
            u0 = float(rng.uniform(-6, 6)); v0 = float(rng.uniform(-6, 6))
            ru = float(rng.uniform(8.0, 20.0)); rv = float(rng.uniform(8.0, 20.0))
            mask = np.exp(-0.5 * np.maximum(np.sqrt(((u - u0) / ru) ** 2 + ((v - v0) / rv) ** 2) - 0.7, 0.0) ** 2 / 0.15)
            sheet *= mask

        # Smooth brightness variation along sheet
        mod = 1.0 + 0.3 * np.sin(float(rng.uniform(0.05, 0.2)) * u + float(rng.uniform(0, 6.28)))
        vol += (amp * sheet * np.clip(mod, 0.4, 1.5)).astype(np.float32)
    else:
        # Curved membrane shell (hollow deformed ellipsoid touching/crossing boundaries)
        c = rng.uniform(0.0, 31.0, size=3).astype(np.float32)
        r = rng.uniform(5.0, 14.0, size=3).astype(np.float32)
        R = _random_rotation_matrix(rng).astype(np.float32)
        dz = _VOL_Z - c[0]; dy = _VOL_Y - c[1]; dx = _VOL_X - c[2]
        u = (R[0, 0] * dz + R[0, 1] * dy + R[0, 2] * dx) / r[0]
        v = (R[1, 0] * dz + R[1, 1] * dy + R[1, 2] * dx) / r[1]
        w = (R[2, 0] * dz + R[2, 1] * dy + R[2, 2] * dx) / r[2]
        rad = np.sqrt(u * u + v * v + w * w + 1e-6)
        r_mean = float(np.mean(r))
        dist = np.abs(rad - 1.0) * r_mean
        sheet = np.exp(-0.5 * (dist / thickness) ** 2)
        # Optional open cap (half-shell / cup)
        if rng.random() < 0.5:
            cut = float(rng.uniform(-0.3, 0.4))
            sheet *= 1.0 / (1.0 + np.exp(-6.0 * (w - cut)))
        vol += (amp * sheet).astype(np.float32)


def _add_cell_body(vol: np.ndarray, rng: np.random.Generator) -> None:
    """Add a textured cell body (deformed ellipsoid with smooth boundary and internal texture/cavities)."""
    # Center can be near or outside edges so body touches/crosses boundaries
    c = rng.uniform(-4.0, 35.0, size=3).astype(np.float32)
    r = rng.uniform(4.5, 13.5, size=3).astype(np.float32)
    R = _random_rotation_matrix(rng).astype(np.float32)
    dz = _VOL_Z - c[0]; dy = _VOL_Y - c[1]; dx = _VOL_X - c[2]
    u = (R[0, 0] * dz + R[0, 1] * dy + R[0, 2] * dx) / r[0]
    v = (R[1, 0] * dz + R[1, 1] * dy + R[1, 2] * dx) / r[1]
    w = (R[2, 0] * dz + R[2, 1] * dy + R[2, 2] * dx) / r[2]
    rad = np.sqrt(u * u + v * v + w * w + 1e-6)
    # Soft boundary transition (crisp to soft edges)
    edge_soft = float(rng.uniform(0.06, 0.28))
    body = 1.0 / (1.0 + np.exp(np.clip((rad - 1.0) / edge_soft, -30.0, 30.0)))

    # Internal smooth 3D texture
    tex_sigma = float(rng.uniform(1.5, 4.0))
    raw_tex = gaussian_filter(rng.normal(size=(32, 32, 32)).astype(np.float32), sigma=tex_sigma)
    raw_tex /= max(float(raw_tex.std()), 1e-6)
    tex_strength = float(rng.uniform(0.12, 0.48))
    tex = np.clip(1.0 + tex_strength * raw_tex, 0.12, 2.0)

    # Optional internal dark cavity / nucleus
    if rng.random() < 0.45:
        nc = c + rng.normal(scale=0.25 * r)
        nr = float(rng.uniform(2.0, 5.5))
        nd2 = ((_VOL_Z - nc[0]) ** 2 + (_VOL_Y - nc[1]) ** 2 + (_VOL_X - nc[2]) ** 2) / (nr ** 2)
        depth = float(rng.uniform(0.45, 0.90))
        tex *= (1.0 - depth * np.exp(-0.5 * nd2))

    amp = float(rng.uniform(0.06, 0.36))
    vol += (amp * body * tex).astype(np.float32)


def _add_smooth_background(vol: np.ndarray, rng: np.random.Generator) -> None:
    """Add a smooth positive undulating background field."""
    sig = float(rng.uniform(7.0, 16.0))
    field = gaussian_filter(rng.normal(size=(32, 32, 32)).astype(np.float32), sigma=sig)
    field = (field - field.min()) / max(float(field.max() - field.min()), 1e-6)
    # Optional linear gradient
    g = rng.uniform(-0.5, 0.5, size=3).astype(np.float32)
    ramp = (g[0] * (_VOL_Z / 31.0 - 0.5) + g[1] * (_VOL_Y / 31.0 - 0.5) + g[2] * (_VOL_X / 31.0 - 0.5))
    bg = np.maximum(0.35 + 0.65 * field + ramp, 0.05)
    # Target mean background in [0.004, 0.045]
    mean_bg = float(np.exp(rng.uniform(np.log(0.005), np.log(0.045))))
    bg = bg * (mean_bg / max(float(bg.mean()), 1e-6))
    vol += bg.astype(np.float32)


def sample_specimen(rng: np.random.Generator) -> np.ndarray:
    """Sample a 32x32x32 synthetic fluorescence specimen with diverse combinations of structures."""
    vol = np.zeros((32, 32, 32), dtype=np.float32)

    # Choose random sparse / moderate / dense archetype weights
    regime = rng.random()
    has_any = False

    # 1. Filaments
    p_fil = 0.78 if regime > 0.25 else 0.65
    if rng.random() < p_fil:
        n_fil = int(rng.integers(1, 3)) if regime < 0.30 else int(rng.integers(1, 6))
        for _ in range(n_fil):
            _add_filament_tree(vol, rng)
        has_any = True

    # 2. Puncta
    if rng.random() < 0.85:
        if regime < 0.30:
            n_p = int(rng.integers(2, 12))
        elif rng.random() < 0.3:
            n_p = int(rng.integers(15, 38))
        else:
            n_p = int(rng.integers(3, 18))
        _add_puncta(vol, rng, n_p)
        has_any = True

    # 3. Membrane curved sheets
    if regime > 0.20 and rng.random() < 0.34:
        n_s = 1 if rng.random() < 0.85 else 2
        for _ in range(n_s):
            _add_membrane_sheet(vol, rng)
        has_any = True

    # 4. Textured cell bodies
    if regime > 0.20 and rng.random() < 0.38:
        n_c = int(rng.integers(1, 3))
        for _ in range(n_c):
            _add_cell_body(vol, rng)
        has_any = True

    if not has_any:
        _add_filament_tree(vol, rng)
        _add_puncta(vol, rng, int(rng.integers(4, 15)))

    # 5. Smooth background (~45% probability)
    if rng.random() < 0.45:
        _add_smooth_background(vol, rng)

    vol = np.maximum(vol, 0.0)
    vmax = float(vol.max())
    if vmax > 1e-6:
        # Target peak in [0.42, 0.98], softly compressing extreme overlapping peaks
        target_peak = float(rng.uniform(0.45, 0.98))
        if vmax > target_peak:
            # Smooth saturation at high overlap or linear scale
            if rng.random() < 0.5:
                vol = vol * (target_peak / vmax)
            else:
                vol = target_peak * np.tanh(vol / (0.65 * vmax)) / np.tanh(1.0 / 0.65)
        else:
            vol = vol * (target_peak / vmax)

    return vol.astype(np.float32)


def simulate_case(
    rng: np.random.Generator,
    psf_kind: int | None = None,
    G: float | None = None,
    sigma_read: float | None = None,
) -> dict:
    """Generate one (observed, psf, truth, metadata) synthetic training/validation sample."""
    truth = sample_specimen(rng)
    psf, kind = sample_psf(rng, kind=psf_kind)
    blur = np.maximum(same_conv_zero(truth, psf), 0.0)

    if G is None:
        # Broad log-uniform photon budget spanning low (~6) to high (~300), with tail
        if rng.random() < 0.90:
            G = float(np.exp(rng.uniform(np.log(7.5), np.log(260.0))))
        else:
            G = float(np.exp(rng.uniform(np.log(4.5), np.log(500.0))))

    if sigma_read is None:
        if rng.random() < 0.80:
            # Camera read noise in electrons (0.35 to 4.0 e-, with tail to 5.5) divided by G
            if rng.random() < 0.88:
                sigma_e = float(np.exp(rng.uniform(np.log(0.45), np.log(3.8))))
            else:
                sigma_e = float(np.exp(rng.uniform(np.log(0.20), np.log(5.5))))
            sigma_read = sigma_e / G
        else:
            # Decoupled read noise floor
            sigma_read = float(np.exp(rng.uniform(np.log(0.002), np.log(0.085))))
        sigma_read = float(np.clip(sigma_read, 0.001, 0.12))

    # Poisson shot noise + Gaussian read noise + clip at zero
    lam = np.maximum(G * blur, 0.0)
    pois = rng.poisson(lam).astype(np.float64) / G
    gauss = rng.normal(0.0, sigma_read, size=blur.shape)
    obs = np.clip(pois + gauss, 0.0, None).astype(np.float32)

    return {
        'observed': obs,
        'psf': psf,
        'truth': truth,
        'psf_kind': kind,
        'G': G,
        'sigma_read': sigma_read,
    }
