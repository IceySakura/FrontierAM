import numpy as np
from scipy.spatial import cKDTree
D = 32
_g = np.stack(np.meshgrid(np.arange(D), np.arange(D), np.arange(D), indexing='ij'), -1).reshape(-1, 3).astype(np.float64)

def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])

def smooth1d(rng, n, ncomp=3, scale=1.0):
    """smooth random function over n samples in ~[-1,1]"""
    s = np.linspace(0, 1, n)
    f = np.zeros(n)
    for k in range(1, ncomp+1):
        f += rng.normal() / k * np.sin(np.pi * k * s * rng.uniform(0.5, 2.0) + rng.uniform(0, 2*np.pi))
    return f * scale

# ---------------- PSFs ----------------
def psf_gauss(rng, tilt=False):
    sxy = rng.uniform(0.6, 2.7)
    sx = sxy * rng.uniform(0.85, 1.15); sy = sxy * rng.uniform(0.85, 1.15)
    sz = sxy * rng.uniform(0.7, 2.0)
    sz = min(sz, 4.0)
    C = np.diag([sz**2, sy**2, sx**2])
    if tilt:
        # rotate around a random axis by moderate angle
        ang = rng.uniform(0.1, 0.6)
        ax = rng.normal(size=3); ax[0] *= 0.3; ax /= np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + np.sin(ang)*K + (1-np.cos(ang))*K@K
        C = R @ C @ R.T
    Ci = np.linalg.inv(C)
    r = np.arange(-4, 5)
    zz, yy, xx = np.meshgrid(r, r, r, indexing='ij')
    v = np.stack([zz, yy, xx], -1).astype(float)
    q = np.einsum('...i,ij,...j->...', v, Ci, v)
    p = np.exp(-0.5*q)
    return p / p.sum()

def _wf_field(rng, N, dx, dz, lam, NA, n, ab, zoff):
    """returns intensity (9, 9, 9) of scalar widefield psf with aberration coefficients ab"""
    k = np.fft.fftfreq(N, d=dx)  # cycles/um
    KY, KX = np.meshgrid(k, k, indexing='ij')
    kr2 = KX**2 + KY**2
    kc = NA / lam
    pupil = (kr2 <= kc**2).astype(float)
    rho = np.sqrt(kr2) / kc
    th = np.arctan2(KY, KX)
    kz = np.sqrt(np.maximum((n/lam)**2 - kr2, 0))
    phase = (ab[0]*np.sqrt(5)*(6*rho**4 - 6*rho**2 + 1) + ab[1]*np.sqrt(6)*rho**2*np.cos(2*th) + ab[2]*np.sqrt(6)*rho**2*np.sin(2*th)
             + ab[3]*np.sqrt(8)*(3*rho**3-2*rho)*np.cos(th) + ab[4]*np.sqrt(8)*(3*rho**3-2*rho)*np.sin(th))
    out = np.zeros((9, 9, 9))
    for i, zi in enumerate(range(-4, 5)):
        z = zi*dz + zoff
        E = np.fft.ifft2(pupil * np.exp(1j*(phase + 2*np.pi*z*kz)))
        I = np.abs(E)**2
        I = np.fft.fftshift(I)
        c = N//2
        out[i] = I[c-4:c+5, c-4:c+5]
    return out

def psf_widefield(rng, confocal=False):
    lam = rng.uniform(0.45, 0.65)
    NA = rng.uniform(0.7, 1.4)
    n = max(1.33, NA + rng.uniform(0.05, 0.25)) if NA < 1.3 else 1.515
    n = max(n, NA + 0.02)
    # lateral pixel: aim for airy core sigma ~ 0.5-2 px
    sig_um = 0.21 * lam / NA
    dx = sig_um / rng.uniform(0.5, 1.6) if not confocal else sig_um / rng.uniform(0.3, 1.1)
    dz = dx * rng.uniform(1.5, 4.0) if not confocal else dx * rng.uniform(1.5, 3.5)
    ab = rng.normal(size=5) * np.array([0.8, 0.5, 0.5, 0.5, 0.5]) * rng.uniform(0, 0.9)
    zoff = rng.normal() * dz * 0.3
    N = 64
    I = _wf_field(rng, N, dx, dz, lam, NA, n, ab, zoff)
    if confocal:
        lam2 = lam * rng.uniform(0.8, 0.95)
        I2 = _wf_field(rng, N, dx, dz, lam2, NA, n, ab, zoff)
        I = I * I2
    I = np.maximum(I, 0)
    return I / I.sum()

def rand_psf(rng, kind=None):
    if kind is None: kind = rng.integers(4)
    if kind == 0: p = psf_gauss(rng, False)
    elif kind == 1: p = psf_gauss(rng, True)
    elif kind == 2: p = psf_widefield(rng, False)
    else: p = psf_widefield(rng, True)
    # random flips
    if rng.random() < 0.5: p = p[:, ::-1]
    if rng.random() < 0.5: p = p[:, :, ::-1]
    if rng.random() < 0.5: p = p.transpose(0, 2, 1)
    p = np.ascontiguousarray(p, dtype=np.float64)
    return p / p.sum(), kind

# ---------------- specimen ----------------
def render_path(rng, pts, sig, amp, vol):
    tree = cKDTree(pts)
    dmax = 4.0 * sig.max() + 1
    d, idx = tree.query(_g, k=1, distance_upper_bound=dmax)
    m = np.isfinite(d)
    val = np.zeros(len(_g))
    val[m] = amp[idx[m]] * np.exp(-0.5 * d[m]**2 / sig[idx[m]]**2)
    vol += val.reshape(D, D, D)

def make_path(rng, start, direc, length, curv, step=0.5):
    n = int(length / step)
    pts = np.empty((n, 3)); p = start.copy(); d = direc / np.linalg.norm(direc)
    w = rng.normal(size=3)
    for i in range(n):
        pts[i] = p
        w = 0.85 * w + 0.15 * rng.normal(size=3) * 3
        d = d + curv * step * (w - np.dot(w, d) * d)
        d /= np.linalg.norm(d)
        p = p + step * d
    return pts

def add_filament(rng, vol, depth=None):
    if depth is None:
        start = rng.uniform(-6, D+6, size=3)
        length = rng.uniform(20, 90)
    else:
        start = depth  # passed point
        length = rng.uniform(8, 40)
    direc = rng.normal(size=3)
    curv = rng.uniform(0.0, 0.25)
    pts = make_path(rng, np.asarray(start, float), direc, length, curv)
    n = len(pts)
    s0 = rng.uniform(0.5, 2.0) if depth is None else rng.uniform(0.45, 1.3)
    sig = s0 * np.exp(smooth1d(rng, n, 3, rng.uniform(0, 0.35)))
    sig = np.clip(sig, 0.4, 3.0)
    a0 = rng.uniform(0.15, 1.0)
    amp = a0 * np.exp(smooth1d(rng, n, 3, rng.uniform(0, 0.5)))
    render_path(rng, pts, sig, amp, vol)
    if depth is None and rng.random() < 0.45:
        for _ in range(rng.integers(1, 4)):
            j = rng.integers(n)
            add_filament(rng, vol, depth=pts[j])

def add_punctum(rng, vol, center=None, big=False):
    c = rng.uniform(-2, D+2, size=3) if center is None else center
    if big:
        s = rng.uniform(1.5, 4.5) * np.exp(rng.uniform(-0.3, 0.3, size=3))
        a = rng.uniform(0.1, 0.7)
    else:
        s = rng.uniform(0.4, 1.6) * np.exp(rng.uniform(-0.5, 0.5, size=3))
        a = rng.uniform(0.2, 1.0)
    R = rand_rot(rng)
    v = (_g - c) @ R
    q = (v**2 / s**2).sum(1)
    m = q < 30
    val = np.zeros(len(_g)); val[m] = a * np.exp(-0.5*q[m])
    vol += val.reshape(D, D, D)

def add_sheet(rng, vol):
    a = rng.uniform(0.1, 0.7); sg = rng.uniform(0.5, 1.6)
    if rng.random() < 0.6:
        R = rng.uniform(8, 45)
        nrm = rng.normal(size=3); nrm /= np.linalg.norm(nrm)
        p0 = rng.uniform(4, D-4, size=3)
        c = p0 - R * nrm
        d = np.abs(np.linalg.norm(_g - c, axis=1) - R)
    else:
        nrm = rng.normal(size=3); nrm /= np.linalg.norm(nrm)
        u = np.cross(nrm, rng.normal(size=3)); u /= np.linalg.norm(u)
        w = np.cross(nrm, u)
        p0 = rng.uniform(4, D-4, size=3)
        rel = _g - p0
        h = rng.uniform(0, 4) * np.sin(rel @ u * rng.uniform(0.05, 0.3) + rng.uniform(0, 6.3)) + rng.uniform(0, 3) * np.sin(rel @ w * rng.uniform(0.05, 0.3) + rng.uniform(0, 6.3))
        d = np.abs(rel @ nrm - h) / 1.2
    val = a * np.exp(-0.5 * d**2 / sg**2)
    # partial patch mask
    if rng.random() < 0.5:
        c2 = rng.uniform(0, D, size=3); r2 = rng.uniform(8, 25)
        val *= 1 / (1 + np.exp((np.linalg.norm(_g - c2, axis=1) - r2) / 1.5))
    # brightness modulation
    val *= np.exp(0.3 * rng.normal() * np.sin(_g @ rng.normal(size=3) * 0.15 + rng.uniform(0, 6.3)))
    vol += val.reshape(D, D, D)

def texture(rng):
    # band-limited random field via few random cosines
    f = np.zeros(len(_g))
    for _ in range(6):
        kv = rng.normal(size=3) * rng.uniform(0.2, 1.0)
        f += np.cos(_g @ kv + rng.uniform(0, 6.3))
    f /= np.sqrt(3)
    if rng.random() < 0.4:
        # contour-like rings
        f = np.sin(f * rng.uniform(2, 6))
    return f

def add_cell(rng, vol):
    c = rng.uniform(-6, D+6, size=3)
    rad = rng.uniform(5, 18) * np.exp(rng.uniform(-0.3, 0.3, size=3))
    R = rand_rot(rng)
    v = (_g - c) @ R
    r = np.sqrt(((v / rad)**2).sum(1))
    w = rng.uniform(0.03, 0.15)
    inside = 1 / (1 + np.exp((r - 1) / w))
    a = rng.uniform(0.08, 0.6)
    tex = 1 + rng.uniform(0.0, 0.35) * texture(rng)
    val = a * inside * np.maximum(tex, 0)
    if rng.random() < 0.3:  # nucleus darker / brighter
        rn = r / rng.uniform(0.3, 0.6)
        val *= 1 + rng.uniform(-0.6, 0.6) / (1 + np.exp((rn - 1) / 0.1))
    if rng.random() < 0.3:  # bright rim
        val += a * rng.uniform(0.3, 1.0) * np.exp(-0.5 * ((r - 1) * rad.mean() / rng.uniform(0.6, 1.5))**2)
    vol += val.reshape(D, D, D)

def add_background(rng, vol):
    lvl = 10**rng.uniform(-2.3, -1.0)
    f = np.ones(len(_g))
    for _ in range(3):
        kv = rng.normal(size=3) * rng.uniform(0.02, 0.15)
        f += rng.uniform(0, 0.5) * np.cos(_g @ kv + rng.uniform(0, 6.3))
    vol += (lvl * np.maximum(f, 0.1)).reshape(D, D, D)

def make_clean(rng):
    vol = np.zeros((D, D, D))
    while True:
        nf = rng.integers(0, 7) if rng.random() < 0.8 else 0
        npu = rng.integers(0, 25) if rng.random() < 0.75 else 0
        ncl = rng.integers(0, 3) if rng.random() < 0.3 else 0
        nbig = rng.integers(0, 6) if rng.random() < 0.5 else 0
        nsh = rng.integers(1, 3) if rng.random() < 0.25 else 0
        nce = rng.integers(1, 3) if rng.random() < 0.3 else 0
        if nf + npu + ncl + nbig + nsh + nce > 0: break
    for _ in range(nf): add_filament(rng, vol)
    for _ in range(npu): add_punctum(rng, vol)
    for _ in range(ncl):
        cc = rng.uniform(0, D, size=3); rr = rng.uniform(1.5, 5)
        for _ in range(rng.integers(3, 12)):
            add_punctum(rng, vol, center=cc + rng.normal(size=3) * rr)
    for _ in range(nbig): add_punctum(rng, vol, big=True)
    for _ in range(nsh): add_sheet(rng, vol)
    for _ in range(nce): add_cell(rng, vol)
    if vol.max() < 1e-6:
        add_punctum(rng, vol, center=rng.uniform(4, D-4, size=3))
    if rng.random() < 0.5: add_background(rng, vol)
    vol = vol / vol.max() * rng.uniform(0.5, 0.95)
    return vol

def degrade(rng, clean, psf, op=None):
    from common import Op
    if op is None: op = Op(psf, clean.shape)
    b = np.maximum(op.fwd(clean), 0)
    k = np.exp(rng.uniform(np.log(9), np.log(230)))
    sig = np.exp(rng.uniform(np.log(0.003), np.log(0.085)))
    y = rng.poisson(b * k).astype(np.float64) / k + rng.normal(size=b.shape) * sig
    y = np.maximum(y, 0)
    return y, k, sig

def make_sample(rng):
    clean = make_clean(rng)
    psf, kind = rand_psf(rng)
    y, k, sig = degrade(rng, clean, psf)
    return clean.astype(np.float32), psf.astype(np.float32), y.astype(np.float32), kind, k, sig
