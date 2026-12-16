"""Directional signed-difference fusion and common-guide residual interpolation."""
import numpy as np


def _view(a, di=0, dj=0, r=1):
    """Offset view over the valid interior of a radius-r stencil."""
    return a[r+di:di-r or None, r+dj:dj-r or None]


def _pair(a, di, dj):
    return _view(a, di, dj) + _view(a, -di, -dj)


def _diagonal(a):
    return _pair(a, 1, 1) + _pair(a, 1, -1)


def _direction(x, di, dj, gain):
    """Measured minus interpolated neighbour phase, with a reliability estimate."""
    a, b = _view(x, di, dj, 2), _view(x, -di, -dj, 2)
    l, r = _view(x, 2*di, 2*dj, 2), _view(x, -2*di, -2*dj, 2)
    z = _view(x, r=2)
    curve = z - 0.5*(l+r)
    delta = z - 0.5*(a+b) - gain*curve
    inv = 1.0 / (np.abs(a-b) + 2.0*np.abs(curve) + 12.0)
    return delta, inv*inv


def _axis(x, di, dj):
    delta, w = _direction(x, di, dj, 0.25)
    # Across a one-pixel shift the two measured phases trade places.
    total = _view(w) + 0.25*_pair(w, di, dj)
    numerator = _view(w)*_view(delta) - 0.25*_pair(w*delta, di, dj)
    return numerator/total, total


def _orthogonal(x):
    left, wl = _direction(x, 1, 1, 0.5)
    right, wr = _direction(x, 1, -1, 0.5)
    w = wl+wr
    summed = left*wl + right*wr
    return (_view(summed) - 0.125*_diagonal(summed)) / (_view(w) + 0.125*_diagonal(w))


def _residual(x):
    """Estimate raw minus the common intensity on the full-resolution lattice."""
    d = _orthogonal(x)
    h, wh = _axis(x, 0, 1)
    v, wv = _axis(x, 1, 0)
    # d/2 and each axial path (measured difference + neighbour's d/2)
    # estimate the same component under ideal linear polarization.
    x_path = _view(h) + 0.25*_pair(d, 0, 1)
    y_path = _view(v) + 0.25*_pair(d, 1, 0)
    w = _view(wh) / (_view(wh)+_view(wv))
    s = 0.26*_view(d) + 0.48*(w*x_path + (1.0-w)*y_path)
    # Move slowly varying leakage back into the guide, without mixing phases
    # at DC for a constant polarized field (the binomial has a Nyquist zero).
    lp = 0.25*_view(s) + 0.125*(_pair(s, 1, 0)+_pair(s, 0, 1)) + 0.0625*_diagonal(s)
    return _view(s) - lp


def _noise(x):
    """Robust scale on the four phase lattices, using an odd subsampling step."""
    hp = x[:, 2:-2:5] - 0.5*(x[:, :-4:5]+x[:, 4::5])
    hh = hp[2:-2:5] - 0.5*(hp[:-4:5]+hp[4::5])
    return max(0.35, float(np.median(np.abs(hh))))


def _shrink(x, stride, scale, gain):
    """Average two directional local corrections, attenuating each near edges."""
    t = scale*scale
    z = _view(x, r=stride)

    def correction(i, j):
        u, v = _view(x, i, j, stride), _view(x, -i, -j, stride)
        delta = 0.5*(u+v) - z
        return delta / (t + delta*delta + 0.25*(u-v)**2)

    return z + (0.5*gain*t)*(correction(stride, 0) + correction(0, stride))


def _interpolate(s, m, di, dj):
    """Ridge-regularized two-point regression of residual on common intensity."""
    a, b = _view(s, di, dj), _view(s, -di, -dj)
    u, v = _view(m, di, dj), _view(m, -di, -dj)
    diff = u-v
    slope = (a-b)*diff / (diff*diff + 32.0**2)
    return 0.5*(a+b) + slope*(_view(m)-0.5*(u+v))


def _tile(x, noise):
    s = _residual(x)
    m = _view(x, r=5) - s
    # The guide lives on all pixels, but a particular residual is available
    # every other pixel. The two smoothing operations have different strides.
    for _ in range(2):
        s = _shrink(s, 2, 3.0*noise, 0.875)
    s = _view(s)
    m = _shrink(_view(m, r=4), 1, 2.5*noise, 0.625)
    h = _interpolate(s, m, 0, 1)
    v = _interpolate(s, m, 1, 0)
    d = 0.5*(_interpolate(s, m, 1, 1) + _interpolate(s, m, 1, -1))
    return _view(m)+h, _view(m)+v, _view(m)+d


def reconstruct(raw):
    """Return float32 planes (0, 45, 90, 135) for the [[90,45],[135,0]] mosaic."""
    height, width = raw.shape
    halo = 11  # 5 initial + 2*2 residual + 1 guide + 1 interpolation
    raw = np.asarray(raw, dtype=np.float32)
    noise = _noise(raw)
    padded = np.pad(raw, halo, mode="reflect")
    planes = np.empty((4, height, width), dtype=np.float32)
    phase = ((2, 1), (3, 0))
    for start in range(0, height, 128):
        stop = min(start+128, height)
        h, v, d = _tile(padded[start:stop+2*halo], noise)
        for i in (0, 1):
            for j in (0, 1):
                for k, field in enumerate((raw[start:stop], h, v, d)):
                    angle = phase[i ^ (k//2)][j ^ (k%2)]
                    planes[angle, start+i:stop:2, j::2] = field[i::2, j::2]
    return np.clip(planes, 0.0, 255.0, out=planes)
