import numpy as np


def fit_spectrum(u, w, B, pivot, power=1.6):
    """Approximate empirical-Bayes fit of a stationary spectral prior."""
    # Tapering removes the dominant jumps from using a Fourier spectrum
    # as a local power diagnostic on a cropped convolution.
    wz, wy, wx = [np.sin(np.pi*(np.arange(n)+.5)/n)**1.45 for n in u.shape]
    win = (wz[:,None,None]*wy[None,:,None]*wx[None,None,:]).astype(np.float32)
    norm = np.sum(win**2)
    v = B.rfft(win*(u - np.sum(win*u)/np.sum(win)))
    py = (v.real**2+v.imag**2)/norm
    vn = np.sum(win*win/w)/norm
    good = (B.L>.26) & (B.L<4.5) & (B.K2>2e-5)
    if not np.any(good):
        return pivot, power, 0
    py = py[good]
    K2 = B.K2[good] / (vn*np.median(w))
    freq = B.L[good]
    py = np.minimum(py/vn, 1e6)
    weight = 1 / (freq**.45)
    lam = np.geomspace(.0001, .40, 50)
    arr = (K2 / freq**power)[:, None]
    P = 1 + arr/lam[None]
    cost = np.sum(weight[:,None]*(np.log(P) + py[:,None]/P),axis=0)
    ix = np.argmin(cost)
    return float(lam[ix]), power, float(cost[ix]/weight.sum())
