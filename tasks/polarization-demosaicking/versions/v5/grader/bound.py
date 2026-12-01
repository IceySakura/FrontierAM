"""The 100-point anchor of polarization-demosaicking v5: the posterior mean of the Stokes fields given the mosaic AND the
scene's latent structure (the partition into materials, every material's mean, polarization, texture amplitude and
spectrum, the polarization texture). Conditioning on more than the mosaic, its expected squared error is a lower bound
for every estimator that sees the mosaic only; the curved partition is not recoverable exactly from the mosaic, so no
estimator reaches it. Kept with the grader, not shipped to the models.

The prior is Gaussian: on material r, S = a_r (mu_r + sigma_r T_r) plus the shared polarization texture, so
Cov(S) v = sum_r D_r sigma_r^2 a_r a_r^T K_r D_r v + sigma_p^2 diag(0, 1, 1) K_p v with D_r the material indicator and K
the stationary covariances (diagonal in the unitary DFT). With the mosaic y = H S + noise, the posterior mean is
m + C H^T z, (H C H^T + sigma_n^2 I) z = y - H m, solved by preconditioned conjugate gradients to a relative residual
of tol. The preconditioner is sum_r D_r A_r^-1 D_r (symmetric positive definite), A_r the system of material r's prior
over the whole torus: the mosaic weights are 2-periodic, so A_r couples each frequency with its three aliases only and
is inverted as one 4 x 4 matrix per alias class.
"""

import numpy as np

from generator import intensities, mosaic_weights

SHIFTS = ((0, 0), (1, 0), (0, 1), (1, 1))


def _convolve(field: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(field, norm='ortho') * spectrum, norm='ortho').real


def _quadrant(x: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    h = x.shape[-1] // 2
    return x[..., shift[0] * h:(shift[0] + 1) * h, shift[1] * h:(shift[1] + 1) * h]


def _alias_weights() -> np.ndarray:
    """c[c, m]: the mosaic weight of Stokes channel c is sum_m c[c, m] (-1)^(m_i i + m_j j), m in SHIFTS."""
    h = mosaic_weights(2)
    return np.array([[sum(h[c, a, b] * (-1) ** (m[0] * a + m[1] * b) for a in range(2) for b in range(2)) / 4
                      for m in SHIFTS] for c in range(3)])


class _StationaryInverse:
    """A_r^-1 = (H C_r H^T + sigma_n^2 I)^-1 for one stationary prior C_r, by 4 x 4 blocks over the alias classes."""

    def __init__(self, a: np.ndarray, sigma: float, spectrum: np.ndarray, sigma_p: float, pol: np.ndarray,
                 sigma_n: float):
        c = _alias_weights()
        n = spectrum.shape[0]
        block = np.zeros((n // 2, n // 2, 4, 4))
        for s in SHIFTS:
            e = np.array([[c[ch, SHIFTS.index((s[0] ^ p[0], s[1] ^ p[1]))] for p in SHIFTS] for ch in range(3)])
            ea = e.T @ a
            ep = e[1:].T @ e[1:]
            block += (sigma ** 2 * _quadrant(spectrum, s)[..., None, None] * np.outer(ea, ea)
                      + sigma_p ** 2 * _quadrant(pol, s)[..., None, None] * ep)
        block += sigma_n ** 2 * np.eye(4)
        self.inverse = np.linalg.inv(block)

    def __call__(self, v: np.ndarray) -> np.ndarray:
        f = np.fft.fft2(v, norm='ortho')
        classes = np.stack([_quadrant(f, s) for s in SHIFTS], axis=-1)
        solved = np.einsum('ijpq,ijq->ijp', self.inverse, classes)
        out = np.empty_like(f)
        h = f.shape[0] // 2
        for k, s in enumerate(SHIFTS):
            out[s[0] * h:(s[0] + 1) * h, s[1] * h:(s[1] + 1) * h] = solved[..., k]
        return np.fft.ifft2(out, norm='ortho').real


def posterior_mean(scene: dict, tol: float = 1e-7, max_iter: int = 20000) -> tuple[np.ndarray, int]:
    """(intensities (4, n, n), conjugate-gradient iterations)."""
    y, sigma_n, label, regions = scene['mosaic'], scene['sigma_n'], scene['label'], scene['regions']
    n = y.shape[0]
    h = mosaic_weights(n)
    masks = [(label == r).astype(float) for r in range(len(regions))]
    mean = sum(region['a'][:, None, None] * region['mu'] * masks[r] for r, region in enumerate(regions))

    def cov(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        for r, region in enumerate(regions):
            w = masks[r] * np.einsum('c,cij->ij', region['a'], v)
            out += region['sigma'] ** 2 * masks[r] * region['a'][:, None, None] * _convolve(w, region['spectrum'])[None]
        out[1] += scene['sigma_p'] ** 2 * _convolve(v[1], scene['pol_spectrum'])
        out[2] += scene['sigma_p'] ** 2 * _convolve(v[2], scene['pol_spectrum'])
        return out

    def op(z: np.ndarray) -> np.ndarray:
        return np.einsum('cij,cij->ij', h, cov(h * z[None])) + sigma_n ** 2 * z

    present = [r for r in range(len(regions)) if masks[r].any()]
    inverses = {r: _StationaryInverse(regions[r]['a'], regions[r]['sigma'], regions[r]['spectrum'], scene['sigma_p'],
                                      scene['pol_spectrum'], sigma_n) for r in present}

    def precondition(v: np.ndarray) -> np.ndarray:
        return sum(masks[r] * inverses[r](masks[r] * v) for r in present)

    b = y - np.einsum('cij,cij->ij', h, mean)
    z, r = np.zeros_like(b), b.copy()
    g = precondition(r)
    p, rg = g.copy(), float(np.sum(r * g))
    target = tol * float(np.sum(b * b)) ** 0.5
    it = 0
    for it in range(1, max_iter + 1):
        ap = op(p)
        alpha = rg / float(np.sum(p * ap))
        z += alpha * p
        r -= alpha * ap
        if float(np.sum(r * r)) ** 0.5 < target:
            break
        g = precondition(r)
        new = float(np.sum(r * g))
        p, rg = g + (new / rg) * p, new
    else:
        raise RuntimeError(f'conjugate gradients did not reach {tol} in {max_iter} iterations')
    return intensities(mean + cov(h * z[None])), it
