"""The 100-point anchor of polarization-demosaicking v4: the posterior mean of the Stokes fields given the mosaic AND the
scene's latent structure (partition, every region's mean, polarization, texture amplitude and spectrum, the polarization
texture). Conditioning on more than the mosaic, its expected squared error is a lower bound for every estimator that sees
the mosaic only. Kept with the grader, not shipped to the models.

The prior is Gaussian: inside region r, S = a_r (mu_r + sigma_r T_r) plus the shared polarization texture, so
Cov(S) v = sum_r D_r sigma_r^2 a_r a_r^T K_r D_r v + sigma_p^2 diag(0, 1, 1) K_p v with D_r the region indicator and K
the stationary covariances (diagonal in the unitary DFT). With the mosaic y = H S + noise, the posterior mean is
m + C H^T z, (H C H^T + sigma_n^2 I) z = y - H m, solved by conjugate gradients. A stationary preconditioner (the
area-weighted average prior) is exact for one region but slows the solve on scenes of several regions.
"""

import numpy as np

from generator import intensities, mosaic_weights


def _convolve(field: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(field, norm='ortho') * spectrum, norm='ortho').real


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

    b = y - np.einsum('cij,cij->ij', h, mean)
    z, r = np.zeros_like(b), b.copy()
    p, rs = r.copy(), float(np.sum(r * r))
    target = tol * float(np.sum(b * b)) ** 0.5
    it = 0
    for it in range(1, max_iter + 1):
        ap = op(p)
        alpha = rs / float(np.sum(p * ap))
        z += alpha * p
        r -= alpha * ap
        new = float(np.sum(r * r))
        if new ** 0.5 < target:
            break
        p, rs = r + (new / rs) * p, new
    else:
        raise RuntimeError(f'conjugate gradients did not reach {tol} in {max_iter} iterations')
    return intensities(mean + cov(h * z[None])), it
