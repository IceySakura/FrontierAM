"""Scene model of polarization-demosaicking v4. This file is the exact definition; problem.md describes it in words.

A scene lives on an N x N periodic grid (N = 256) and is drawn from a seed:

1. Partition: K ~ uniform{1, ..., 6} seeds placed uniformly on the torus; every pixel belongs to its nearest seed
   (periodic Euclidean distance), so the regions are the cells of a periodic Voronoi diagram.
2. Region r ("material"): mean intensity mu_r ~ U(40, 200), texture amplitude sigma_r ~ U(4, 25), degree and angle of
   linear polarization rho_r ~ U(0, 0.5), alpha_r ~ U(0, pi), and a texture spectrum (anisotropic Matern type,
   `matern_spectrum`: correlation length ell_r ~ logU(1.5, 24) pixels, smoothness nu_r ~ U(0.5, 2.5), anisotropy
   ratio a_r ~ U(1, 3) at angle phi_r ~ U(0, pi)).
3. Stokes fields: inside region r, (S0, S1, S2) = (1, rho_r cos 2 alpha_r, rho_r sin 2 alpha_r) * (mu_r + sigma_r T_r)
   with T_r a unit-variance stationary Gaussian field of region r's spectrum (drawn on the whole torus, used inside
   the region only); then a polarization texture shared by the scene is added: S1 += sigma_p U1, S2 += sigma_p U2,
   sigma_p ~ U(1, 6), U1 and U2 independent unit-variance stationary Gaussian fields of one isotropic spectrum
   (ell ~ logU(1, 8), nu ~ U(0.5, 2)).
4. Intensities behind ideal polarizers at 0, 45, 90 and 135 degrees: I_theta = (S0 + S1 cos 2 theta + S2 sin 2 theta) / 2.
5. Mosaic: the micro-polarizer pattern [[90, 45], [135, 0]] (pixel (i, j) sees the angle at (i mod 2, j mod 2)),
   plus independent Gaussian noise of standard deviation sigma_n ~ logU(0.5, 3), which is given with the mosaic.

The quantity to estimate is the four noise-free intensity images; the loss of a scene is their mean squared error.
"""

import numpy as np

N = 256
PATTERN = np.array([[90, 45], [135, 0]])
ANGLES = (0, 45, 90, 135)


def frequencies(n: int):
    k = 2 * np.pi * np.fft.fftfreq(n)
    return np.meshgrid(k, k, indexing='ij')


def matern_spectrum(n: int, ell: float, nu: float, aniso: float, phi: float) -> np.ndarray:
    """Spectral density on the n x n torus (unitary DFT), normalized to unit field variance:
    (1 + (ell u)^2 + (ell aniso v)^2)^-(nu + 1), (u, v) the frequency rotated by phi."""
    ki, kj = frequencies(n)
    u = np.cos(phi) * ki + np.sin(phi) * kj
    v = -np.sin(phi) * ki + np.cos(phi) * kj
    p = (1 + (u * ell) ** 2 + (v * ell * aniso) ** 2) ** (-(nu + 1))
    return p / p.mean()


def gaussian_field(spectrum: np.ndarray, rng) -> np.ndarray:
    white = np.fft.fft2(rng.standard_normal(spectrum.shape), norm='ortho')
    return np.fft.ifft2(np.sqrt(spectrum) * white, norm='ortho').real


def intensities(stokes: np.ndarray) -> np.ndarray:
    """(S0, S1, S2) -> intensities at 0, 45, 90, 135 degrees, shape (4, n, n)."""
    s0, s1, s2 = stokes
    return 0.5 * np.stack([s0 + s1, s0 + s2, s0 - s1, s0 - s2])


def mosaic_weights(n: int) -> np.ndarray:
    """Weights h with mosaic = sum_c h[c] * S_c + noise: (1, cos 2 theta, sin 2 theta) / 2 of each pixel's angle."""
    theta = np.deg2rad(np.tile(PATTERN, (n // 2, n // 2)))
    return 0.5 * np.stack([np.ones((n, n)), np.cos(2 * theta), np.sin(2 * theta)])


def make_scene(seed: int, n: int = N) -> dict:
    """The scene of `seed`: mosaic (n, n), sigma_n, truth (4, n, n) and the latent structure (label, regions, ...)."""
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, 7))
    seeds = rng.uniform(0, n, size=(k, 2))
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    distance = []
    for si, sj in seeds:
        di = np.minimum(np.abs(ii - si), n - np.abs(ii - si))
        dj = np.minimum(np.abs(jj - sj), n - np.abs(jj - sj))
        distance.append(di ** 2 + dj ** 2)
    label = np.argmin(np.stack(distance), axis=0)
    regions = []
    for _ in range(k):
        rho, alpha = rng.uniform(0, 0.5), rng.uniform(0, np.pi)
        regions.append({'mu': rng.uniform(40, 200), 'sigma': rng.uniform(4, 25), 'rho': rho, 'alpha': alpha,
                        'a': np.array([1.0, rho * np.cos(2 * alpha), rho * np.sin(2 * alpha)]),
                        'spectrum': matern_spectrum(n, np.exp(rng.uniform(np.log(1.5), np.log(24))), rng.uniform(0.5, 2.5),
                                                    rng.uniform(1, 3), rng.uniform(0, np.pi))})
    sigma_p = rng.uniform(1, 6)
    pol_spectrum = matern_spectrum(n, np.exp(rng.uniform(np.log(1), np.log(8))), rng.uniform(0.5, 2.0), 1.0, 0.0)
    u1, u2 = gaussian_field(pol_spectrum, rng), gaussian_field(pol_spectrum, rng)
    stokes = np.zeros((3, n, n))
    for r, region in enumerate(regions):
        texture = gaussian_field(region['spectrum'], rng)
        inside = label == r
        for c in range(3):
            stokes[c][inside] = (region['a'][c] * (region['mu'] + region['sigma'] * texture))[inside]
    stokes[1] += sigma_p * u1
    stokes[2] += sigma_p * u2
    sigma_n = float(np.exp(rng.uniform(np.log(0.5), np.log(3))))
    mosaic = np.einsum('cij,cij->ij', mosaic_weights(n), stokes) + sigma_n * rng.standard_normal((n, n))
    return {'mosaic': mosaic, 'sigma_n': sigma_n, 'truth': intensities(stokes), 'stokes': stokes, 'label': label,
            'regions': regions, 'sigma_p': sigma_p, 'pol_spectrum': pol_spectrum}


def mse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((np.asarray(estimate, dtype=np.float64) - truth) ** 2))
