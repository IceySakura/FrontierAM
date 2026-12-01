"""Scene model of polarization-demosaicking v5. This file is the exact definition; problem.md describes it in words.

A scene lives on an N x N periodic grid (N = 256) and is drawn from a seed:

1. Materials and partition: K ~ uniform{2, ..., 8} materials. Each material k has a smooth unit-variance stationary
   Gaussian field Z_k (isotropic Matern-type spectrum, `partition_spectrum`: correlation length ell_z ~ logU(8, 32)
   pixels and smoothness nu_z ~ U(1, 3), shared by the K fields of the scene) and an offset b_k ~ N(0, 0.5^2); every
   pixel belongs to the material with the largest Z_k + b_k. The boundaries are random curves and a material can occupy
   several separate patches.
2. Material k: mean intensity mu_k ~ U(60, 180), texture amplitude sigma_k ~ U(6, 30), degree and angle of linear
   polarization rho_k ~ U(0, 0.7), alpha_k ~ U(0, pi), and a texture spectrum (anisotropic Matern type,
   `matern_spectrum`: correlation length ell_k ~ logU(1.5, 24) pixels, smoothness nu_k ~ U(0.5, 2.5), anisotropy ratio
   a_k ~ U(1, 3) at angle phi_k ~ U(0, pi)).
3. Stokes fields: where material k lies, (S0, S1, S2) = (1, rho_k cos 2 alpha_k, rho_k sin 2 alpha_k) * (mu_k + sigma_k
   T_k) with T_k a unit-variance stationary Gaussian field of material k's spectrum (drawn on the whole torus, used on
   the material's pixels only); then a polarization texture shared by the scene is added: S1 += sigma_p U1,
   S2 += sigma_p U2, sigma_p ~ U(1, 8), U1 and U2 independent unit-variance stationary Gaussian fields of one isotropic
   spectrum (ell ~ logU(1, 8), nu ~ U(0.5, 2)).
4. Intensities behind ideal polarizers at 0, 45, 90 and 135 degrees: I_theta = (S0 + S1 cos 2 theta + S2 sin 2 theta) / 2.
5. Mosaic: the micro-polarizer pattern [[90, 45], [135, 0]] (pixel (i, j) sees the angle at (i mod 2, j mod 2)),
   plus independent Gaussian noise of standard deviation sigma_n ~ logU(0.5, 4), which is given with the mosaic.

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


def partition_spectrum(n: int, ell: float, nu: float) -> np.ndarray:
    return matern_spectrum(n, ell, nu, 1.0, 0.0)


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


def log_uniform(rng, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def make_scene(seed: int, n: int = N) -> dict:
    """The scene of `seed`: mosaic (n, n), sigma_n, truth (4, n, n) and the latent structure (label, regions, ...)."""
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 9))
    z_spectrum = partition_spectrum(n, log_uniform(rng, 8, 32), rng.uniform(1, 3))
    fields = np.stack([gaussian_field(z_spectrum, rng) + rng.normal(0, 0.5) for _ in range(k)])
    label = np.argmax(fields, axis=0)
    regions = []
    for _ in range(k):
        rho, alpha = rng.uniform(0, 0.7), rng.uniform(0, np.pi)
        regions.append({'mu': rng.uniform(60, 180), 'sigma': rng.uniform(6, 30), 'rho': rho, 'alpha': alpha,
                        'a': np.array([1.0, rho * np.cos(2 * alpha), rho * np.sin(2 * alpha)]),
                        'spectrum': matern_spectrum(n, log_uniform(rng, 1.5, 24), rng.uniform(0.5, 2.5),
                                                    rng.uniform(1, 3), rng.uniform(0, np.pi))})
    sigma_p = rng.uniform(1, 8)
    pol_spectrum = matern_spectrum(n, log_uniform(rng, 1, 8), rng.uniform(0.5, 2.0), 1.0, 0.0)
    u1, u2 = gaussian_field(pol_spectrum, rng), gaussian_field(pol_spectrum, rng)
    stokes = np.zeros((3, n, n))
    for r, region in enumerate(regions):
        texture = gaussian_field(region['spectrum'], rng)
        inside = label == r
        for c in range(3):
            stokes[c][inside] = (region['a'][c] * (region['mu'] + region['sigma'] * texture))[inside]
    stokes[1] += sigma_p * u1
    stokes[2] += sigma_p * u2
    sigma_n = log_uniform(rng, 0.5, 4)
    mosaic = np.einsum('cij,cij->ij', mosaic_weights(n), stokes) + sigma_n * rng.standard_normal((n, n))
    return {'mosaic': mosaic, 'sigma_n': sigma_n, 'truth': intensities(stokes), 'stokes': stokes, 'label': label,
            'regions': regions, 'sigma_p': sigma_p, 'pol_spectrum': pol_spectrum}


def mse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((np.asarray(estimate, dtype=np.float64) - truth) ** 2))
