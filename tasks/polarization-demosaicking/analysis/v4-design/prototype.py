"""Prototype of a model-based polarization demosaicking task (v4 design, 2026-12-01): can a fully specified scene model
give anchors that spread the scores, with 100 at a bound no estimator can beat?

Scene model (periodic N x N grid): a random Voronoi partition into K regions ("materials"). In region r the Stokes
fields are S = a_r (mu_r + sigma_r T_r) + sigma_p (0, U1, U2), with a_r = (1, rho_r cos 2 alpha_r, rho_r sin 2 alpha_r),
T_r a unit-variance stationary Gaussian field with an anisotropic Matern-type spectrum, and U1, U2 independent
polarization textures shared by the scene. Intensities I_theta = (S0 + S1 cos 2 theta + S2 sin 2 theta) / 2; the 2 x 2
micro-polarizer pattern of the original task (90, 45 / 135, 0) samples one angle per pixel, plus Gaussian noise of known
sigma_n. Loss: mean squared error of the four noise-free intensity images.

Estimators measured per scene:
  bilinear   per-angle bilinear interpolation (candidate 0 anchor)
  wiener     stationary empirical-Bayes Wiener filter over the four aliases, spectra estimated from the mosaic in two
             passes (candidate 50 anchor: uses the aliasing structure, not the regions)
  genie      exact posterior mean given the partition and every region parameter, by conjugate gradients (candidate
             100 anchor: it conditions on more than the mosaic, so its error bounds every estimator's from below)

Usage: prototype.py SCENES [N] [SEED]   (prints one JSON line per scene and a summary)
"""

import json
import sys
import time

import numpy as np

PATTERN = np.array([[90, 45], [135, 0]])  # angle of pixel (i % 2, j % 2), as in the original task


def freqs(n: int):
    k = 2 * np.pi * np.fft.fftfreq(n)
    return np.meshgrid(k, k, indexing='ij')


def matern_spectrum(n: int, ell: float, nu: float, aniso: float, phi: float) -> np.ndarray:
    """Anisotropic Matern-type spectral density on the n x n torus, normalized to unit field variance (ortho DFT)."""
    ki, kj = freqs(n)
    u = np.cos(phi) * ki + np.sin(phi) * kj
    v = -np.sin(phi) * ki + np.cos(phi) * kj
    q = (u * ell) ** 2 + (v * ell * aniso) ** 2
    p = (1 + q) ** (-(nu + 1))
    return p / p.mean()


def gaussian_field(p: np.ndarray, rng) -> np.ndarray:
    w = np.fft.fft2(rng.standard_normal(p.shape), norm='ortho')
    return np.fft.ifft2(np.sqrt(p) * w, norm='ortho').real


def scene(n: int, rng) -> dict:
    k = int(rng.integers(1, 7))
    seeds = rng.uniform(0, n, size=(k, 2))
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    dist = []
    for si, sj in seeds:
        di = np.minimum(np.abs(ii - si), n - np.abs(ii - si))
        dj = np.minimum(np.abs(jj - sj), n - np.abs(jj - sj))
        dist.append(di ** 2 + dj ** 2)
    label = np.argmin(np.stack(dist), axis=0)
    regions = []
    for _ in range(k):
        rho, alpha = rng.uniform(0, 0.5), rng.uniform(0, np.pi)
        regions.append({'mu': rng.uniform(40, 200), 'sigma': rng.uniform(4, 25), 'rho': rho, 'alpha': alpha,
                        'a': np.array([1.0, rho * np.cos(2 * alpha), rho * np.sin(2 * alpha)]),
                        'P': matern_spectrum(n, np.exp(rng.uniform(np.log(1.5), np.log(24))), rng.uniform(0.5, 2.5),
                                             rng.uniform(1, 3), rng.uniform(0, np.pi))})
    sigma_p = rng.uniform(1, 6)
    pp = matern_spectrum(n, np.exp(rng.uniform(np.log(1), np.log(8))), rng.uniform(0.5, 2.0), 1.0, 0.0)
    u1, u2 = gaussian_field(pp, rng), gaussian_field(pp, rng)
    s = np.zeros((3, n, n))
    for r, reg in enumerate(regions):
        t = gaussian_field(reg['P'], rng)
        mask = label == r
        for c in range(3):
            s[c][mask] = (reg['a'][c] * (reg['mu'] + reg['sigma'] * t))[mask]
    s[1] += sigma_p * u1
    s[2] += sigma_p * u2
    sigma_n = float(np.exp(rng.uniform(np.log(0.5), np.log(3))))
    intens = stokes_to_intensity(s)
    h = mosaic_weights(n)
    y = np.einsum('cij,cij->ij', h, s) + sigma_n * rng.standard_normal((n, n))
    return {'y': y, 'truth': intens, 'sigma_n': sigma_n, 'label': label, 'regions': regions, 'sigma_p': sigma_p,
            'Pp': pp, 'stokes': s}


def stokes_to_intensity(s: np.ndarray) -> np.ndarray:
    """(S0, S1, S2) -> intensities at 0, 45, 90, 135 degrees."""
    return 0.5 * np.stack([s[0] + s[1], s[0] + s[2], s[0] - s[1], s[0] - s[2]])


def mosaic_weights(n: int) -> np.ndarray:
    """y = sum_c h_c * S_c: weights (1/2, cos 2 theta / 2, sin 2 theta / 2) of the angle sampled at each pixel."""
    theta = np.deg2rad(np.tile(PATTERN, (n // 2, n // 2)))
    return 0.5 * np.stack([np.ones((n, n)), np.cos(2 * theta), np.sin(2 * theta)])


def mse(est: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((est - truth) ** 2))


# --- bilinear ------------------------------------------------------------------------------------------------------

def bilinear(y: np.ndarray) -> np.ndarray:
    n = y.shape[0]
    out = []
    kernel = np.zeros((n, n))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            kernel[di % n, dj % n] = (1 - abs(di) / 2) * (1 - abs(dj) / 2)
    kf = np.fft.fft2(kernel)
    for angle in (0, 45, 90, 135):
        m = np.tile(PATTERN == angle, (n // 2, n // 2)).astype(float)
        out.append(np.fft.ifft2(np.fft.fft2(y * m) * kf).real)
    return np.stack(out)


def nearest(y: np.ndarray) -> np.ndarray:
    """Each angle's sample copied over its 2 x 2 cell (pixel replication)."""
    n = y.shape[0]
    out = []
    for angle in (0, 45, 90, 135):
        (r, c), = np.argwhere(PATTERN == angle)
        out.append(np.repeat(np.repeat(y[r::2, c::2], 2, axis=0), 2, axis=1))
    return np.stack(out)


def leic(y: np.ndarray) -> np.ndarray:
    """The v3 task's strong reference r3 (LEIC, edge-aware, tuned on real scenes), unchanged."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / 'references/r3/source/solution.py'
    spec = importlib.util.spec_from_file_location('leic_r3', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reconstruct(y)


# --- stationary empirical-Bayes Wiener over the four aliases -----------------------------------------------------------

def alias_system(n: int):
    """Index maps of the folded problem: Y at the four frequencies k + a (a in {0, (pi,0), (0,pi), (pi,pi)}) is a
    linear map of the 12 Stokes coefficients S_c(k + a'). Returns the 4 x 12 matrix (same for every k) and the alias
    index shifts."""
    h = 0.5
    # y = S0/2 - (e_i + e_j) S1 / 4 + (e_i - e_j) S2 / 4 with e_i = (-1)^i, e_j = (-1)^j (pattern 90 45 / 135 0)
    # e_i shifts frequency by (pi, 0) = alias 1, e_j by (0, pi) = alias 2; alias index a -> a xor shift
    a_mat = np.zeros((4, 12))
    for a in range(4):
        a_mat[a, 0 * 4 + a] += h                         # S0 at the same alias
        for shift, w1, w2 in ((1, -0.25, 0.25), (2, -0.25, -0.25)):
            src = a ^ shift
            a_mat[a, 1 * 4 + src] += w1
            a_mat[a, 2 * 4 + src] += w2
    return a_mat


def fold(x: np.ndarray) -> np.ndarray:
    """Spectrum (..., n, n) -> (..., 4, n/2, n/2): aliases 0, (pi,0), (0,pi), (pi,pi) of each folded frequency."""
    m = x.shape[-1] // 2
    return np.stack([x[..., :m, :m], x[..., m:, :m], x[..., :m, m:], x[..., m:, m:]], axis=-3)


def unfold(x: np.ndarray) -> np.ndarray:
    m = x.shape[-1]
    out = np.zeros(x.shape[:-3] + (2 * m, 2 * m), dtype=x.dtype)
    out[..., :m, :m], out[..., m:, :m], out[..., :m, m:], out[..., m:, m:] = x[..., 0, :, :], x[..., 1, :, :], x[..., 2, :, :], x[..., 3, :, :]
    return out


def smooth_spectrum(p: np.ndarray, width: float = 2.0) -> np.ndarray:
    """Smooth a (3, 3, n, n) cross-periodogram over frequency with a Gaussian of `width` bins (circular)."""
    n = p.shape[-1]
    k = np.fft.fftfreq(n) * n
    g = np.exp(-0.5 * (k[:, None] ** 2 + k[None, :] ** 2) / width ** 2)
    gf = np.fft.fft2(g / g.sum())
    return np.fft.ifft2(np.fft.fft2(p, axes=(-2, -1)) * gf, axes=(-2, -1))


def wiener(y: np.ndarray, sigma_n: float, passes: int = 2) -> np.ndarray:
    n = y.shape[0]
    a_mat = alias_system(n)
    yf = fold(np.fft.fft2(y, norm='ortho'))                                  # (4, m, m)
    est = bilinear(y)
    for _ in range(passes):
        s = np.stack([0.5 * (est[0] + est[1] + est[2] + est[3]), est[0] - est[2], est[1] - est[3]])
        mean = s.mean(axis=(1, 2))
        sf = np.fft.fft2(s - mean[:, None, None], norm='ortho')
        cross = np.einsum('aij,bij->abij', sf, sf.conj())
        prior = smooth_spectrum(cross)                                       # (3, 3, n, n)
        pf = fold(prior)                                                     # (3, 3, 4, m, m)
        # prior covariance of the 12-vector (c, alias): block-diagonal over aliases
        c12 = np.zeros((12, 12) + pf.shape[-2:], dtype=complex)
        for a in range(4):
            for c in range(3):
                for d in range(3):
                    c12[c * 4 + a, d * 4 + a] = pf[c, d, a]
        # the Stokes means sit at the DC of alias 0 (ortho DFT of a constant c is c n); the mosaic carries them to the
        # four aliases of folded frequency 0 through the same 4 x 12 map
        m12 = np.zeros(12)
        m12[[0, 4, 8]] = mean * n
        mean_y = np.zeros_like(yf)
        mean_y[:, 0, 0] = a_mat @ m12
        cy = np.einsum('ik,klxy,jl->ijxy', a_mat, c12, a_mat) + sigma_n ** 2 * np.eye(4)[:, :, None, None]
        rhs = (yf - mean_y)
        gain = np.einsum('klxy,jl->kjxy', c12, a_mat)                        # C A^T
        sol = np.linalg.solve(np.moveaxis(cy, (0, 1), (-2, -1)), np.moveaxis(rhs, 0, -1)[..., None])[..., 0]
        post = np.einsum('kjxy,xyj->kxy', gain, sol)                         # (12, m, m)
        stokes_f = unfold(post.reshape(3, 4, *post.shape[-2:]))
        stokes = np.fft.ifft2(stokes_f, norm='ortho').real + mean[:, None, None]
        est = stokes_to_intensity(stokes)
    return est


# --- genie: exact posterior mean given the partition and all parameters ------------------------------------------------

def genie(sc: dict, tol: float = 1e-6, max_iter: int = 2000) -> tuple[np.ndarray, int]:
    y, sigma_n, label, regions = sc['y'], sc['sigma_n'], sc['label'], sc['regions']
    n = y.shape[0]
    h = mosaic_weights(n)
    masks = [(label == r).astype(float) for r in range(len(regions))]
    mean = np.zeros((3, n, n))
    for r, reg in enumerate(regions):
        mean += reg['a'][:, None, None] * reg['mu'] * masks[r]
    conv = lambda f, p: np.fft.ifft2(np.fft.fft2(f, norm='ortho') * p, norm='ortho').real  # noqa: E731

    def cov(v: np.ndarray) -> np.ndarray:                                   # prior covariance of S applied to v (3, n, n)
        out = np.zeros_like(v)
        for r, reg in enumerate(regions):
            w = masks[r] * np.einsum('c,cij->ij', reg['a'], v)
            out += reg['sigma'] ** 2 * masks[r] * reg['a'][:, None, None] * conv(w, reg['P'])[None]
        out[1] += sc['sigma_p'] ** 2 * conv(v[1], sc['Pp'])
        out[2] += sc['sigma_p'] ** 2 * conv(v[2], sc['Pp'])
        return out

    op = lambda z: np.einsum('cij,cij->ij', h, cov(h * z[None])) + sigma_n ** 2 * z  # noqa: E731
    b = y - np.einsum('cij,cij->ij', h, mean)
    z, r = np.zeros_like(b), b.copy()
    p, rs = r.copy(), float(np.sum(r * r))
    it = 0
    for it in range(1, max_iter + 1):
        ap = op(p)
        alpha = rs / float(np.sum(p * ap))
        z += alpha * p
        r -= alpha * ap
        new = float(np.sum(r * r))
        if new ** 0.5 < tol * float(np.sum(b * b)) ** 0.5:
            break
        p, rs = r + (new / rs) * p, new
    stokes = mean + cov(h * z[None])
    return stokes_to_intensity(stokes), it


def kmeans(x: np.ndarray, k: int, rng, iters: int = 30) -> np.ndarray:
    """Lloyd iterations with k-means++ seeding on rows of x; returns labels."""
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(x[rng.choice(len(x), p=d / d.sum())])
    centers = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        centers = np.array([x[lab == j].mean(0) if np.any(lab == j) else centers[j] for j in range(k)])
    return lab


def blur(f: np.ndarray, width: float) -> np.ndarray:
    n = f.shape[-1]
    k = np.fft.fftfreq(n) * n
    g = np.exp(-0.5 * (k[:, None] ** 2 + k[None, :] ** 2) / width ** 2)
    return np.fft.ifft2(np.fft.fft2(f, axes=(-2, -1)) * np.fft.fft2(g / g.sum()), axes=(-2, -1)).real


def segment(s: np.ndarray, max_k: int = 8, beta: float = 1.5, sweeps: int = 6, seed: int = 0) -> np.ndarray:
    """Partition from a Stokes estimate (3, n, n): k-means on blurred, standardized features for k = 1..max_k, k chosen
    where adding a cluster stops cutting the within-cluster variance by a fifth, then ICM sweeps on the unblurred
    features with a Potts penalty `beta` per disagreeing 4-neighbour."""
    n = s.shape[-1]
    blurred = blur(s, 1.0)
    scale = blurred.reshape(3, -1).std(axis=1) + 1e-9
    x = (blurred.reshape(3, -1) / scale[:, None]).T
    best, prev = np.zeros(n * n, dtype=int), float(((x - x.mean(0)) ** 2).sum())
    for k in range(2, max_k + 1):
        lab = kmeans(x, k, np.random.default_rng(seed))
        within = float(sum(((x[lab == j] - x[lab == j].mean(0)) ** 2).sum() for j in range(k) if np.any(lab == j)))
        if within > 0.8 * prev:
            break
        best, prev = lab, within
    label = best.reshape(n, n)
    feat = s / scale[:, None, None]
    for _ in range(sweeps):
        ks = sorted(set(label.ravel().tolist()))
        cost = []
        for r in ks:
            m = label == r
            mu = feat[:, m].mean(axis=1)
            var = feat[:, m].var(axis=1) + 1e-6
            data = (((feat - mu[:, None, None]) ** 2) / var[:, None, None]).sum(0) + np.log(var).sum()
            same = sum((np.roll(label, sh, ax) == r).astype(float) for sh in (1, -1) for ax in (0, 1))
            cost.append(data + 2 * beta * (4 - same))
        new = np.array(ks)[np.argmin(np.stack(cost), axis=0)]
        if np.array_equal(new, label):
            break
        label = new
    return label


def structured(y: np.ndarray, sigma_n: float, segments: int = 8, seed: int = 0, label: np.ndarray | None = None) -> np.ndarray:
    """No genie information: stationary Wiener start, k-means segmentation of blurred Stokes features, per-segment
    means, texture level and spectrum from the start's deviations, then the non-stationary posterior mean. With
    `label` given (the true partition), only the parameters are estimated."""
    n = y.shape[0]
    start = wiener(y, sigma_n)
    s = np.stack([0.5 * start.sum(0), start[0] - start[2], start[1] - start[3]])
    if label is None:
        label = segment(s, max_k=segments, seed=seed)
        segments = int(label.max()) + 1
    else:
        label = label.copy()
        segments = int(label.max()) + 1
    regions = []
    resid_p = []
    for r in range(segments):
        mask = label == r
        if mask.sum() < 16:
            label[mask] = np.argmax(np.bincount(label[~mask].ravel())) if (~mask).any() else 0
            continue
    used = sorted(set(label.ravel().tolist()))
    remap = {old: new for new, old in enumerate(used)}
    label = np.vectorize(remap.get)(label)
    for r in range(len(used)):
        mask = label == r
        m = s[:, mask].mean(axis=1)
        a = m / m[0] if abs(m[0]) > 1e-9 else np.array([1.0, 0.0, 0.0])
        dev = np.where(mask, s[0] - m[0], 0.0)
        var = max(float(np.mean(dev[mask] ** 2)), 1e-6)
        per = np.abs(np.fft.fft2(dev, norm='ortho')) ** 2
        p = np.real(smooth_spectrum(per[None, None], 3.0)[0, 0])
        p = np.maximum(p, 1e-9)
        regions.append({'mu': m[0], 'sigma': var ** 0.5, 'a': a, 'P': p / p.mean()})
        resid_p.append(np.where(mask[None], s[1:] - a[1:, None, None] * s[0][None], 0.0))
    rp = np.sum(resid_p, axis=0)
    sigma_p = max(float(rp.std()), 1e-3)
    per = (np.abs(np.fft.fft2(rp[0], norm='ortho')) ** 2 + np.abs(np.fft.fft2(rp[1], norm='ortho')) ** 2) / 2
    pp = np.maximum(np.real(smooth_spectrum(per[None, None], 3.0)[0, 0]), 1e-9)
    est = {'y': y, 'sigma_n': sigma_n, 'label': label, 'regions': regions, 'sigma_p': sigma_p, 'Pp': pp / pp.mean()}
    return genie(est)[0]


def main() -> None:
    scenes, n, seed = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 256, int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(scenes):
        sc = scene(n, rng)
        row = {'scene': i, 'regions': len(sc['regions']), 'sigma_n': round(sc['sigma_n'], 3)}
        for name, fn in (('nearest', lambda: nearest(sc['y'])), ('bilinear', lambda: bilinear(sc['y'])),
                         ('leic', lambda: leic(sc['y'])), ('wiener', lambda: wiener(sc['y'], sc['sigma_n'])),
                         ('structured', lambda: structured(sc['y'], sc['sigma_n'])),
                         ('partition_known', lambda: structured(sc['y'], sc['sigma_n'], label=sc['label'])),
                         ('genie', lambda: genie(sc)[0])):
            t = time.process_time()
            est = fn()
            row[name] = mse(est, sc['truth'])
            row[f'{name}_cpu_s'] = round(time.process_time() - t, 3)
        print(json.dumps(row), flush=True)
        rows.append(row)
    names = ('nearest', 'bilinear', 'leic', 'wiener', 'structured', 'partition_known', 'genie')
    mean = {k: float(np.mean([r[k] for r in rows])) for k in names}
    # the proposed raw metric: mean over scenes of log(MSE / genie MSE), split by single- and multi-region scenes
    for subset, keep in (('all', lambda r: True), ('single-region', lambda r: r['regions'] == 1),
                         ('multi-region', lambda r: r['regions'] > 1)):
        sel = [r for r in rows if keep(r)]
        if sel:
            print(json.dumps({'mean_log_ratio': subset, 'scenes': len(sel),
                              **{k: round(float(np.mean([np.log(r[k] / r['genie']) for r in sel])), 3) for k in names}}))
    print(json.dumps({'summary': mean, 'bilinear/wiener': mean['bilinear'] / mean['wiener'],
                      'wiener/structured': mean['wiener'] / mean['structured'], 'structured/genie': mean['structured'] / mean['genie'],
                      'partition_known/genie': mean['partition_known'] / mean['genie'],
                      'cpu_s': {k: float(np.mean([r[f'{k}_cpu_s'] for r in rows])) for k in names}}))


if __name__ == '__main__':
    main()
