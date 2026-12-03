"""Noise-adaptive, nonnegative 3-D fluorescence deconvolution."""
import time
_START = time.monotonic()
import os
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

_DEADLINE = min(
    float(os.environ.get("DECONV_DEADLINE_MONOTONIC", "inf")),
    _START + float(os.environ.get("TIME_BUDGET_SECONDS", "1.25")),
)

import ctypes
import numpy as np
from scipy import fft, ndimage, optimize, special


def estimate_noise(y):
    predictor = ndimage.gaussian_filter(y, 1.2, mode="reflect")
    center = (1 / np.sqrt(2 * np.pi) / 1.2) ** 3
    predictor = (predictor - center * y) / (1 - center)
    predictor = predictor[3:-3, 3:-3, 3:-3].ravel()
    yy = y[3:-3, 3:-3, 3:-3].ravel()
    groups = np.array_split(np.argsort(predictor), 20)
    means = np.array([yy[g].mean() for g in groups])
    second = np.array([(yy[g] ** 2).mean() for g in groups])
    zeros = np.array([(yy[g] == 0).mean() for g in groups])
    means = np.maximum(means, 1e-9)

    def objective(par):
        a, sigma = np.exp(np.clip(par, -20, 5))
        m = means.copy()
        for _ in range(10):
            s = np.sqrt(a * np.maximum(m, 0) + sigma * sigma)
            t = m / s
            cdf = special.ndtr(t)
            pdf = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
            pred = m * cdf + s * pdf
            m -= (pred - means) / np.maximum(cdf + 0.5 * a / s * pdf, 0.1)
            np.maximum(m, 0, out=m)
        s = np.sqrt(a * m + sigma * sigma)
        t = m / s
        cdf = special.ndtr(t)
        pdf = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
        pred2 = (m * m + s * s) * cdf + m * s * pdf
        pred1 = m * cdf + s * pdf
        return np.mean(
            ((pred2 - second) / np.maximum(second, 1e-6)) ** 2
            + 4 * (1 - cdf - zeros) ** 2
            + ((pred1 - means) / means) ** 2
        )

    fit = optimize.minimize(
        objective, np.log([0.015, max(float(np.median(y)) * 0.5, 0.01)]),
        method="Nelder-Mead", options={"maxiter": 80, "xatol": 0.02},
    )
    scale = max(float(y.max()), 0.01)
    a, sigma = np.exp(np.clip(fit.x, -20, 5))
    return float(np.clip(a, 1e-6 * scale, scale)), float(np.clip(sigma, 1e-6 * scale, scale))


class Convolution:
    def __init__(self, psf, shape):
        self.pad = tuple(fft.next_fast_len(n + k - 1) for n, k in zip(shape, psf.shape))
        hp = np.zeros(self.pad, np.float32)
        hp[tuple(slice(0, k) for k in psf.shape)] = psf
        for axis, k in enumerate(psf.shape):
            hp = np.roll(hp, -(k // 2), axis=axis)
        self.h = fft.rfftn(hp, workers=1)
        self.ht = self.h.conj()
        self.crop = tuple(slice(0, n) for n in shape)

    def forward(self, x):
        return fft.irfftn(
            fft.rfftn(x, s=self.pad, workers=1) * self.h,
            s=self.pad, workers=1,
        )[self.crop].copy()

    def adjoint(self, x):
        return fft.irfftn(
            fft.rfftn(x, s=self.pad, workers=1) * self.ht,
            s=self.pad, workers=1,
        )[self.crop].copy()


class Denoiser:
    def __init__(self, directory):
        with np.load(os.path.join(directory, "weights.npz"), allow_pickle=False) as data:
            self.depth = len(data.files) // 2
            self.weights = np.concatenate([
                data[f"w{i}"].transpose(1, 2, 3, 4, 0).ravel()
                for i in range(self.depth)
            ])
            self.biases = np.concatenate([data[f"b{i}"].ravel() for i in range(self.depth)])
        self.library = ctypes.CDLL(os.path.join(directory, "fastnet.so"))
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.library.denoise.argtypes = [
            ptr, ctypes.c_float, ptr, ptr, ctypes.c_int, ptr,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.library.denoise.restype = None

    def __call__(self, x, sigma):
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty_like(x)
        self.library.denoise(
            x, sigma, self.weights, self.biases, self.depth, out, *x.shape
        )
        return out


def cg_solve(operator, b, x, iterations=6):
    r = b - operator(x)
    p = r.copy()
    rr = np.sum(r * r)
    for _ in range(iterations):
        ap = operator(p)
        alpha = rr / max(np.sum(p * ap), 1e-20)
        x = x + alpha * p
        r = r - alpha * ap
        new = np.sum(r * r)
        if new < 1e-15:
            break
        p = r + (new / max(rr, 1e-30)) * p
        rr = new
    return x


def clipped_completion_table(y, a, sigma):
    means = np.linspace(0, 1, 512) ** 2 * max(float(y.max()) * 2, 0.1)
    if sigma > 30 * a:
        s = np.sqrt(a * means + sigma * sigma)
        completed = means - s * np.sqrt(2 / np.pi) / special.erfcx(means / s / np.sqrt(2))
        return means, completed
    k = np.arange(min(1024, int(10 * sigma / max(a, 1e-6) + 15)))[None, :]
    t = k * a / max(sigma, 1e-8)
    logw = (special.xlogy(k, means[:, None] / max(a, 1e-8))
            - special.gammaln(k + 1) + special.log_ndtr(-t))
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    negative = k * a - sigma * np.sqrt(2 / np.pi) / special.erfcx(t / np.sqrt(2))
    completed = (w * negative).sum(axis=1) / w.sum(axis=1)
    return means, completed


def reconstruct(y, psf):
    if y.max() <= 1e-12 or time.monotonic() > _DEADLINE - 0.18:
        return y.copy()
    a, sigma = estimate_noise(y)
    conv = Convolution(psf, y.shape)
    net = Denoiser(os.path.dirname(os.path.abspath(__file__)))
    x = np.maximum(ndimage.gaussian_filter(y, 0.6) - sigma * 0.3, 0)
    z = x.copy()
    yy = y.copy()
    zero = y == 0
    completion = clipped_completion_table(y, a, sigma)
    variance_base = max(sigma * sigma, 1e-5)
    strength = float(np.clip(0.12 * (np.sum(psf * psf) / 0.006) ** 0.12, 0.08, 0.25))
    sigmas = np.exp(np.linspace(np.log(0.12), np.log(0.01), 16))
    permutations = ((0, 1, 2), (1, 2, 0), (2, 0, 1),
                    (0, 2, 1), (1, 0, 2), (2, 1, 0))
    step_time = 0.06
    for it, denoise_sigma in enumerate(sigmas):
        if time.monotonic() + max(0.045, step_time * 1.4) > _DEADLINE - 0.08:
            break
        tick = time.monotonic()
        m = np.maximum(conv.forward(x), 0)
        # Conditional mean of the clipped samples, summed over photon counts.
        yy[zero] = np.interp(m[zero], *completion)
        w = 1 / (1 + a * m / variance_base)
        rho = strength * variance_base / (denoise_sigma * denoise_sigma)
        b = conv.adjoint(w * yy) + rho * z

        def operator(v):
            return conv.adjoint(w * conv.forward(v)) + rho * v

        x = cg_solve(operator, b, x)
        perm = permutations[it % len(permutations)]
        transformed = x.transpose(perm)
        if it % 2:
            transformed = transformed[::-1]
        z = net(transformed, denoise_sigma)
        if it % 2:
            z = z[::-1]
        z = np.maximum(z.transpose(np.argsort(perm)), 0)
        step_time = time.monotonic() - tick
    return z


def main():
    with np.load(sys.argv[1], allow_pickle=False) as data:
        observed = np.asarray(data["observed"], dtype=np.float32)
        psf = np.asarray(data["psf"], dtype=np.float32)
    result = reconstruct(observed, psf)
    result = np.asarray(result, dtype=np.float32)
    np.nan_to_num(result, copy=False, nan=0.0, posinf=float(observed.max()), neginf=0.0)
    np.maximum(result, 0, out=result)
    with open(sys.argv[2], "wb") as output:
        np.save(output, result, allow_pickle=False)
        output.flush()


if __name__ == "__main__":
    main()
