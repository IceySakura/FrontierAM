#!/usr/bin/env python3
"""Nonnegative, noise-adaptive, zero-boundary 3D deconvolution."""
import os
import sys
import time
import ctypes
import glob

START = time.monotonic()
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import fft, ndimage, optimize, special

BASE = os.path.dirname(os.path.abspath(__file__))


def scale_weights(features, alpha, sigma, widths, scale, norm, model):
    values = [np.log(max(alpha / scale, 1e-5)), np.log(max(sigma / scale, 1e-5)),
              *widths, np.log(max(scale, .005)), float(norm.mean())]
    for f in features:
        mean = float(f.mean())
        rms = np.sqrt(float(np.mean(f * f)))
        dif = sum(float(np.mean(np.diff(f, axis=a) ** 2)) for a in range(3))
        values.extend([np.log(max(mean, 1e-6)), np.log(max(rms, 1e-6)),
                       np.log(max(dif, 1e-7)), float(np.mean(f > .1)), float(np.mean(f > .4))])
    v = (np.asarray(values, np.float32) - model["gate_mean"]) / model["gate_std"]
    v = np.maximum(v @ model["gate_w0"] + model["gate_b0"], 0)
    logits = v @ model["gate_w1"] + model["gate_b1"]
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def estimate_noise(y):
    d = y.copy()
    m = y.copy()
    z = (y == 0).astype(np.float32)
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        d = (d[a] - d[b]) * np.float32(2 ** -0.5)
        m = (m[a] + m[b]) * .5
        z = (z[a] + z[b]) * .5
    m = ndimage.gaussian_filter(m, 1.8)
    groups = np.array_split(np.argsort(m.ravel()), 16)
    means = np.array([m.ravel()[g].mean() for g in groups], np.float64)
    variances = np.array([(d.ravel()[g] ** 2).mean() for g in groups], np.float64)
    zeros = np.array([z.ravel()[g].mean() for g in groups], np.float64)
    grid = np.linspace(0, max(.3, means.max() * 1.5), 160)

    def residual(theta):
        alpha, sigma = np.exp(theta)
        n = np.arange(min(300, max(3, int(8 * sigma / alpha) + 2)))
        u = n * alpha
        cdf = special.ndtr(-u / sigma)
        pdf = np.exp(-.5 * (u / sigma) ** 2) / np.sqrt(2 * np.pi)
        c1 = sigma * pdf - u * cdf
        c2 = u * sigma * pdf - (u * u + sigma * sigma) * cdf
        lam = np.maximum(grid[:, None] / alpha, 1e-15)
        p = np.exp(-lam + n[None, :] * np.log(lam) - special.gammaln(n + 1)[None, :])
        mg = grid + p @ c1
        vg = grid * grid + alpha * grid + sigma * sigma + p @ c2 - mg * mg
        vhat = np.interp(means, mg, vg)
        zhat = np.interp(means, mg, p @ cdf)
        return np.r_[np.log(vhat + 1e-9) - np.log(variances + 1e-9),
                     2 * (zhat - zeros),
                     5 * np.maximum(mg[0] - means, 0) / np.maximum(means, .01)]

    fit = optimize.least_squares(residual, np.log([.025, .025]),
                                bounds=(np.log([.001, .001]), np.log([.3, .2])),
                                max_nfev=25, diff_step=.005)
    return np.exp(fit.x)


def solve(y, k, stop):
    alpha, sigma = estimate_noise(y)
    target = np.where(y > 0, y, -sigma * np.sqrt(2 / np.pi)).astype(np.float32)
    shape = y.shape
    padded = tuple(fft.next_fast_len(s + t - 1) for s, t in zip(shape, k.shape))
    sl = tuple(slice(0, s) for s in shape)
    buf = np.zeros(padded, np.float32)
    buf[tuple(slice(0, t) for t in k.shape)] = k
    h = fft.rfftn(np.roll(buf, tuple(-(t // 2) for t in k.shape), axis=(0, 1, 2)))
    hc = h.conj()

    def blur(x, adjoint=False):
        buf.fill(0)
        buf[sl] = x
        return fft.irfftn(fft.rfftn(buf) * (hc if adjoint else h), padded)[sl].copy()

    lam = .04
    step = 1 / (1 + 144 * lam)
    x = np.maximum(target, 0)
    z, t = x.copy(), 1.
    for it in range(110):
        if it % 5 == 0 and time.monotonic() > stop:
            break
        lap = ndimage.laplace(z, mode="nearest")
        regularizer = ndimage.laplace(lap, mode="nearest")
        xn = np.maximum(z - step * (blur(blur(z) - target, True) + lam * regularizer), 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
    return x


def refine_output(lib, target, psf, initial, alpha, sigma, stop):
    path = os.path.join(BASE, "refine.npz")
    if not os.path.isfile(path) or stop - time.monotonic() < .13:
        return initial
    try:
        with np.load(path, allow_pickle=False) as model:
            weights = np.ascontiguousarray(model["weights"], dtype=np.float32)
            biases = np.ascontiguousarray(model["biases"], dtype=np.float32)
            channels = np.ascontiguousarray(model["channels"], dtype=np.int32)
            layers, stages, cg = int(model["depth"]), int(model["stages"]), int(model["cg"])
            reg, start, end = float(model["reg"]), float(model["start"]), float(model["end"])
            pcg = int(model["pcg"]) if "pcg" in model.files else 0
            weighted = int(model["weighted"]) if "weighted" in model.files else 0
        if (len(channels) != layers + 1 or channels[0] != 9 or channels[-1] != 1
                or not 1 <= stages <= 8 or not 1 <= cg <= 16):
            return initial
        count = sum(int(channels[i]) * int(channels[i+1]) * (1 if i == layers-1 else 27)
                    for i in range(layers))
        if weights.size != count * stages or biases.size != int(channels[1:].sum()) * stages:
            return initial
        function = (lib.pnp_refine_weighted if weighted
                    else lib.pnp_refine_pcg if pcg else lib.pnp_refine)
        function.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int]
                             + [ctypes.c_float] * 5 + [ctypes.c_int] * 2
                             + [ctypes.c_void_p, ctypes.c_double])
    except (OSError, KeyError, AttributeError, IndexError, ValueError):
        return initial
    output = np.empty_like(initial)
    function(target.ctypes.data, psf.ctypes.data, initial.ctypes.data,
             weights.ctypes.data, biases.ctypes.data, channels.ctypes.data, layers,
             alpha, sigma, reg, start, end, stages, cg, output.ctypes.data, stop)
    return output


def learned_solve(y, k, stop):
    if y.shape != (32, 32, 32) or k.shape != (9, 9, 9):
        return None
    weights_path = os.path.join(BASE, "weights.npz")
    library_path = os.path.join(BASE, "native.so")
    if not os.path.isfile(weights_path) or not os.path.isfile(library_path):
        return None
    try:
        lib = ctypes.CDLL(library_path)
        lib.prepare_wisdom.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.prepare_wisdom(os.path.join(BASE, "fftw.wisdom").encode(), 0)
        blas_path = glob.glob(os.path.join(os.path.dirname(os.path.dirname(np.__file__)),
                                         "numpy.libs", "libopenblas*.so"))[0]
        blas = ctypes.CDLL(blas_path)
        lib.set_blas.argtypes = [ctypes.c_void_p]
        lib.set_blas(ctypes.cast(blas.cblas_sgemm64_, ctypes.c_void_p))
        lib.recon_features.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        lib.recon_features_timed.argtypes = lib.recon_features.argtypes + [ctypes.c_double]
        lib.psf_norm.argtypes = [ctypes.c_void_p] * 2
        lib.unet_infer.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
        with np.load(weights_path, allow_pickle=False) as model:
            weights = np.ascontiguousarray(model["weights"], dtype=np.float32)
            biases = np.ascontiguousarray(model["biases"], dtype=np.float32)
            width, deep = int(model["width"]), int(model["deep"])
            levels = int(model["levels"]) if "levels" in model.files else 1
            bottom = int(model["bottom"]) if "bottom" in model.files else 28
            scale_input = int(model["scale_input"]) if "scale_input" in model.files else 0
            fusion = int(model["fusion"]) if "fusion" in model.files else 0
            gate_model = {key: model[key] for key in model.files if key.startswith("gate_")} if fusion else None
        if levels == 2:
            lib.unet2_infer.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
            if scale_input:
                lib.unet2_infer_input.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    except (OSError, AttributeError, IndexError, ValueError):
        return None
    alpha, sigma = estimate_noise(y)
    remaining = stop - time.monotonic()
    if remaining < .42:
        return np.maximum(y - sigma * .4, 0)
    iterations = min(80, max(20, int((remaining - .24) / .006)))
    target = np.ascontiguousarray(np.where(y > 0, y, -sigma * np.sqrt(2 / np.pi)), dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    lambdas = np.array([.003, .01, .04, .16, .64], np.float32)
    features = np.empty((5, 32, 32, 32), np.float32)
    completed = lib.recon_features_timed(target.ctypes.data, k.ctypes.data, lambdas.ctypes.data,
                                         len(lambdas), iterations, features.ctypes.data, stop - .21)
    if completed < len(lambdas):
        return features[2]
    if stop - time.monotonic() < .04:
        return features[2]
    norm = np.empty(y.shape, np.float32)
    lib.psf_norm(k.ctypes.data, norm.ctypes.data)
    scale = max(float(np.quantile(features[2], .995)), .05)
    coords = np.indices(k.shape, dtype=np.float32) - 4
    widths = np.sqrt((coords ** 2 * k).sum((1, 2, 3))) / 3
    inputs = np.empty((12 if scale_input else 11, 32, 32, 32), np.float32)
    inputs[:5] = features / scale
    inputs[5] = alpha / scale
    inputs[6] = sigma / scale
    inputs[7] = norm
    inputs[8:11] = widths[:, None, None, None]
    if scale_input:
        inputs[11] = np.log(scale/.2)
    if fusion:
        mixing = scale_weights(inputs[:5], alpha, sigma, widths, scale, norm, gate_model)
        inputs[2] = np.einsum("i,izyx->zyx", mixing, inputs[:5], optimize=True)
    if stop - time.monotonic() < .20:
        return inputs[2] * scale
    output = np.empty(y.shape, np.float32)
    if levels == 2:
        if scale_input:
            lib.unet2_infer_input(inputs.ctypes.data, output.ctypes.data, weights.ctypes.data, biases.ctypes.data,
                                  width, deep, bottom, 12)
        else:
            lib.unet2_infer(inputs.ctypes.data, output.ctypes.data, weights.ctypes.data, biases.ctypes.data,
                            width, deep, bottom)
    else:
        lib.unet_infer(inputs.ctypes.data, output.ctypes.data, weights.ctypes.data, biases.ctypes.data,
                       width, deep)
    output *= scale
    return refine_output(lib, target, k, output, alpha, sigma, stop + .08)


def main():
    deadline = min(float(os.environ.get("DECONV_DEADLINE_MONOTONIC", START + 1.25)),
                   START + 1.20)
    with np.load(sys.argv[1], allow_pickle=False) as data:
        y, k = data["observed"], data["psf"]
    try:
        x = learned_solve(y, k, deadline - .14)
        if x is None:
            x = solve(y, k, deadline - .14)
    except Exception:
        x = y.copy()
    np.maximum(x, 0, out=x)
    np.nan_to_num(x, copy=False, nan=0., posinf=0., neginf=0.)
    with open(sys.argv[2], "wb") as out:
        np.save(out, x.astype(np.float32, copy=False), allow_pickle=False)


if __name__ == "__main__":
    main()
