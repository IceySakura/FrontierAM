#!/usr/bin/env python3
"""Small-volume, noise-aware fluorescence deconvolution."""
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

START = time.monotonic()
DEADLINE = float(os.environ.get("DECONV_DEADLINE_MONOTONIC", START + 1.15))
FINISH = DEADLINE - 0.10

import ctypes
import numpy as np

# Cache machine limits before the native helper enables denormal flushing.
np.finfo(np.float32)

HERE = os.path.dirname(os.path.abspath(__file__))
ARRAY = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


class RefinementDeadline(Exception):
    pass


class Network:
    def __init__(self, library, path):
        self.lib = library
        with np.load(path, allow_pickle=False) as data:
            self.weights = {key: data[key] for key in data.files}
        self.scratch = np.empty(32 * 27 * 32**3, dtype=np.float32)

    def conv(self, x, name, stride=1):
        if time.monotonic() > FINISH - 0.05:
            raise RefinementDeadline
        w = self.weights[name + "_w"]
        b = self.weights[name + "_b"]
        channels, n = x.shape[:2]
        m = (n + stride - 1) // stride
        if w.shape[-1] == 1:
            out = w[:, :, 0, 0, 0] @ x.reshape(channels, -1)
        else:
            cols = self.scratch[:channels * 27 * m**3].reshape(channels * 27, m**3)
            self.lib.im2col(np.ascontiguousarray(x), cols, channels, n, stride)
            out = w.reshape(w.shape[0], -1) @ cols
        out += b[:, None]
        out = out.reshape(-1, m, m, m)
        if name != "out":
            np.maximum(out, 0, out=out)
        return out

    def __call__(self, x):
        def up(v):
            return v.repeat(2, 1).repeat(2, 2).repeat(2, 3)
        e0 = self.conv(self.conv(x, "e0a"), "e0b")
        e1 = self.conv(self.conv(e0, "e1a", 2), "e1b")
        e2 = self.conv(self.conv(e1, "e2a", 2), "e2b")
        d1 = self.conv(self.conv(np.concatenate((up(e2), e1)), "d1a"), "d1b")
        d0 = self.conv(self.conv(np.concatenate((up(d1), e0)), "d0a"), "d0b")
        return self.conv(d0, "out")[0] + x[3]


def library():
    lib = ctypes.CDLL(os.path.join(HERE, "kernels.so"))
    lib.load_wisdom.argtypes = [ctypes.c_char_p]
    lib.load_wisdom.restype = None
    lib.load_wisdom(os.fsencode(os.path.join(HERE, "fftw.wisdom")))
    lib.preprocess.argtypes = [ARRAY, ARRAY, ctypes.c_float, ARRAY]
    lib.preprocess.restype = None
    lib.im2col.argtypes = [ARRAY, ARRAY, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.im2col.restype = None
    lib.highpass_std.argtypes = [ARRAY]
    lib.highpass_std.restype = ctypes.c_float
    return lib


def noise_scale(y):
    pos = y[y > 0]
    if not len(pos):
        return 0.0
    zero = 1.0 - len(pos) / y.size
    q = float(np.quantile(pos, 0.1))
    return float(0.798 * zero * q / max(0.1 * (1.0 - zero), 1e-12))


def reconstruct(y, h):
    if y.shape != (32, 32, 32) or h.shape != (9, 9, 9) or not np.any(y):
        return y.copy()
    if FINISH - time.monotonic() < 0.48:
        return y.copy()
    lib = library()
    sigma = noise_scale(y)
    features = np.empty((4, 32, 32, 32), dtype=np.float32)
    lib.preprocess(y, h, sigma, features)
    result = features[3].copy()
    if FINISH - time.monotonic() < 0.23:
        return result
    coords = np.indices(h.shape, dtype=np.float32) - 4
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    cov = [float(np.sum(h * coords[a] * coords[b])) / 4 for a, b in pairs]
    const = np.asarray(cov + [sigma * 10, float(lib.highpass_std(y)) * 10], dtype=np.float32)
    x = np.empty((12, 32, 32, 32), dtype=np.float32)
    x[:4] = features * 4
    x[4:] = const[:, None, None, None]
    network = Network(lib, os.path.join(HERE, "model.npz"))
    total = np.zeros(y.shape, dtype=np.float32)
    count = 0
    cost = 0.15
    for flips in ((), (0, 1, 2), (0,), (1, 2), (1,), (0, 2), (2,), (0, 1)):
        if FINISH - time.monotonic() < max(0.14, cost * 1.4):
            break
        t = time.monotonic()
        try:
            if flips:
                v = np.ascontiguousarray(np.flip(x, tuple(ax + 1 for ax in flips)))
                for k, (a, b) in enumerate(pairs[3:], 7):
                    if (a in flips) != (b in flips):
                        v[k] *= -1
                prediction = np.flip(network(v), flips)
            else:
                prediction = network(x)
        except RefinementDeadline:
            break
        total += prediction
        count += 1
        cost = max(cost, time.monotonic() - t)
    if count:
        result = total * (0.25 / count)
    return result


def main():
    with np.load(sys.argv[1], allow_pickle=False) as data:
        y = np.ascontiguousarray(data["observed"], dtype=np.float32)
        h = np.ascontiguousarray(data["psf"], dtype=np.float32)
    result = y
    try:
        result = reconstruct(y, h)
    except (OSError, ValueError, KeyError, MemoryError):
        pass
    result = np.asarray(result, dtype=np.float32)
    np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(result, 0, out=result)
    with open(sys.argv[2], "wb") as stream:
        np.save(stream, result, allow_pickle=False)


if __name__ == "__main__":
    main()
