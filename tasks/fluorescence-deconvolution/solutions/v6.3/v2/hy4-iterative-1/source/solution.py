#!/usr/bin/env python3
"""Fast 3D fluorescence deconvolution with a deadline-safe learned ensemble.

The classical reconstruction is always written first.  A depthwise CNN, a
ridge prior and two multi-scale full-convolution CNNs are then evaluated in
deadline order.  After each model is available, a weighted average of the
available estimates is written, so any early exit leaves a valid best-so-far
array.  The depthwise CNN uses an optional compiled C helper with a NumPy
fallback; full-convolution inference uses its NumPy backend.
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_n] = '1'
import sys
import time
import importlib
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
import classical_core as C

START = C.START
DEADLINE = C.DEADLINE
C.SOFT_DEADLINE = min(DEADLINE - 0.40, START + 0.78)
MODEL_START_DEADLINE = min(DEADLINE - 0.40, START + 0.72)
NETWORK_START_DEADLINE = min(DEADLINE - 0.30, START + 0.82)
LINEAR_START_DEADLINE = min(DEADLINE - 0.28, START + 0.86)
FULL_START_DEADLINE = min(DEADLINE - 0.22, START + 0.94)
STRONG_START_DEADLINE = min(DEADLINE - 0.20, START + 0.98)
WEIGHTS = {'cnn': 0.2, 'linear': 0.3, 'full': 0.2, 'full_strong': 0.3}


def safe(a, scale):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(np.minimum(a, np.float32(10.0 * scale)), 0).astype(np.float32)


def prepare(y, psf, sigma):
    z = (y - np.float32(0.25 * sigma)).astype(np.float32)
    z[y == 0] = np.float32(-0.8 * sigma)
    op = C.Operator(psf, y.shape)
    floor = np.float32(0.03 * float(np.mean(np.maximum(z, 0))))
    init = np.maximum(z + floor, 1e-5).astype(np.float32)
    eps = np.float32(max(1e-5, 0.15 * sigma))
    return z, op, init, eps


def classical(y, sigma, gain, state):
    z, op, init, eps = state
    x = init.copy()
    inv = op.norm_inv
    for k in range(24):
        if time.monotonic() >= C.SOFT_DEADLINE:
            break
        h = np.maximum(op.forward(x), eps)
        u = x * op.back(z / h) * inv
        if k % 2 == 0 or k == 23:
            u = C.gaussian_filter(u, 0.5)
        x = np.maximum(u, 0).astype(np.float32)
    x = np.maximum(C.gaussian_filter(x, 0.25), 0).astype(np.float32)
    x = C.tv_polish(x, 0.03 * sigma, 2)
    if time.monotonic() < DEADLINE - 0.16:
        x = np.float32(1.1) * x
        x = C.nlmeans3(x, C.adaptive_range(y, sigma, gain))
        if time.monotonic() < DEADLINE - 0.10:
            x = C.nlmeans3(x, 0.01)
    scale = max(float(np.quantile(y, 0.995)), 1e-4)
    return safe(x, scale), scale


def blend_available(candidates, scale):
    if not candidates:
        return None
    total = sum(WEIGHTS[k] for k in candidates)
    out = np.zeros_like(next(iter(candidates.values())), dtype=np.float32)
    for k, a in candidates.items():
        out += np.float32(WEIGHTS[k] / total) * a
    return safe(out, scale)


def cnn_estimate(y, psf, x, op, sigma):
    mi = importlib.import_module('model_infer')
    W = mi.load_weights(os.path.join(BASE, 'model.npz'))
    beta = float(W['beta'][0])
    f, info = mi.build_features(y, psf, classical=x, sigma=sigma, conv=op)
    if time.monotonic() >= NETWORK_START_DEADLINE:
        return None, None
    delta = mi.network_forward(f, W, alpha=1.5, gate=0.5)
    scale = float(info['scale'])
    out = np.maximum(np.float32(beta) * x + np.float32(delta * scale), 0)
    return safe(out, scale), scale


def full_estimate(y, psf, x, weight_name, alpha=None, gate=None):
    fi = importlib.import_module('full_infer')
    out = fi.predict(y, psf, x,
                     weights_path=os.path.join(BASE, weight_name),
                     alpha=alpha, gate=gate, backend='numpy')
    if float(np.mean(np.abs(out - x))) <= 1e-10:
        return None
    return out


def main():
    if len(sys.argv) != 3:
        print('usage: solution.py INPUT OUTPUT', file=sys.stderr)
        return 0
    inp, out = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as data:
        y = np.ascontiguousarray(data['observed'], dtype=np.float32)
        psf = np.ascontiguousarray(data['psf'], dtype=np.float32)
    fallback = np.maximum(y, 0)
    try:
        sigma = C.estimate_read_sigma(y)
        gain, _ = C.estimate_gain(y)
        fallback = np.maximum(y - np.float32(0.25 * sigma), 0).astype(np.float32)
        C.save_array(out, fallback)
        state = prepare(y, psf, sigma)
        x, robust_scale = classical(y, sigma, gain, state)
        fallback = x
        C.save_array(out, x)
        candidates = {}

        def commit(key, value, scale):
            nonlocal fallback
            if value is None:
                return
            candidates[key] = value
            current = blend_available(candidates, scale)
            fallback = current
            if time.monotonic() < DEADLINE - 0.05:
                C.save_array(out, current)

        if time.monotonic() < MODEL_START_DEADLINE:
            try:
                cnn, scale = cnn_estimate(y, psf, x, state[1], sigma)
                commit('cnn', cnn, scale)
            except Exception as exc:
                print('CNN fallback:', type(exc).__name__, file=sys.stderr)
        if candidates and time.monotonic() < LINEAR_START_DEADLINE:
            try:
                li = importlib.import_module('linear_infer')
                commit('linear', li.predict(y, psf, x), robust_scale)
            except Exception as exc:
                print('linear fallback:', type(exc).__name__, file=sys.stderr)
        if candidates and time.monotonic() < FULL_START_DEADLINE:
            try:
                commit('full', full_estimate(y, psf, x, 'full_model.npz'), robust_scale)
            except Exception as exc:
                print('full-conv fallback:', type(exc).__name__, file=sys.stderr)
        if candidates and time.monotonic() < STRONG_START_DEADLINE:
            try:
                commit('full_strong', full_estimate(y, psf, x, 'full_model_strong.npz',
                                                  alpha=1.5, gate=0.5), robust_scale)
                if time.monotonic() < DEADLINE - 0.045 and 'full_strong' in candidates:
                    C.save_array(out, blend_available(candidates, robust_scale))
            except Exception as exc:
                print('strong-conv fallback:', type(exc).__name__, file=sys.stderr)
    except Exception as exc:
        print('solver fallback:', type(exc).__name__, file=sys.stderr)
        try:
            C.save_array(out, fallback)
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
