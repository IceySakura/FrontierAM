"""Drop-in inference kernels for the frozen r4 model; see assemble.py."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DIRECT = False  # Fixed by the assembler, not selected per input.
if DIRECT:
    import ctypes

    _conv = ctypes.CDLL(str(Path(__file__).with_name('direct.so'))).conv
    _conv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
    _conv.restype = None


@lru_cache(maxsize=1)
def _load_weights(filename):
    path = Path(__file__).with_name(filename)
    meta, layout = json.loads(path.with_suffix('.json').read_bytes())
    values = np.load(path, allow_pickle=False)
    params = {key: values[start:end].reshape(shape, order=order)
              for key, shape, order, start, end in layout}
    return meta, params


def _silu(x):
    # Same operations as r4, without allocating an array at every ufunc.
    d = np.maximum(x, -40.0)
    np.negative(d, out=d)
    np.exp(d, out=d)
    d += 1.0
    return np.divide(x, d, out=d)


@lru_cache(maxsize=8)
def _workspace(shape, channels):
    c, d, h, w = shape
    padded = np.zeros((c, d + 2, h + 2, w + 2), np.float32)
    if DIRECT:
        return padded, None, np.empty((d, h, w, channels), np.float32)
    # View only. Match exactly the (input channel, dz, dy, dx) order of r4.
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3, 3), axis=(1, 2, 3))
    patches = windows.transpose(0, 4, 5, 6, 1, 2, 3)
    depth = 1
    while d % (2 * depth) == 0 and 2 * depth * h * w * c * 27 <= 384 * 1024:
        depth *= 2
    tile = np.empty((c, 3, 3, 3, depth, h, w), np.float32)
    return padded, patches, tile


def _conv3x3x3(x, w_oik, b):
    c, d, h, w = x.shape
    padded, patches, tile = _workspace(x.shape, len(b))
    padded[:, 1:-1, 1:-1, 1:-1] = x
    if DIRECT:
        assert w_oik.shape == (len(b), 27 * c) and w_oik.flags.f_contiguous and len(b) % 16 == 0
        _conv(padded.ctypes.data, w_oik.ctypes.data, b.ctypes.data, tile.ctypes.data,
              c, d, h, w, len(b))
        return np.ascontiguousarray(tile.transpose(3, 0, 1, 2))
    depth = tile.shape[4]
    cols = tile.reshape(c * 27, -1)
    out = np.empty((len(b), d * h * w), np.float32)
    for z in range(0, d, depth):
        tile[:] = patches[..., z:z + depth, :, :]
        np.matmul(w_oik, cols, out=out[:, z * h * w:(z + depth) * h * w])
    out += b[:, None]
    return out.reshape(len(b), d, h, w)
