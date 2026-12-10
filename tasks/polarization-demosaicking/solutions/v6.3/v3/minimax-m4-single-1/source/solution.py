"""Polarization mosaic demosaicking.

For every pixel the sensor reports one of four linear polarizer orientations
(90/45/135/0 degrees on a 2x2 repeating pattern).  The four full images are
reconstructed with a per-phase linear regression that is applied to the
7x7 mosaic neighbourhood, averaged with a second, more local 5x5 model.
All parameters were fitted offline on the public development scenes.
"""
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_DIR = os.path.dirname(os.path.abspath(__file__))
_D = np.load(os.path.join(_DIR, "weights.npz"))

_W3 = 0.5 * _D["W3"]                      # (4, 49, 4)
_B3 = 0.5 * _D["b3"]                      # (4, 4)
_W2 = 0.5 * _D["W2"]                      # (4, 25, 4)
_B2 = 0.5 * _D["b2"]                      # (4, 4)
_IDX2 = _D["idx2"]                  # centre 5x5 inside the 7x7 window

# (row parity, column parity) of the phase that carries each channel
_PH = ((1, 1), (0, 1), (0, 0), (1, 0))   # 0, 45, 90, 135 degrees


def reconstruct(raw):
    raw = np.asarray(raw, dtype=np.float32)
    h, w = raw.shape
    out = np.empty((4, h, w), dtype=np.float32)
    pad = np.pad(raw, 3, mode="edge")
    view = sliding_window_view(pad, (7, 7))
    for pi, (a, b) in enumerate(_PH):
        x = view[a::2, b::2].reshape(-1, 49)
        y = x @ _W3[pi]
        y += _B3[pi]
        y += x[:, _IDX2] @ _W2[pi]
        y += _B2[pi]
        y = y.reshape(h // 2, w // 2, 4)
        for c in range(4):
            out[c, a::2, b::2] = y[:, :, c]
        # the channel that is actually observed at this phase is known exactly
        out[pi, a::2, b::2] = raw[a::2, b::2]
    np.clip(out, 0.0, 255.0, out=out)
    return out
