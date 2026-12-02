"""Weak reference (0-point anchor) for memory-convex-opt-v1: Projected Subgradient Method (eta_t = 1/sqrt(t)).

Stateless API strictly respecting M_bytes:
  init_state(d, T, M_bytes) -> (x_1, state_bytes)
  step(d, T, M_bytes, t, f, g, state_bytes) -> (x_next, state_bytes)
"""
from __future__ import annotations

import math
import struct

import numpy as np


def _project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return x / nrm if nrm > 1.0 else x


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    # State: f_best (8B) + x (8d B) + x_best (8d B) = 16d + 8 bytes <= M_bytes
    state = struct.pack('<d', float('inf')) + x0.tobytes() + x0.tobytes()
    return x0, state


def step(
    d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, state: bytes
) -> tuple[np.ndarray, bytes]:
    f_best = struct.unpack('<d', state[:8])[0]
    x = np.frombuffer(state, dtype='<f8', count=d, offset=8).copy()
    x_best = np.frombuffer(state, dtype='<f8', count=d, offset=8 + 8 * d).copy()
    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, state
    x_next = _project_ball(x - (1.0 / math.sqrt(t)) * g)
    new_state = struct.pack('<d', f_best) + x_next.astype('<f8').tobytes() + x_best.astype('<f8').tobytes()
    return x_next, new_state
