"""Family 1: Higher-order interlaced digital nets, periodized lattices, and median-of-means QMC.

Literature:
- Dick (2008), SIAM J. Numer. Anal. 46(3), 1519-1553 (higher-order interlaced digital nets)
- Sidi (1993), ISNM 112, 359-373; Korobov (1963); Laurie (1996) (periodizing transformations)
- Goda & L'Ecuyer (2022), SIAM J. Sci. Comput. 44(4), A2765-A2788 (construction-free median rank-1 lattice)
- Pan & Owen (2023), Math. Comp. (super-polynomial median-of-means completely random digital nets)
"""
import math
import numpy as np
from baselines import qmc_points


def higher_order_dnb2_points(d: int, n: int, seed: int, alpha: int = 2) -> np.ndarray:
    """Dick (2008) digit-interlaced Owen-scrambled base-2 digital net of order alpha."""
    u = qmc_points('dnb2', alpha * d, n, seed)
    bits_per = 52 // alpha  # 26 for alpha=2 (52 bits), 17 for alpha=3 (51 bits)
    total_bits = bits_per * alpha
    u_int = np.floor(np.clip(u, 0.0, 1.0 - 1e-16) * (1 << bits_per)).astype(np.uint64)
    out = np.zeros((n, d), dtype=np.uint64)
    for b in range(bits_per):
        src_shift = bits_per - 1 - b
        for r in range(alpha):
            dst_shift = total_bits - 1 - (b * alpha + r)
            bit_val = (u_int[:, r::alpha] >> np.uint64(src_shift)) & np.uint64(1)
            out |= bit_val << np.uint64(dst_shift)
    return out.astype(np.float64) / float(1 << total_bits)


def ho_dnb2(f, d: int, budget: int, seed: int, alpha: int) -> float:
    x = higher_order_dnb2_points(d, budget, seed, alpha=alpha)
    return float(np.mean(f(x)))


def _apply_periodizer(u: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == 'baker':
        x = 1.0 - np.abs(2.0 * u - 1.0)
        return np.clip(x, 0.0, 1.0), np.ones(len(u), dtype=float)
    if kind == 'sin1':
        x = 0.5 * (1.0 - np.cos(np.pi * u))
        jac = np.prod(0.5 * np.pi * np.sin(np.pi * u), axis=1)
        return np.clip(x, 0.0, 1.0), jac
    if kind == 'sin2':
        x = u - np.sin(2.0 * np.pi * u) / (2.0 * np.pi)
        jac = np.prod(1.0 - np.cos(2.0 * np.pi * u), axis=1)
        return np.clip(x, 0.0, 1.0), jac
    if kind == 'poly3':
        x = u * u * (3.0 - 2.0 * u)
        jac = np.prod(6.0 * u * (1.0 - u), axis=1)
        return np.clip(x, 0.0, 1.0), jac
    raise ValueError(kind)


def lattice_periodized(f, d: int, budget: int, seed: int, kind: str) -> float:
    u = qmc_points('lattice', d, budget, seed)
    x, jac = _apply_periodizer(u, kind)
    y = np.asarray(f(x), dtype=float)
    return float(np.mean(y * jac))


def median_lattice(f, d: int, budget: int, seed: int, kind: str, reps: int = 15) -> float:
    """Goda & L'Ecuyer (2022) construction-free median-of-means random rank-1 lattice rule."""
    # Power-of-2 replicate size n such that reps * n <= budget
    m = int(math.floor(math.log2(budget / reps)))
    n = 1 << m
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)[:, None]
    u_all = np.empty((reps * n, d), dtype=float)
    for r in range(reps):
        z = 2 * rng.integers(0, n // 2, size=d, dtype=np.int64) + 1
        shift = rng.random(d)
        u_all[r * n:(r + 1) * n] = ((idx * z[None, :]) / float(n) + shift[None, :]) % 1.0
    x_all, jac_all = _apply_periodizer(u_all, kind)
    y_all = np.asarray(f(x_all), dtype=float) * jac_all
    means = np.mean(y_all.reshape(reps, n), axis=1)
    return float(np.median(means))


def median_random_net(f, d: int, budget: int, seed: int, reps: int = 15) -> float:
    """Pan & Owen (2023) median-of-means completely random base-2 digital nets over F_2."""
    m = int(math.floor(math.log2(budget / reps)))
    n = 1 << m
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(m, dtype=np.uint32)[None, :]) & np.uint32(1)).astype(bool)
    scale = 1.0 / float(1 << 32)
    x_all = np.empty((reps * n, d), dtype=float)
    for r in range(reps):
        C = rng.integers(0, 1 << 32, size=(m, d), dtype=np.uint32)
        shift = rng.integers(0, 1 << 32, size=(1, d), dtype=np.uint32)
        acc = np.broadcast_to(shift, (n, d)).copy()
        for b in range(m):
            acc[bits[:, b]] ^= C[b]
        jitter = rng.random((n, d)) * scale
        x_all[r * n:(r + 1) * n] = np.clip(acc.astype(np.float64) * scale + jitter, 0.0, 1.0)
    y_all = np.asarray(f(x_all), dtype=float)
    means = np.mean(y_all.reshape(reps, n), axis=1)
    return float(np.median(means))
