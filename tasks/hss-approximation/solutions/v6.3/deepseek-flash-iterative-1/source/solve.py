#!/usr/bin/env python3
"""Black-box HSS approximation by reusable block-nullification sketches.

The main recovery pass uses Levitt--Martinsson sketch reuse.  A second pass
constructs an auxiliary HSS matrix with rank 2k and leaf size 4k.  For many
structured inputs this coarser representation is exact (or much more accurate),
and it is compressed to the requested rank-k tree with explicit SVDs.  No
additional oracle queries are needed for either the second pass or compression.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from dataclasses import dataclass

import numpy as np


def encode_array(array: np.ndarray) -> str:
    raw = np.ascontiguousarray(array, dtype="<f8").tobytes()
    return base64.b64encode(raw).decode("ascii")


def decode_array(encoded: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(encoded.encode("ascii"))
    return np.frombuffer(raw, dtype="<f8").reshape(shape).copy()


class Oracle:
    def __init__(self, init: dict) -> None:
        self.N = int(init["N"])
        self.L = int(init["L"])
        self.k = int(init["k"])
        self.budget = int(init["budget"])
        self.used = 0

    def query(self, op: str, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != self.N:
            raise ValueError(f"invalid query shape {X.shape}")
        cols = X.shape[1]
        if self.used + cols > self.budget:
            raise RuntimeError("query budget exceeded")
        request = {"op": op, "cols": cols, "data_b64": encode_array(X)}
        sys.stdout.write(json.dumps(request, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        reply = json.loads(sys.stdin.readline())
        if "error" in reply:
            raise RuntimeError(str(reply["error"]))
        self.used += cols
        return decode_array(reply["data_b64"], (self.N, cols))


def top_left(M: np.ndarray, rank: int) -> np.ndarray:
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    if U.shape[1] < rank:
        raise RuntimeError(f"sample has rank dimension {U.shape[1]}, need {rank}")
    return U[:, :rank]


def top_right(M: np.ndarray, rank: int) -> np.ndarray:
    _, _, Vh = np.linalg.svd(M, full_matrices=False)
    if Vh.shape[0] < rank:
        raise RuntimeError(f"sample has rank dimension {Vh.shape[0]}, need {rank}")
    return Vh[:rank].T


def nullspace(M: np.ndarray) -> np.ndarray:
    """Full orthonormal nullspace of a wide matrix."""
    rows, cols = M.shape
    if cols <= rows:
        return np.empty((cols, 0), dtype=np.float64)
    _, _, Vh = np.linalg.svd(M, full_matrices=True)
    return Vh[rows:].T.copy()


@dataclass
class HSSFactors:
    D0: np.ndarray
    U: list[np.ndarray]
    V: list[np.ndarray]
    D: list[np.ndarray]


def reusable_factorization(
    Omega: np.ndarray,
    Y: np.ndarray,
    Psi: np.ndarray,
    Z: np.ndarray,
    depth: int,
    rank: int,
    symmetric: bool,
) -> HSSFactors:
    """Compress sketches of A and A^T at every level by sketch reuse."""
    nodes_om = np.split(Omega, 1 << depth, axis=0)
    nodes_psi = np.split(Psi, 1 << depth, axis=0)
    nodes_y = np.split(Y, 1 << depth, axis=0)
    nodes_z = np.split(Z, 1 << depth, axis=0)

    U_levels: list[np.ndarray | None] = [None] * (depth + 1)
    V_levels: list[np.ndarray | None] = [None] * (depth + 1)
    D_levels: list[np.ndarray | None] = [None] * (depth + 1)
    block = 2 * rank

    for ell in range(depth, 0, -1):
        count = 1 << ell
        U_ell = np.empty((count, block, rank), dtype=np.float64)
        V_ell = np.empty((count, block, rank), dtype=np.float64)
        D_ell = np.empty((count, block, block), dtype=np.float64)

        for node in range(count):
            om = nodes_om[node]
            psi = nodes_psi[node]
            y = nodes_y[node]
            z = nodes_z[node]
            P = nullspace(om)
            Q = nullspace(psi)
            if P.shape[1] < rank or Q.shape[1] < rank:
                raise RuntimeError("sketch is not wide enough for block nullification")

            U = top_left(y @ P, rank)
            V = top_left(z @ Q, rank)
            first = (y - U @ (U.T @ y)) @ np.linalg.pinv(om)
            second = (z - V @ (V.T @ z)) @ np.linalg.pinv(psi)
            D = first + U @ (U.T @ second.T)
            if symmetric:
                D = 0.5 * (D + D.T)
            U_ell[node] = U
            V_ell[node] = V
            D_ell[node] = D

        U_levels[ell] = U_ell
        V_levels[ell] = V_ell
        D_levels[ell] = D_ell

        # Move the sketches from A^(ell+1) to A^(ell).  This also computes
        # the 2k-by-2k root sketch when ell == 1.
        parents = count // 2
        next_om = np.empty((parents, block, Omega.shape[1]), dtype=np.float64)
        next_psi = np.empty((parents, block, Psi.shape[1]), dtype=np.float64)
        next_y = np.empty((parents, block, Y.shape[1]), dtype=np.float64)
        next_z = np.empty((parents, block, Z.shape[1]), dtype=np.float64)
        for parent in range(parents):
            left = 2 * parent
            right = left + 1
            next_om[parent] = np.vstack(
                (V_ell[left].T @ nodes_om[left], V_ell[right].T @ nodes_om[right])
            )
            next_psi[parent] = np.vstack(
                (U_ell[left].T @ nodes_psi[left], U_ell[right].T @ nodes_psi[right])
            )
            next_y[parent] = np.vstack(
                (
                    U_ell[left].T @ (nodes_y[left] - D_ell[left] @ nodes_om[left]),
                    U_ell[right].T @ (nodes_y[right] - D_ell[right] @ nodes_om[right]),
                )
            )
            next_z[parent] = np.vstack(
                (
                    V_ell[left].T @ (nodes_z[left] - D_ell[left].T @ nodes_psi[left]),
                    V_ell[right].T @ (nodes_z[right] - D_ell[right].T @ nodes_psi[right]),
                )
            )
        nodes_om = list(next_om)
        nodes_psi = list(next_psi)
        nodes_y = list(next_y)
        nodes_z = list(next_z)

    D0_forward = nodes_y[0] @ np.linalg.pinv(nodes_om[0])
    if not symmetric and nodes_psi[0].shape[1]:
        D0_transpose = (nodes_z[0] @ np.linalg.pinv(nodes_psi[0])).T
        D0 = 0.5 * (D0_forward + D0_transpose)
    else:
        D0 = D0_forward
    if symmetric:
        D0 = 0.5 * (D0 + D0.T)

    return HSSFactors(
        D0=D0,
        U=[level for level in U_levels[1:] if level is not None],
        V=[level for level in V_levels[1:] if level is not None],
        D=[level for level in D_levels[1:] if level is not None],
    )


def apply_hss(factors: HSSFactors, X: np.ndarray, transpose: bool = False) -> np.ndarray:
    """Apply an HSS factorisation in near-linear time."""

    def recurse(level: int, vectors: np.ndarray) -> np.ndarray:
        if level == 0:
            return factors.D0.T @ vectors if transpose else factors.D0 @ vectors

        U = factors.U[level - 1]
        V = factors.V[level - 1]
        D = factors.D[level - 1]
        block = U.shape[1]
        reduced_parts = []
        for node in range(1 << level):
            part = vectors[node * block : (node + 1) * block]
            reduced_parts.append((U[node].T if transpose else V[node].T) @ part)
        inner = recurse(level - 1, np.vstack(reduced_parts))

        out = np.empty_like(vectors)
        rank = U.shape[2]
        for node in range(1 << level):
            part = vectors[node * block : (node + 1) * block]
            basis = V[node] if transpose else U[node]
            diagonal = D[node].T if transpose else D[node]
            out[node * block : (node + 1) * block] = (
                basis @ inner[node * rank : (node + 1) * rank]
                + diagonal @ part
            )
        return out

    return recurse(len(factors.U), X)


def materialize(factors: HSSFactors, rank: int) -> np.ndarray:
    current = factors.D0
    for level in range(len(factors.U)):
        U = factors.U[level]
        V = factors.V[level]
        D = factors.D[level]
        count = U.shape[0]
        output_block = 2 * rank
        next_matrix = np.empty((count * output_block, count * output_block), dtype=np.float64)
        for i in range(count):
            rows_in = slice(i * rank, (i + 1) * rank)
            rows_out = slice(i * output_block, (i + 1) * output_block)
            for j in range(count):
                cols_in = slice(j * rank, (j + 1) * rank)
                cols_out = slice(j * output_block, (j + 1) * output_block)
                next_matrix[rows_out, cols_out] = U[i] @ current[rows_in, cols_in] @ V[j].T
            next_matrix[rows_out, rows_out] += D[i]
        current = next_matrix
    return current


def exact_greedy_compress(A: np.ndarray, depth: int, rank: int) -> HSSFactors:
    """Rank-k greedy HSS compression from an explicitly materialized matrix."""
    current = A.copy()
    U_levels: list[np.ndarray | None] = [None] * (depth + 1)
    V_levels: list[np.ndarray | None] = [None] * (depth + 1)
    D_levels: list[np.ndarray | None] = [None] * (depth + 1)
    block = 2 * rank

    for ell in range(depth, 0, -1):
        count = 1 << ell
        U_ell = np.empty((count, block, rank), dtype=np.float64)
        V_ell = np.empty((count, block, rank), dtype=np.float64)
        D_ell = np.empty((count, block, block), dtype=np.float64)
        for node in range(count):
            start = node * block
            stop = start + block
            row_block = np.hstack((current[start:stop, :start], current[start:stop, stop:]))
            col_block = np.vstack((current[:start, start:stop], current[stop:, start:stop]))
            U_ell[node] = top_left(row_block, rank)
            V_ell[node] = top_right(col_block, rank)
            D_ell[node] = current[start:stop, start:stop]

        next_size = count * rank
        next_matrix = np.empty((next_size, next_size), dtype=np.float64)
        for i in range(count):
            rows_in = slice(i * block, (i + 1) * block)
            rows_out = slice(i * rank, (i + 1) * rank)
            for j in range(count):
                cols_in = slice(j * block, (j + 1) * block)
                cols_out = slice(j * rank, (j + 1) * rank)
                block_matrix = current[rows_in, cols_in]
                if i == j:
                    block_matrix = block_matrix - D_ell[i]
                next_matrix[rows_out, cols_out] = (
                    U_ell[i].T @ block_matrix @ V_ell[j]
                )
        U_levels[ell] = U_ell
        V_levels[ell] = V_ell
        D_levels[ell] = D_ell
        current = next_matrix

    return HSSFactors(
        D0=current,
        U=[level for level in U_levels[1:] if level is not None],
        V=[level for level in V_levels[1:] if level is not None],
        D=[level for level in D_levels[1:] if level is not None],
    )


def gaussian_sketch(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    return rng.standard_normal((rows, cols))


def acquire_sketches(
    oracle: Oracle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    N, k, budget = oracle.N, oracle.k, oracle.budget
    seed = (
        0x9E3779B97F4A7C15
        ^ N
        ^ (oracle.L << 17)
        ^ (k << 29)
        ^ budget
        ^ (int(os.environ.get("HSS_SEED", "0")) & ((1 << 64) - 1))
    ) & ((1 << 64) - 1)
    rng = np.random.default_rng(seed)

    probe_cols = 2 if budget >= 4 * k else 0
    if probe_cols:
        probe = gaussian_sketch(rng, N, probe_cols)
        forward_probe = oracle.query("matvec", probe)
        transpose_probe = oracle.query("rmatvec", probe)
        scale = max(
            float(np.linalg.norm(forward_probe)),
            float(np.linalg.norm(transpose_probe)),
            1e-300,
        )
        default_tol = 0.05 if budget <= 12 * k else 1e-7
        tolerance = float(os.environ.get("HSS_SYM_TOL", str(default_tol)))
        relative_asymmetry = float(np.linalg.norm(forward_probe - transpose_probe)) / scale
        symmetric = relative_asymmetry <= tolerance
        near_symmetric = relative_asymmetry <= 0.05
    else:
        probe = np.empty((N, 0), dtype=np.float64)
        forward_probe = np.empty((N, 0), dtype=np.float64)
        transpose_probe = np.empty((N, 0), dtype=np.float64)
        symmetric = False
        near_symmetric = False

    if symmetric:
        cols = max(2 * k + 1, budget - oracle.used)
    else:
        cols = max(2 * k + 1, (budget - oracle.used) // 2 + probe_cols)

    extra = max(0, cols - probe_cols)
    Omega_extra = gaussian_sketch(rng, N, extra)
    Y_extra = oracle.query("matvec", Omega_extra)
    Omega = np.hstack((probe, Omega_extra))
    Y = np.hstack((forward_probe, Y_extra))
    if symmetric:
        Psi = Omega
        Z = Y
    else:
        Psi_extra = gaussian_sketch(rng, N, extra)
        Z_extra = oracle.query("rmatvec", Psi_extra)
        Psi = np.hstack((probe, Psi_extra))
        Z = np.hstack((transpose_probe, Z_extra))
    return Omega, Y, Psi, Z, symmetric, near_symmetric


def main() -> None:
    line = sys.stdin.readline()
    if not line:
        raise EOFError("missing init message")
    init = json.loads(line)
    if init.get("op") != "init":
        raise ValueError("expected init message")
    oracle = Oracle(init)
    Omega, Y, Psi, Z, symmetric, near_symmetric = acquire_sketches(oracle)

    primary = reusable_factorization(Omega, Y, Psi, Z, oracle.L, oracle.k, symmetric)
    result = primary

    # A rank-2k auxiliary HSS with 4k leaves often resolves the nested spaces
    # much more accurately at the same query cost.  Accept it only when its
    # sketch residual confirms that it actually fits the observed directions.
    if oracle.L >= 1 and Omega.shape[1] >= 6 * oracle.k:
        auxiliary = reusable_factorization(
            Omega, Y, Psi, Z, oracle.L - 1, 2 * oracle.k, symmetric
        )
        fitted_forward = apply_hss(auxiliary, Omega)
        forward_residual = np.linalg.norm(Y - fitted_forward) / max(np.linalg.norm(Y), 1e-300)
        fitted_transpose = apply_hss(auxiliary, Psi, transpose=True)
        transpose_residual = np.linalg.norm(Z - fitted_transpose) / max(np.linalg.norm(Z), 1e-300)
        residual = max(forward_residual, transpose_residual)
        primary_fit_forward = apply_hss(primary, Omega)
        primary_fit_transpose = apply_hss(primary, Psi, transpose=True)
        primary_residual = max(
            np.linalg.norm(Y - primary_fit_forward) / max(np.linalg.norm(Y), 1e-300),
            np.linalg.norm(Z - primary_fit_transpose) / max(np.linalg.norm(Z), 1e-300),
        )
        relative_gain = residual / max(float(primary_residual), 1e-300)
        strong_auxiliary = residual <= 0.15
        comparable_auxiliary = 0.15 < residual <= 0.30 and 0.80 <= relative_gain <= 1.25
        if strong_auxiliary or comparable_auxiliary:
            if near_symmetric:
                weight = 1.0
            elif relative_gain <= 0.20:
                weight = 1.0
            elif relative_gain <= 0.50:
                weight = 0.75
            else:
                weight = 0.50
            dense_primary = materialize(primary, oracle.k)
            dense_auxiliary = materialize(auxiliary, 2 * oracle.k)
            dense_mixed = weight * dense_auxiliary + (1.0 - weight) * dense_primary
            result = exact_greedy_compress(dense_mixed, oracle.L, oracle.k)

    payload = {
        "op": "result",
        "D0": encode_array(result.D0),
        "U": [encode_array(level) for level in result.U],
        "V": [encode_array(level) for level in result.V],
        "D": [encode_array(level) for level in result.D],
    }
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
