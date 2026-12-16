"""Chronological seed CG and joint Galerkin correction for changing SPD systems.

The chronological window holds solutions and optional terminal CG increments.
Images are always computed under the current operator.  See ../SELECTION.md.
"""
import json
from pathlib import Path

import numpy as np


def inverse(gram, tolerance):
    """Rank-revealing inverse in unit-diagonal coordinates."""
    diagonal = gram.diagonal()
    scale = np.zeros_like(diagonal)
    good = diagonal > 0
    scale[good] = 1.0 / np.sqrt(diagonal[good])
    normalized = (gram + gram.T) * (0.5 * scale[:, None] * scale)
    values, vectors = np.linalg.eigh(normalized)
    keep = values > tolerance * max(0.0, values[-1])
    transform = scale[:, None] * vectors[:, keep]
    return (transform / values[keep]) @ transform.T


class Solver:
    def __init__(self, dimension, n, method, window=1, boost=2, predictor='last',
                 blocks=8, extra=0, tolerance=1.e-10, trace=False):
        self.n, self.method, self.window = n, method, window
        self.boost, self.predictor = boost, predictor
        self.blocks, self.extra = blocks, extra
        self.tolerance, self.trace = tolerance, trace
        self.used = 0
        self.history = []
        self.tails = []
        # Contiguous rows for projection. A single terminal seed only needs
        # one rolling checkpoint; no long Krylov basis or images of it.
        self.rolling = method == 'aug' and extra == 1
        self.capacity = window + extra + (blocks or 2*n)
        width = window + extra + 1 if self.rolling else self.capacity
        self.basis = np.empty((width, dimension))
        self.images = np.empty_like(self.basis)
        self.p = np.empty(dimension)
        self.tmp = np.empty_like(self.p)

    def allowance(self, context):
        left = self.n * context['steps'] - self.used
        steps = context['steps'] - context['step']
        share = left // steps
        if context['phase_changed']:
            reserve = (steps - 1) * (self.n // 2)
            share = min(left - reserve, int(self.boost * share))
        return share

    def predict(self, b, width):
        weights = np.zeros(width)
        weights[0] = 1.0
        if self.predictor == 'corr':
            old = self.history[0][1]
            weights[0] = np.clip((old @ b) / (old @ old), -1.5, 1.5)
        elif self.predictor == 'slope' and width > 1 and len(self.history) > 1:
            delta = self.history[0][1] - self.history[1][1]
            if delta @ delta > 0:
                beta = np.clip((b - self.history[0][1]) @ delta / (delta @ delta), -1., 1.)
                weights[:2] = 1.0 + beta, -beta
        elif self.predictor == 'ls':
            rhs = np.stack([v for _, v in self.history[:width]])
            w = inverse(rhs @ rhs.T, self.tolerance) @ (rhs @ b)
            if w @ w <= 4.0:
                weights[:len(w)] = w
        return weights

    def solve(self, hvp, b, context):
        quota = self.allowance(context)
        if context['phase_changed']:
            self.history.clear()
            self.tails.clear()
        recycle = [x for x, _ in self.history] + self.tails
        k = min(len(recycle), quota - 1, 64)
        v, av = self.basis, self.images
        dual = None
        if k:
            v[:k] = recycle[:k]
            if k == 1:
                av[0] = hvp(v[0])
            else:
                av[:k] = hvp(np.ascontiguousarray(v[:k].T)).T
            if self.method == 'aug':
                # Galerkin start and a fixed projector onto span(V)^{perp_H}.
                inv = inverse(v[:k] @ av[:k].T, self.tolerance)
                weights = inv @ (v[:k] @ b)
                dual = inv @ av[:k]
            else:
                weights = self.predict(b, k)
            x = v[:k].T @ weights
            r = b - av[:k].T @ weights
        else:
            x, r = np.zeros_like(b), b.copy()

        rr = initial = r @ r
        norm2 = b @ b
        target = 1.e-22 * norm2
        p, tmp = self.p, self.tmp
        total = quota - k
        # Endpoints of contiguous Krylov intervals. Save only their net moves.
        late = self.method == 'joint' and k > 0
        count = min(total, self.blocks or total, self.capacity - k) if late or self.extra else 1
        done, m = 0, k
        previous = 1.
        for j in range(1, count + 1):
            if rr <= target:
                break
            if self.rolling:
                v[k] = x
                m = k + 1
            elif late or self.extra:
                v[m], av[m] = x, r
            end = total * j // count
            while done < end and rr > target:
                if done:
                    p *= rr / previous
                    p += r
                else:
                    p[:] = r
                if dual is not None:
                    np.dot(v[:k].T, dual @ r, out=tmp)
                    p -= tmp
                ap = hvp(p)
                done += 1
                curvature = p @ ap
                if not curvature > 0.:
                    break
                alpha = rr / curvature
                np.multiply(p, alpha, out=tmp)
                x += tmp
                np.multiply(ap, alpha, out=tmp)
                r -= tmp
                previous, rr = rr, r @ r
            if not self.rolling and (late or self.extra):
                np.subtract(x, v[m], out=v[m])
                av[m] -= r
                m += 1
            if done and not curvature > 0.:
                break

        if late and rr > target:
            # x is in span(V).  Refit in that entire space with H_t, not H_{t-1}.
            # The residual form retains small corrections near convergence.
            gram = v[:m] @ av[:m].T
            delta = inverse(gram, self.tolerance) @ (v[:m] @ r)
            x += v[:m].T @ delta
            r -= av[:m].T @ delta
        self.used += k + done
        if self.trace:
            old = self.history[0][1] if self.history else None
            corr = (old @ b) / np.sqrt((old @ old) * norm2) if old is not None else 0
            print(f"step {context['step']:2d} phase {context['phase']} "
                  f"kappa {context['L']/context['mu']:.4g} corr {corr:.6g} "
                  f"n {k+done} residual {np.sqrt(initial/norm2):.4g} -> "
                  f"{np.sqrt((r @ r)/norm2):.4g} energy {b @ x / norm2:.4g}")
        self.history.insert(0, (x, b))
        del self.history[self.window:]
        if self.extra:
            if self.rolling:
                self.tails = [x - v[k]] if m > k else []
            else:
                self.tails = [row.copy() for row in v[max(k, m-self.extra):m]]
        return x, {'hvps': k + done, 'refreshed': k, 'cg': done}


def make_solver(dimension, seed, options):
    config = json.loads(Path(__file__).with_name('config.json').read_text())
    return Solver(dimension, **config)
