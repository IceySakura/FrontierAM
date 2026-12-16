"""Small POD-augmented CG, after Carlberg, Forstall & Tuminaro (2016).

The previous solution coefficients weight consecutive groups of Krylov
directions. Both snapshots and their operator images are obtained for free
from successive iterates and residuals. Only the POD basis survives a solve.
"""
import json
from pathlib import Path

import numpy as np


def _pod(s, hs, metric, rank):
    """Snapshots are rows. Compress in the *completed* system's metric."""
    if metric == 'S':
        # Unit energy per snapshot before Euclidean POD favours slow modes.
        energies = np.einsum('ij,ij->i', s, hs)
        keep = energies > 1e-14 * max(0.0, energies.max())
        s[~keep] = 0.0
        s[keep] /= np.sqrt(energies[keep, None])
    s[0] *= 8
    if metric == 'E':
        hs[0] *= 8
        gram = s @ hs.T
    else:
        gram = s @ s.T
    lam, v = np.linalg.eigh((gram + gram.T) * 0.5)
    take = np.flatnonzero(lam > 1e-13 * max(lam[-1], 0.0))[::-1][:rank]
    return ((v[:, take] / np.sqrt(lam[take])).T @ s).T


class Solver:
    def __init__(self, dimension, metric, rank, phase_boost, mean_hvps):
        self.metric = metric
        self.rank = rank
        self.phase_boost = phase_boost
        self.mean_hvps = mean_hvps
        self.assigned = 0
        self.basis = np.empty((dimension, 0))
        # Solution, at most rank coarse corrections and seven Krylov blocks.
        self.snapshots = np.empty((rank + 8, dimension))
        self.images = np.empty_like(self.snapshots)

    def _allowance(self, context):
        steps = context['steps']
        remaining = steps - context['step']
        left = steps * self.mean_hvps - self.assigned
        allowance = left // remaining
        if self.phase_boost and context['phase_changed']:
            reserve = (remaining - 1) * (3 * self.mean_hvps // 4)
            allowance = min(left - reserve, 7 * allowance // 4)
        self.assigned += allowance
        return allowance

    def solve(self, hvp, b, context):
        allowance = self._allowance(context)
        width = 0 if context['phase_changed'] else min(self.basis.shape[1], allowance - 1)
        s, hs = self.snapshots, self.images
        if width:
            u = self.basis[:, :width]
            # One batch of current images; no previous-system HVP is reused.
            c = hvp(u) if width > 1 else hvp(u[:, 0])[:, None]
            gram = u.T @ c
            lam, v = np.linalg.eigh((gram + gram.T) * 0.5)
            keep = lam > 1e-13 * lam[-1]
            inv = (v[:, keep] / lam[keep]) @ v[:, keep].T
            dual = inv @ c.T
            q = inv @ (u.T @ b)
            x = u @ q
            r = b - c @ q
            np.multiply(q[:, None], u.T, out=s[1:width + 1])
            np.multiply(q[:, None], c.T, out=hs[1:width + 1])
        else:
            x, r = np.zeros_like(b), b.copy()

        # Augmented CG (Algorithm 1, identity preconditioner). Use one
        # reusable scratch vector for the projection and both axpys.
        p, tmp = np.empty_like(b), np.empty_like(b)
        stop = 1e-22 * (b @ b)
        rr = r @ r
        m, used = 1 + width, 0
        iters = allowance - width
        for shift in range(6, -1, -1):
            end = iters >> shift
            if end == used:
                continue
            if rr <= stop:
                break
            s[m], hs[m] = x, r
            while used < end and rr > stop:
                if used:
                    p *= rr / last_rr
                    p += r
                else:
                    p[:] = r
                if width:
                    np.dot(u, dual @ r, out=tmp)
                    p -= tmp
                hp = hvp(p)
                alpha = rr / (p @ hp)
                np.multiply(p, alpha, out=tmp)
                x += tmp
                np.multiply(hp, alpha, out=tmp)
                r -= tmp
                last_rr, rr = rr, r @ r
                used += 1
            # Aggregated weighted directions and their images, not just
            # the two iterates: H(x_end - x_start) = r_start - r_end.
            np.subtract(x, s[m], out=s[m])
            hs[m] -= r
            m += 1
        if context['step'] + 1 < context['steps']:
            s[0] = x
            hs[0] = b - r
            self.basis = _pod(s[:m], hs[:m], self.metric, self.rank)
        return x, {'allowance': allowance, 'refresh_hvps': width,
                   'iterations': used, 'hvps': width + used}


def make_solver(dimension, seed, options):
    config = json.loads(Path(__file__).with_name('config.json').read_text())
    return Solver(dimension, **config)
