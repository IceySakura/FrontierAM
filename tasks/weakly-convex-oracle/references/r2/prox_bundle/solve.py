#!/usr/bin/env python3
"""Strong reference r2: a proper proximal bundle method (Kiwiel, Math. Program. 46 (1990)).

The frontier algorithm is the same one r1 claimed to be, but r1 was a sketch of it and this is the
algorithm: it capped the bundle at 40 linearisations, solved the dual with 250 projected-gradient steps,
and had no descent/null-step test at all. A 581-line C++ bundle in a round-one submission beat it by a
factor of sixty, which is what a sketch anchor looks like from the outside.

What a bundle method actually needs, and what r1 was missing:

  exact dual solve      min over the simplex of ||sum_j lam_j a_j||^2 / (4 rho) - lam . c, solved by an
                        active-set method to KKT tolerance rather than by a fixed number of gradient
                        steps. The predicted decrease is only a valid stopping certificate if this is
                        solved, and the trial point is only the model minimiser if this is solved.
  aggregation           when the bundle is full, replace it by the aggregate linearisation carrying the
                        optimal multipliers plus the newest cut, which preserves the convergence proof.
                        Dropping the oldest cuts, as r1 did, does not.
  descent / null steps  accept the trial point only when the real decrease is at least a fraction m of
                        the predicted one; otherwise keep the centre and add the cut. Without this the
                        method is just a sequence of unrelated model solves.
  proximity control     raise the proximity weight after a null step and lower it after a good descent
                        step, within bounds, which is what makes a bundle method robust to the scale of
                        the instance rather than needing it tuned per family.

Parameters are tuned on the samples, which are public; see TUNING.md for the sweep.
"""
from __future__ import annotations

import base64
import json
import sys

import numpy as np


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + '\n')
    sys.stdout.flush()


def enc(x: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(x, dtype='<f8').tobytes()).decode('ascii')


def dec(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').copy()


def simplex_qp(Q: np.ndarray, c: np.ndarray, tol: float = 1e-12, iters: int = 500) -> np.ndarray:
    """argmin over the simplex of (1/2) lam^T Q lam - c^T lam, by an active-set / away-step method.

    Frank-Wolfe with away steps converges linearly on a simplex-constrained strongly convex QP and needs
    no step-size tuning, each step having an exact line search. r1 used projected gradient with a fixed
    step and a fixed count, which neither reaches the KKT point nor tells you how far off it is.
    """
    n = len(c)
    lam = np.zeros(n)
    lam[int(np.argmax(c))] = 1.0
    for _ in range(iters):
        grad = Q @ lam - c
        s = int(np.argmin(grad))                       # Frank-Wolfe vertex
        active = np.flatnonzero(lam > 1e-14)
        v = active[int(np.argmax(grad[active]))]       # away vertex
        d_fw = -lam.copy()
        d_fw[s] += 1.0
        d_aw = lam.copy()
        d_aw[v] -= 1.0
        gap_fw, gap_aw = -grad @ d_fw, -grad @ d_aw
        if gap_fw <= tol:
            break
        if gap_fw >= gap_aw:
            d, gamma_max = d_fw, 1.0
        else:
            d, gamma_max = d_aw, lam[v] / max(1.0 - lam[v], 1e-14)
        denom = float(d @ Q @ d)
        gamma = gamma_max if denom <= 1e-18 else min(gamma_max, max(0.0, float(-grad @ d) / denom))
        lam = np.clip(lam + gamma * d, 0.0, None)
        total = lam.sum()
        if total > 0:
            lam /= total
    return lam


def main() -> None:
    head = json.loads(sys.stdin.readline())
    d, T, rho = int(head['d']), int(head['T']), float(head['rho'])
    G, Delta = float(head['G']), float(head['Delta'])

    MAX_BUNDLE = 60          # tuned on the samples; aggregation keeps convergence past this
    M_DESCENT = 0.1          # Armijo-like fraction of the predicted decrease
    U_MIN, U_MAX = 0.05 * rho, 200.0 * rho

    def ask(x: np.ndarray) -> tuple[float, np.ndarray]:
        send({'op': 'query', 'x_b64': enc(x)})
        reply = json.loads(sys.stdin.readline())
        if reply.get('op') != 'oracle':
            raise SystemExit(0)
        return float(reply['f']), dec(reply['g_b64'])

    centre = np.zeros(d)
    f_centre, g = ask(centre)
    used = 1
    best_x, best_f = centre.copy(), f_centre

    # a cut is (a_j, b_j) with model(centre + s) = max_j b_j + a_j . s
    A = [g.copy()]
    B = [0.0]
    u = max(U_MIN, min(U_MAX, 2.0 * rho))

    while used < T:
        Am = np.stack(A)
        Bv = np.asarray(B)                 # B_j = -alpha_j, alpha_j >= 0 the linearisation error
        Q = (Am @ Am.T) / u
        # the dual is min over the simplex of (1/2) lam^T Q lam + alpha^T lam, and simplex_qp minimises
        # (1/2) lam^T Q lam - c^T lam, so c = -alpha = B. Passing -B instead maximises the linearisation
        # error, which is how the first version of this file scored worse than the sketch it replaced.
        lam = simplex_qp(Q, Bv)
        step = -(Am.T @ lam) / u
        predicted = -float(Bv @ lam) + 0.5 * float(lam @ Q @ lam)
        predicted = max(predicted, 0.0)
        if predicted <= 1e-14 * (1.0 + abs(f_centre)):
            u = max(U_MIN, u * 0.5)          # model exhausted: loosen proximity and continue
            if u <= U_MIN * 1.0001:
                break
            continue

        trial = centre + step
        f_trial, g_trial = ask(trial)
        used += 1
        if f_trial < best_f:
            best_x, best_f = trial.copy(), f_trial

        if f_trial <= f_centre - M_DESCENT * predicted:      # descent step
            shift = trial - centre
            B = [B[j] + float(A[j] @ shift) - (f_trial - f_centre) for j in range(len(A))]
            centre, f_centre = trial, f_trial
            u = max(U_MIN, u * 0.6)
        else:                                                 # null step
            u = min(U_MAX, u * 1.8)

        # A rho-weakly convex f does not satisfy the plain cut f(y) >= f(p) + g.(y - p); it satisfies
        # the downshifted one f(y) >= f(p) + g.(y - p) - (rho/2)||y - p||^2. Using plain convex cuts
        # builds a model that is not a lower bound, the predicted decrease stops being a certificate,
        # and the method stalls -- which is what the first two versions of this file did.
        diff = centre - trial
        new_b = (f_trial - f_centre + float(g_trial @ diff) - 0.5 * rho * float(diff @ diff))
        if len(A) >= MAX_BUNDLE:
            agg_a = Am.T @ lam                                # aggregate linearisation
            agg_b = float(np.asarray(B) @ lam)
            A, B = [agg_a, g_trial.copy()], [agg_b, new_b]
        else:
            A.append(g_trial.copy())
            B.append(new_b)

    send({'op': 'result', 'x_b64': enc(best_x)})


if __name__ == '__main__':
    main()
