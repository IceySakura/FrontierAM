"""Adaptive Gaussian cubature from a point-value oracle."""

import sys

import numpy as np
from scipy.linalg import null_space

from boundaries import binary_cubature
from cubature_protocol import Session
from importance import rare_cubature, rare_probes
from jumps import common_jump_cubature, scan_rays
from kinks import acquire_hinge
from numerics import (gradient_design, normals, reflection_pilot, rotation,
                      sample_reflected, sample_rotated)
from slices import acquire_slice


def solve(session, rng, adaptive, x, y):
    zeros = y == 0.
    option = np.min(y) >= 0. and np.mean(zeros) > .03
    d = session.d
    cv = None
    subspace = None
    if len(y) == 1024 and session.remaining >= 14500:
        if np.unique(y).size == 2 and option:
            estimate = binary_cubature(session, adaptive, x, y)
            if estimate is not None:
                return estimate
        elif not option:
            pilot = rare_probes(session, adaptive, x, y)
            if pilot is not None:
                estimate = rare_cubature(session, adaptive, x, y, pilot)
                if estimate is not None:
                    return estimate
            else:
                scan = scan_rays(session,adaptive)
                estimate = common_jump_cubature(session, adaptive, x, y, scan)
                if estimate is not None:
                    return estimate
                cv, subspace = acquire_hinge(session, adaptive, x, y, scan)
    if option:
        indexes = np.flatnonzero(~zeros)
        if len(indexes):
            central = np.argsort(y[indexes])
            indexes = indexes[central[:max(10, int(.92 * len(central)))]]
    else:
        low, high = np.quantile(y, [.012, .988])
        indexes = np.flatnonzero((y >= low) & (y <= high))
    m = min(len(indexes), max(18, min(38, 1600 // (d + 1))),
            session.remaining // (4 * (d + 1)))
    if option and np.unique(y).size <= 2:
        m = 0
    g = np.empty((0, d))
    xg = np.empty((0,d))
    if m:
        select = rng.choice(indexes, size=m, replace=False)
        xg = x[select]
        _, g = gradient_design(session, xg)
        if cv is not None:
            g -= cv.gradient(xg)
    if cv is None and not option:
        cv = acquire_slice(session, adaptive, subspace, x, y, xg, g)
        if cv is not None:
            g -= cv.gradient(xg)
    if cv is None:
        basis = rotation(x, y, g, option=option)
        pair = (option and len(g) and .28 < (~zeros).mean() < .86 and
                reflection_pilot(session,adaptive,x,y,basis,1))
        v = (sample_reflected(session,rng,basis,1,option=option) if pair else
             sample_rotated(session,rng,basis,option=option))
        return float(y.mean()) if v is None else v
    else:
        basis = rotation(x, y-cv(x), g, option=option)
        if hasattr(cv,"coeff"):
            V=cv.axes
            C=null_space(V.T)
            k=V.shape[1]
            order = rotation(x@C,y-cv(x),g@C)
            B = np.column_stack((V,C@order))
            pair = reflection_pilot(session,adaptive,x,y,B,k,model=cv)
        else:
            pair = False
        v = (sample_reflected(session,rng,B,k,model=cv) if pair else
             sample_rotated(session,rng,basis,option=option,transform=lambda x,v: v-cv(x)))
        return float(y.mean()) if v is None else v + cv.mean


def main():
    session = Session()
    # Independent streams keep the production nets separate from adaptive pilots.
    pilot_rng = np.random.default_rng([session.seed, 4109])
    rng = np.random.default_rng([session.seed, 6593])
    adaptive = np.random.default_rng([session.seed, 8401])
    n = min(1024, session.budget)
    x = normals(pilot_rng, n, session.d)
    y = session.query(x)
    estimate = float(y.mean())
    if y.size >= 64 and session.remaining >= 512:
        try:
            candidate = solve(session, rng, adaptive, x, y)
            if np.isfinite(candidate):
                estimate = candidate
        except Exception as exc:
            # Geometry and regression branches are optional; the standard
            # Gaussian pilot remains a valid estimate on a numerical failure.
            print(f"cubature fallback: {exc}", file=sys.stderr)
    session.result(estimate)


if __name__ == "__main__":
    main()
