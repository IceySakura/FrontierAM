#!/usr/bin/env python3
"""Strict Galerkin AMG reference, built only from the protocol's matrix and budgets."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from cycle import Plan, Probe, metadata, schedules
from reduction import Parameters, canonical, capped_level, hierarchy


PROFILES = (
    # theta, Jacobi steps, max row width, relative drop, candidate relaxation
    Parameters(0.523, 9, 3, 0.12, 4),
    Parameters(0.523, 9, 3, 0.12, 4, degree_ties=True),
    Parameters(0.515, 8, 3, 0.08, 5, coarse_dominance=0.56),
    Parameters(0.530, 7, 4, 0.10, 6, degree_ties=True, coarse_dominance=0.54, aggressive=True),
)


def default_profiles(budget):
    base, degree, _, aggressive = PROFILES
    balanced = replace(base, balance=0.25, degree=7)
    balanced_half = replace(degree, balance=0.50, degree=6, drop=0.15)
    menu = (base, balanced, balanced_half)
    return (aggressive,) + menu if budget <= 7.5 else menu


def build_hierarchy(A, cap, budget, setup_s=2.60, profiles=None, refine=True):
    """Choose parameters of the same AMGr method by probing the supplied A."""
    profiles = default_profiles(budget) if profiles is None else profiles
    start = time.monotonic()
    deadline = start + setup_s
    screening_deadline = start + 0.62 * setup_s
    candidates = []
    built = None
    for params in profiles:
        now = time.monotonic()
        if now >= screening_deadline:
            break
        try:
            setup_end = deadline if built is None else min(screening_deadline, now + 0.85)
            levels, transfers, roots = hierarchy(A, cap, budget, params, setup_end)
            probe = Probe(levels, transfers, roots, budget)
            if built is None:
                nu, ga = schedules(levels, transfers, budget, brief=True)[0]
                built = (probe, Plan("rcm", 1.26, 1.0, nu, ga))
            score, plan = probe.screen(screening_deadline)
        except (ValueError, RuntimeError, TimeoutError, np.linalg.LinAlgError):
            continue
        candidates.append((score, plan, probe))

    if not candidates:
        if built is not None:
            probe, plan = built
            return _pack(probe.transfers, probe.order(plan.ordering), plan)
        if A.shape[0] <= cap:
            return _pack([], [], Plan("rcm", 1.0, 1.0, (), ()))
        C, P, Ac = capped_level(A, cap, int(budget * A.nnz), profiles[0])
        probe = Probe([A, Ac], [P], [C], budget)
        nu, gamma = schedules(probe.levels, probe.transfers, budget, brief=True)[-1]
        plan = Plan("rcm", 1.18, 1.0, nu, gamma)
        return _pack([P], probe.order(plan.ordering), plan)

    ranked = sorted(candidates, key=lambda x: x[0])
    best = ranked[0]
    if refine:
        confirmed = []
        for _, plan, probe in ranked[:2]:
            try:
                confirmed.append((probe.condition(plan, 26, deadline=deadline), plan, probe))
            except TimeoutError:
                break
        if confirmed:
            best = min(confirmed, key=lambda x: x[0])
        _, plan, probe = best
        _, tuned = probe.refine(plan, deadline - 0.07)
        try:
            base = probe.condition(plan, 26, deadline=deadline)
            score = probe.condition(tuned, 26, deadline=deadline)
            if score < base:
                best = (score, tuned, probe)
        except TimeoutError:
            pass
    _, plan, probe = best
    return _pack(probe.transfers, probe.order(plan.ordering), plan)


def _pack(transfers, perms, plan):
    out = {"num_levels": np.int64(len(transfers)),
           "meta_json": np.array(json.dumps({"levels": metadata(plan)}, separators=(",", ":")))}
    for lv, (P, p) in enumerate(zip(transfers, perms)):
        out[f"P_{lv}_shape"] = np.asarray(P.shape, dtype=np.int64)
        out[f"P_{lv}_data"] = P.data
        out[f"P_{lv}_indices"] = P.indices
        out[f"P_{lv}_indptr"] = P.indptr
        out[f"perm_{lv}"] = np.ascontiguousarray(p, dtype=np.int32)
    return out


def main(argv):
    if len(argv) != 3:
        raise SystemExit(f"Usage: {argv[0]} input.npz output.npz")
    with np.load(argv[1], allow_pickle=False) as z:
        A = canonical(sp.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]), shape=tuple(z["A_shape"])))
        cap = int(z["n_coarse_max"])
        budget = float(z["gamma_max"])
        time_limit = float(z["time_limit_s"])
    out = build_hierarchy(A, cap, budget, setup_s=max(0.05, min(2.60, time_limit - 0.4)))
    np.savez(argv[2], **out)


if __name__ == "__main__":
    main(sys.argv)
