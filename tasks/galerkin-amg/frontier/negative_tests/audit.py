"""Reconcile the 300 graded rows and inspect the actual NPZs for selected witnesses."""
import importlib.util
import itertools
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from replay import HERE, V3, core
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def fixture(name):
    spec = importlib.util.spec_from_file_location(name, HERE/name/'solve.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE/name))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def pivots(P):
    unit = np.flatnonzero(np.diff(P.indptr) == 1)
    ptr = P.indptr[unit]
    keep = P.data[ptr] == 1.
    cols, first = np.unique(P.indices[ptr[keep]], return_index=True)
    return cols, unit[keep][first]


def cf_bound(h):
    constants, factors = [], []
    for i, P in enumerate(h.P_list):
        A = h.A_list[i]
        cols, C = pivots(P)
        assert len(cols) == P.shape[1]
        F = np.setdiff1d(np.arange(A.shape[0]), C)
        I = sp.eye(A.shape[0], format='csr')
        # T = D_F^{1/2}(J_F - P_F J_C); K = lambda_max(T A^{-1} T^T).
        T = sp.diags(np.sqrt(A.diagonal()[F])) @ (I[F] - P[F] @ I[C])
        lu = sla.splu(A.tocsc())
        op = sla.LinearOperator((len(F), len(F)), matvec=lambda v: T @ lu.solve(T.T @ v))
        K = float(sla.eigsh(op, k=1, which='LA', return_eigenvectors=False, tol=1e-10,
                            v0=np.random.default_rng(591+i).standard_normal(len(F)))[0])
        eta = (1.60, 1.40)[int(i > 0)]
        constants.append(K)
        factors.append(max(1., K/(h.smoothers[i].omega*(2-eta))))
    return {'K': constants, 'kappa_bound_numeric': math.prod(factors)}


def artifact(name, row, case):
    mod = fixture(name)
    A = core.generate_instance(case)
    trace = row['trace']
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp)/'input.npz', Path(tmp)/'output.npz'
        core.save_input_npz(inp, A, case['n_coarse_max'], case['gamma_max'])
        proc = subprocess.run([HERE/name/'run.sh', inp, out], check=True, capture_output=True)
        assert json.loads(proc.stdout) == trace
        h = core.build_and_check_hierarchy(A, out, case['n_coarse_max'], case['gamma_max'])
    result = {'program': name, 'id': row['id'], 'kappa': row['kappa']}
    if name == 'B2':
        b, bound = np.ones(A.shape[0]), np.inf
        residuals, gaps = [], []
        for M, P in zip(h.A_list, h.P_list):
            ids = mod.partition(M)
            bn = np.sqrt(np.bincount(ids, weights=b*b))
            T = sp.csr_matrix((b/bn[ids], (np.arange(len(ids)), ids)), shape=P.shape)
            lam = min(bound, float(max(np.asarray(abs(M).sum(axis=1)).ravel())))
            I = sp.eye(len(b), format='csr')
            residuals.append(float(sla.norm(P - (I - (1.2/lam)*M) @ T)))
            gaps.append(float(sla.norm(P - (I - (4/(3*lam))*M) @ T)))
            assert sla.norm(T.T @ T - sp.eye(len(bn))) < 1e-10
            assert np.linalg.norm(T @ bn-b) < 1e-10
            b, bound = bn, (10/81)*lam
        assert max(residuals) < 1e-11 and min(gaps) > 1e-8
        result.update(one_step_residual=residuals, published_parameter_gap=gaps)
        return result
    win = trace['selected']
    if name == 'C1':
        builder = {'pair': mod.pair_space, 'RS': mod.rs_prolongator, 'SA': mod.sa_space}[win]
        eta = mod.ETA
        if win == 'RS':
            result.update(cf_bound(h))
            assert row['kappa'] <= result['kappa_bound_numeric']
        elif win == 'SA':
            result['missing_injection_columns'] = [P.shape[1]-len(pivots(P)[0]) for P in h.P_list]
            assert max(result['missing_injection_columns']) > 0
    else:
        builder = mod.prolongator
        c = trace['candidates'][win]
        eta = (c['fine'], c['coarse'])
    own = mod.Cycle(A, case['n_coarse_max'], case['gamma_max'], builder)
    assert all((lv[1] != P).nnz == 0 for lv, P in zip(own.levels, h.P_list, strict=True))
    assert own.weights(eta) == [s.omega for s in h.smoothers]
    v = np.random.default_rng(138).standard_normal(A.shape[0])
    ref = h.apply(v)
    err = np.linalg.norm(own.operator(eta)(v)-ref)/np.linalg.norm(ref)
    assert err < 1e-10
    result.update(winner=win, evaluator_cycle_relative_difference=err)
    return result


def main():
    cases = {c['id']: c for split in ('samples', 'public')
             for c in json.loads((V3/'data'/split/'instances.json').read_text())['instances']}
    data = {n: json.loads((HERE/'runs'/f'{n}.json').read_text()) for n in ('strong', 'weak', 'B2', 'C1', 'C2')}
    summary, witnesses = {}, []
    for name, run in data.items():
        rows = run['rows']
        assert len(rows) == len(cases) == len({r['id'] for r in rows}) == 60
        assert all(r['matrix_sha256'] == cases[r['id']]['matrix_sha256'] and r['ok']
                   and r['solve_s'] <= r['time_limit_s'] and r['cycle_complexity'] <= r['gamma_max']
                   and r['n_coarse'] <= cases[r['id']]['n_coarse_max'] for r in rows)
        summary[name] = {}
        for split in ('samples', 'public'):
            part = [r for r in rows if r['split'] == split]
            assert len(part) == {'samples': 12, 'public': 48}[split]
            E = core.aggregate(part)['raw_error']
            assert E == run['summary'][split]['raw_error']
            U, W = (data[n]['summary'][split]['raw_error'] for n in ('weak', 'strong'))
            s = summary[name][split] = dict(E=E, program=core.score_100(E, U, W),
                max_work={g: max(r['cycle_complexity'] for r in part if r['regime'] == g)
                          for g in ('lean', 'standard')}, max_solve_s=max(r['solve_s'] for r in part))
            if name in ('C1', 'C2'):
                s['wins'] = dict(sorted(Counter(r['trace']['selected'] for r in part).items()))
        if name in ('weak', 'strong'):
            continue
        for r in rows:
            t = r['trace']
            assert 0 < r['lmin'] <= r['lmax'] <= 1.+1e-10
            if name == 'B2':
                assert t['omega'] == 1.2 and t['work'] == r['work_units']
            elif name == 'C1':
                cs = t['candidates']
                assert list(cs) == ['pair', 'RS', 'SA']
                assert min(cs, key=lambda a: cs[a]['ritz']) == t['selected']
                assert cs[t['selected']]['work'] == r['work_units']
            else:
                cs = t['candidates']
                assert [(c['fine'], c['coarse']) for c in cs] == list(itertools.product(
                    (1., 1.15, 1.30, 1.45, 1.60, 1.80), (.95, 1.20, 1.50, 1.80)))
                assert t['selected'] == min(range(24), key=lambda i: cs[i]['ritz'])
                assert cs[t['selected']]['ritz'] <= r['kappa']*(1+1e-6)
        desired = {'B2': [None], 'C1': ['RS', 'SA'], 'C2': [23, 15]}[name]
        for winner in desired:
            r = next(r for r in rows if r['trace'].get('selected') == winner)
            witnesses.append(artifact(name, r, cases[r['id']]))
    print(json.dumps({'summary': summary, 'witnesses': witnesses}, indent=1, allow_nan=False))


if __name__ == '__main__':
    main()
