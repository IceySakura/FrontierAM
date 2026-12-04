"""blackbox-cubature v4-r2 strong reference: per-dimension choice among human-literature cubature methods."""
import json
import os
import sys

import numpy as np

from baselines import gauss_tensor, hcubature, pcubature, qmc_mean, qreg
from qmc import ho_dnb2, lattice_periodized, median_lattice, median_random_net
from adaptive import dcuhre_gm7, gk_adaptive, hp_adaptive, stroud_h5
from sparse_grids import dim_adaptive_sg, spatially_adaptive_sg
from regression import qreg_omp, qreg_omp_cf, qreg_press_iso, qreg_ridge
from kernel_quadrature import bq_anova, bq_ard_product, bq_fast_lattice, bq_select, bq_sobolev
from hybrid import cv_strat
from rule_v2 import bq_ard_custom, bq_m72, bq_portfolio, bq_twoscale, hp_probe, qreg_ridge_v2
from rule_v3 import bq_anova_custom, bq_m72_custom, bq_portfolio_v2, hp_gp31

CONFIG = {
    '2': 'gauss-tensor',
    '3': 'bq-m52-p2',
    '5': 'bq-anova-m32-p2',
    '8': 'bq-port-mle-v2',
}  # ../SELECTION.md (Rule v1..v3)
if os.environ.get('R4_CONFIG'):
    CONFIG = json.loads(os.environ['R4_CONFIG'])


def estimate(f, d: int, budget: int, seed: int, method: str) -> float:
    # Family 0: existing v4 baselines
    if method == 'pcubature':
        return pcubature(f, d, budget)
    if method == 'hcubature':
        return hcubature(f, d, budget)
    if method == 'gauss-tensor':
        return gauss_tensor(f, d, budget)
    if method in ('dnb2', 'halton', 'lattice'):
        return qmc_mean(f, d, budget, seed, method)
    if method == 'lattice-baker':
        return qmc_mean(f, d, budget, seed, 'lattice', 'baker')
    if method in ('qreg-1', 'qreg-2', 'qreg-3', 'qreg-4', 'qreg-cv'):
        return qreg(f, d, budget, seed, method.split('-', 1)[1])

    # Family 1: Higher-order, periodized, and median QMC
    if method == 'ho-dnb2-a2':
        return ho_dnb2(f, d, budget, seed, alpha=2)
    if method == 'ho-dnb2-a3':
        return ho_dnb2(f, d, budget, seed, alpha=3)
    if method in ('lattice-sin1', 'lattice-sin2', 'lattice-poly3'):
        return lattice_periodized(f, d, budget, seed, method.split('-', 1)[1])
    if method == 'med-lattice-baker-r15':
        return median_lattice(f, d, budget, seed, 'baker', reps=15)
    if method == 'med-lattice-sin1-r15':
        return median_lattice(f, d, budget, seed, 'sin1', reps=15)
    if method == 'med-lattice-sin2-r15':
        return median_lattice(f, d, budget, seed, 'sin2', reps=15)
    if method == 'med-rnet-r15':
        return median_random_net(f, d, budget, seed, reps=15)
    if method == 'med-rnet-r7':
        return median_random_net(f, d, budget, seed, reps=7)

    # Family 2: h-adaptive and hp-adaptive cubature
    if method.startswith('gk-h-k'):
        rest = method[len('gk-h-k'):]
        m_str, split_mode = rest.split('-', 1)
        return gk_adaptive(f, d, budget, seed, int(m_str), split_mode)
    if method == 'dcuhre-gm7':
        return dcuhre_gm7(f, d, budget)
    if method == 'stroud-h5':
        return stroud_h5(f, d, budget)
    if method == 'hp-gp-t015':
        return hp_adaptive(f, d, budget, seed, 'gp', 0.15)
    if method == 'hp-gp-t030':
        return hp_adaptive(f, d, budget, seed, 'gp', 0.30)
    if method == 'hp-cc-t015':
        return hp_adaptive(f, d, budget, seed, 'cc', 0.15)
    if method == 'hp-cc-t030':
        return hp_adaptive(f, d, budget, seed, 'cc', 0.30)

    # Family 3: Dimension-adaptive and spatially adaptive sparse grids
    if method == 'sg-gp-int-w10':
        return dim_adaptive_sg(f, d, budget, 'gp', 'int', 1.0)
    if method == 'sg-gp-surp-w10':
        return dim_adaptive_sg(f, d, budget, 'gp', 'surp', 1.0)
    if method == 'sg-gp-surp-w09':
        return dim_adaptive_sg(f, d, budget, 'gp', 'surp', 0.9)
    if method == 'sg-cc-surp-w10':
        return dim_adaptive_sg(f, d, budget, 'cc', 'surp', 1.0)
    if method == 'sg-cc-surp-w09':
        return dim_adaptive_sg(f, d, budget, 'cc', 'surp', 0.9)
    if method == 'sg-leja-surp-w10':
        return dim_adaptive_sg(f, d, budget, 'leja', 'surp', 1.0)
    if method == 'sg-leja-surp-w09':
        return dim_adaptive_sg(f, d, budget, 'leja', 'surp', 0.9)
    if method == 'sg-trap-surp-w10':
        return dim_adaptive_sg(f, d, budget, 'trap', 'surp', 1.0)
    if method == 'sasg-lin':
        return spatially_adaptive_sg(f, d, budget, modified=False)
    if method == 'sasg-modlin':
        return spatially_adaptive_sg(f, d, budget, modified=True)

    # Family 4: Regularized and sparse quasi-regression control variates
    if method == 'qreg-press-iso':
        return qreg_press_iso(f, d, budget, seed)
    if method == 'qreg-ridge-iso-dnb2':
        return qreg_ridge(f, d, budget, seed, 'iso', 'dnb2')
    if method == 'qreg-ridge-hc-dnb2':
        return qreg_ridge(f, d, budget, seed, 'hc', 'dnb2')
    if method == 'qreg-ridge-hccos-dnb2':
        return qreg_ridge(f, d, budget, seed, 'hccos', 'dnb2')
    if method == 'qreg-ridge-hc-ho2':
        return qreg_ridge(f, d, budget, seed, 'hc', 'ho2')
    if method == 'qreg-omp-hc-dnb2':
        return qreg_omp(f, d, budget, seed, 'hc', 'dnb2')
    if method == 'qreg-omp-hccos-dnb2':
        return qreg_omp(f, d, budget, seed, 'hccos', 'dnb2')
    if method == 'qreg-omp-hc-ho2':
        return qreg_omp(f, d, budget, seed, 'hc', 'ho2')
    if method == 'qreg-omp-iso-dnb2':
        return qreg_omp(f, d, budget, seed, 'iso', 'dnb2')
    if method == 'qreg-omp-cf-hc':
        return qreg_omp_cf(f, d, budget, seed, 'hc')

    # Family 5: Kernel quadrature / Bayesian cubature
    if method == 'bq-fast-lattice-baker':
        return bq_fast_lattice(f, d, budget, seed, 'baker')
    if method == 'bq-fast-lattice-sin1':
        return bq_fast_lattice(f, d, budget, seed, 'sin1')
    if method == 'bq-se-p0':
        return bq_ard_product(f, d, budget, seed, 'se', 0)
    if method == 'bq-se-p2':
        return bq_ard_product(f, d, budget, seed, 'se', 2)
    if method == 'bq-m52-p2':
        return bq_ard_product(f, d, budget, seed, 'm52', 2)
    if method == 'bq-m32-p2':
        return bq_ard_product(f, d, budget, seed, 'm32', 2)
    if method == 'bq-m12-p2':
        return bq_ard_product(f, d, budget, seed, 'm12', 2)
    if method == 'bq-sob-r1':
        return bq_sobolev(f, d, budget, seed, 1)
    if method == 'bq-sob-r2':
        return bq_sobolev(f, d, budget, seed, 2)
    if method == 'bq-sob-r3':
        return bq_sobolev(f, d, budget, seed, 3)
    if method == 'bq-sob-auto':
        return bq_sobolev(f, d, budget, seed, 'auto')
    if method == 'bq-anova-se-p2':
        return bq_anova(f, d, budget, seed, 'se', 2)
    if method == 'bq-anova-m52-p2':
        return bq_anova(f, d, budget, seed, 'm52', 2)
    if method == 'bq-anova-m32-p2':
        return bq_anova(f, d, budget, seed, 'm32', 2)
    if method == 'bq-select-mle':
        return bq_select(f, d, budget, seed, 'mle')
    if method == 'bq-select-loo':
        return bq_select(f, d, budget, seed, 'loo')

    # Family 6: Two-stage control variate + Neyman-stratified QMC
    if method == 'cv-strat-omp':
        return cv_strat(f, d, budget, seed, 'omp')
    if method == 'cv-strat-anova':
        return cv_strat(f, d, budget, seed, 'anova')

    # Rule v2 additions (24 configurations)
    if method == 'hp-probe-dcuhre-t1e3':
        return hp_probe(f, d, budget, seed, 'dcuhre', 1e-3)
    if method == 'hp-probe-dcuhre-t1e4':
        return hp_probe(f, d, budget, seed, 'dcuhre', 1e-4)
    if method == 'hp-probe-dcuhre-t1e5':
        return hp_probe(f, d, budget, seed, 'dcuhre', 1e-5)
    if method == 'hp-probe-bq-t1e3':
        return hp_probe(f, d, budget, seed, 'bq', 1e-3)
    if method == 'hp-probe-bq-t1e4':
        return hp_probe(f, d, budget, seed, 'bq', 1e-4)
    if method == 'hp-probe-bq-t1e5':
        return hp_probe(f, d, budget, seed, 'bq', 1e-5)
    if method == 'bq-m72-p2':
        return bq_m72(f, d, budget, seed, 2)
    if method == 'bq-m72-p0':
        return bq_m72(f, d, budget, seed, 0)
    if method == 'bq-m52-p0':
        return bq_ard_custom(f, d, budget, seed, 'm52', 0, 256)
    if method == 'bq-m52-p1':
        return bq_ard_custom(f, d, budget, seed, 'm52', 1, 256)
    if method == 'bq-m52-p4':
        return bq_ard_custom(f, d, budget, seed, 'm52', 4, 256)
    if method == 'bq-m32-p0':
        return bq_ard_custom(f, d, budget, seed, 'm32', 0, 256)
    if method == 'bq-m32-p1':
        return bq_ard_custom(f, d, budget, seed, 'm32', 1, 256)
    if method == 'bq-m52-p2-n512':
        return bq_ard_custom(f, d, budget, seed, 'm52', 2, 512)
    if method == 'bq-anova-m32-p0':
        return bq_anova(f, d, budget, seed, 'm32', 0)
    if method == 'bq-anova-m32-p1':
        return bq_anova(f, d, budget, seed, 'm32', 1)
    if method == 'bq-anova-m12-p0':
        return bq_anova(f, d, budget, seed, 'm12', 0)
    if method == 'bq-twoscale-p2':
        return bq_twoscale(f, d, budget, seed, 2)
    if method == 'bq-port-loo':
        return bq_portfolio(f, d, budget, seed, 'loo')
    if method == 'bq-port-mle':
        return bq_portfolio(f, d, budget, seed, 'mle')
    if method == 'bq-stack-loo':
        return bq_portfolio(f, d, budget, seed, 'stack')
    if method == 'qreg-ridge-hcfour-dnb2':
        return qreg_ridge_v2(f, d, budget, seed, 'hcfour')
    if method == 'qreg-ridge-hccos-wide':
        return qreg_ridge_v2(f, d, budget, seed, 'hccos-wide')
    if method == 'qreg-ridge-cos-dnb2':
        return qreg_ridge_v2(f, d, budget, seed, 'cos')

    # Rule v3 refinements (12 configurations)
    if method == 'hp-gp31-dcuhre-t1e3':
        return hp_gp31(f, d, budget, seed, 'dcuhre', 1e-3)
    if method == 'hp-gp31-dcuhre-t1e4':
        return hp_gp31(f, d, budget, seed, 'dcuhre', 1e-4)
    if method == 'hp-gp31-dcuhre-t1e5':
        return hp_gp31(f, d, budget, seed, 'dcuhre', 1e-5)
    if method == 'hp-gp31-bq-t1e3':
        return hp_gp31(f, d, budget, seed, 'bq', 1e-3)
    if method == 'hp-gp31-bq-t1e4':
        return hp_gp31(f, d, budget, seed, 'bq', 1e-4)
    if method == 'hp-probe-dcuhre-t1e2':
        return hp_probe(f, d, budget, seed, 'dcuhre', 1e-2)
    if method == 'bq-m52-p3':
        return bq_ard_custom(f, d, budget, seed, 'm52', 3, 256)
    if method == 'bq-m72-p3':
        return bq_m72_custom(f, d, budget, seed, 3)
    if method == 'bq-anova-m32-p3':
        return bq_anova_custom(f, d, budget, seed, 'm32', 3, 256)
    if method == 'bq-anova-m32-p2-n384':
        return bq_anova_custom(f, d, budget, seed, 'm32', 2, 384)
    if method == 'bq-port-mle-v2':
        return bq_portfolio_v2(f, d, budget, seed, 'mle')
    if method == 'bq-port-loo-v2':
        return bq_portfolio_v2(f, d, budget, seed, 'loo')

    raise ValueError(f'unknown method: {method}')


def main():
    init = json.loads(sys.stdin.readline())
    d, budget, seed = int(init['dimension']), int(init['budget']), int(init['seed'])

    def ask(x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = []
        for start in range(0, len(x), 512):
            print(json.dumps({'type': 'query', 'points': x[start:start + 512].tolist()}), flush=True)
            out += json.loads(sys.stdin.readline())['values']
        return np.asarray(out, dtype=float)

    value = estimate(ask, d, budget, seed, CONFIG[str(d)])
    print(json.dumps({'type': 'result', 'estimate': value}), flush=True)


if __name__ == '__main__':
    main()
