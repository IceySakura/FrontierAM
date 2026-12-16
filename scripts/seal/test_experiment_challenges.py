"""Numerical controls for the study generators; run in an operator lease with restored private sources."""
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import qmc

from scripts.analyze.challenge_probes import cube_probes, improved, limit_probes
from scripts.seal.experiment_challenges import ROOT, STUDIES, generator


class Probes(unittest.TestCase):
    def test_linear_and_additive_rules(self):
        p = limit_probes(dict(x=[.2, .4, .15, .03], y=[2.6, 3.2, 2.45, 2.09]))
        for k in ('polynomial', 'rich1', 'power3'):
            self.assertAlmostEqual(p[k], 2.)
        for d in (2, 3, 5, 8):
            def additive(points):
                self.assertLessEqual(len(points), 512)
                return np.sum(points**2, axis=1)

            result = cube_probes(d, 95, additive)
            for k in ('tensor', 'axis'):
                self.assertAlmostEqual(result[k], d/3)

    def test_rates_not_counts(self):
        small = dict(n=10, passed={'a': 5}, none_pass=5)
        large = dict(n=20, passed={'a': 7}, none_pass=13)
        self.assertTrue(improved(large, [small]))
        self.assertFalse(improved(small, [large]))
        self.assertFalse(improved(large, [small, large]))


def present(family):
    return (ROOT / 'tasks' / family / 'versions' / STUDIES[family][0] / 'data/private/generation/generate.py').is_file()


@unittest.skipUnless(present('blackbox-cubature'), 'restore the private oracle from the data repository')
class Integrals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = generator('blackbox-cubature')
        cls.oracle = cls.g.oracle

    def test_products_and_moving_sections(self):
        # Independent nested integration, split explicitly at the nonsmooth points.
        rng = np.random.default_rng(811)
        for kind in ('layer', 'peak', 'cusp'):
            for f in self.g.product(rng, 2, kind)['factors']:
                v = quad(lambda x: self.oracle.factor_value(f, np.array([[x, x]]))[0],
                         0, 1, points=[f.get('center', .5)], epsabs=1e-12)[0]
                self.assertAlmostEqual(v, self.oracle.factor_mean(f), places=10)
        for kind, powers in (('front', range(3)), ('band', range(1, 4))):
            for p in powers:
                c = dict(self.g.surface(rng, 2, kind), power=p)
                term, = c['terms']

                def line(u):
                    height = c['center'] + term['amp'] * math.sin(math.tau * term['cycles'] * u + term['phase'])
                    cuts = [height]
                    if kind == 'band':
                        radius = c['width'] * (1 + c['taper'] * (2*u - 1))
                        cuts = [height-radius, height+radius]

                    def value(t):
                        point = [u, u]
                        point[c['axis']] = t
                        return self.oracle.component_values(c, np.array([point]))[0]

                    return quad(value, 0., 1., points=cuts, epsabs=1e-12)[0]

                self.assertAlmostEqual(quad(line, 0., 1.)[0], self.oracle.component_mean(c), places=10)

    def test_support_and_independence_conditions(self):
        c = self.g.surface(np.random.default_rng(51), 3, 'band')
        with self.assertRaises(ValueError):
            self.oracle.component_mean(dict(c, width=1))
        with self.assertRaises(ValueError):
            self.oracle.component_mean(dict(c, axis=c['terms'][0]['axis']))

    def test_low_dimensional_arm(self):
        for d in self.g.DIMS:
            c = self.g.draw(np.random.default_rng(402), d, 'boundary', coupled=True)
            part = c['components'][0]
            if d <= 3:
                self.assertEqual(part['kind'], 'band')
                self.assertGreater(2*part['width']*(1-abs(part['taper'])), .04)
            else:
                self.assertEqual(c, self.g.draw(np.random.default_rng(402), d, 'boundary'))

    def test_full_mixtures(self):
        rng = np.random.default_rng(9215)
        for label in self.g.STRATA:
            dim, kind = label.split('/')
            d = int(dim)
            case = self.g.draw(rng, d, kind)
            x = qmc.Sobol(d, seed=182 + d).random_base2(15)
            values = self.oracle.values(case, x)
            point, exact = self.oracle.value_and_exact(case, x[0])
            self.assertAlmostEqual(point, values[0], places=11)
            self.assertTrue(.4999999 < abs(exact) < 2.0000001)
            self.assertLess(abs(values.mean() - exact), .015 * values.std(), label)
            self.assertTrue(np.isfinite(self.oracle.values(case, np.vstack([np.zeros(d), np.ones(d)]))).all())


@unittest.skipUnless(present('continuum-estimation'), 'restore the private generator from the data repository')
class Limits(unittest.TestCase):
    def test_singular_source(self):
        g = generator('continuum-estimation')
        for alpha in (-.52, -.3, .2, .87):
            for rate in (.35, 1., 5.):
                value = quad(lambda t: math.exp(-rate * (1-t)), 0, 1, weight='alg', wvar=(alpha, 0.))[0]
                self.assertAlmostEqual(g.forcing_integral(rate, alpha), value, places=12)
        n = np.array([10, 15, 20, 100, 100000])
        for method in (g.forced_heat, lambda rng, n: g.derivative(rng, n, coupled=True)):
            bias = method(np.random.default_rng(91), n)
            self.assertLess(abs(bias[-1]), abs(bias[0]) * .01)

    def test_levels_and_labels(self):
        g = generator('continuum-estimation')
        with tempfile.TemporaryDirectory() as tmp:
            labels = g.generate(Path(tmp), np.random.default_rng(591), 3)
            self.assertEqual(Counter(labels.values()), {s: 3 for s in g.STRATA})
            for key, label in labels.items():
                case = Path(tmp) / key
                data = json.loads((case / 'input.json').read_text())
                truth = json.loads((case / 'truth.json').read_text())
                self.assertEqual(set(data), {'x', 'y'})
                self.assertEqual(set(truth), {'truth'})
                levels = np.asarray(data['x'])
                self.assertEqual(len(np.unique(levels)), int(label.split('/')[1]))
                self.assertTrue((levels > 0).all())
                bias = np.abs(np.asarray(data['y']) - truth['truth'])
                self.assertTrue(np.isfinite(bias).all())
                self.assertLess(bias[levels.argmin()], bias[levels.argmax()])

    def test_direct_limits(self):
        g = generator('continuum-estimation')
        n = np.array([10, 20, 40, 400, 10000])
        for name, method in g.METHODS.items():
            # x^p log x vanishes at x=1 and x=0 but can decay slowly in between.
            # A small coarse bias is not an upper bound on the intermediate bias.
            levels = np.r_[n, 1e24] if name == 'expansion' else n
            e = method(np.random.default_rng(246), levels)
            self.assertLess(abs(e[-1]), abs(e[0]) * .15, name)


if __name__ == '__main__':
    unittest.main()
