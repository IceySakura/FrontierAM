"""Fast analytic invariants, independent of the task oracle. Run in a pinned slot."""
import sys
from pathlib import Path

import numpy as np

if Path("/solver/reference.py").is_file():
    sys.path.insert(0, "/solver")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from edges import trace
from pursuit import Conditional
from residual import covariance, posterior, sidebands
from ridges import Atom, Fit, trend, truncated_mean
from spectral_edges import filtered_rule


def check_means():
    assert truncated_mean([1., 1.], 0., 0) == .5
    assert abs(truncated_mean([1., 1.], 0., 1) - 1 / 6) < 1.e-14
    assert abs(truncated_mean([1., 0., 1.e-10, 2.e-12], .15, 0) - .65) < 1.e-14
    assert abs(truncated_mean([0., 2.], -.5, 1) - .0625) < 1.e-14
    t, w = np.polynomial.legendre.leggauss(50)
    x = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2) * .5
    weights = np.outer(w, w).ravel() * .25
    for a in (Atom("wave", np.array([5., -7.])),
              Atom("local", np.array([.1, -.3, -2.5, -.9]))):
        np.testing.assert_allclose(weights @ a.column(x), a.mean(), atol=4.e-14)
    np.testing.assert_allclose(weights @ trend(x), [1., 0., 0., 0., 0., 0.], atol=3.e-14)
    fit = Fit(x, x[:, 1], trend(x), [Atom("wave", np.array([5., -7.]))])
    h, mu = sidebands(fit)
    np.testing.assert_allclose(weights @ h, mu, atol=5.e-14)
    z = np.array([-.4, .1, .2, -1., .4, -8.])
    # The product kernel has a separable mean on each coordinate.
    x1 = np.r_[.123, .5 * t][:, None]
    for l in z[:2]:
        params = np.r_[l, z[2:]]
        k, mu = covariance(x1, params)
        np.testing.assert_allclose(k[0, 1:] @ (w * .5), mu[0], atol=4.e-5)


def check_derivatives():
    rng = np.random.default_rng(312)
    x = rng.uniform(-.5, .5, (256, 3))
    y = rng.standard_normal(len(x))
    fit = Fit(x, y, trend(x), [])
    obj = Conditional(fit, len(x))
    for fun, width in ((obj.wave, 3), (obj.local, 6),
                       (lambda p: obj.plane(p, "hinge", 12), 4),
                       (lambda p: obj.plane(p, "jump", 16), 4)):
        p = rng.standard_normal((2, width))
        if width == 4:
            p[:, -1] *= .2
        v = rng.standard_normal(p.shape)
        delta = 1.e-6
        diff = (fun(p + delta * v)[0] - fun(p - delta * v)[0]) / (2 * delta)
        np.testing.assert_allclose(diff, (v * fun(p)[1]).sum(axis=1), atol=1.e-7)
    base = trend(x)
    y = base @ np.arange(1., base.shape[1] + 1)
    np.testing.assert_allclose(posterior(x, y, base), 1., atol=1.e-7)


def check_trace():
    rng = np.random.default_rng(42)
    for d in (2, 3, 5, 8):
        x = rng.uniform(-.5, .5, (1024, d))
        v = rng.normal(size=d)
        v /= np.linalg.norm(v)
        for kind in ("jump", "hinge"):
            actual = Atom(kind, np.r_[v, -.055])
            approximate = Atom(kind, np.r_[v, -.052])
            used = 0

            def function(z):
                return z[:, 0]**2 + .7 * actual.column(z).ravel()

            def query(t):
                nonlocal used
                used += len(t)
                assert np.all((t >= 0.) & (t <= 1.))
                return function(t - .5)

            fit = Fit(x, function(x), trend(x), [approximate])
            controls, reserve = trace(query, fit, 0., 1., 512)
            assert reserve >= 0 and reserve + used == 512
            assert set(controls) == {0}
            atom, amplitude = controls[0]
            np.testing.assert_allclose(atom.par, actual.par, atol=5.e-6)
            np.testing.assert_allclose(amplitude, .7, atol=1.e-5)


def check_plane():
    for kind in ("jump", "hinge"):
        used = 0

        def query(points):
            nonlocal used
            used += len(points)
            x = points - .5
            return x[:, 0]**2 + atom.column(x).ravel()

        atom = Atom(kind, np.array([.8, .6, -.091]))
        result, _, _ = filtered_rule(query)
        assert 2025 <= used <= 2048
        np.testing.assert_allclose(result, 1. / 12 + atom.mean()[0], atol=6.e-5)


if __name__ == "__main__":
    check_means()
    check_derivatives()
    check_trace()
    check_plane()
    print("OK: analytic integrals, directional scores, polynomial reproduction, active edges")
