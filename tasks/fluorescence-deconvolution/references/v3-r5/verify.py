"""Check numerical invariants on public sample inputs. No reconstruction or truth needed."""
import json

import numpy as np

from assemble import PUBLIC
from ensemble import VIEWS
from screen import engine


def main():
    m = engine()
    root = PUBLIC / 'samples'
    cases = json.loads((root / 'manifest.json').read_text())['cases']
    worst_adjoint = worst_transform = 0.
    for case in cases:
        with np.load(root / case['observed'], allow_pickle=False) as f:
            y, psf = f['observed'].astype('d'), f['psf'].astype('d')
        # Verify binning excludes every voxel contributing to the high-pass.
        windows = np.lib.stride_tricks.sliding_window_view(y, (5, 5, 5))
        inner = windows[..., 1:-1, 1:-1, 1:-1]
        expected = windows.sum(axis=(-3, -2, -1)) - inner.sum(axis=(-3, -2, -1))
        np.testing.assert_allclose(m.shell_guide(y), expected.ravel(), atol=1e-12)
        fit = m.moment_fit(y, m.estimate_pg_decensored(y), m._Phi)
        assert 1 / 200 <= fit[0] <= 1 / 12 and fit[1] >= max(.003, .6 * fit[0])
        ops = m.ZeroBoundaryOps(y.shape, psf)
        z = y.transpose(2, 0, 1)
        az = ops.fwd(z)
        worst_adjoint = max(worst_adjoint, abs((az * y).sum() - (z * ops.adj(y)).sum()))
        for sym in VIEWS:
            joint = m.ZeroBoundaryOps(y.shape, m.apply_symmetry(psf, sym))
            actual = m.invert_symmetry(joint.fwd(m.apply_symmetry(z, sym)), sym)
            worst_transform = max(worst_transform, float(np.max(np.abs(actual - az))))

        # Each short normal-equations solve must be a descent direction for
        # the corresponding weighted quadratic with pseudo-data held fixed.
        fe = dict(ops=ops, sensor=fit)
        mu = np.maximum(ops.fwd(y), 0.)
        a, s = fit
        weight = (s * s + a * mu.mean()) / (s * s + a * mu)
        for kind in ('tobit', 'poisson'):
            r = m.censored_residual(y, mu, a, s, kind, m._Phi, m.inv_mills_neg)
            assert np.isfinite(r).all() and np.all(r[y == 0.] < 0.)
            spec = dict(sensor=True, weighted=True, mobile=True, steps=4, ridge=.1, censor=kind)
            d = m.data_update(y, y, fe, spec, m._Phi, m.inv_mills_neg)
            assert np.sum(weight * r * ops.fwd(d)) >= -1e-12
    assert worst_transform < 1e-11 and worst_adjoint < 1e-10
    print(f'{len(cases)} cases: max adjoint gap={worst_adjoint:.3g}, '
          f'max inverse-transformed forward gap={worst_transform:.3g}. '
          'Noise, shell means and mobility-scaled CG direction checks passed.')


if __name__ == '__main__':
    main()
