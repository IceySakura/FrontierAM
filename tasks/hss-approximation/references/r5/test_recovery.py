"""Algebra and query-count tests; generated tiny nonsymmetric matrices, no case files."""
import unittest

import sweep
from sweep import np, solve


class RecoveryTest(unittest.TestCase):
    def test_one_level_against_explicit_nullspaces_and_pseudoinverses(self):
        rng = np.random.default_rng(42)
        k, nb = 3, 4
        m = 2*k
        A = rng.normal(size=(nb*m, nb*m))
        for s in (3*k+2, 12*k):
            o, p = rng.normal(size=(2, nb*m, s))
            y, z = A@o, A.T@p
            u, v, d, (oc, pc, yc, zc) = solve.one_level(k, o, p, y, z, True)
            for i in range(nb):
                sl = slice(i*m, (i+1)*m)
                slk = slice(i*k, (i+1)*k)
                def projector(sample, test):
                    K = np.linalg.svd(test, full_matrices=True)[2][m:].T
                    W = np.linalg.svd(sample@K, full_matrices=False)[0][:, :k]
                    return W@W.T
                pu, pv = projector(y[sl], o[sl]), projector(z[sl], p[sl])
                rr = (np.eye(m)-pu) @ y[sl] @ np.linalg.pinv(o[sl])
                sr = pu @ (z[sl]@np.linalg.pinv(p[sl])).T @ (np.eye(m)-pv)
                for actual, expected in ((u[i]@u[i].T, pu), (v[i]@v[i].T, pv),
                                         (d[i], rr+sr), (oc[slk], v[i].T@o[sl]),
                                         (pc[slk], u[i].T@p[sl]),
                                         (yc[slk], u[i].T@(y[sl]-d[i]@o[sl])),
                                         (zc[slk], v[i].T@(z[sl]-d[i].T@p[sl]))):
                    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
        with self.assertRaises(np.linalg.LinAlgError):
            solve._side(np.zeros_like(o[:m]), y[:m])

    def test_exact_hss_and_projected_root_in_all_schedules(self):
        rng = np.random.default_rng(17)
        k, L = 3, 4
        N = (2 << L)*k
        def orth(ell):
            return np.linalg.qr(rng.normal(size=(1 << ell, 2*k, k)))[0]
        original = sweep.HSSFactors(L, k, rng.normal(size=(2*k, 2*k)),
                                    {l: orth(l) for l in range(1, L+1)},
                                    {l: orth(l) for l in range(1, L+1)},
                                    {l: rng.normal(size=(1 << l, 2*k, 2*k)) for l in range(1, L+1)})
        exact = sweep.expand_hss(original)
        for A, is_exact in ((exact, True), (rng.normal(size=(N, N)), False)):
            for mode, Q in (("full", 30), ("reduced", 30), ("reduced", 56),
                            ("reduced", 2*L*(3*k+2)+2*k), ("carried", 30)):
                counts = {"matvec": 0, "rmatvec": 0}
                def query(op, X):
                    counts[op] += X.shape[1]
                    return (A if op == "matvec" else A.T) @ X
                plan = solve.schedule(L, k, Q, "2", mode)
                raw = solve.recover(N, L, k, Q, query, "2", mode)
                fac = sweep.HSSFactors(L, k, *raw)
                B = sweep.expand_hss(fac)
                if is_exact:
                    np.testing.assert_allclose(B, A, atol=2e-12)
                self.assertEqual((counts["matvec"], counts["rmatvec"]), (plan["forward"], plan["adjoint"]))
                if mode != "full":
                    self.assertLessEqual(sum(counts.values()), Q)
                if plan["exact_root"]:
                    core = A
                    from scipy.linalg import block_diag
                    for l in range(L, 0, -1):
                        core = block_diag(*fac.U[l]).T @ core @ block_diag(*fac.V[l])
                    np.testing.assert_allclose(fac.D0, core, atol=2e-12)


if __name__ == "__main__":
    unittest.main()
