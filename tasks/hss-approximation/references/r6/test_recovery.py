"""Algebra and protocol-facing tests, using only synthetic matrices."""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

from public_sweep import driver
from strong import solve as s

import numpy as np


def dense(L, k, u, v, coeff):
    root, d = s.to_telescope(L, k, coeff)
    return driver.expand_hss(driver.HSSFactors(L, k, root, u, v, d))


def random_tree(rng, L, m, rank, symmetric=False):
    u, v = {}, {}
    c = [rng.normal(size=(1 << L, m, m))]
    for level in range(1, L+1):
        shape = (1 << level, m if level == L else 2*rank, rank)
        u[level] = np.linalg.qr(rng.normal(size=shape))[0]
        v[level] = u[level] if symmetric else np.linalg.qr(rng.normal(size=shape))[0]
        c.append(rng.normal(size=(1 << level, rank, rank)))
    if symmetric:
        c = [s.sym(c[0]), *((x+s.t(s.sibling(x)))*0.5 for x in c[1:])]
    return u, v, c


def dense_greedy(a, L, k, symmetric):
    """Direct Amsel Algorithm 1 for an explicitly available *test* matrix."""
    u, v, d = {}, {}, {}
    for level in range(L, 0, -1):
        count = 1 << level
        m = a.shape[0] // count
        ind = np.arange(len(a))
        u[level], v[level] = np.empty((count, m, k)), np.empty((count, m, k))
        d[level] = np.empty((count, m, m))
        for i in range(count):
            ii = slice(i*m, (i+1)*m)
            complement = ind // m != i
            u[level][i] = np.linalg.svd(a[ii, :][:, complement], full_matrices=False)[0][:, :k]
            v[level][i] = (u[level][i] if symmetric else
                           np.linalg.svd(a[:, ii][complement, :].T, full_matrices=False)[0][:, :k])
            d[level][i] = a[ii, ii]
        blocks = a.reshape(count, m, count, m).copy()
        blocks[np.arange(count), :, np.arange(count), :] = 0
        a = np.einsum("iak,iajb,jbl->ikjl", u[level], blocks, v[level]).reshape(count*k, count*k)
    return driver.expand_hss(driver.HSSFactors(L, k, a, u, v, d))


class RecoveryTests(unittest.TestCase):
    def test_group_test_frames(self):
        rng = np.random.default_rng(41)
        n, m, w = 96, 6, 27
        x = s.sketch(n, m, w, -1, rng).reshape(-1, 24, w)
        np.testing.assert_allclose(x @ s.t(x), np.broadcast_to(w*np.eye(24), (4, 24, 24)), atol=1e-12)

    def test_sibling_apply_and_gradient(self):
        rng = np.random.default_rng(42)
        k, L = 3, 4
        n = (2 << L)*k
        for symmetric in (False, True):
            u, v, c = random_tree(rng, L, 2*k, k, symmetric)
            a = dense(L, k, u, v, c)
            o, p = rng.normal(size=(n, 15)), rng.normal(size=(n, 17))
            y, z = rng.normal(size=o.shape), rng.normal(size=p.shape)
            op = s.projected_tests(L, v, o)
            pp = s.projected_tests(L, u, p)
            test = s.apply(L, u, op, c).reshape(y.shape)
            adjt = s.apply(L, v, pp, c, adjoint=True).reshape(z.shape)
            np.testing.assert_allclose(test, a @ o, atol=1e-12)
            np.testing.assert_allclose(adjt, a.T @ p, atol=1e-12)
            g = s.coefficient_gradient(L, u, v, op, pp, y, z, symmetric)
            lhs = np.sum(test*y) + (0 if symmetric else np.sum(adjt*z))
            self.assertAlmostEqual(lhs, s.inner(c, g), places=11)

    def test_compact_recompression(self):
        rng = np.random.default_rng(43)
        k, r, L = 3, 4, 4
        for symmetric in (False, True):
            u, v, coeff = random_tree(rng, L, 2*k, r, symmetric)
            d0 = np.zeros((2*r, 2*r))
            ds = {L: coeff[0].copy()}
            for j in range(1, L+1):
                ds[j-1] = np.zeros((1 << (j-1), 2*r, 2*r))
                ds[j-1][:, :r, r:], ds[j-1][:, r:, :r] = coeff[j][::2], coeff[j][1::2]
            d0[:] = ds.pop(0)[0]
            # Expand the *oversampled* test matrix with variable leaf/interior widths.
            a = d0
            for j in range(1, L+1):
                nb, m, _ = u[j].shape
                a = np.einsum("iak,ikjl,jbl->iajb", u[j], a.reshape(nb, r, nb, r), v[j])
                a[np.arange(nb), :, np.arange(nb), :] += ds[j]
                a = a.reshape(nb*m, nb*m)
            un, vn, compressed = s.recompress(L, k, u, v, tuple(coeff), symmetric, reweight=True)
            np.testing.assert_allclose(dense(L, k, un, vn, compressed), dense_greedy(a, L, k, symmetric),
                                       atol=1e-10)

    def test_symmetric_updates_improve_local_projection(self):
        rng = np.random.default_rng(46)
        k, r, L = 3, 5, 3
        u, v, coeff = random_tree(rng, L, 2*k, r, symmetric=True)
        # Form the test-only dense off-diagonal matrix at leaf level.
        n = (2 << L)*k
        inp = s.projected_tests(L, v, np.eye(n))
        c = [np.zeros_like(coeff[0]), *coeff[1:]]
        off = s.apply(L, u, inp, c).reshape(1 << L, 2*k, 1 << L, 2*k)
        chosen = np.linalg.qr(rng.normal(size=(1 << L, 2*k, k)))[0]

        def explained(q):
            arr = np.einsum("iak,iajb,jbl->ikjl", q, off, q, optimize=True)
            return np.sum(arr**2)

        before = explained(chosen)
        refined = s.symmetric_sweeps(u, L, u[L], chosen, c, loops=2)
        self.assertGreater(explained(refined), before)

    def test_exact_oracle_recovery_and_budget(self):
        rng = np.random.default_rng(44)
        k, L = 3, 4
        n = (2 << L)*k
        for symmetric in (False, True):
            u, v, c = random_tree(rng, L, 2*k, k, symmetric)
            a = dense(L, k, u, v, c)
            for q in (6*k, 12*k, 20*k):
                count = {"matvec": 0, "rmatvec": 0}

                def query(op, x):
                    count[op] += x.shape[1]
                    self.assertLessEqual(sum(count.values()), q)
                    return (a if op == "matvec" else a.T) @ x

                d0, u_out, v_out, d = s.recover(n, L, k, q, query)
                approx = driver.expand_hss(driver.HSSFactors(L, k, d0, u_out, v_out, d))
                np.testing.assert_allclose(approx, a, atol=1e-9)
                if symmetric and q > 6*k:
                    self.assertEqual(count["rmatvec"], 1)

    def test_wire_ignores_instance_id(self):
        n, L, k, q = 16, 2, 2, 24
        a = np.random.default_rng(45).normal(size=(n, n))
        folder = Path(__file__).resolve().parent / "strong"

        def replay(id_text):
            transcript = []
            with subprocess.Popen(["./run.sh"], cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True) as proc:
                def send(msg):
                    proc.stdin.write(json.dumps(msg) + "\n")
                    proc.stdin.flush()

                send(dict(op="init", id=id_text, N=n, L=L, k=k, budget=q, time_limit_s=30))
                used = 0
                while True:
                    msg = json.loads(proc.stdout.readline())
                    transcript.append(msg)
                    op = msg["op"]
                    if op == "result":
                        driver._parse_factors(msg, L, k)
                        break
                    self.assertIn(op, ("matvec", "rmatvec"))
                    used += msg["cols"]
                    self.assertLessEqual(used, q)
                    x = driver._decode(msg["data_b64"], (n, msg["cols"]))
                    send(dict(op="values", data_b64=s.encode((a if op == "matvec" else a.T) @ x)))
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=5), 0)
            return transcript

        self.assertEqual(replay("synthetic-one"), replay("suitesparse-looking-two"))


if __name__ == "__main__":
    unittest.main()
