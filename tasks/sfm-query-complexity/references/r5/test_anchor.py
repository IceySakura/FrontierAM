"""Numerics and wire/accounting tests with a generated toy oracle only."""

import base64
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

STRONG = Path(__file__).resolve().parent / "strong"
sys.path.insert(0, str(STRONG))
from anchor import Oracle, correct, price


def cut_value(mask, n):
    """Balanced path cut plus a modular term."""
    sel = [bool(mask & (1 << i)) for i in range(n)]
    return sum(0.5 for i in range(1, n) if sel[i - 1] != sel[i]) + sum(
        ((i + 0.5) * 2 - n) / n for i in range(n) if sel[i])


class TestAnchor(unittest.TestCase):
    def test_exact_packing_and_dedup_at_budget_boundary(self):
        seen = []

        def oracle(data, count):
            batch = [int.from_bytes(data[i * 9:(i + 1) * 9], "little") for i in range(count)]
            self.assertEqual(len(data), count * 9)
            self.assertFalse(set(seen) & set(batch))
            seen.extend(batch)
            return [-float(x.bit_count()) for x in batch]

        o = Oracle(70, 2, oracle)
        p, q = (1 << 69), 7
        o.buy([0, p, p, o.full, q, 1])
        o.buy([q, 2])
        self.assertEqual(seen, [p, q])
        self.assertEqual(o.used, 2)
        self.assertEqual(o.best_mask, q)

    def test_affine_correction_drops_an_unneeded_vertex(self):
        a = np.array([[2., 0.], [1., 1.], [1., -1.], [1., 1.]])
        x, weights = correct(a, np.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(x, [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(weights @ a, x, atol=1e-12)
        self.assertTrue(np.all(weights >= 0))
        self.assertAlmostEqual(float(weights.sum()), 1)

    def test_priced_atoms_minor_and_global_are_feasible(self):
        n = 7
        o = Oracle(n, 2 * n, lambda packed, count: [cut_value(m, n) for m in packed])
        for ids, lower in (([0, 1, 2, 3, 4, 5, 6], 0), ([1, 2, 4], 1 << 5)):
            ids = np.array(ids)
            d = np.linspace(1., -1., len(ids))
            q = price(o, ids, np.argsort(d), d, lower)
            for mask in range(1 << len(ids)):
                ind = [j for j in range(len(ids)) if mask & (1 << j)]
                lift = lower | sum(1 << int(ids[j]) for j in ind)
                self.assertLessEqual(q[ind].sum(), cut_value(lift, n) - cut_value(lower, n) + 1e-12)
            self.assertAlmostEqual(q.sum(), cut_value(lower | sum(1 << int(i) for i in ids), n)
                                   - cut_value(lower, n))

    def wire_run(self, iid, n, budget):
        with subprocess.Popen(["./run.sh"], cwd=STRONG, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as proc:
            def send(message):
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()

            send({"op": "init", "id": iid, "n": n, "budget": budget, "time_limit_s": 5.0})
            masks_seen = set()
            trace = []
            for line in proc.stdout:
                msg = json.loads(line)
                trace.append(msg)
                if msg["op"] == "result":
                    subset = msg["subset"]
                    self.assertEqual(subset, sorted(set(subset)))
                    self.assertTrue(all(type(i) is int and 0 <= i < n for i in subset))
                    mask = sum(1 << i for i in subset)
                    self.assertIn(mask, masks_seen | {0, (1 << n) - 1})
                    break
                self.assertEqual(msg["op"], "eval_bits")
                count, packed = msg["count"], base64.b64decode(msg["bits_b64"], validate=True)
                size = (n + 7) // 8
                self.assertGreater(count, 0)
                self.assertLessEqual(len(masks_seen) + count, budget)
                self.assertEqual(len(packed), count * size)
                masks = [int.from_bytes(packed[i:i + size], "little")
                         for i in range(0, len(packed), size)]
                for m in masks:
                    self.assertLess(m, 1 << n)
                    self.assertNotIn(m, masks_seen)
                    masks_seen.add(m)
                send({"op": "values", "values": [cut_value(m, n) for m in masks]})
            self.assertTrue(trace)
            self.assertEqual(trace[-1]["op"], "result")
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
            self.assertEqual(proc.stdout.read(), "")
        return trace

    def test_wire_metadata_invariance(self):
        self.assertEqual(self.wire_run("public-family-a", 23, 138),
                         self.wire_run("private-family-b", 23, 138))

    def test_wire_tiny_budget(self):
        for budget in (0, 1, 5):
            with self.subTest(budget=budget):
                self.wire_run("fixture", 13, budget)

    def test_wire_matches_small_brute_force(self):
        n = 9
        trace = self.wire_run("toy", n, 12 * n)
        got = sum(1 << i for i in trace[-1]["subset"])
        self.assertAlmostEqual(cut_value(got, n), min(cut_value(m, n) for m in range(1 << n)))


if __name__ == "__main__":
    unittest.main()
