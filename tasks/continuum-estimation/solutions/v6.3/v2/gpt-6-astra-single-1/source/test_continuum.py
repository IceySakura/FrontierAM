import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from continuum import estimate


class ContinuumTests(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(estimate([0.2, 0.1, 0.4, 0.3], [2.5] * 4), 2.5)

    def test_exact_power(self):
        for n in (4, 5):
            x = np.geomspace(0.03, 0.5, n)
            for p in (0.23, 1.37, 2.79, 4.3):
                y = 1.0 + 2.0 * x**p
                self.assertAlmostEqual(estimate(x, y), 1.0, delta=2e-12)

    def test_exact_polynomial(self):
        x = np.asarray([0.03, 0.12, 0.21, 0.5, 0.7])
        for p, gap in ((1, 1), (2, 2), (4, 1)):
            y = -0.7 + 1.2 * x**p - 0.8 * x**(p + gap)
            self.assertAlmostEqual(estimate(x, y), -0.7, delta=2e-12)

    def test_permutation_and_units(self):
        x = np.asarray([0.03, 0.12, 0.21, 0.5])
        y = 0.4 + x**1.3 * (1 + 0.2 * x + 0.3 * x**2)
        base = estimate(x, y)
        order = [2, 0, 3, 1]
        shifted = estimate(x[order] * 193.0, 2.0 - 3.0 * y[order])
        self.assertAlmostEqual(shifted, 2.0 - 3.0 * base, delta=3e-9)

    def test_extreme_inputs(self):
        for x, y in (
            ([1e-300, 1e-100, 1, 1e300], [1.0, 1.2, 1.3, 1.4]),
            ([0.1, 0.2, 0.3, 0.4], [1e308, 1e308, 1e308, 1e308]),
            ([0.1, 0.2, 0.3, 0.4], [1e-300, 2e-300, 3e-300, 4e-300]),
            ([1, 1.00000000001, 1.00000000002, 1.00000000003],
             [1.0, 1.00000000001, 1.00000000002, 1.00000000003]),
        ):
            self.assertTrue(math.isfinite(estimate(x, y)))

    def test_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "input.json"
            out = Path(tmp) / "nested" / "output.json"
            inp.write_text(json.dumps({"x": [0.4, 0.1, 0.3, 0.2],
                                       "y": [1.16, 1.01, 1.09, 1.04]}))
            subprocess.run([sys.executable, str(Path(__file__).with_name("main.py")),
                            str(inp), str(out)], check=True, timeout=55)
            result = json.loads(out.read_text())
            self.assertEqual(set(result), {"estimate"})
            self.assertIsInstance(result["estimate"], float)
            self.assertTrue(math.isfinite(result["estimate"]))
            self.assertAlmostEqual(result["estimate"], 1.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
