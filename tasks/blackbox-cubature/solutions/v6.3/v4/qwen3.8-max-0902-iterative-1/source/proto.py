"""JSON Lines query protocol client for the cubature evaluator."""
import json
import sys


class BudgetError(RuntimeError):
    pass


class Channel:
    """Speaks the {"type": "query"/"values"/"result"} protocol over stdin/stdout."""

    def __init__(self, budget, max_batch=512):
        self.budget = int(budget)
        self.max_batch = int(max_batch)
        self.used = 0
        self._in = sys.stdin.buffer
        self._out = sys.stdout.buffer

    @property
    def left(self):
        return self.budget - self.used

    def query(self, pts):
        """Evaluate the unknown integrand at the rows of `pts`; returns a 1-D float array."""
        import numpy as np

        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        n = len(pts)
        if n == 0:
            return np.zeros(0)
        if n > self.left:
            raise BudgetError(f'requested {n} points, only {self.left} left')
        out = []
        i = 0
        while i < n:
            k = min(self.max_batch, n - i)
            self._out.write(json.dumps({'type': 'query',
                                        'points': pts[i:i + k].tolist()}).encode())
            self._out.write(b'\n')
            self._out.flush()
            line = self._in.readline()
            if not line:
                raise BudgetError('evaluator closed the pipe')
            msg = json.loads(line)
            vals = msg.get('values')
            if vals is None or len(vals) != k:
                raise BudgetError('malformed values reply')
            out.extend(vals)
            i += k
            self.used += k
        return np.asarray(out, dtype=float)

    def result(self, estimate):
        self._out.write(json.dumps({'type': 'result', 'estimate': float(estimate)}).encode())
        self._out.write(b'\n')
        self._out.flush()
