"""JSON Lines protocol client (stdin/stdout); logs go to stderr."""
import json
import sys
import numpy as np


class Session:
    def __init__(self, stdin=sys.stdin, stdout=sys.stdout):
        self.stdin, self.stdout = stdin, stdout
        init = json.loads(self.stdin.readline())
        if init.get('type') != 'init':
            raise RuntimeError('expected init')
        self.init = init
        self.d = int(init['dimension'])
        self.budget = int(init['budget'])
        self.max_batch = int(init['max_batch'])
        self.seed = int(init['seed'])
        self.time_limit = float(init.get('time_limit_s', 30))
        self.used = 0

    def query(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        out = []
        for s in range(0, len(points), self.max_batch):
            batch = points[s:s + self.max_batch]
            self.stdout.write('{"type": "query", "points": ' + json.dumps(batch.tolist()) + '}\n')
            self.stdout.flush()
            reply = json.loads(self.stdin.readline())
            if reply.get('type') != 'values':
                raise RuntimeError('expected values')
            out.append(np.asarray(reply['values'], dtype=float))
            self.used += len(batch)
        return np.concatenate(out) if out else np.zeros(0)

    def result(self, estimate, error_bound=None, confidence=None):
        msg = {'type': 'result', 'estimate': float(estimate)}
        if error_bound is not None and np.isfinite(error_bound) and error_bound > 0:
            msg['error_bound'] = float(error_bound)
            msg['confidence'] = confidence
        self.stdout.write(json.dumps(msg) + '\n')
        self.stdout.flush()
