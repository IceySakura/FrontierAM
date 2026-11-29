"""JSON Lines client; all oracle access goes through Session.query."""

import json
import sys
import time

import numpy as np


class Session:
    def __init__(self):
        self.started = time.monotonic()
        init = json.loads(sys.stdin.buffer.readline())
        if init.get("type") != "init":
            raise ValueError("expected init")
        self.d = int(init["dimension"])
        self.seed = int(init["seed"])
        self.budget = int(init["budget"])
        self.max_batch = int(init["max_batch"])
        self.limit = float(init.get("time_limit_s", 30))
        self.used = 0

    @property
    def remaining(self):
        return self.budget - self.used

    @property
    def seconds_left(self):
        return self.started + self.limit - time.monotonic()

    def query(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.d)
        n = len(points)
        if n > self.remaining:
            raise ValueError("query budget exceeded")
        if not np.isfinite(points).all():
            raise ValueError("non-finite query")
        points = np.clip(points, -40., 40.)
        out = np.empty(n)
        for i in range(0, n, self.max_batch):
            if self.seconds_left < 2.3:
                raise TimeoutError("leaving time to return the current estimate")
            batch = points[i:i + self.max_batch]
            message = json.dumps({"type": "query", "points": batch.tolist()},
                                 separators=(",", ":"), allow_nan=False)
            sys.stdout.write(message + "\n")
            sys.stdout.flush()
            reply = json.loads(sys.stdin.buffer.readline())
            if reply.get("type") != "values" or len(reply["values"]) != len(batch):
                raise ValueError("invalid values reply")
            self.used += len(batch)
            out[i:i + len(batch)] = reply["values"]
        return out

    def result(self, estimate):
        print(json.dumps({"type": "result", "estimate": float(estimate)}, allow_nan=False),
              flush=True)
