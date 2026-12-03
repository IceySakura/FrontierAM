"""Budgeted JSON-line black-box access. A set is a nonnegative Python int."""

import base64
import json
import sys
import time

import numpy as np


class Done(Exception):
    """A new evaluation would exceed the local query or time cap."""


class Oracle:
    def __init__(self):
        msg = json.loads(sys.stdin.readline())
        if msg["op"] != "init":
            raise ValueError("expected an init message")
        self.n = int(msg["n"])
        self.budget = int(msg["budget"])
        self.used = 0
        self.nbytes = (self.n + 7) // 8
        self.bits = tuple(1 << j for j in range(self.n))
        self.full = (1 << self.n) - 1
        self.cache = {0: 0.0, self.full: 0.0}
        self.best = 0
        self.best_val = 0.0
        self.start = time.monotonic()
        self.deadline = self.start + min(27.5, float(msg.get("time_limit_s", 30)) - 1.0)
        self.sec_per_set = 0.0

    @property
    def left(self):
        return self.budget - self.used

    def as_bool(self, mask):
        return np.unpackbits(np.frombuffer(mask.to_bytes(self.nbytes, "little"), dtype=np.uint8),
                             bitorder="little", count=self.n).view(np.bool_)

    def as_mask(self, arr):
        return int.from_bytes(np.packbits(arr, bitorder="little").tobytes(), "little")

    def _wire(self, keys):
        started = time.monotonic()
        payload = base64.b64encode(b"".join(k.to_bytes(self.nbytes, "little") for k in keys))
        print(json.dumps({"op": "eval_bits", "count": len(keys),
                          "bits_b64": payload.decode("ascii")}), flush=True)
        msg = json.loads(sys.stdin.readline())
        vals = msg["values"]
        if len(vals) != len(keys):
            raise ValueError("wrong number of oracle values")
        t = (time.monotonic() - started) / len(keys)
        if len(keys) >= 8:
            self.sec_per_set = max(self.sec_per_set * 0.90, t)
        self.used += len(keys)
        for k, val in zip(keys, vals):
            self.cache[k] = val
            if val < self.best_val:
                self.best, self.best_val = k, val

    def eval(self, keys, limit=None):
        keys = list(keys)
        missing = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if limit is not None:
            missing = missing[:max(0, limit)]
        missing = missing[:self.left]
        i = 0
        while i < len(missing):
            available = self.deadline - time.monotonic()
            if available <= 0:
                raise Done
            b = min(192, len(missing) - i)
            if self.sec_per_set > 0:
                b = min(b, max(1, int(0.65 * available / self.sec_per_set)))
            self._wire(missing[i:i + b])
            i += b
        return np.array([self.cache.get(k, np.nan) for k in keys], dtype=float)

    def one(self, key):
        if key not in self.cache:
            self.eval([key])
        return self.cache.get(key, np.inf)

    def grad(self, key, indices=None):
        """Delta for adding i, regardless of whether i is already in key."""
        if indices is None:
            indices = range(self.n)
        keys = [key ^ self.bits[i] for i in indices]
        needed = int(key not in self.cache) + sum(k not in self.cache for k in set(keys))
        if needed > self.left:
            raise Done
        ori = self.one(key)
        vals = self.eval(keys)
        signs = np.fromiter((1 if key & self.bits[i] == 0 else -1 for i in indices),
                            dtype=float, count=len(indices))
        return (vals - ori) * signs

    def output(self):
        print(json.dumps({"op": "result", "subset":
                          [i for i, bit in enumerate(self.bits) if self.best & bit]}), flush=True)
