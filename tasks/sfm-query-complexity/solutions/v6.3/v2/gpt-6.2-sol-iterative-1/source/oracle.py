"""Cached value-oracle protocol. Sets are Python integers, LSB first."""
import base64
import json
import sys
import time


class BudgetEnd(Exception):
    pass


class Oracle:
    def __init__(self, init, balanced=True):
        self.n = int(init["n"])
        self.budget = int(init["budget"])
        self.stop = time.monotonic() + float(init.get("time_limit_s", 30)) - 1.25
        self.full = (1 << self.n) - 1
        self.nbytes = (self.n + 7) // 8
        self.bits = tuple(1 << i for i in range(self.n))
        self.cache = {0: 0., self.full: 0.} if balanced else {}
        self.used = 0
        self.best = 0
        self.bestval = 0. if balanced else float("inf")

    @property
    def left(self):
        return self.budget - self.used

    def query(self, masks, partial=False):
        masks = list(masks)
        unknown = list(dict.fromkeys(s for s in masks if s not in self.cache))
        if len(unknown) > self.left:
            if not partial:
                raise BudgetEnd
            unknown = unknown[:self.left]
        for start in range(0, len(unknown), 256):
            if time.monotonic() > self.stop:
                raise BudgetEnd
            batch = unknown[start:start + 256]
            wire = b"".join(s.to_bytes(self.nbytes, "little") for s in batch)
            print(json.dumps({"op": "eval_bits", "count": len(batch),
                              "bits_b64": base64.b64encode(wire).decode("ascii")},
                             separators=(",", ":")), flush=True)
            raw = sys.stdin.readline()
            if not raw:
                raise EOFError("no oracle reply")
            reply = json.loads(raw)
            if reply.get("op") != "values" or len(reply["values"]) != len(batch):
                raise ValueError("invalid oracle reply")
            self.used += len(batch)
            for s, v in zip(batch, reply["values"]):
                self.cache[s] = v
                if v < self.bestval:
                    self.best = s
                    self.bestval = v
        return [self.cache.get(s, float("inf")) for s in masks]

    def chain(self, order, start=0):
        masks = [start]
        for i in order:
            masks.append(masks[-1] | self.bits[i])
        return masks

    def output(self):
        print(json.dumps({"op": "result",
                          "subset": [i for i, b in enumerate(self.bits) if self.best & b]},
                         separators=(",", ":")), flush=True)
