#!/usr/bin/env python3
"""Single fixed EN26-det candidate. The only task-budget adaptation is returning Xout."""
import base64
import json
import math
import sys
import time

import numpy as np

from geometry import Barrier
from graph import Graph, bits, extract_arc


class Exhausted(Exception):
    pass


class Censored(Exception):
    pass


class Session:
    def __init__(self, n, budget, oracle, cpu_limit=None, real=float):
        self.n, self.budget, self.oracle = n, budget, oracle
        self.real = real
        self.deadline = None if cpu_limit is None else time.process_time() + cpu_limit
        self.used, self.m, self.witness = 0, math.inf, 0
        self.cache = {}
        self.stats = dict(separations=0, wide=0, thin=0, arcs=0, contractions=0,
                          newton=0, best_at=0)

    def check(self):
        if self.deadline is not None and time.process_time() >= self.deadline:
            raise Censored

    def values(self, masks):
        self.check()
        missing = list(dict.fromkeys(v for v in masks if v not in self.cache))
        take = missing if self.budget is None else missing[:self.budget-self.used]
        if take:
            size = (self.n+7)//8
            packed = b"".join(v.to_bytes(size,"little") for v in take)
            obs = self.oracle(packed, len(take))
            if len(obs) != len(take) or not np.isfinite(obs).all():
                raise ValueError("invalid oracle response")
            for key, value in zip(take,obs):
                self.used += 1
                self.cache[key] = value = self.real(float(value))
                if value < self.m:
                    self.m, self.witness = value, key
                    self.stats["best_at"] = self.used
        if len(take) != len(missing):
            raise Exhausted  # records on an affordable partial chain still count
        return np.array([self.cache[v] for v in masks])


def run(s):
    n = s.n
    if s.real is float:
        bar = Barrier(n)
    else:
        from decimal_geometry import DecimalBarrier
        bar = DecimalBarrier(n)
    g = Graph(n,s.real)
    stats = s.stats
    try:
        s.values([0,g.full])
        g.calibrate(s)
        while len(g.blocks) > 1:
            s.check()
            a, order = g.separation(s,bar.x/g.sizes)
            stats["separations"] += 1
            if not np.any(a):
                return "zero_greedy"
            iso = a/g.sizes
            sigma = np.linalg.norm(iso)
            if bar.wide(bar.lift(iso/sigma), s.check):
                stats["wide"] += 1
                g.store(a,order,s.m,sigma)
                continue
            stats["thin"] += 1
            creation = np.array([r.creation_sigma for r in g.rows])
            current = np.array([np.linalg.norm(r.current/g.sizes) for r in g.rows])
            all_alpha = bar.certificate_weights(creation,current)
            rows = [r for r,p in zip(g.rows,all_alpha) if p > 0]
            alpha = all_alpha[all_alpha > 0]
            y = alpha @ np.array([r.current for r in rows])
            beta = np.maximum(-y,0).sum()
            theta = sum(p for r,p in zip(rows,alpha) if r.order is not None)
            if not theta > 0:
                raise ArithmeticError("missing greedy term in certificate")
            while True:
                s.check()
                delta = sum(p*(r.m-s.m) for p,r in zip(alpha,rows) if r.order is not None)
                if delta >= beta:
                    return "certificate"
                arc = extract_arc(g,s,rows,alpha,y,theta,beta,delta)
                if arc is None:
                    return "certificate"
                merged = g.insert(*arc)
                stats["arcs"] += 1
                if merged:
                    stats["contractions"] += 1
                    if any(r.order is not None and not np.any(r.current) for r in g.rows):
                        return "zero_historical"
                    bar.contract(g.basis(),s.check)
                g.calibrate(s)
                if merged:
                    break
        return "one_block"
    except Exhausted:
        return "budget"
    except Censored:
        return "cpu_censored"
    finally:
        stats["newton"] = bar.newton_steps


def wire_oracle(packed, count):
    print(json.dumps({"op":"eval_bits", "count":count,
                      "bits_b64":base64.b64encode(packed).decode("ascii")}), flush=True)
    rep = json.loads(sys.stdin.readline())
    if rep.get("op") != "values":
        raise ValueError("invalid values reply")
    return rep["values"]


def main():
    init = json.loads(sys.stdin.readline())
    if init["op"] != "init":
        raise ValueError("expected init")
    sess = Session(init["n"],init["budget"],wire_oracle)
    run(sess)
    print(json.dumps({"op":"result", "subset":list(bits(sess.witness))}),flush=True)


if __name__ == "__main__":
    main()
