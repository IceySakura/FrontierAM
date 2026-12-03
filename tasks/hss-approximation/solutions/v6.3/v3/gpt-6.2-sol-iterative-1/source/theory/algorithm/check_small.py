"""Independent synthetic test of the executable at its proved widths."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from hss_client import encode_array, decode_array


def block_diag(blocks):
    m, nr, nc = blocks.shape
    out = np.zeros((m, nr, m, nc))
    ids = np.arange(m)
    out[ids, :, ids, :] = blocks
    return out.reshape(m*nr,m*nc)


def generate(k, depth):
    rng = np.random.default_rng(19)
    a = rng.standard_normal((2*k, 2*k))
    for lev in range(1, depth+1):
        m = 1 << lev
        u = np.linalg.qr(rng.standard_normal((m, 2*k,k)))[0]
        v = np.linalg.qr(rng.standard_normal((m, 2*k,k)))[0]
        d = rng.standard_normal((m,2*k,2*k))
        a = block_diag(u) @ a @ block_diag(v).T + block_diag(d)
    return a


def trial(a, l, k):
    q = 258*k*l + 4*k + 2
    env = dict(os.environ, HSS_THEORY_SEED="73")
    n = a.shape[0]
    with subprocess.Popen(["./run.sh"], cwd=Path(__file__).resolve().parent,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as p:
        def send(msg):
            p.stdin.write(json.dumps(msg)+"\n")
            p.stdin.flush()

        send({"op":"init", "id":"synthetic", "N":n, "L":l, "k":k,
              "budget":q, "time_limit_s":30.0})
        queries = 0
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("no result")
            req = json.loads(line)
            if req["op"] == "result":
                break
            assert req["op"] in ("matvec", "rmatvec")
            s = req["cols"]
            x = decode_array(req["data_b64"], (n,s))
            y = (a if req["op"] == "matvec" else a.T) @ x
            queries += s
            assert queries <= q
            send({"op":"values", "data_b64":encode_array(y)})
        assert p.wait(timeout=5) == 0
    assert queries == q
    b = decode_array(req["D0"],(2*k,2*k))
    for lev in range(1,l+1):
        m = 1 << lev
        u = decode_array(req["U"][lev-1],(m,2*k,k))
        v = decode_array(req["V"][lev-1],(m,2*k,k))
        d = decode_array(req["D"][lev-1],(m,2*k,2*k))
        b = block_diag(u) @ b @ block_diag(v).T + block_diag(d)
    return np.linalg.norm(a-b)/np.linalg.norm(a)


if __name__ == "__main__":
    for k,l in [(1,1),(2,3),(3,4)]:
        a = generate(k,l)
        err = trial(a,l,k)
        print(f"k={k}, L={l}: relative Frobenius recovery error {err:.3g}")
        assert err < 2e-12
