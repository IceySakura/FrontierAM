"""Small dense oracles for checking both theoretical readouts."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hss_client import decode_array, encode_array
from solve import dense_proxy


def run_oracle(a, ell, k, budget, mode):
    n = len(a)
    child = subprocess.Popen([str(ROOT / "run.sh"), mode], text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    columns = 0
    try:
        child.stdin.write(json.dumps(dict(op="init", id="synthetic", N=n, L=ell,
                                          k=k, budget=budget, time_limit_s=30.0))+"\n")
        child.stdin.flush()
        while True:
            line = child.stdout.readline()
            if not line:
                raise RuntimeError("the solver exited without a result")
            msg = json.loads(line)
            op = msg["op"]
            if op == "result":
                u = [None]+[decode_array(s,(1<<j,2*k,k)) for j,s in enumerate(msg["U"],1)]
                v = [None]+[decode_array(s,(1<<j,2*k,k)) for j,s in enumerate(msg["V"],1)]
                d = [decode_array(msg["D0"],(1,2*k,2*k))]
                d += [decode_array(s,(1<<j,2*k,2*k)) for j,s in enumerate(msg["D"],1)]
                c = [d[-1]]
                for j in range(ell):
                    c.append(np.stack((d[j][:,:k,k:],d[j][:,k:,:k]),axis=1).reshape(-1,k,k))
                return dense_proxy(u,v,c), columns
            if op not in ("matvec", "rmatvec"):
                raise RuntimeError("unexpected request")
            m = int(msg["cols"])
            columns += m
            assert 0 < m and columns <= budget
            x = decode_array(msg["data_b64"],(n,m))
            y = (a if op == "matvec" else a.T) @ x
            child.stdin.write(json.dumps(dict(op="values",data_b64=encode_array(y)))+"\n")
            child.stdin.flush()
    finally:
        child.stdin.close()
        rc = child.wait(timeout=30)
        if rc != 0:
            raise RuntimeError(f"solver exit code {rc}")


def main():
    for ell in (2,4,6):
        k = 2
        n = (1<<(ell+1))*k
        rng = np.random.default_rng(1661+ell)
        def bases():
            return [None]+[np.linalg.qr(rng.standard_normal((1<<j,2*k,k)))[0]
                           for j in range(1,ell+1)]
        c = [rng.standard_normal((1<<ell,2*k,2*k))]
        c += [rng.standard_normal((1<<j,k,k)) for j in range(1,ell+1)]
        clean = dense_proxy(bases(),bases(),c)
        noise = rng.standard_normal((n,n))
        noise *= 0.035*np.linalg.norm(clean)/np.linalg.norm(noise)
        d = (ell+2)*k
        for mode, q in (("--panels",(8*k+32)*ell+2*d+2),
                        ("--wavelets",(8*k+32)*ell+d)):
            b, full = run_oracle(clean,ell,k,q,mode)
            exact = np.linalg.norm(clean-b)/np.linalg.norm(clean)
            assert exact < 1e-10 and full == q
            bh, _ = run_oracle(clean+noise,ell,k,q,mode)
            reduced_q = 22*k if ell == 2 else 5*k*ell
            br, reduced = run_oracle(clean+noise,ell,k,reduced_q,mode)
            print(f"L={ell}, k={k}, {mode:10s}, exact rel={exact:.2e}; "
                  f"noisy / planted squared error, {full:3d} q: "
                  f"{(np.linalg.norm(clean+noise-bh)/np.linalg.norm(noise))**2:.3f}; "
                  f"{reduced:3d} q: {(np.linalg.norm(clean+noise-br)/np.linalg.norm(noise))**2:.3f}")


if __name__ == "__main__":
    main()
