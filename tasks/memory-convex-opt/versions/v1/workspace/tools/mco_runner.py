#!/usr/bin/env python3
"""Trusted OS-enforced stateless step runner for memory-convex-opt v1.

Imports <submission_dir>/solver.py ONCE before receiving any oracle query, then executes init_state()
and every step() call inside a fresh os.fork() child process that exits immediately via os._exit(0).
Inside a --read-only --network none container, NO globals, heap, static memory, or files can persist
from step t to step t+1 except the explicitly byte-checked `state` buffer (len(state) <= M_bytes).

Usage: python3 mco_runner.py <submission_dir>
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import struct
import sys
import traceback
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def _dec(b64: str, d: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'expected {8 * d} bytes, got {len(raw)}')
    return np.frombuffer(raw, dtype='<f8').copy()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise OSError('short write to pipe')
        sent += n


def _read_all(fd: int) -> bytes:
    chunks = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b''.join(chunks)


def _validate_x(x: np.ndarray, d: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (d,):
        raise ValueError(f'x must have shape ({d},), got {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError('x contains non-finite values')
    nrm = float(np.linalg.norm(arr))
    if nrm > 1.0 + 1e-6:
        raise ValueError(f'||x||_2 = {nrm:.6g} exceeds unit ball B_2^d')
    if nrm > 1.0:
        arr = arr / nrm
    return np.ascontiguousarray(arr, dtype='<f8')


def _run_in_child(fn, args: tuple, d: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            x_out, state_out = fn(*args)
            x_arr = _validate_x(x_out, d)
            if not isinstance(state_out, (bytes, bytearray, memoryview)):
                raise TypeError(f'state must be bytes, got {type(state_out).__name__}')
            st_bytes = bytes(state_out)
            if len(st_bytes) > M_bytes:
                raise ValueError(f'state size {len(st_bytes)} exceeds M_bytes={M_bytes}')
            payload = struct.pack('<BI', 0, len(st_bytes)) + x_arr.tobytes() + st_bytes
            _write_all(w_fd, payload)
        except BaseException as exc:
            msg = f'{type(exc).__name__}: {exc}'.encode('utf-8', 'replace')[:4096]
            try:
                _write_all(w_fd, struct.pack('<BI', 1, len(msg)) + msg)
            except OSError:
                pass
        finally:
            os.close(w_fd)
            os._exit(0)

    os.close(w_fd)
    raw = _read_all(r_fd)
    os.close(r_fd)
    _, status = os.waitpid(pid, 0)
    if len(raw) < 5:
        raise RuntimeError(f'child exited abnormally (status={status}) without output')
    tag, slen = struct.unpack('<BI', raw[:5])
    body = raw[5:]
    if tag != 0:
        raise RuntimeError(body[:slen].decode('utf-8', 'replace'))
    if len(body) != 8 * d + slen:
        raise RuntimeError(f'corrupt child payload ({len(body)} != {8 * d + slen})')
    if slen > M_bytes:
        raise ValueError(f'state size {slen} exceeds M_bytes={M_bytes}')
    x_arr = np.frombuffer(body[:8 * d], dtype='<f8').copy()
    st_bytes = body[8 * d:]
    return x_arr, st_bytes


def load_solver(sub_dir: Path):
    solver_py = sub_dir / 'solver.py'
    if not solver_py.is_file():
        raise FileNotFoundError(f'missing {solver_py}')
    sys.path.insert(0, str(sub_dir))
    spec = importlib.util.spec_from_file_location('candidate_solver', solver_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, 'init_state', None)) or not callable(getattr(mod, 'step', None)):
        raise AttributeError('solver.py must define callable init_state(d, T, M_bytes) and step(d, T, M_bytes, t, f, g, state)')
    return mod


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: mco_runner.py <submission_dir>')
    sub_dir = Path(sys.argv[1]).resolve()
    try:
        mod = load_solver(sub_dir)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError('missing init message')
        init = json.loads(line)
        if init.get('op') != 'init':
            raise RuntimeError(f'expected init, got {init.get("op")}')
        d, T, M_bytes = int(init['d']), int(init['T']), int(init['M_bytes'])

        x_cur, state = _run_in_child(mod.init_state, (d, T, M_bytes), d, M_bytes)
        sys.stdout.write(json.dumps({'op': 'query', 't': 1, 'x_b64': _enc(x_cur), 'state_bytes': len(state)}) + '\n')
        sys.stdout.flush()

        for t in range(1, T + 1):
            rep_line = sys.stdin.readline()
            if not rep_line:
                raise RuntimeError(f'missing oracle reply at t={t}')
            rep = json.loads(rep_line)
            if rep.get('op') != 'oracle':
                raise RuntimeError(f'unexpected oracle op {rep.get("op")}')
            f_val = float(rep['f'])
            g_vec = _dec(rep['g_b64'], d)
            x_next, state = _run_in_child(mod.step, (d, T, M_bytes, t, f_val, g_vec, state), d, M_bytes)
            if t < T:
                sys.stdout.write(json.dumps({'op': 'query', 't': t + 1, 'x_b64': _enc(x_next), 'state_bytes': len(state)}) + '\n')
                sys.stdout.flush()
            else:
                sys.stdout.write(json.dumps({'op': 'result', 'x_b64': _enc(x_next), 'state_bytes': len(state)}) + '\n')
                sys.stdout.flush()
    except BaseException as exc:
        sys.stdout.write(json.dumps({'op': 'error', 'error': f'{type(exc).__name__}: {exc}'}) + '\n')
        sys.stdout.flush()
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
