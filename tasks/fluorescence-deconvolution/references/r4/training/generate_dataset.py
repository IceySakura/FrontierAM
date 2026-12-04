"""Generate synthetic 3D fluorescence microscopy training shards with precomputed exact physics front-ends.

Usage:
  python3 generate_dataset.py --out /work/data_shard0 --n 4000 --seed 100001
  python3 generate_dataset.py --prepare-val /work/sim_val_256.npz --out /work/val_256_fe
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from physics import build_frontend
from simulator import simulate_case


def generate_shard(out_dir: Path, n: int, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    feats_path = out_dir / 'feats.fp16.bin'
    feats_mm = np.memmap(feats_path, dtype=np.float16, mode='w+', shape=(n, 12, 32, 32, 32))
    y_norm = np.empty((n, 32, 32, 32), dtype=np.float32)
    truth_norm = np.empty((n, 32, 32, 32), dtype=np.float32)
    psf_arr = np.empty((n, 9, 9, 9), dtype=np.float32)
    cond_arr = np.empty((n, 16), dtype=np.float32)
    alpha_arr = np.empty((n,), dtype=np.float32)
    sigma_arr = np.empty((n,), dtype=np.float32)
    scale_arr = np.empty((n,), dtype=np.float32)
    kind_arr = np.empty((n,), dtype=np.int32)
    true_g = np.empty((n,), dtype=np.float32)
    true_sig = np.empty((n,), dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n):
        c = simulate_case(rng, psf_kind=i % 4)
        fe = build_frontend(c['observed'], c['psf'])
        feats_mm[i] = fe['feats'].astype(np.float16)
        y_norm[i] = fe['y_norm']
        truth_norm[i] = (c['truth'].astype(np.float64) / fe['scale']).astype(np.float32)
        psf_arr[i] = c['psf']
        cond_arr[i] = fe['cond']
        alpha_arr[i] = fe['alpha']
        sigma_arr[i] = fe['sigma']
        scale_arr[i] = fe['scale']
        kind_arr[i] = c['psf_kind']
        true_g[i] = c['G']
        true_sig[i] = c['sigma_read']

        if (i + 1) % 500 == 0 or (i + 1) == n:
            elapsed = time.perf_counter() - t0
            print(f"[{out_dir.name}] {i+1}/{n} done in {elapsed:.1f}s ({elapsed/(i+1)*1000:.1f} ms/case)", flush=True)

    feats_mm.flush()
    del feats_mm
    np.savez(
        out_dir / 'meta.npz',
        y_norm=y_norm,
        truth_norm=truth_norm,
        psf=psf_arr,
        cond=cond_arr,
        alpha=alpha_arr,
        sigma=sigma_arr,
        scale=scale_arr,
        psf_kind=kind_arr,
        true_G=true_g,
        true_sigma=true_sig,
        n=np.int32(n),
        seed=np.int64(seed),
    )
    print(f"[{out_dir.name}] Saved shard ({n} cases) cleanly.", flush=True)


def prepare_val(val_npz: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(val_npz)
    obs = d['observed']
    psf = d['psf']
    truth = d['truth']
    n = len(obs)
    feats = np.empty((n, 12, 32, 32, 32), dtype=np.float32)
    y_norm = np.empty((n, 32, 32, 32), dtype=np.float32)
    truth_norm = np.empty((n, 32, 32, 32), dtype=np.float32)
    cond = np.empty((n, 16), dtype=np.float32)
    alpha = np.empty((n,), dtype=np.float32)
    sigma = np.empty((n,), dtype=np.float32)
    scale = np.empty((n,), dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(n):
        fe = build_frontend(obs[i], psf[i])
        feats[i] = fe['feats']
        y_norm[i] = fe['y_norm']
        truth_norm[i] = (truth[i].astype(np.float64) / fe['scale']).astype(np.float32)
        cond[i] = fe['cond']
        alpha[i] = fe['alpha']
        sigma[i] = fe['sigma']
        scale[i] = fe['scale']
    print(f"[val] Prepared {n} cases in {time.perf_counter() - t0:.1f}s", flush=True)
    np.savez(
        out_dir / 'val.npz',
        feats=feats,
        y_norm=y_norm,
        truth_norm=truth_norm,
        truth_raw=truth,
        psf=psf,
        cond=cond,
        alpha=alpha,
        sigma=sigma,
        scale=scale,
        psf_kind=d['psf_kind'],
        G=d['G'],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=100001)
    ap.add_argument('--prepare-val', type=Path, default=None)
    args = ap.parse_args()
    if args.prepare_val is not None:
        prepare_val(args.prepare_val, args.out)
    else:
        generate_shard(args.out, args.n, args.seed)


if __name__ == '__main__':
    main()
