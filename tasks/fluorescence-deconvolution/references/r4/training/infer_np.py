"""Pure-NumPy inference engine for DWDN_CARE_3D, MoDL_USRNet_3D, and LPD_RLN_3D.

Zero PyTorch or SciPy dependency at runtime. Verified bit-close (<1e-4) to PyTorch models.py.
Supports single-model inference, exact 16-fold joint (volume, PSF) geometric self-ensemble (TTA)
sharing a single front-end evaluation, and multi-model ensembling sharing a single front-end.
"""
from __future__ import annotations

import json
import numpy as np

from physics import ZeroBoundaryOps, apply_symmetry, build_frontend, inv_mills_neg, invert_symmetry


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.maximum(x, -40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _unshuffle3d(x: np.ndarray) -> np.ndarray:
    C, D, H, W = x.shape
    return x.reshape(C, D // 2, 2, H // 2, 2, W // 2, 2).transpose(0, 2, 4, 6, 1, 3, 5).reshape(C * 8, D // 2, H // 2, W // 2)


def _shuffle3d(x: np.ndarray) -> np.ndarray:
    C8, d, h, w = x.shape
    C = C8 // 8
    return x.reshape(C, 2, 2, 2, d, h, w).transpose(0, 4, 1, 5, 2, 6, 3).reshape(C, d * 2, h * 2, w * 2)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (Cin, D, H, W), w: (Cout, Cin), b: (Cout,)
    C, D, H, W = x.shape
    out = w @ x.reshape(C, D * H * W)
    out += b[:, None]
    return out.reshape(w.shape[0], D, H, W)


def _conv3x3x3(x: np.ndarray, w_oik: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (Cin, D, H, W), w_oik: (Cout, Cin * 27), b: (Cout,)
    # Note: PyTorch Conv3d weight is (Cout, Cin, 3, 3, 3) -> reshaped (Cout, Cin * 27)
    # where inner 27 order is dz=0..2, dy=0..2, dx=0..2!
    C, D, H, W = x.shape
    xp = np.zeros((C, D + 2, H + 2, W + 2), dtype=np.float32)
    xp[:, 1:-1, 1:-1, 1:-1] = x
    cols = np.empty((C, 27, D, H, W), dtype=np.float32)
    idx = 0
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                cols[:, idx] = xp[:, dz:dz + D, dy:dy + H, dx:dx + W]
                idx += 1
    out = w_oik @ cols.reshape(C * 27, D * H * W)
    out += b[:, None]
    return out.reshape(w_oik.shape[0], D, H, W)


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return w @ x + b


def _film_resblock(x: np.ndarray, emb: np.ndarray, p: dict, prefix: str) -> np.ndarray:
    h = _conv3x3x3(x, p[f'{prefix}.c1.weight'], p[f'{prefix}.c1.bias'])
    gb = _linear(emb, p[f'{prefix}.film.weight'], p[f'{prefix}.film.bias'])
    c = x.shape[0]
    gamma = gb[:c, None, None, None]
    beta = gb[c:, None, None, None]
    h = _silu(h * (1.0 + gamma) + beta)
    return x + _conv3x3x3(h, p[f'{prefix}.c2.weight'], p[f'{prefix}.c2.bias'])


def _cond_encode(cond: np.ndarray, p: dict) -> np.ndarray:
    c = (cond - p['cond_enc.mean']) / np.maximum(p['cond_enc.std'], 1e-4)
    h = _silu(_linear(c, p['cond_enc.fc1.weight'], p['cond_enc.fc1.bias']))
    return _silu(_linear(h, p['cond_enc.fc2.weight'], p['cond_enc.fc2.bias']))


def _unet_trunk(s32: np.ndarray, h16: np.ndarray, emb: np.ndarray, p: dict, blocks: tuple[int, int, int], fullres: bool = False) -> np.ndarray:
    if fullres:
        s32 = _film_resblock(s32, emb, p, 'unet.enc0')
    x1 = h16
    for i in range(blocks[0]):
        x1 = _film_resblock(x1, emb, p, f'unet.enc1.{i}')
    x2 = _silu(_conv1x1(_unshuffle3d(x1), p['unet.down1.weight'], p['unet.down1.bias']))
    for i in range(blocks[1]):
        x2 = _film_resblock(x2, emb, p, f'unet.enc2.{i}')
    xm = _silu(_conv1x1(_unshuffle3d(x2), p['unet.down2.weight'], p['unet.down2.bias']))
    for i in range(blocks[2]):
        xm = _film_resblock(xm, emb, p, f'unet.mid.{i}')
    d2 = _shuffle3d(_conv1x1(xm, p['unet.up2.weight'], p['unet.up2.bias'])) + x2
    for i in range(blocks[1]):
        d2 = _film_resblock(d2, emb, p, f'unet.dec2.{i}')
    d1 = _shuffle3d(_conv1x1(d2, p['unet.up1.weight'], p['unet.up1.bias'])) + x1
    for i in range(blocks[0]):
        d1 = _film_resblock(d1, emb, p, f'unet.dec1.{i}')
    d0 = _silu(_shuffle3d(_conv1x1(d1, p['unet.up0.weight'], p['unet.up0.bias'])) + s32)
    if fullres:
        d0 = _film_resblock(d0, emb, p, 'unet.dec0')
    h0 = _silu(_conv3x3x3(d0, p['unet.head1.weight'], p['unet.head1.bias']))
    return _conv1x1(h0, p['unet.head2.weight'], p['unet.head2.bias'])


def _unet_full(x: np.ndarray, emb: np.ndarray, p: dict, blocks: tuple[int, int, int], fullres: bool = False) -> np.ndarray:
    s32 = _silu(_conv3x3x3(x, p['unet.skip32.weight'], p['unet.skip32.bias']))
    h16 = _silu(_conv1x1(_unshuffle3d(x), p['unet.stem16.weight'], p['unet.stem16.bias']))
    return _unet_trunk(s32, h16, emb, p, blocks, fullres=fullres)


def export_torch_to_npz(model, out_path: str) -> dict:
    """Export a PyTorch model from models.py to a compact float32 .npz file for pure-NumPy inference."""
    meta = {
        'arch': model.ARCH_NAME,
        'cs': list(model.cs),
        'blocks': list(model.blocks),
        'emb_dim': int(model.emb_dim),
        'fullres': bool(getattr(model, 'fullres', False)),
    }
    if hasattr(model, 'stages'):
        meta['stages'] = int(model.stages)
    if hasattr(model, 'cg_iters'):
        meta['cg_iters'] = int(model.cg_iters)
    if hasattr(model, 'dual_c'):
        meta['dual_c'] = int(model.dual_c)

    arrays = {'__meta_json__': np.frombuffer(json.dumps(meta).encode('utf-8'), dtype=np.uint8)}
    sd = model.state_dict()
    for k, v in sd.items():
        arr = v.detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 5:
            Cout, Cin, kd, kh, kw = arr.shape
            if kd == 1 and kh == 1 and kw == 1:
                arr = arr.reshape(Cout, Cin)
            else:
                arr = arr.reshape(Cout, Cin * kd * kh * kw)
        arrays[k] = np.ascontiguousarray(arr)
    np.savez(out_path, **arrays)
    return meta


def load_np_weights(npz_path: str) -> tuple[dict, dict]:
    with np.load(npz_path, allow_pickle=False) as d:
        meta = json.loads(d['__meta_json__'].tobytes().decode('utf-8'))
        params = {k: np.ascontiguousarray(d[k]) for k in d.files if k != '__meta_json__'}
    return meta, params


def _tobit_weighted_cg_np(
    z: np.ndarray,
    y_norm: np.ndarray,
    ops: ZeroBoundaryOps,
    alpha: float,
    sigma: float,
    lam: float,
    cg_iters: int,
):
    mu = np.maximum(ops.fwd(z.astype(np.float64)), 0.0)
    s2 = max(sigma * sigma, 1e-7)
    v = np.maximum(alpha * mu + s2, 1e-7)
    sd = np.sqrt(v)

    is_zero = (y_norm == 0.0)
    y_tobit = y_norm.astype(np.float64).copy()
    if np.any(is_zero):
        u_z = mu[is_zero] / sd[is_zero]
        y_tobit[is_zero] = mu[is_zero] - sd[is_zero] * inv_mills_neg(u_z)

    y_mean = max(float(np.mean(y_norm)), 1e-4)
    v_ref = max(s2, 0.2 * alpha * y_mean)
    w = np.clip(v_ref / v, 0.02, 1.0)

    r0 = ops.adj(w * (y_tobit - mu))
    x = z.astype(np.float64).copy()
    r = r0.copy()
    p = r.copy()
    rr = float(np.sum(r * r))

    for _ in range(cg_iters):
        Ap = ops.adj(w * ops.fwd(p)) + lam * p
        pAp = float(np.sum(p * Ap))
        step = rr / max(pAp, 1e-10)
        x = x + step * p
        r_new = r - step * Ap
        rr_new = float(np.sum(r_new * r_new))
        beta = rr_new / max(rr, 1e-10)
        p = r_new + beta * p
        r = r_new
        rr = rr_new

    return (
        x.astype(np.float32),
        r0.astype(np.float32),
        y_tobit.astype(np.float32),
        mu.astype(np.float32),
        sd.astype(np.float32),
    )


def forward_model_np(
    meta: dict,
    params: dict,
    feats: np.ndarray,
    cond: np.ndarray,
    y_norm: np.ndarray,
    psf: np.ndarray,
    alpha: float,
    sigma: float,
    ops: ZeroBoundaryOps | None = None,
) -> np.ndarray:
    """Run one single-view normalized forward pass of any exported model in pure NumPy."""
    arch = meta['arch']
    blocks = tuple(meta['blocks'])
    fullres = bool(meta.get('fullres', False))
    base_emb = _cond_encode(cond, params)
    w_base = _softmax(_linear(base_emb, params['base_gate.weight'], params['base_gate.bias']))
    # [y_tobit0, x_cg0..4] = indices [1, 3, 4, 5, 6, 7]
    bank_idx = (1, 3, 4, 5, 6, 7)
    base = np.zeros(feats.shape[1:], dtype=np.float32)
    for wi, idx in zip(w_base, bank_idx):
        base += wi * feats[idx]

    if arch == 'dwdn_care':
        delta = _unet_full(feats, base_emb, params, blocks, fullres=fullres)[0]
        return np.maximum(base + delta, 0.0)

    stages = int(meta['stages'])
    stage_emb = params['stage_emb']

    if arch == 'modl_usrnet':
        emb0 = base_emb + stage_emb[0]
        delta0 = _unet_full(feats, emb0, params, blocks, fullres=fullres)[0]
        z = np.maximum(base + delta0, 0.0)
        if stages == 1:
            return z
        if ops is None:
            ops = ZeroBoundaryOps(z.shape, psf)
        lams = _softplus(_linear(base_emb, params['lam_head.weight'], params['lam_head.bias'])) + 0.01
        cg_iters = int(meta['cg_iters'])
        is_zero_f = feats[2]
        F1 = feats[9]
        S = feats[10]
        S_safe = np.maximum(S, 0.05)

        for k in range(1, stages):
            x_dc, g_data, y_tobit, mu, sd = _tobit_weighted_cg_np(
                z, y_norm, ops, alpha, sigma, float(lams[k - 1]), cg_iters
            )
            raw_bp = ops.adj((y_tobit - mu).astype(np.float64)).astype(np.float32) / S_safe
            ref_in = np.stack([
                x_dc,
                z,
                x_dc - z,
                np.clip(g_data, -20.0, 20.0),
                np.clip(raw_bp, -20.0, 20.0),
                y_norm,
                y_tobit,
                is_zero_f,
                F1,
                S,
                sd,
                base,
            ], axis=0).astype(np.float32)
            emb_k = base_emb + stage_emb[k]
            s32 = _silu(_conv3x3x3(ref_in, params['refine_skip32.weight'], params['refine_skip32.bias']))
            h16 = _silu(_conv1x1(_unshuffle3d(ref_in), params['refine_stem16.weight'], params['refine_stem16.bias']))
            delta = _unet_trunk(s32, h16, emb_k, params, blocks, fullres=fullres)[0]
            z = np.maximum(x_dc + delta, 0.0)
        return z

    if arch == 'lpd_rln':
        emb0 = base_emb + stage_emb[0]
        out0 = _unet_full(feats, emb0, params, blocks, fullres=fullres)
        z = np.maximum(base + out0[0], 0.0)
        p_mem1 = out0[1]
        p_mem2 = out0[2]
        if stages == 1:
            return z
        if ops is None:
            ops = ZeroBoundaryOps(z.shape, psf)
        is_zero_f = feats[2]
        F1 = feats[9]
        S = feats[10]
        S_safe = np.maximum(S, 0.05)
        s2 = max(sigma * sigma, 1e-7)
        eps_rl = max(np.sqrt(s2), 0.05)
        d_mem1 = np.zeros_like(z)
        d_mem2 = np.zeros_like(z)

        for k in range(1, stages):
            mu64 = np.maximum(ops.fwd(z.astype(np.float64)), 0.0)
            v = np.maximum(alpha * mu64 + s2, 1e-7)
            sd64 = np.sqrt(v)
            is_zero = (y_norm == 0.0)
            y_tobit64 = y_norm.astype(np.float64).copy()
            if np.any(is_zero):
                y_tobit64[is_zero] = mu64[is_zero] - sd64[is_zero] * inv_mills_neg(mu64[is_zero] / sd64[is_zero])
            mu = mu64.astype(np.float32)
            sd = sd64.astype(np.float32)
            y_tobit = y_tobit64.astype(np.float32)

            d_in = np.stack([mu, y_norm, y_tobit, is_zero_f, F1, sd, d_mem1, d_mem2], axis=0).astype(np.float32)
            dh = _silu(_conv3x3x3(d_in, params['dual.c1.weight'], params['dual.c1.bias']))
            dh = _silu(_conv3x3x3(dh, params['dual.c2.weight'], params['dual.c2.bias']))
            d_out = _conv1x1(dh, params['dual.c3.weight'], params['dual.c3.bias'])
            bp1 = ops.adj(d_out[0].astype(np.float64)).astype(np.float32) / S_safe
            bp2 = ops.adj(d_out[1].astype(np.float64)).astype(np.float32) / S_safe
            d_mem1 = d_mem1 + d_out[2]
            d_mem2 = d_mem2 + d_out[3]

            rl_num = np.maximum(y_tobit64, 0.0) + eps_rl
            rl_ratio = ops.adj(rl_num / (mu64 + eps_rl)).astype(np.float32) / S_safe
            x_rl = np.clip(z * rl_ratio, 0.0, 25.0)

            y_mean = max(float(np.mean(y_norm)), 1e-4)
            v_ref = max(s2, 0.2 * alpha * y_mean)
            w = np.clip(v_ref / v, 0.02, 1.0)
            g_tobit = ops.adj(w * (y_tobit64 - mu64)).astype(np.float32)

            ref_in = np.stack([
                z,
                x_rl,
                x_rl - z,
                np.clip(g_tobit, -20.0, 20.0),
                np.clip(bp1, -20.0, 20.0),
                np.clip(bp2, -20.0, 20.0),
                p_mem1,
                p_mem2,
                F1,
                S,
                sd,
                base,
            ], axis=0).astype(np.float32)
            emb_k = base_emb + stage_emb[k]
            s32 = _silu(_conv3x3x3(ref_in, params['refine_skip32.weight'], params['refine_skip32.bias']))
            h16 = _silu(_conv1x1(_unshuffle3d(ref_in), params['refine_stem16.weight'], params['refine_stem16.bias']))
            out_k = _unet_trunk(s32, h16, emb_k, params, blocks, fullres=fullres)
            z = np.maximum(z + out_k[0], 0.0)
            p_mem1 = p_mem1 + out_k[1]
            p_mem2 = p_mem2 + out_k[2]
        return z

    raise ValueError(f"Unknown arch: {arch}")


def predict_volume_np(
    observed: np.ndarray,
    psf: np.ndarray,
    models_specs: list[tuple[dict, dict, float]],
    tta_syms: tuple[int, ...] = (0,),
    cg_iters: int = 10,
) -> np.ndarray:
    """Full end-to-end pure-NumPy inference supporting ensembling and equivariant TTA.
    models_specs: list of (meta, params, weight).
    tta_syms: tuple of sym_ids in 0..15 (shared frontend computed ONCE!).
    """
    orig_shape = observed.shape
    # Handle arbitrary shape gracefully by padding to multiples of 8 if needed
    pad_spec = tuple((0, (8 - s % 8) % 8) for s in orig_shape)
    if any(p[1] > 0 for p in pad_spec):
        obs_in = np.pad(observed, pad_spec, mode='constant')
    else:
        obs_in = observed

    fe = build_frontend(obs_in, psf, cg_iters=cg_iters)
    feats0 = fe['feats']
    cond0 = fe['cond']
    y_norm0 = fe['y_norm']
    scale = fe['scale']
    alpha = fe['alpha']
    sigma = fe['sigma']
    ops0 = fe['ops']

    acc = np.zeros(obs_in.shape, dtype=np.float64)
    total_w = 0.0

    for sym in tta_syms:
        if sym == 0:
            feats_s, cond_s, y_s, psf_s, ops_s = feats0, cond0, y_norm0, psf, ops0
        else:
            feats_s = apply_symmetry(feats0, sym)
            cond_s = apply_symmetry(cond0, sym, is_cond=True)
            y_s = apply_symmetry(y_norm0, sym)
            psf_s = apply_symmetry(psf, sym)
            ops_s = None  # lazily created only if unrolled model needs A, A^T

        for meta, params, w in models_specs:
            pred_s = forward_model_np(meta, params, feats_s, cond_s, y_s, psf_s, alpha, sigma, ops=ops_s)
            if sym != 0:
                pred_s = invert_symmetry(pred_s, sym)
            acc += float(w) * pred_s.astype(np.float64)
            total_w += float(w)

    pred = np.maximum((acc / max(total_w, 1e-12)) * scale, 0.0)
    if any(p[1] > 0 for p in pad_spec):
        pred = pred[:orig_shape[0], :orig_shape[1], :orig_shape[2]]
    return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
