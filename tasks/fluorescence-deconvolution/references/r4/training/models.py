"""Physics-informed 3D fluorescence deconvolution architectures (PyTorch).

All architectures are grounded in published human literature and designed for exact 1-to-1
pure-NumPy CPU inference within <= 5 MB float32 weights and <= 0.7 s wall time:

1. DWDN_CARE_3D:
   - Deep Wiener Deconvolution Network (Dong, Roth & Schiele, NeurIPS 2020) adapted to exact
     zero-boundary convolution via Shifted CG (Frommer 2003; Jegerlehner 1996)
   - 3D Residual U-Net (CARE: Weigert et al., Nature Methods 2018; DRUNet: Zhang et al., TPAMI 2021)
   - Space-to-Depth / PixelShuffle (Shi et al., CVPR 2016) + FiLM conditioning (Perez et al., AAAI 2018)

2. MoDL_USRNet_3D:
   - Model-Based Deep Learning (Aggarwal, Mani & Jacob, IEEE TMI 2019)
   - Deep Unfolding Network / HQS (Zhang, Van Gool & Timofte, CVPR 2020)
   - Exact zero-boundary Tobit-censored Poisson-Gaussian weighted CG data-consistency layers
     (Tobin 1958; Dempster, Laird & Rubin 1977; Foi et al., IEEE TIP 2008) + weight-shared 3D ResUNet

3. LPD_RLN_3D:
   - Learned Primal-Dual Reconstruction (Adler & Oktem, IEEE TMI 2018)
   - Richardson-Lucy Network (Li et al., Nature Methods 2022)
   - Unrolled dual-space CNN + stabilized RL multiplicative ratio + 3D ResUNet primal updater
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def unshuffle3d(x: torch.Tensor) -> torch.Tensor:
    B, C, D, H, W = x.shape
    return x.view(B, C, D // 2, 2, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(B, C * 8, D // 2, H // 2, W // 2)


def shuffle3d(x: torch.Tensor) -> torch.Tensor:
    B, C8, d, h, w = x.shape
    C = C8 // 8
    return x.view(B, C, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(B, C, d * 2, h * 2, w * 2)


def inv_mills_neg_torch(u: torch.Tensor) -> torch.Tensor:
    """Computes phi(u) / Phi(-u) stably for all u in PyTorch (matching physics.inv_mills_neg)."""
    inv_sqrt2pi = 0.3989422804014327
    inv_sqrt2 = 0.7071067811865475
    hi = u > 3.0
    u_lo = torch.clamp(u, max=3.0)
    phi_lo = torch.exp(-0.5 * u_lo * u_lo) * inv_sqrt2pi
    Phi_neg_lo = torch.clamp(0.5 * torch.erfc(u_lo * inv_sqrt2), min=1e-15)
    val_lo = phi_lo / Phi_neg_lo

    u_hi = torch.clamp(u, min=3.0)
    val_hi = u_hi + 1.0 / (u_hi + 2.0 / (u_hi + 3.0 / (u_hi + 4.0 / (u_hi + 5.0 / u_hi))))
    return torch.where(hi, val_hi, val_lo)


class BatchZeroBoundaryOps:
    """Differentiable batched exact zero-boundary 3D linear convolution A and adjoint A^T."""
    def __init__(self, psf: torch.Tensor, vol_shape=(32, 32, 32)):
        # psf: (B, kz, ky, kx)
        self.vol_shape = vol_shape
        kz, ky, kx = psf.shape[-3:]
        self.oz, self.oy, self.ox = kz // 2, ky // 2, kx // 2
        self.full = (vol_shape[0] + kz - 1, vol_shape[1] + ky - 1, vol_shape[2] + kx - 1)
        self.H = torch.fft.rfftn(psf, s=self.full, dim=(-3, -2, -1))
        self.Hc = torch.conj(self.H)

    def fwd(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, H, W)
        X = torch.fft.rfftn(x, s=self.full, dim=(-3, -2, -1))
        y = torch.fft.irfftn(X * self.H, s=self.full, dim=(-3, -2, -1))
        D, H, W = self.vol_shape
        return y[..., self.oz:self.oz + D, self.oy:self.oy + H, self.ox:self.ox + W]

    def adj(self, r: torch.Tensor) -> torch.Tensor:
        # r: (B, D, H, W)
        pad = F.pad(r, (self.ox, self.ox, self.oy, self.oy, self.oz, self.oz))
        R = torch.fft.rfftn(pad, dim=(-3, -2, -1))
        x = torch.fft.irfftn(R * self.Hc, s=self.full, dim=(-3, -2, -1))
        D, H, W = self.vol_shape
        return x[..., :D, :H, :W]


class FiLMResBlock3D(nn.Module):
    """Residual 3D block with FiLM conditioning (Perez et al. AAAI 2018; DRUNet Zhang et al. TPAMI 2021)."""
    def __init__(self, c: int, emb_dim: int = 64):
        super().__init__()
        self.c1 = nn.Conv3d(c, c, 3, padding=1)
        self.film = nn.Linear(emb_dim, 2 * c)
        self.c2 = nn.Conv3d(c, c, 3, padding=1)
        # Initialize FiLM to near-identity (gamma=0, beta=0)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.c1(x)
        gb = self.film(emb).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = F.silu(h * (1.0 + gamma) + beta)
        return x + self.c2(h)


class SpaceToDepthResUNet3D(nn.Module):
    """Fast 3D Residual U-Net using Space-to-Depth (32^3 -> 16^3 -> 8^3 -> 4^3) + 32^3 skip branch.
    All down/up layers are exact PixelUnshuffle/PixelShuffle + 1x1 conv (pure BLAS GEMM in NumPy!).
    """
    def __init__(
        self,
        cin: int = 12,
        cout: int = 1,
        cs: tuple[int, int, int, int] = (16, 32, 48, 64),
        blocks: tuple[int, int, int] = (1, 1, 2),
        emb_dim: int = 64,
        fullres: bool = False,
    ):
        super().__init__()
        c0, c1, c2, c3 = cs
        self.c0, self.c1, self.c2, self.c3 = cs
        self.fullres = fullres
        self.skip32 = nn.Conv3d(cin, c0, 3, padding=1)
        if fullres:
            self.enc0 = FiLMResBlock3D(c0, emb_dim)
            self.dec0 = FiLMResBlock3D(c0, emb_dim)
        self.stem16 = nn.Conv3d(cin * 8, c1, 1)
        self.enc1 = nn.ModuleList([FiLMResBlock3D(c1, emb_dim) for _ in range(blocks[0])])
        self.down1 = nn.Conv3d(c1 * 8, c2, 1)
        self.enc2 = nn.ModuleList([FiLMResBlock3D(c2, emb_dim) for _ in range(blocks[1])])
        self.down2 = nn.Conv3d(c2 * 8, c3, 1)
        self.mid = nn.ModuleList([FiLMResBlock3D(c3, emb_dim) for _ in range(blocks[2])])
        self.up2 = nn.Conv3d(c3, c2 * 8, 1)
        self.dec2 = nn.ModuleList([FiLMResBlock3D(c2, emb_dim) for _ in range(blocks[1])])
        self.up1 = nn.Conv3d(c2, c1 * 8, 1)
        self.dec1 = nn.ModuleList([FiLMResBlock3D(c1, emb_dim) for _ in range(blocks[0])])
        self.up0 = nn.Conv3d(c1, c0 * 8, 1)
        self.head1 = nn.Conv3d(c0, c0, 3, padding=1)
        self.head2 = nn.Conv3d(c0, cout, 1)

    def forward_trunk(self, s32: torch.Tensor, h16: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.fullres:
            s32 = self.enc0(s32, emb)
        x1 = h16
        for blk in self.enc1:
            x1 = blk(x1, emb)
        x2 = F.silu(self.down1(unshuffle3d(x1)))
        for blk in self.enc2:
            x2 = blk(x2, emb)
        xm = F.silu(self.down2(unshuffle3d(x2)))
        for blk in self.mid:
            xm = blk(xm, emb)
        d2 = shuffle3d(self.up2(xm)) + x2
        for blk in self.dec2:
            d2 = blk(d2, emb)
        d1 = shuffle3d(self.up1(d2)) + x1
        for blk in self.dec1:
            d1 = blk(d1, emb)
        d0 = F.silu(shuffle3d(self.up0(d1)) + s32)
        if self.fullres:
            d0 = self.dec0(d0, emb)
        return self.head2(F.silu(self.head1(d0)))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        s32 = F.silu(self.skip32(x))
        h16 = F.silu(self.stem16(unshuffle3d(x)))
        return self.forward_trunk(s32, h16, emb)


class CondEncoder(nn.Module):
    """Standardizes and embeds the 16-dim global PSF/noise physics descriptor."""
    def __init__(self, cond_dim: int = 16, emb_dim: int = 64):
        super().__init__()
        self.register_buffer('mean', torch.zeros(cond_dim))
        self.register_buffer('std', torch.ones(cond_dim))
        self.fc1 = nn.Linear(cond_dim, emb_dim)
        self.fc2 = nn.Linear(emb_dim, emb_dim)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        c = (cond - self.mean) / torch.clamp(self.std, min=1e-4)
        return F.silu(self.fc2(F.silu(self.fc1(c))))


class DWDN_CARE_3D(nn.Module):
    """Architecture A: Exact Zero-Boundary Multi-Shift Wiener + FiLM 3D Residual U-Net.
    Combines learned PSF/noise-adaptive linear fusion of the Multi-Shift CG bank with deep 3D U-Net residual.
    """
    ARCH_NAME = 'dwdn_care'

    def __init__(
        self,
        cs: tuple[int, int, int, int] = (16, 32, 48, 64),
        blocks: tuple[int, int, int] = (1, 1, 2),
        emb_dim: int = 64,
        fullres: bool = False,
    ):
        super().__init__()
        self.cs = cs
        self.blocks = blocks
        self.emb_dim = emb_dim
        self.fullres = fullres
        self.cond_enc = CondEncoder(16, emb_dim)
        # Adaptive convex combination weights over [y_tobit0, x_cg0, x_cg1, x_cg2, x_cg3, x_cg4] (indices 1,3,4,5,6,7)
        self.base_gate = nn.Linear(emb_dim, 6)
        self.unet = SpaceToDepthResUNet3D(cin=12, cout=1, cs=cs, blocks=blocks, emb_dim=emb_dim, fullres=fullres)

    def forward(self, feats: torch.Tensor, cond: torch.Tensor, y_norm=None, psf=None, alpha=None, sigma=None):
        emb = self.cond_enc(cond)
        w = torch.softmax(self.base_gate(emb), dim=-1)  # (B, 6)
        # Select [y_tobit0, x_cg0..4] -> indices [1, 3, 4, 5, 6, 7]
        bank = feats[:, [1, 3, 4, 5, 6, 7]]
        base = (bank * w[:, :, None, None, None]).sum(dim=1, keepdim=True)
        delta = self.unet(feats, emb)
        out = F.relu(base + delta).squeeze(1)
        return out, [out]


class MoDL_USRNet_3D(nn.Module):
    """Architecture B: Deep Unfolded Tobit-Heteroscedastic HQS-CG + Weight-Shared FiLM 3D ResUNet.
    Stage 1: Initial 3D reconstruction from 12-channel Multi-Shift CG front-end.
    Stages 2..K: Exact zero-boundary Tobit E-step + Heteroscedastic Weighted CG data-consistency
                 (warm-started, T_cg steps, noise/PSF-conditioned HQS penalty lam_k) followed by
                 weight-shared FiLM 3D ResUNet proximal refinement (MoDL + USRNet).
    """
    ARCH_NAME = 'modl_usrnet'

    def __init__(
        self,
        cs: tuple[int, int, int, int] = (12, 28, 48, 64),
        blocks: tuple[int, int, int] = (1, 1, 2),
        stages: int = 3,
        cg_iters: int = 4,
        emb_dim: int = 64,
        fullres: bool = False,
    ):
        super().__init__()
        self.cs = cs
        self.blocks = blocks
        self.stages = stages
        self.cg_iters = cg_iters
        self.emb_dim = emb_dim
        self.fullres = fullres

        self.cond_enc = CondEncoder(16, emb_dim)
        self.stage_emb = nn.Parameter(torch.zeros(stages, emb_dim))
        nn.init.normal_(self.stage_emb, std=0.05)
        self.base_gate = nn.Linear(emb_dim, 6)

        # Shared 3D ResUNet trunk (stage 1 uses unet.skip32 & unet.stem16; stages 2..K use refine_skip32 & refine_stem16)
        self.unet = SpaceToDepthResUNet3D(cin=12, cout=1, cs=cs, blocks=blocks, emb_dim=emb_dim, fullres=fullres)
        self.refine_skip32 = nn.Conv3d(12, cs[0], 3, padding=1)
        self.refine_stem16 = nn.Conv3d(12 * 8, cs[1], 1)

        # Learned per-stage noise/PSF-adaptive HQS penalty lambda_k > 0 and blend factor
        self.lam_head = nn.Linear(emb_dim, stages - 1)
        nn.init.zeros_(self.lam_head.weight)
        nn.init.constant_(self.lam_head.bias, -1.5)  # softplus(-1.5) ~ 0.20

    def _tobit_weighted_cg(
        self,
        z: torch.Tensor,
        y_norm: torch.Tensor,
        ops: BatchZeroBoundaryOps,
        alpha: torch.Tensor,
        sigma: torch.Tensor,
        lam: torch.Tensor,
    ):
        """Warm-started Weighted CG solving (A^T W A + lam I) x = A^T W y_tobit + lam z."""
        mu = torch.clamp(ops.fwd(z), min=0.0)
        with torch.no_grad():
            a_b = alpha[:, None, None, None]
            s2_b = torch.clamp(sigma[:, None, None, None] ** 2, min=1e-7)
            v = torch.clamp(a_b * mu + s2_b, min=1e-7)
            sd = torch.sqrt(v)
            is_zero = (y_norm == 0.0)
            y_imp = mu - sd * inv_mills_neg_torch(mu / sd)
            y_tobit = torch.where(is_zero, y_imp, y_norm)
            y_mean = torch.clamp(y_norm.mean(dim=(1, 2, 3), keepdim=True), min=1e-4)
            v_ref = torch.maximum(s2_b, 0.2 * a_b * y_mean)
            w = torch.clamp(v_ref / v, min=0.02, max=1.0)

        # Warm-start from x = z: exact residual r0 = A^T (w * (y_tobit - A z))
        r0 = ops.adj(w * (y_tobit - mu))
        x = z
        r = r0
        p = r
        rr = (r * r).sum(dim=(1, 2, 3), keepdim=True)
        lam_b = lam[:, None, None, None]

        for _ in range(self.cg_iters):
            Ap = ops.adj(w * ops.fwd(p)) + lam_b * p
            pAp = (p * Ap).sum(dim=(1, 2, 3), keepdim=True)
            step = rr / torch.clamp(pAp, min=1e-10)
            x = x + step * p
            r_new = r - step * Ap
            rr_new = (r_new * r_new).sum(dim=(1, 2, 3), keepdim=True)
            beta = rr_new / torch.clamp(rr, min=1e-10)
            p = r_new + beta * p
            r = r_new
            rr = rr_new

        return x, r0, y_tobit, mu, sd

    def forward(self, feats: torch.Tensor, cond: torch.Tensor, y_norm: torch.Tensor, psf: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor):
        base_emb = self.cond_enc(cond)
        w_base = torch.softmax(self.base_gate(base_emb), dim=-1)
        bank = feats[:, [1, 3, 4, 5, 6, 7]]
        base = (bank * w_base[:, :, None, None, None]).sum(dim=1, keepdim=True)

        # Stage 1: initial estimate from Multi-Shift CG front-end
        emb0 = base_emb + self.stage_emb[0]
        z = F.relu(base + self.unet(feats, emb0)).squeeze(1)
        preds = [z]

        if self.stages == 1:
            return z, preds

        ops = BatchZeroBoundaryOps(psf, vol_shape=z.shape[-3:])
        lams = F.softplus(self.lam_head(base_emb)) + 0.01  # (B, stages-1)
        is_zero_f = feats[:, 2]
        F1 = feats[:, 9]
        S = feats[:, 10]
        S_safe = torch.clamp(S, min=0.05)
        base_sq = base.squeeze(1)

        for k in range(1, self.stages):
            x_dc, g_data, y_tobit, mu, sd = self._tobit_weighted_cg(z, y_norm, ops, alpha, sigma, lams[:, k - 1])
            raw_bp = ops.adj(y_tobit - mu) / S_safe
            # 12 rich physics refinement channels
            ref_in = torch.stack([
                x_dc,
                z,
                x_dc - z,
                torch.clamp(g_data, -20.0, 20.0),
                torch.clamp(raw_bp, -20.0, 20.0),
                y_norm,
                y_tobit,
                is_zero_f,
                F1,
                S,
                sd,
                base_sq,
            ], dim=1)
            emb_k = base_emb + self.stage_emb[k]
            s32 = F.silu(self.refine_skip32(ref_in))
            h16 = F.silu(self.refine_stem16(unshuffle3d(ref_in)))
            delta = self.unet.forward_trunk(s32, h16, emb_k).squeeze(1)
            z = F.relu(x_dc + delta)
            preds.append(z)

        return z, preds


class DualBlock3D(nn.Module):
    """Lightweight measurement-space CNN block for Learned Primal-Dual (Adler & Oktem, IEEE TMI 2018)."""
    def __init__(self, cin: int = 8, c: int = 12, cout: int = 4):
        super().__init__()
        self.c1 = nn.Conv3d(cin, c, 3, padding=1)
        self.c2 = nn.Conv3d(c, c, 3, padding=1)
        self.c3 = nn.Conv3d(c, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c3(F.silu(self.c2(F.silu(self.c1(x)))))


class LPD_RLN_3D(nn.Module):
    """Architecture C: Learned Primal-Dual (Adler & Oktem, IEEE TMI 2018) + Richardson-Lucy Network
    (Li et al., Nature Methods 2022) unrolled 3D deconvolution network.

    Alternates:
    - Exact zero-boundary forward projection mu = A z
    - Measurement-space dual CNN producing learned dual residual channels + stabilized RL ratio update
    - Exact adjoint backprojection A^T of dual channels & RL ratio
    - Weight-shared FiLM 3D ResUNet primal updater with primal memory channels
    """
    ARCH_NAME = 'lpd_rln'

    def __init__(
        self,
        cs: tuple[int, int, int, int] = (12, 28, 48, 64),
        blocks: tuple[int, int, int] = (1, 1, 2),
        stages: int = 3,
        dual_c: int = 12,
        emb_dim: int = 64,
        fullres: bool = False,
    ):
        super().__init__()
        self.cs = cs
        self.blocks = blocks
        self.stages = stages
        self.dual_c = dual_c
        self.emb_dim = emb_dim
        self.fullres = fullres

        self.cond_enc = CondEncoder(16, emb_dim)
        self.stage_emb = nn.Parameter(torch.zeros(stages, emb_dim))
        nn.init.normal_(self.stage_emb, std=0.05)
        self.base_gate = nn.Linear(emb_dim, 6)

        # Primal updater outputs (delta_x, mem1, mem2) -> cout=3
        self.unet = SpaceToDepthResUNet3D(cin=12, cout=3, cs=cs, blocks=blocks, emb_dim=emb_dim, fullres=fullres)
        # Dual block: takes [mu, y_norm, y_tobit, is_zero, F1, sd, dual_mem1, dual_mem2] (8 ch)
        # outputs [bp1, bp2, dual_mem1_new, dual_mem2_new] (4 ch)
        self.dual = DualBlock3D(cin=8, c=dual_c, cout=4)
        # Refinement stage entry (12 ch)
        self.refine_skip32 = nn.Conv3d(12, cs[0], 3, padding=1)
        self.refine_stem16 = nn.Conv3d(12 * 8, cs[1], 1)

    def forward(self, feats: torch.Tensor, cond: torch.Tensor, y_norm: torch.Tensor, psf: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor):
        base_emb = self.cond_enc(cond)
        w_base = torch.softmax(self.base_gate(base_emb), dim=-1)
        bank = feats[:, [1, 3, 4, 5, 6, 7]]
        base = (bank * w_base[:, :, None, None, None]).sum(dim=1, keepdim=True)

        # Stage 1
        emb0 = base_emb + self.stage_emb[0]
        out0 = self.unet(feats, emb0)  # (B, 3, 32, 32, 32)
        z = F.relu(base.squeeze(1) + out0[:, 0])
        p_mem1, p_mem2 = out0[:, 1], out0[:, 2]
        preds = [z]

        if self.stages == 1:
            return z, preds

        ops = BatchZeroBoundaryOps(psf, vol_shape=z.shape[-3:])
        is_zero_f = feats[:, 2]
        F1 = feats[:, 9]
        S = feats[:, 10]
        S_safe = torch.clamp(S, min=0.05)
        base_sq = base.squeeze(1)
        a_b = alpha[:, None, None, None]
        s2_b = torch.clamp(sigma[:, None, None, None] ** 2, min=1e-7)
        s_b = torch.sqrt(s2_b)
        eps_rl = torch.clamp(s_b, min=0.05)  # stabilized RL denominator against read noise

        d_mem1 = torch.zeros_like(z)
        d_mem2 = torch.zeros_like(z)

        for k in range(1, self.stages):
            mu = torch.clamp(ops.fwd(z), min=0.0)
            with torch.no_grad():
                v = torch.clamp(a_b * mu + s2_b, min=1e-7)
                sd = torch.sqrt(v)
                is_zero = (y_norm == 0.0)
                y_imp = mu - sd * inv_mills_neg_torch(mu / sd)
                y_tobit = torch.where(is_zero, y_imp, y_norm)
                y_mean = torch.clamp(y_norm.mean(dim=(1, 2, 3), keepdim=True), min=1e-4)
                v_ref = torch.maximum(s2_b, 0.2 * a_b * y_mean)
                w = torch.clamp(v_ref / v, min=0.02, max=1.0)

            # Dual measurement-space CNN (Adler & Oktem 2018)
            d_in = torch.stack([mu, y_norm, y_tobit, is_zero_f, F1, sd, d_mem1, d_mem2], dim=1)
            d_out = self.dual(d_in)
            bp1 = ops.adj(d_out[:, 0]) / S_safe
            bp2 = ops.adj(d_out[:, 1]) / S_safe
            d_mem1 = d_mem1 + d_out[:, 2]
            d_mem2 = d_mem2 + d_out[:, 3]

            # Stabilized Richardson-Lucy multiplicative update (Li et al., Nature Methods 2022)
            # Ratio in measurement space using shifted positive Tobit/raw observation
            rl_ratio = ops.adj((torch.clamp(y_tobit, min=0.0) + eps_rl) / (mu + eps_rl)) / S_safe
            x_rl = torch.clamp(z * rl_ratio, 0.0, 25.0)

            # Analytical Tobit-weighted gradient backprojection
            g_tobit = ops.adj(w * (y_tobit - mu))

            ref_in = torch.stack([
                z,
                x_rl,
                x_rl - z,
                torch.clamp(g_tobit, -20.0, 20.0),
                torch.clamp(bp1, -20.0, 20.0),
                torch.clamp(bp2, -20.0, 20.0),
                p_mem1,
                p_mem2,
                F1,
                S,
                sd,
                base_sq,
            ], dim=1)
            emb_k = base_emb + self.stage_emb[k]
            s32 = F.silu(self.refine_skip32(ref_in))
            h16 = F.silu(self.refine_stem16(unshuffle3d(ref_in)))
            out_k = self.unet.forward_trunk(s32, h16, emb_k)
            z = F.relu(z + out_k[:, 0])
            p_mem1 = p_mem1 + out_k[:, 1]
            p_mem2 = p_mem2 + out_k[:, 2]
            preds.append(z)

        return z, preds


def build_model(arch: str, **kwargs) -> nn.Module:
    if arch == 'dwdn_care':
        return DWDN_CARE_3D(**kwargs)
    if arch == 'modl_usrnet':
        return MoDL_USRNet_3D(**kwargs)
    if arch == 'lpd_rln':
        return LPD_RLN_3D(**kwargs)
    raise ValueError(f"Unknown arch: {arch}")
