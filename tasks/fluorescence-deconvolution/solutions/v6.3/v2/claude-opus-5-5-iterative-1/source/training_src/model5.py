import torch, torch.nn as nn, torch.nn.functional as F
RL_IT = (1, 2, 4, 8, 16, 32)
NCAND = 1 + len(RL_IT)
NAUX = 6
class Net5(nn.Module):
    """inputs: cand (B, NCAND, D,D,D) = [y, RL_1, RL_2, ...]; aux (B, NAUX, D,D,D) =
    [H^T 1, psf sz, psf sy, psf sx, log mean y, zero fraction of y].
    output: relu(sum_j softmax(logits)_j * cand_j + corr)"""
    def __init__(self, c0=16, c1=32, c2=64):
        super().__init__()
        cin = 2 * NCAND + 1 + NAUX
        C = lambda a, b: nn.Conv3d(a, b, 3, padding=1)
        self.e0a, self.e0b = C(cin, c0), C(c0, c0)
        self.e1a, self.e1b = C(c0, c1), C(c1, c1)
        self.ba, self.bb = C(c1, c2), C(c2, c2)
        self.g = nn.Linear(c2, c2)
        self.d1a, self.d1b = C(c2 + c1, c1), C(c1, c1)
        self.d0a, self.d0b = C(c1 + c0, c0), C(c0, c0)
        self.out = nn.Conv3d(c0, NCAND + 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, cand, aux):
        r = F.relu
        x = torch.cat([cand, torch.sqrt(cand.clamp_min(0)), (cand[:, :1] <= 0).float(), aux], 1)
        e0 = r(self.e0b(r(self.e0a(x))))
        e1 = r(self.e1b(r(self.e1a(F.avg_pool3d(e0, 2)))))
        b = r(self.ba(F.avg_pool3d(e1, 2)))
        b = b + self.g(b.mean((2, 3, 4)))[:, :, None, None, None]
        b = r(self.bb(b))
        u = F.interpolate(b, scale_factor=2, mode='nearest')
        d1 = r(self.d1b(r(self.d1a(torch.cat([u, e1], 1)))))
        u = F.interpolate(d1, scale_factor=2, mode='nearest')
        d0 = r(self.d0b(r(self.d0a(torch.cat([u, e0], 1)))))
        o = self.out(d0)
        w = torch.softmax(o[:, :NCAND], 1)
        return r((w * cand).sum(1) + o[:, NCAND])

def psf_moments(p):
    """p: (B,9,9,9) tensor -> (B,3) sqrt second moments along z,y,x"""
    r = torch.arange(p.shape[-1], dtype=p.dtype) - p.shape[-1] // 2
    rz = (torch.arange(p.shape[1], dtype=p.dtype) - p.shape[1] // 2)
    ry = (torch.arange(p.shape[2], dtype=p.dtype) - p.shape[2] // 2)
    rx = (torch.arange(p.shape[3], dtype=p.dtype) - p.shape[3] // 2)
    sz = (p.sum((2, 3)) * rz**2).sum(1).sqrt()
    sy = (p.sum((1, 3)) * ry**2).sum(1).sqrt()
    sx = (p.sum((1, 2)) * rx**2).sum(1).sqrt()
    return torch.stack([sz, sy, sx], 1)
