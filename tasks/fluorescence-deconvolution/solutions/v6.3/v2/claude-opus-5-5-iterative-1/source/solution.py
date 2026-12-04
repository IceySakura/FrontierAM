"""3D fluorescence deconvolution: Richardson-Lucy feature stack + small 3D U-Net (numpy inference)."""
import os, sys, time
T0 = time.monotonic()
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL_IT = (1, 2, 4, 8, 16, 32)


def _good(n):
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


class Op:
    """'same' 3D linear convolution with zero extension (FFT based) and its adjoint."""
    def __init__(self, psf, shape):
        self.N = tuple(_good(int(s + p // 2)) for s, p in zip(shape, psf.shape))
        k = np.zeros(self.N)
        pz, py, px = psf.shape
        k[:pz, :py, :px] = psf
        k = np.roll(k, (-(pz // 2), -(py // 2), -(px // 2)), axis=(0, 1, 2))
        self.K = np.fft.rfftn(k)
        self.Kc = np.conj(self.K)
        self.sl = tuple(slice(0, s) for s in shape)

    def fwd(self, x):
        return np.fft.irfftn(np.fft.rfftn(x, self.N) * self.K, self.N)[self.sl]

    def adj(self, r):
        return np.fft.irfftn(np.fft.rfftn(r, self.N) * self.Kc, self.N)[self.sl]


def candidates(y, psf):
    """observation and boundary-normalised Richardson-Lucy iterates (flat start), plus auxiliary maps:
    H^T 1, PSF second moments (z, y, x), log mean of y, fraction of zeros in y."""
    op = Op(psf, y.shape)
    ones = np.maximum(op.adj(np.ones(y.shape)), 1e-6)
    x = np.full(y.shape, max(float(y.mean()), 1e-6))
    out = [y.copy()]
    for it in range(1, max(RL_IT) + 1):
        x = x * op.adj(y / np.maximum(op.fwd(x), 1e-6)) / ones
        if it in RL_IT:
            out.append(x.copy())
    cand = np.stack(out).astype(np.float32)
    mom = []
    for ax in range(3):
        r = np.arange(psf.shape[ax]) - psf.shape[ax] // 2
        mom.append(np.sqrt((psf.sum(tuple(a for a in range(3) if a != ax)) * r ** 2).sum()))
    aux = np.empty((6,) + y.shape, np.float32)
    aux[0] = ones
    aux[1], aux[2], aux[3] = mom
    aux[4] = np.log(max(float(y.mean()), 1e-6))
    aux[5] = float((y <= 0).mean())
    return cand, aux


class UNetNP:
    """numpy port of the trained 3D U-Net; channels-last, zero-padded flat layout."""
    def __init__(self, w):
        self.w = {}
        for k in ('e0a', 'e0b', 'e1a', 'e1b', 'ba', 'bb', 'd1a', 'd1b', 'd0a', 'd0b'):
            W = w[k + '.weight'].astype(np.float32)
            self.w[k] = (np.ascontiguousarray(W.transpose(2, 3, 4, 1, 0).reshape(27, W.shape[1], W.shape[0])),
                         w[k + '.bias'].astype(np.float32))
        self.gW = w['g.weight'].astype(np.float32)
        self.gb = w['g.bias'].astype(np.float32)
        Wo = w['out.weight'].astype(np.float32)
        self.oW = np.ascontiguousarray(Wo.reshape(Wo.shape[0], Wo.shape[1]).T)
        self.ob = w['out.bias'].astype(np.float32)
        self.c0 = self.w['e0b'][1].shape[0]
        self.c1 = self.w['e1b'][1].shape[0]
        self.c2 = self.w['bb'][1].shape[0]

    @staticmethod
    def conv(xs, Ws, b, D, relu=True):
        P = D + 2
        M = P ** 3
        Cout = Ws[0].shape[2]
        out = np.empty((M, Cout), np.float32)
        out[:] = b
        offs = [dz * P * P + dy * P + dx for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        lo = P * P + P + 1
        hi = M - lo
        for x, W in zip(xs, Ws):
            for k, off in enumerate(offs):
                out[lo:hi] += x[lo + off:hi + off] @ W[k]
        if relu:
            np.maximum(out, 0, out)
        o = out.reshape(P, P, P, Cout)
        o[0] = 0; o[-1] = 0; o[:, 0] = 0; o[:, -1] = 0; o[:, :, 0] = 0; o[:, :, -1] = 0
        return out

    @staticmethod
    def pad(v):
        D = v.shape[0]
        C = v.shape[-1]
        o = np.zeros((D + 2, D + 2, D + 2, C), np.float32)
        o[1:-1, 1:-1, 1:-1] = v
        return o.reshape(-1, C)

    @staticmethod
    def interior(x, D):
        P = D + 2
        return x.reshape(P, P, P, -1)[1:-1, 1:-1, 1:-1]

    def pool(self, x, D):
        v = self.interior(x, D)
        C = v.shape[-1]
        d = D // 2
        return self.pad(v.reshape(d, 2, d, 2, d, 2, C).mean((1, 3, 5)))

    def up(self, x, D):
        v = self.interior(x, D)
        C = v.shape[-1]
        o = np.zeros((2 * D + 2, 2 * D + 2, 2 * D + 2, C), np.float32)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    o[1 + a:2 * D + 1:2, 1 + b:2 * D + 1:2, 1 + c:2 * D + 1:2] = v
        return o.reshape(-1, C)

    def __call__(self, cand, aux):
        D = cand.shape[1]
        w = self.w
        feats = np.concatenate([cand, np.sqrt(np.maximum(cand, 0)), (cand[:1] <= 0).astype(np.float32), aux], 0)
        x = self.pad(np.ascontiguousarray(feats.transpose(1, 2, 3, 0), dtype=np.float32))
        e0 = self.conv([x], [w['e0a'][0]], w['e0a'][1], D)
        e0 = self.conv([e0], [w['e0b'][0]], w['e0b'][1], D)
        D1 = D // 2
        e1 = self.conv([self.pool(e0, D)], [w['e1a'][0]], w['e1a'][1], D1)
        e1 = self.conv([e1], [w['e1b'][0]], w['e1b'][1], D1)
        D2 = D1 // 2
        b = self.conv([self.pool(e1, D1)], [w['ba'][0]], w['ba'][1], D2)
        gv = self.interior(b, D2).reshape(-1, self.c2).mean(0)
        gv = self.gW @ gv + self.gb
        b = self.pad(self.interior(b, D2) + gv)
        b = self.conv([b], [w['bb'][0]], w['bb'][1], D2)
        u = self.up(b, D2)
        Wd = w['d1a'][0]
        d1 = self.conv([u, e1], [Wd[:, :self.c2], Wd[:, self.c2:]], w['d1a'][1], D1)
        d1 = self.conv([d1], [w['d1b'][0]], w['d1b'][1], D1)
        u = self.up(d1, D1)
        Wd = w['d0a'][0]
        d0 = self.conv([u, e0], [Wd[:, :self.c1], Wd[:, self.c1:]], w['d0a'][1], D)
        d0 = self.conv([d0], [w['d0b'][0]], w['d0b'][1], D)
        o = self.interior(d0, D) @ self.oW + self.ob  # (D,D,D,ncand+1)
        nc = cand.shape[0]
        lg = o[..., :nc]
        lg = lg - lg.max(-1, keepdims=True)
        e = np.exp(lg)
        mix = (e * cand.transpose(1, 2, 3, 0)).sum(-1) / e.sum(-1)
        return np.maximum(mix + o[..., nc], 0)


def deadline():
    try:
        return float(os.environ['DECONV_DEADLINE_MONOTONIC'])
    except Exception:
        return T0 + float(os.environ.get('TIME_BUDGET_SECONDS', '1.25'))


def save(path, arr):
    arr = np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    np.maximum(arr, 0, out=arr)
    with open(path, 'wb') as f:
        np.save(f, arr, allow_pickle=False)
        f.flush()


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as d:
        y = np.asarray(d['observed'], dtype=np.float64)
        psf = np.asarray(d['psf'], dtype=np.float64)
    y = np.nan_to_num(np.maximum(y, 0))
    psf = np.maximum(np.nan_to_num(psf), 0)
    psf = psf / max(psf.sum(), 1e-12)
    dl = deadline()
    shape_ok = y.ndim == 3 and all(s % 4 == 0 for s in y.shape) and len(set(y.shape)) == 1
    cand, aux = candidates(y, psf)
    est = cand[2]  # fallback: 2 RL iterations
    # network inference if the shape is supported and time allows; if a second set of weights is shipped and
    # time permits, average the two networks (checkpoint ensemble)
    if shape_ok and time.monotonic() < dl - 0.6:
        outs = []
        for name in ('weights.npz', 'weights2.npz'):
            path = os.path.join(HERE, name)
            if not os.path.exists(path):
                break
            if outs and time.monotonic() + 1.5 * tau + 0.2 >= dl:
                break
            try:
                t1 = time.monotonic()
                with np.load(path, allow_pickle=False) as wz:
                    w = {k: wz[k] for k in wz.files}
                out = UNetNP(w)(cand, aux)
                tau = time.monotonic() - t1
                if np.all(np.isfinite(out)):
                    outs.append(out)
            except Exception as e:  # fall back to the RL estimate / first network
                print('net failed', name, e)
                break
        if outs:
            est = outs[0] if len(outs) == 1 else 0.5 * (outs[0] + outs[1])
    save(outp, est)


if __name__ == '__main__':
    main()
