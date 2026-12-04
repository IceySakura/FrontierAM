import numpy as np
RL_SAVE = (2, 5, 12, 30)
class Op:
    def __init__(self, psf, shape):
        self.shape = shape
        def good(n):
            while True:
                m = n
                for f in (2, 3, 5):
                    while m % f == 0: m //= f
                if m == 1: return n
                n += 1
        self.N = tuple(good(int(s + p // 2)) for s, p in zip(shape, psf.shape))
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

def features(y, psf, save=RL_SAVE):
    """y: observed float64 (Z,Y,X); returns list of arrays [y, RL_k...]"""
    op = Op(psf.astype(np.float64), y.shape)
    ones = op.adj(np.ones(y.shape))
    ones = np.maximum(ones, 1e-6)
    x = np.full(y.shape, max(y.mean(), 1e-6))
    out = [y.copy()]
    for it in range(1, max(save) + 1):
        x = x * op.adj(y / np.maximum(op.fwd(x), 1e-6)) / ones
        if it in save: out.append(x.copy())
    return out
