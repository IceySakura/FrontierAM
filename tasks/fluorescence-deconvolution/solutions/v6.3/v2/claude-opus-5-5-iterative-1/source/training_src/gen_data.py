import numpy as np, sys, time
sys.path.insert(0, '/workspace/dev')
from sim import make_clean, rand_psf, degrade
from feats import features, Op
seed = int(sys.argv[1]); n = int(sys.argv[2]); out = sys.argv[3]
rng = np.random.default_rng(seed)
X = np.zeros((n, 5, 32, 32, 32), np.float16)
T = np.zeros((n, 32, 32, 32), np.float32)
P = np.zeros((n, 9, 9, 9), np.float32)
meta = np.zeros((n, 3), np.float32)
t0 = time.time()
for i in range(n):
    clean = make_clean(rng)
    psf, kind = rand_psf(rng)
    psf = psf.astype(np.float32).astype(np.float64); psf /= psf.sum()
    op = Op(psf, clean.shape)
    y, k, sig = degrade(rng, clean, psf, op)
    y = y.astype(np.float32).astype(np.float64)
    f = features(y, psf)
    X[i] = np.stack(f).astype(np.float16)
    T[i] = clean
    P[i] = psf
    meta[i] = (kind, k, sig)
np.savez(out, X=X, T=T, P=P, meta=meta)
print(out, 'done', time.time() - t0)
