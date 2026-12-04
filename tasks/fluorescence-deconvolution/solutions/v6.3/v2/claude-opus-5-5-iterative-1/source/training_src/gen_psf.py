import numpy as np, sys, time
sys.path.insert(0, '/workspace/dev')
from sim import rand_psf
rng = np.random.default_rng(int(sys.argv[1])); n = int(sys.argv[2])
P = np.zeros((n, 9, 9, 9), np.float32); K = np.zeros(n, np.int8)
t = time.time()
for i in range(n):
    p, k = rand_psf(rng, kind=i % 4)
    P[i] = p / p.sum(); K[i] = k
np.savez(sys.argv[3], P=P, K=K)
print('psf done', time.time() - t)
