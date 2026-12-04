import numpy as np, torch, time, glob, sys, os, math
sys.path.insert(0, '/workspace/dev')
torch.set_num_threads(1)
from model5 import Net5, RL_IT, psf_moments
from feats import Op
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--minutes', type=float, default=60)
ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--out', default='ckpt/net3')
ap.add_argument('--init', default='')
ap.add_argument('--evalevery', type=int, default=300)
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

def np_cands(y, psf):
    op = Op(psf, y.shape)
    ones = np.maximum(op.adj(np.ones(y.shape)), 1e-6)
    x = np.full(y.shape, max(float(y.mean()), 1e-6))
    out = [y.copy()]
    for it in range(1, max(RL_IT) + 1):
        x = x * op.adj(y / np.maximum(op.fwd(x), 1e-6)) / ones
        if it in RL_IT: out.append(x.copy())
    cand = np.stack(out).astype(np.float32)
    zr = np.arange(psf.shape[0]) - psf.shape[0] // 2; yr = np.arange(psf.shape[1]) - psf.shape[1] // 2; xr = np.arange(psf.shape[2]) - psf.shape[2] // 2
    mom = [np.sqrt((psf.sum((1, 2)) * zr**2).sum()), np.sqrt((psf.sum((0, 2)) * yr**2).sum()), np.sqrt((psf.sum((0, 1)) * xr**2).sum())]
    aux = np.empty((6,) + y.shape, np.float32)
    aux[0] = ones; aux[1] = mom[0]; aux[2] = mom[1]; aux[3] = mom[2]
    aux[4] = np.log(max(float(y.mean()), 1e-6)); aux[5] = float((y <= 0).mean())
    return cand, aux
DEV = []
for f in sorted(glob.glob('/workspace/public-dev/cases/case_??.npz')):
    d = np.load(f); y = d['observed'].astype(np.float64); p = d['psf'].astype(np.float64)
    t = np.load(f.replace('.npz', '_truth.npy')).astype(np.float64)
    c_, a_ = np_cands(y, p); DEV.append((c_, a_, t))
def dev_eval(net):
    net.eval(); errs = []
    with torch.no_grad():
        for X, A, t in DEV:
            pr = net(torch.from_numpy(X)[None], torch.from_numpy(A)[None])[0].double().numpy()
            errs.append(min(np.mean((pr - t)**2) / np.mean(t**2), 1.0))
    net.train()
    return np.mean(errs), errs

def load_T():
    Ts = []
    for f in sorted(glob.glob('/run/atr/data/shard_*.npz')) + sorted(glob.glob('/run/atr/data/clean_*.npz')):
        try:
            d = np.load(f); Ts.append(d['T'])
        except Exception as e:
            print('skip', f, e)
    return torch.from_numpy(np.concatenate(Ts))
T = load_T(); nfiles = len(glob.glob('/run/atr/data/*.npz'))
PB = np.concatenate([np.load(f)['P'] for f in sorted(glob.glob('/run/atr/data/psfbank_*.npz'))])
print('clean', T.shape, 'psfs', PB.shape, flush=True)
N = 36; D = 32
def psf_fft(p):
    B = p.shape[0]
    k = torch.zeros(B, N, N, N, dtype=torch.float32)
    k[:, :9, :9, :9] = p
    k = torch.roll(k, (-4, -4, -4), dims=(1, 2, 3))
    return torch.fft.rfftn(k, dim=(1, 2, 3))
def conv(x, K):
    return torch.fft.irfftn(torch.fft.rfftn(x, s=(N, N, N), dim=(1, 2, 3)) * K, s=(N, N, N), dim=(1, 2, 3))[:, :D, :D, :D]
def simulate(clean, psf):
    B = clean.shape[0]
    K = psf_fft(psf); Kc = torch.conj(K)
    b = conv(clean, K).clamp_min(0)
    k = torch.exp(torch.empty(B, 1, 1, 1, dtype=torch.float32).uniform_(math.log(9), math.log(230)))
    sig = torch.exp(torch.empty(B, 1, 1, 1, dtype=torch.float32).uniform_(math.log(0.003), math.log(0.085)))
    y = torch.poisson(b * k) / k + torch.randn_like(b) * sig
    y = y.clamp_min(0)
    ones = conv(torch.ones_like(y), Kc).clamp_min(1e-6)
    x = y.mean((1, 2, 3), keepdim=True).clamp_min(1e-6).expand_as(y).clone()
    feats = [y]
    for it in range(1, max(RL_IT) + 1):
        x = x * conv(y / conv(x, K).clamp_min(1e-6), Kc) / ones
        if it in RL_IT: feats.append(x)
    mom = psf_moments(psf)
    aux = torch.empty(B, 6, D, D, D)
    aux[:, 0] = ones
    aux[:, 1:4] = mom[:, :, None, None, None]
    aux[:, 4] = torch.log(y.mean((1, 2, 3)).clamp_min(1e-6))[:, None, None, None]
    aux[:, 5] = (y <= 0).float().mean((1, 2, 3))[:, None, None, None]
    return torch.stack(feats, 1).float(), aux

net = Net5()
if args.init:
    net.load_state_dict(torch.load(args.init))
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
t_start = time.time(); budget = args.minutes * 60
step = 0; ema = None; tsim = 0; tnet = 0; gn_ema = None; best = 9.0; nclip = 0
m, errs = dev_eval(net)
print('DEV init mean %.4f' % m, ' '.join('%.3f' % e for e in errs), flush=True)
while True:
    el = time.time() - t_start
    if el > budget: break
    frac = el / budget
    lr = args.lr * (0.5 * (1 + math.cos(math.pi * frac))) * min(1, (step + 1) / 100) + 1e-6
    for g in opt.param_groups: g['lr'] = lr
    t0 = time.time()
    idx = torch.randint(0, T.shape[0], (args.bs,))
    tb = T[idx].float()
    for ax in (1, 2, 3):
        if np.random.rand() < 0.5: tb = tb.flip(ax)
    if np.random.rand() < 0.5: tb = tb.transpose(2, 3)
    tb = tb.contiguous()
    pidx = torch.randint(0, PB.shape[0], (args.bs,))
    pb = torch.from_numpy(PB[pidx.numpy()]).float()
    with torch.no_grad():
        xb, ab = simulate(tb, pb)
    tb = tb.float()
    t1 = time.time()
    pr = net(xb, ab)
    loss = (((pr - tb)**2).mean((1, 2, 3)) / (tb**2).mean((1, 2, 3)).clamp_min(1e-8)).mean()
    opt.zero_grad(); loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1e9))
    if gn_ema is not None and gn > 2.0 * gn_ema:
        for p_ in net.parameters():
            if p_.grad is not None: p_.grad.mul_(2.0 * gn_ema / gn)
        nclip += 1
    gn_ema = gn if gn_ema is None else 0.98 * gn_ema + 0.02 * min(gn, 2.0 * gn_ema)
    if not np.isfinite(gn):
        opt.zero_grad()
    opt.step()
    t2 = time.time(); tsim += t1 - t0; tnet += t2 - t1
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    step += 1
    if step % 50 == 0:
        print('step %d t %.0f lr %.2e loss %.4f  (sim %.3f net %.3f s/step) gn_ema %.3g clipped %d' % (step, el, lr, ema, tsim / step, tnet / step, gn_ema, nclip), flush=True)
    if step % args.evalevery == 0:
        m, errs = dev_eval(net)
        print('DEV step %d mean %.4f' % (step, m), ' '.join('%.3f' % e for e in errs), flush=True)
        torch.save(net.state_dict(), args.out + '.pt')
        torch.save(net.state_dict(), args.out + '_s%d.pt' % step)
        if m < best:
            best = m; torch.save(net.state_dict(), args.out + '_best.pt')
        nf = len(glob.glob('/run/atr/data/*.npz'))
        if nf != nfiles:
            T = load_T(); nfiles = nf; print('clean', T.shape, flush=True)
m, errs = dev_eval(net)
print('DEV final step %d mean %.4f' % (step, m), ' '.join('%.3f' % e for e in errs), flush=True)
torch.save(net.state_dict(), args.out + '.pt')
