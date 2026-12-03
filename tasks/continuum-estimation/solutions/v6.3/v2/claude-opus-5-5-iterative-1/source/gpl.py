"""Bayesian exponent-ladder extrapolation (GP prior over correction coefficients)."""
import numpy as np

KMAX = 8


def build_ladders(cfg):
    """Return list of (E, G, logprior, tag). E exponents (K,), G log powers (K,)."""
    lad = []
    pgrid = np.round(np.arange(cfg.get('pmin', 0.15), cfg.get('pmax', 6.01), cfg.get('pstep', 0.05)), 6)
    ints = [1, 2, 3, 4, 5, 6]
    w_int = cfg.get('w_int', 3.0)       # log prior boost for integer p0
    w_frac = cfg.get('w_frac', 0.0)
    for fam in cfg.get('families', ['INT', 'EVEN', 'SING2', 'SING4', 'LOG1', 'LOGALL']):
        famw = cfg.get('fw_' + fam, 0.0)
        for p0 in pgrid:
            isint = abs(p0 - round(p0)) < 1e-9
            if fam in ('SING2', 'SING4') and isint:
                continue
            lp = famw + (w_int if isint else w_frac)
            if fam == 'INT':
                E = p0 + np.arange(KMAX); G = np.zeros(KMAX)
            elif fam == 'EVEN':
                E = p0 + 2 * np.arange(KMAX); G = np.zeros(KMAX)
            elif fam in ('SING2', 'SING4'):
                r0 = 2 if fam == 'SING2' else 4
                a = list(p0 + np.arange(KMAX)) + list(r0 + 2 * np.arange(KMAX))
                a = np.array(sorted(a))
                # drop near duplicates
                keep = [a[0]]
                for v in a[1:]:
                    if v - keep[-1] > 1e-6:
                        keep.append(v)
                E = np.array(keep[:KMAX]); G = np.zeros(len(E))
            elif fam == 'LOG1':
                E = np.concatenate([[p0], p0 + np.arange(KMAX - 1)]); G = np.zeros(KMAX); G[0] = 1
            elif fam == 'LOGALL':
                k = KMAX // 2
                E = np.repeat(p0 + np.arange(k), 2); G = np.tile([1.0, 0.0], k)
            elif fam == 'LOGEVEN':
                k = KMAX // 2
                E = np.repeat(p0 + 2 * np.arange(k), 2); G = np.tile([1.0, 0.0], k)
            lad.append((E, G, lp, (fam, p0)))
    return lad


class GPL:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.lad = build_ladders(self.cfg)
        n = len(self.lad)
        self.E = np.zeros((n, KMAX)); self.G = np.zeros((n, KMAX)); self.mask = np.zeros((n, KMAX))
        self.lp = np.zeros(n)
        for i, (E, G, lp, tag) in enumerate(self.lad):
            k = len(E)
            self.E[i, :k] = E; self.G[i, :k] = G; self.mask[i, :k] = 1; self.lp[i] = lp
            if k < KMAX:
                self.E[i, k:] = E[-1]
        self.tags = [t for (_, _, _, t) in self.lad]
        self.rgrid = np.exp(np.linspace(np.log(self.cfg.get('rmin', 0.05)), np.log(self.cfg.get('rmax', 4.0)), self.cfg.get('nr', 12)))

    def fit(self, x, y):
        cfg = self.cfg
        o = np.argsort(x); x = np.asarray(x, float)[o]; y = np.asarray(y, float)[o]
        m = len(x)
        u = x / x[-1]
        y0 = y[0]
        s = np.max(np.abs(y - y0))
        if not np.isfinite(s) or s == 0:
            return y0, {}
        z = (y - y0) / s
        noise = cfg.get('noise', 4e-16) * max(np.max(np.abs(y)), 1e-300) / s
        lu = np.log(u)
        Phi = u[None, :, None] ** self.E[:, None, :] * np.where(self.G[:, None, :] > 0, lu[None, :, None], 1.0) * self.mask[:, None, :]
        nl = len(self.lad); nr = len(self.rgrid)
        dE = self.E - self.E[:, :1]
        lam = self.rgrid[None, :, None] ** dE[:, None, :]  # nl x nr x K
        A = Phi[:, None, :, :] * lam[:, :, None, :]       # nl x nr x m x K
        eta = max(noise, cfg.get('jit', 1e-15)) ** 2
        se = np.sqrt(eta)
        Kt = A.shape[-1]
        Bm = np.zeros((nl, nr, m + Kt, Kt + 1))
        Bm[:, :, :m, 0] = 1.0 / se
        Bm[:, :, :m, 1:] = A / se
        Bm[:, :, m:, 1:] = np.eye(Kt)
        rhs = np.zeros(m + Kt); rhs[:m] = z / se
        Qf, R = np.linalg.qr(Bm)
        qy = np.einsum('lrij,i->lrj', Qf, rhs)
        diagR = np.abs(np.einsum('lrii->lri', R))
        logdetM = 2 * np.sum(np.log(np.maximum(diagR, 1e-300)), -1)
        # beta = R^{-1} qy ; L = beta[0]; var(L) ~ (R^{-1} R^{-T})_00
        beta = np.linalg.solve(R, qy[..., None])[..., 0]
        res = z - beta[..., :1] - np.einsum('lrik,lrk->lri', A, beta[..., 1:])
        Q = np.maximum(np.sum(res * res, -1) / eta + np.sum(beta[..., 1:] ** 2, -1), 1e-300)
        L = beta[..., 0]
        Rinv = np.linalg.inv(R)
        v00 = np.sum(Rinv[..., 0, :] ** 2, -1)
        ev = -0.5 * (m - 1) * np.log(Q) - 0.5 * logdetM
        lpost = ev + self.lp[:, None]
        var = Q / (m - 1) * v00
        Lr = y0 + s * L
        info = dict(lpost=lpost, L=Lr, var=var * s * s, ev=ev)
        mode = cfg.get('mode', 'map')
        lpf = lpost.ravel(); Lf = Lr.ravel(); vf = info['var'].ravel()
        if mode == 'map':
            i = np.argmax(lpf)
            return Lf[i], info
        # mixture mode
        wts = np.exp(lpf - lpf.max())
        sel = wts > 1e-8
        Lc = Lf[sel]; vc = np.maximum(vf[sel], (1e-15 * max(1, abs(Lf[np.argmax(lpf)]))) ** 2); wc = wts[sel]
        d = (Lc[:, None] - Lc[None, :]) ** 2
        dens = np.sum(wc[None, :] / np.sqrt(vc[None, :]) * np.exp(-0.5 * d / vc[None, :]), 1)
        return Lc[np.argmax(dens)], info


_default = None


def est(x, y):
    global _default
    if _default is None:
        _default = GPL({})
    return _default.fit(x, y)[0]


def est_mix(x, y):
    global _mix
    try:
        _mix
    except NameError:
        _mix = GPL({'mode': 'mix'})
    return _mix.fit(x, y)[0]


def estimate(x, y):
    return GPL({}).fit(np.asarray(x, float), np.asarray(y, float))[0]
