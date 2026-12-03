"""Bayesian exponent-ladder extrapolation, v2: coarse grid over ladder families + zoom refinement of p0."""
import numpy as np

KMAX = 8
FAMS = ('INT', 'EVEN', 'SING2', 'SING4', 'SING1', 'LOG1', 'LOGALL', 'LOGEVEN')


def ladder(fam, p0, kmax=None):
    kmax = kmax or KMAX
    if fam == 'INT':
        E = p0 + np.arange(kmax); G = np.zeros(kmax)
    elif fam == 'EVEN':
        E = p0 + 2 * np.arange(kmax); G = np.zeros(kmax)
    elif fam in ('SING1', 'SING2', 'SING4'):
        r0, st = {'SING1': (1, 1), 'SING2': (2, 2), 'SING4': (4, 2)}[fam]
        a = np.sort(np.concatenate([p0 + np.arange(kmax), r0 + st * np.arange(kmax)]))
        keep = [a[0]]
        for v in a[1:]:
            if v - keep[-1] > 1e-6:
                keep.append(v)
        E = np.array(keep[:kmax]); G = np.zeros(len(E))
    elif fam == 'ZETA':
        E = p0 + np.concatenate([[0, 1, 2], 4 + 2 * np.arange(kmax - 3)]); G = np.zeros(kmax)
    elif fam == 'EM':
        E = p0 + np.concatenate([[0, 1], 3 + 2 * np.arange(kmax - 2)]); G = np.zeros(kmax)
    elif fam == 'LOG1':
        E = np.concatenate([[p0], p0 + np.arange(kmax - 1)]); G = np.zeros(kmax); G[0] = 1
    elif fam == 'LOGALL':
        k = kmax // 2
        E = np.repeat(p0 + np.arange(k), 2); G = np.tile([1.0, 0.0], k)
    elif fam == 'LOGEVEN':
        k = kmax // 2
        E = np.repeat(p0 + 2 * np.arange(k), 2); G = np.tile([1.0, 0.0], k)
    elif fam in ('SL2', 'SL4', 'SL1'):
        # log-singular with fractional p: {(p+j, log), (p+j, 1)} U regular ladder
        r0, st = {'SL1': (1, 1), 'SL2': (2, 2), 'SL4': (4, 2)}[fam]
        items = [(p0 + j, 1.0) for j in range(kmax)] + [(p0 + j, 0.0) for j in range(kmax)] + [(r0 + st * j, 0.0) for j in range(kmax)]
        items.sort(key=lambda t: (t[0], -t[1]))
        keep = []
        for e, g in items:
            if keep and abs(keep[-1][0] - e) < 1e-6 and keep[-1][1] == g:
                continue
            keep.append((e, g))
        keep = keep[:kmax]
        E = np.array([k[0] for k in keep]); G = np.array([k[1] for k in keep])
    elif isinstance(fam, tuple) and fam[0] in ('TWOE2', 'TWOE1'):
        q = fam[1]
        r0, st = (2, 2) if fam[0] == 'TWOE2' else (1, 1)
        a = np.sort(np.concatenate([p0 + np.arange(kmax), q + np.arange(kmax), r0 + st * np.arange(kmax)]))
        keep = [a[0]]
        for v in a[1:]:
            if v - keep[-1] > 1e-6:
                keep.append(v)
        E = np.array(keep[:kmax]); G = np.zeros(len(E))
    elif isinstance(fam, tuple) and fam[0] == 'TWO':
        q = fam[1]
        a = np.sort(np.concatenate([p0 + np.arange(kmax), q + np.arange(kmax)]))
        E = a[:kmax]; G = np.zeros(kmax)
    else:
        raise ValueError(fam)
    return E, G


def stack(lads):
    n = len(lads)
    E = np.zeros((n, KMAX)); G = np.zeros((n, KMAX)); M = np.zeros((n, KMAX))
    for i, (e, g) in enumerate(lads):
        k = len(e)
        E[i, :k] = e; G[i, :k] = g; M[i, :k] = 1
        if k < KMAX:
            E[i, k:] = e[-1]
    return E, G, M


def exp_phi(fams, avals, u, kmax=None):
    """Basis for exponential families. EXP: exp(-k a (1/u - 1)), k=1..K; EXPP: u^j exp(-a (1/u - 1))."""
    kmax = kmax or KMAX
    n = len(avals)
    Phi = np.zeros((n, len(u), kmax)); dE = np.zeros((n, kmax))
    t = 1.0 / u - 1.0
    for i, (f, a) in enumerate(zip(fams, avals)):
        if f == 'EXP':
            k = np.arange(1, kmax + 1)
            Phi[i] = np.exp(-a * t[:, None] * k[None, :])
            dE[i] = k - 1
        else:
            j = np.arange(kmax)
            Phi[i] = u[:, None] ** j[None, :] * np.exp(-a * t)[:, None]
            dE[i] = j
    return Phi, dE


def evaluate(E, G, M, rgrid, u, z, eta, Phi=None, dE=None):
    """Batched GP evidence. Returns ev (n x nr), L (n x nr), var (n x nr) in z units."""
    m = len(u)
    if Phi is None:
        lu = np.log(u)
        Phi = u[None, :, None] ** E[:, None, :] * np.where(G[:, None, :] > 0, lu[None, :, None] ** np.maximum(G[:, None, :], 1), 1.0) * M[:, None, :]
        dE = E - E[:, :1]
    lam = rgrid[None, :, None] ** dE[:, None, :]
    A = Phi[:, None, :, :] * lam[:, :, None, :]
    nl, nr = Phi.shape[0], len(rgrid)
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
    beta = np.linalg.solve(R, qy[..., None])[..., 0]
    res = z - beta[..., :1] - np.einsum('lrik,lrk->lri', A, beta[..., 1:])
    Q = np.maximum(np.sum(res * res, -1) / eta + np.sum(beta[..., 1:] ** 2, -1), 1e-300)
    Rinv = np.linalg.inv(R)
    v00 = np.sum(Rinv[..., 0, :] ** 2, -1)
    ev = -0.5 * (m - 1) * np.log(Q) - 0.5 * logdetM
    var = Q / max(m - 1, 1) * v00
    return ev, beta[..., 0], var


class GPL2:
    def __init__(self, cfg=None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.fams = cfg.get('families', ('INT', 'EVEN', 'SING2', 'SING4', 'LOG1', 'LOGALL'))
        step = cfg.get('pstep', 0.05)
        self.pgrid = np.round(np.arange(cfg.get('pmin', 0.15), cfg.get('pmax', 6.0) + 1e-9, step), 6)
        self.rgrid = np.exp(np.linspace(np.log(cfg.get('rmin', 0.02)), np.log(cfg.get('rmax', 4.0)), cfg.get('nr', 14)))
        tags, lads, lp = [], [], []
        for fam in self.fams:
            fw = cfg.get('fw_' + fam, 0.0)
            for p0 in self.pgrid:
                isint = abs(p0 - round(p0)) < 1e-9
                if fam.startswith('SING') and isint:
                    continue
                tags.append((fam, float(p0), isint))
                lads.append(ladder(fam, p0))
                ishalf = (not isint) and abs(2 * p0 - round(2 * p0)) < 1e-9
                lp.append(fw + (cfg.get('w_int', 3.0) if isint else 0.0) + (cfg.get('w_half', 0.0) if ishalf else 0.0))
        if cfg.get('two', False):
            fw = cfg.get('fw_TWO', 0.0)
            for p0 in np.round(np.arange(cfg.get('pmin', 0.15), cfg.get('two_pmax', 4.0) + 1e-9, cfg.get('two_step', 0.1)), 6):
                for d in np.round(np.arange(cfg.get('two_step', 0.1), 0.951, cfg.get('two_step', 0.1)), 6):
                    q = p0 + d
                    isint_p = abs(p0 - round(p0)) < 1e-9
                    tname = cfg.get('two_kind', 'TWO')
                    tags.append(((tname, float(q)), float(p0), False))
                    lads.append(ladder((tname, q), p0))
                    lp.append(fw + (cfg.get('w_int2', 1.5) if isint_p else 0.0) + (cfg.get('w_int2', 1.5) if abs(q - round(q)) < 1e-9 else 0.0))
        self.tags = tags
        self.E, self.G, self.M = stack(lads)
        self.lp = np.array(lp)

    def _exp_family(self, f, u, z, eta):
        """Grid + zoom over the decay rate a (in units of 1/u); returns flattened (lpost, L, var)."""
        cfg = self.cfg
        fw = cfg.get('fw_' + f, 0.0)
        agrid = np.exp(np.linspace(np.log(cfg.get('amin', 0.02)), np.log(cfg.get('amax', 60.0)), cfg.get('na', 40)))
        Phi, dE = exp_phi([f] * len(agrid), agrid, u)
        ev, L, var = evaluate(None, None, None, self.rgrid, u, z, eta, Phi=Phi, dE=dE)
        lp = ev + fw
        outl, outL, outv = list(lp.ravel()), list(L.ravel()), list(var.ravel())
        k = np.unravel_index(np.argmax(lp), lp.shape)
        la = np.log(agrid[k[0]]); hw = np.log(agrid[1] / agrid[0])
        best = (lp[k], L[k], var[k])
        for it in range(cfg.get('zoom_iters', 4)):
            avs = np.exp(la + np.linspace(-hw, hw, 11))
            Phi, dE = exp_phi([f] * len(avs), avs, u)
            e2, L2, v2 = evaluate(None, None, None, self.rgrid, u, z, eta, Phi=Phi, dE=dE)
            lp2 = e2 + fw
            k2 = np.unravel_index(np.argmax(lp2), lp2.shape)
            if lp2[k2] > best[0]:
                best = (lp2[k2], L2[k2], v2[k2]); la = np.log(avs[k2[0]])
            hw /= 4
        outl.append(best[0] - cfg.get('occam', 0.0)); outL.append(best[1]); outv.append(best[2])
        return outl, outL, outv

    def _decide(self, lf, Lr, vr):
        """Bayes decision under log loss over the candidate pool."""
        cfg = self.cfg
        tau = cfg.get('tau', 1.0)
        ok = np.isfinite(lf) & np.isfinite(Lr) & np.isfinite(vr)
        lf, Lr, vr = lf[ok], Lr[ok], vr[ok]
        w = np.exp((lf - lf.max()) / tau)
        sel = np.argsort(-w)[:cfg.get('ncand', 300)]
        w = w[sel]; Lc = Lr[sel]
        vc = vr[sel] * cfg.get('kappa', 1.0) + (cfg.get('vfloor', 1e-13) * max(1.0, abs(Lc[0]))) ** 2
        w = w / w.sum()
        D = 0.5 * np.log((Lc[:, None] - Lc[None, :]) ** 2 + vc[None, :])
        risk = D @ w
        return Lc[np.argmin(risk)]

    def fit(self, x, y, return_info=False):
        cfg = self.cfg
        o = np.argsort(x); x = np.asarray(x, float)[o]; y = np.asarray(y, float)[o]
        m = len(x)
        u = x / x[-1]
        y0 = y[0]
        s = np.max(np.abs(y - y0))
        if not np.isfinite(s) or s == 0:
            return y0
        z = (y - y0) / s
        noise = cfg.get('noise', 4e-16) * max(np.max(np.abs(y)), 1e-300) / s
        eta = max(noise, cfg.get('jit', 1e-15)) ** 2
        ev, L, var = evaluate(self.E, self.G, self.M, self.rgrid, u, z, eta)
        alpha = cfg.get('cond_alpha', 0.0)
        if alpha and m >= 4:
            nd = cfg.get('cond_drop', 1)
            ev_sub, _, _ = evaluate(self.E, self.G, self.M, self.rgrid, u[nd:], z[nd:], eta)
            ev = ev - alpha * ev_sub
        lpost = ev + self.lp[:, None]
        best = lpost.max(1)
        mode = cfg.get('mode', 'map')
        if mode == 'bayeslog' and not cfg.get('refine', True):
            return self._decide(lpost.ravel(), (y0 + s * L).ravel(), (var * s * s).ravel())
        if mode in ('famavg', 'ravg', 'famavg_r'):
            Lr = y0 + s * L
            if mode == 'ravg':
                # marginalize r for each ladder, then MAP over ladders
                mx = lpost.max(1, keepdims=True)
                w = np.exp(lpost - mx)
                Z = np.log(w.sum(1)) + mx[:, 0]
                Lm = (w * Lr).sum(1) / w.sum(1)
                return Lm[np.argmax(Z)]
            fams = np.array([t[0] for t in self.tags])
            bestZ, bestL = -np.inf, y0
            for f in self.fams:
                sel = fams == f
                lp = lpost[sel]
                mx = lp.max()
                w = np.exp(lp - mx)
                Z = np.log(w.sum()) + mx
                if mode == 'famavg':
                    Lf = (w * Lr[sel]).sum() / w.sum()
                else:
                    # within-family: MAP ladder after r-marginalization
                    wr = w.sum(1)
                    k = np.argmax(wr)
                    Lf = (w[k] * Lr[sel][k]).sum() / wr[k]
                if Z > bestZ:
                    bestZ, bestL = Z, Lf
            return bestL
        cands = []   # (score, L, var, tag)
        # integer-exponent candidates are final as is
        nref = cfg.get('nref', 8)
        order = np.argsort(-best)
        width0 = cfg.get('pwidth', 0.05)
        refined = 0
        for i in order:
            fam, p0, isint = self.tags[i]
            j = np.argmax(lpost[i])
            if isint or not cfg.get('refine', True):
                cands.append((lpost[i, j], L[i, j], var[i, j], (fam, p0, self.rgrid[j])))
                continue
            if refined >= nref:
                continue
            refined += 1
            # zoom refinement of p0
            two = isinstance(fam, tuple)
            fname = fam[0] if two else fam
            hw = width0
            bestv = (lpost[i, j], L[i, j], var[i, j], p0, self.rgrid[j], fam[1] if two else None)
            for it in range(cfg.get('zoom_iters', 4)):
                for which in ((0, 1) if two else (0,)):
                    pc, qc = bestv[3], bestv[5]
                    if which == 0:
                        ps = pc + np.linspace(-hw, hw, 11)
                        ps = ps[(ps > 0.02) & ((qc is None) | (ps < (qc if qc is not None else 1e9) - 0.01))]
                        lads = [ladder((fam[0], qc) if two else fam, p) for p in ps]
                        pars = [(p, qc) for p in ps]
                    else:
                        qs = qc + np.linspace(-hw, hw, 11)
                        qs = qs[qs > pc + 0.01]
                        lads = [ladder((fam[0], q), pc) for q in qs]
                        pars = [(pc, q) for q in qs]
                    if not lads:
                        continue
                    Es, Gs, Ms = stack(lads)
                    e2, L2, v2 = evaluate(Es, Gs, Ms, self.rgrid, u, z, eta)
                    lp2 = e2 + cfg.get('fw_' + fname, 0.0)
                    k = np.unravel_index(np.argmax(lp2), lp2.shape)
                    if lp2[k] > bestv[0]:
                        bestv = (lp2[k], L2[k], v2[k], pars[k[0]][0], self.rgrid[k[1]], pars[k[0]][1])
                hw = hw / 4
            # Occam-ish penalty for fitted continuous exponents
            pen = cfg.get('occam', 0.0) * (2 if two else 1)
            cands.append((bestv[0] - pen, bestv[1], bestv[2], (fname, bestv[3], bestv[5], bestv[4])))
        if mode == 'bayeslog':
            # pool: coarse grid (fractional entries superseded by their refined versions are kept too)
            lf = list(lpost.ravel()); Lf = list((y0 + s * L).ravel()); vf = list((var * s * s).ravel())
            for c in cands:
                lf.append(c[0]); Lf.append(y0 + s * c[1]); vf.append(c[2] * s * s)
            for f in cfg.get('exp_fams', ()):
                el, eL, ev_ = self._exp_family(f, u, z, eta)
                lf.extend(el); Lf.extend(y0 + s * np.asarray(eL)); vf.extend(np.asarray(ev_) * s * s)
            return self._decide(np.array(lf), np.array(Lf), np.array(vf))
        cands.sort(key=lambda c: -c[0])
        Lbest = y0 + s * cands[0][1]
        if return_info:
            return Lbest, [(c[0], y0 + s * c[1], c[2] * s * s, c[3]) for c in cands[:20]]
        return Lbest
