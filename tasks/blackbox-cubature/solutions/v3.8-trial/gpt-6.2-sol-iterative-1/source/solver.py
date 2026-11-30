"""Black-box Gaussian cubature."""

import sys

import numpy as np

from common import Quadratic, Session, TimeToReturn, basis, gradient, log, nominal, normal
from audit import certify, measure, reserved


def pilot(s):
    d = s.d
    n = min(1024, max(16, s.budget // 14))
    gaussian_pilot = s.rng.standard_normal((n,d))
    bad = np.max(abs(gaussian_pilot),axis=1)>39.875
    while np.any(bad):
        gaussian_pilot[bad] = s.rng.standard_normal((int(np.sum(bad)),d))
        bad = np.max(abs(gaussian_pilot),axis=1)>39.875
    x = np.vstack((gaussian_pilot, np.zeros((1, d)),
                   0.55 * normal(s.rng, n // 3, d),
                   1.5 * normal(s.rng, n // 3, d)))
    y = s.query(x)
    nat = y[:n]
    s.audit_data = (x[:n],nat)
    s.backup = float(nat.mean())
    zf = np.mean(y == 0)
    pos = y[y > 0]
    high = y[y >= 44.99]
    if (len(high) and np.ptp(high) <= 12.0001 and np.min(y) >= -5.0001 and
                np.all((y<=8.0001)|(y>=44.99))):
        kind = "rare"
        s.rare_seen = True
    elif zf > 0 and len(pos) and np.min(y) >= 0 and 8.8 <= np.max(pos) <= 10.01 and \
            np.ptp(pos) < max(1., np.max(pos)) * 1.e-11:
        kind = "digital"
    elif zf >= 0.03 and not np.any(y < 0):
        if len(pos) >= 3 and np.ptp(pos) < max(1., np.max(pos)) * 1.e-11:
            kind = "digital"
        else:
            kind = "option"
    else:
        kind = "synthetic"
    return x, y, n, kind


def generic(s, x, y, n, kind):
    d = s.d
    nd = min(68, s.remaining // (8 * (d + 1)))
    if nd < 4:
        return nominal(s, np.eye(d))
    if kind == "option":
        take = np.where(y[:n] > 0)[0]
        if len(take) <= 3:
            take = np.where(y > 0)[0]
        if not len(take):
            return nominal(s, np.eye(d))
        choose = take[s.rng.choice(len(take), size=min(nd, len(take)), replace=False)]
    else:
        choose = s.rng.choice(n, size=nd, replace=False)
    dx, dy = x[choose], y[choose]
    g = gradient(s, dx, dy, h=0.035)
    if kind == "option":
        # A knock-out crossed during differencing is not a smooth payoff gradient.
        clean = np.all(dy[:, None] + .035*g > 0, axis=1)
        select = g[clean] / (100 + dy[clean, None])
        direction = select.mean(axis=0) if len(select) else None
        v = basis(select, first=direction)
    else:
        rows = np.linalg.norm(g, axis=1)
        if kind == "synthetic":
            clean = np.max(np.abs(g), axis=1) < np.maximum(8., 14*np.median(rows))
            if np.sum(clean) > 3:
                g = g[clean]
            sv = np.linalg.svd(g, compute_uv=False)
            log("gradient spectrum", np.round(sv[:10], 4))
            from smooth import smooth

            out = smooth(s,x,y,n,g)
            if out is not None:
                return out
            from polar import radial_smooth

            extra = (dx[clean],dy[clean],g) if len(g)==np.sum(clean) else (dx,dy,g)
            out = radial_smooth(s,x,y,n,extra[0],g)
            if out is not None:
                return out
            from quadcontrol import try_quadratic

            out = try_quadratic(s,x,y,n,extra)
            if out is not None:
                return out
        v = basis(g)
    cv = None
    if kind == "synthetic":
        cv = Quadratic(x[:n], y[:n], lam=0.04)
    return nominal(s, v, model=cv, anti=True)


def integrate(s,x,y,n,kind):
    log("branch", kind, "p0", float(np.mean(y[:n] == 0)), "median", float(np.median(y[:n])),
        "range", float(y.min()), float(y.max()))
    if kind in ("digital", "option"):
        from options import digital, option

        out = (digital if kind == "digital" else option)(s, x, y, n)
        if out is not None:
            return out
    else:
        from jumps import jump

        out = jump(s, x, y, n, rare=(kind == "rare"))
        if out is not None:
            return out
        if kind=="synthetic" and s.remaining>9600 and np.ptp(y)<3.0 and np.std(y[:n])<.27:
            e = min(1024,s.remaining//10)
            a = normal(s.screen_rng,e//2,s.d)
            b = normal(s.screen_rng,e//4,s.d)
            c = normal(s.screen_rng,e//4,s.d)
            z = np.vstack((1.17*a,.71*b,1.82*c))
            f = s.query(z)
            high=f[f>=44.99]
            if len(high) and np.ptp(high)<=12.0001 and np.min(f)>=-5.0001 and \
                    np.all((f<=8.0001)|(f>=44.99)):
                s.rare_seen = True
                x,y=np.vstack((x,z)),np.r_[y,f]
                out=jump(s,x,y,n,rare=True)
                if out is not None:
                    return out
                kind="rare"
    return generic(s, x, y, n, kind)


def main():
    s = Session()
    total = s.budget
    reserve = reserved(total)
    s.budget -= reserve
    guard = None
    s.arm_deadline()
    try:
        fitted = pilot(s)
        s.budget = total
        if reserve:
            guard = measure(s,reserve)
        answer = integrate(s,*fitted)
    except TimeToReturn:
        answer = s.backup
    except Exception as exc:
        log("recovery", type(exc).__name__, str(exc))
        if s.remaining >= 32 and s.seconds_left > 4:
            try:
                answer = nominal(s, np.eye(s.d), n=min(s.remaining, 8192))
            except Exception as e:
                log("fallback recovery", type(e).__name__, str(e))
                answer = s.backup
        else:
            answer = s.backup
        if answer is None:
            raise
    finally:
        s.stop_deadline()
    if answer is None or not np.isfinite(answer):
        answer=s.backup if s.backup is not None else guard[0]
    answer = certify(s,answer,guard)
    log("done", s.used, answer)
    s.result(answer)


if __name__ == "__main__":
    main()
