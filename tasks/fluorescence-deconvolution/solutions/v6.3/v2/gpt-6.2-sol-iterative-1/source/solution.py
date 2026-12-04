"""Deadline-aware fluorescence deconvolution with a conditional 3D prior."""
import os
import signal
import sys
import time

_START = time.monotonic()
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

from baseline import solve as classical_solve
from inference import Inference


TRANSFORMS = (
    (False, (False, False, False)),
    (True, (True, True, True)),
    (False, (False, True, True)),
    (True, (True, False, False)),
)


class SolverDeadline(BaseException):
    pass


def _alarm(_sig, _frame):
    raise SolverDeadline


def transform(f, s, swap, flips):
    if swap:
        f = f.transpose(0, 1, 3, 2)
        s = s.copy()
        for a,b in ((5,6),(7,8),(11,12),(21,22),(24,25)):
            if b<len(s):
                s[a],s[b] = s[b],s[a]
    else:
        s = s.copy()
    z, y, x = (-1 if a else 1 for a in flips)
    s[7:10] *= (z*y,z*x,y*x)
    s[10:13] *= (z,y,x)
    return f[:, ::z, ::y, ::x], s


def undo(z, swap, flips):
    p = tuple(slice(None,None,-1 if a else 1) for a in flips)
    z = z[p]
    return z.transpose(0,2,1) if swap else z


def wide_response(psf):
    rms = float(np.sqrt(np.sum(psf * psf, dtype=np.float64)))
    if rms > .142 or float(psf.max()) > .115:
        return False
    if float(np.max(psf.sum(axis=(1, 2)))) < .300:
        return True
    return float(np.max(np.abs(psf - psf[::-1, ::-1, ::-1]))) < 8.e-6


def estimate(y, p, deadline, saved):
    if y.shape != (32,32,32) or p.shape != (9,9,9):
        return classical_solve(y,p,deadline)
    if y.max() <= 1e-8:
        return y
    try:
        path = os.path.join(_HERE, "prior.npz")
        specialized = os.path.join(_HERE, "broad.npz")
        if os.path.isfile(specialized) and wide_response(p):
            path = specialized
        model = Inference(path, winograd=True)
    except (OSError,AttributeError,KeyError):
        return classical_solve(y,p,deadline)
    if model.shapes[0][-1] > 9:
        from features_v2 import make_features_v2 as features
    else:
        from features import make_features as features
    f,s,scale,aux = features(y,p,return_aux=True)
    saved[0] = f[0]*scale
    use_photons = model.shapes[0][-1] == 19
    if use_photons:
        if deadline-time.monotonic() < .36:
            return saved[0]
        from features_pg import photon_bands
        f = photon_bands(y,p,f,s,scale,aux)
    start = time.monotonic()
    if deadline - start < .30:
        return saved[0]
    z=model(f,s)
    saved[0] = z*scale
    elapsed = time.monotonic()-start
    n = 1
    limit = deadline-.11
    for swap, flips in (TRANSFORMS[1:3] if use_photons else TRANSFORMS[1:]):
        start = time.monotonic()
        if limit-start < .155 + max(.125,elapsed*1.75):
            break
        ff, ss = transform(f,s,swap,flips)
        pred = undo(model(ff,ss),swap,flips)
        z += pred
        elapsed = max(elapsed,time.monotonic()-start)
        n += 1
        saved[0] = z*(scale/n)
    z *= 1. / n
    z *= scale
    saved[0] = z
    if time.monotonic()+.28 < deadline:
        try:
            from local_fit import adjust
            gain,read=aux[2],aux[3]
            peak=max(.024,float(aux[-1][-2]))
            relative=float(np.sqrt(gain*peak+read*read)/peak)
            a=1.
            if float(p.max())>.15:
                a*=float(np.clip(1.-1.28*(relative-.51),.21,1.))
            width=.67+.07*float(np.clip(np.log(.03/float(p.max())),0,1.))
            vv=adjust(z,y,aux,strength=(.98*a,width*a,1.18*a),niter=10,stop=deadline-.15)
            if np.isfinite(vv).all():
                z=vv
                saved[0] = z
        except Exception:
            pass
    if time.monotonic() + .30 < deadline:
        try:
            from sheetfit import sheet_refine
            vv = sheet_refine(z,p,aux,deadline=deadline-.15)
            if np.isfinite(vv).all():
                z = vv
                saved[0] = z
        except Exception:
            pass
    if float(p.max())<.14 and time.monotonic()+.23 < deadline:
        try:
            from refine import refine
            vv = refine(z,p,aux,deadline=deadline-.16,num=11,ratio=.58)
            if np.isfinite(vv).all():
                z = vv
        except Exception:
            pass
    return z


def main():
    try:
        deadline=float(os.environ["DECONV_DEADLINE_MONOTONIC"])
    except (ValueError,KeyError):
        deadline=_START+1.20
    with np.load(sys.argv[1], allow_pickle=False) as source:
        y,psf=source["observed"],source["psf"]
    if deadline-time.monotonic() < .33:
        x = y
    else:
        saved = [y]
        signal.signal(signal.SIGALRM,_alarm)
        try:
            signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()-.142))
            try:
                x = estimate(y,psf,deadline,saved=saved)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0.)
        except (SolverDeadline,Exception):
            x = saved[0]
    if x.shape != y.shape:
        x = y
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.asarray(x, dtype=np.float32)
        x = np.maximum(np.nan_to_num(x, nan=0., posinf=0., neginf=0.), 0.)
    with open(sys.argv[2],"wb") as out:
        np.save(out,x,allow_pickle=False)


if __name__=="__main__":
    main()
