"""Development-only stencil ablations. The deployable source has no search interface."""
import argparse
import json
import statistics
import time

import numpy as np

import screen


def at(x, dy=0, dx=0, r=1):
    return x[r+dy:dy-r or None, r+dx:dx-r or None]


def pair(x, dy, dx, r=1):
    return at(x, dy, dx, r) + at(x, -dy, -dx, r)


def directional(x, dy, dx, k, floor, power):
    a = at(x, dy, dx, 2)
    b = at(x, -dy, -dx, 2)
    l = at(x, 2*dy, 2*dx, 2)
    r = at(x, -2*dy, -2*dx, 2)
    z = at(x, r=2)
    curvature = z - 0.5 * (l+r)
    error = (z - (a+b)*0.5) - (0.5*k)*curvature
    var = np.abs(a-b) + 2*np.abs(curvature) + floor
    w = 1/var
    if power == 2:
        w *= w
    elif power != 1:
        w **= power
    return error, w


def cross(x):
    return pair(x, 0, 1) + pair(x, 1, 0)


def diag(x):
    return pair(x, 1, 1) + pair(x, 1, -1)


def binomial(x):
    return 0.25*at(x) + 0.125*cross(x) + 0.0625*diag(x)


def regularize(f, w, fn, weight):
    if weight == 0:
        return at(f), at(w)
    ws = at(w) + weight*fn(w)
    return (at(f)*at(w) - weight*fn(f*w))/ws, ws


def refine(s, guide, dy, dx, eps):
    a, b = at(s, dy, dx), at(s, -dy, -dx)
    if not eps:
        return 0.5*(a+b)
    u, v = at(guide, dy, dx), at(guide, -dy, -dx)
    diff = u-v
    return (a+b)*0.5 + ((a-b)*diff / (diff*diff + eps**2)) * (at(guide) - 0.5*(u+v))


def shrink(x, stride, scale, strength, method):
    """Edge-limited local shrinkage, stride 2 for a measured residual lattice."""
    z = at(x, r=stride)
    if scale == 0:
        return z
    a, b, c, d = (at(x, i, j, stride) for i, j in ((0, stride), (0, -stride),
                                                   (stride, 0), (-stride, 0)))
    t = float(scale)**2
    if method == "pair":
        def diff(q):
            dq = q-z
            return dq/(t + dq*dq)
        return z + (0.25*strength*t)*(diff(a)+diff(b)+diff(c)+diff(d))
    if method == "axis":
        def step(u, v):
            delta = (u+v)*0.5-z
            return delta/(t + delta*delta + 0.25*(u-v)**2)
        return z + (0.5*strength*t)*(step(a, b) + step(c, d))
    delta = (a+b+c+d)*0.25 - z
    local_var = delta*delta + 0.125*((a-b)**2 + (c-d)**2) + 0.0625*(a+b-c-d)**2
    return z + (strength*t)*delta/(t+local_var)


def noise_scale(x):
    # MAD of the separable [-1/2,1,-1/2] high pass in each sublattice.
    x = np.asarray(x, np.float32)
    z = x[:, 2:-2:5] - 0.5*(x[:, :-4:5]+x[:, 4::5])
    val = z[2:-2:5] - 0.5*(z[:-4:5]+z[4::5])
    return max(.35, float(np.median(np.abs(val))))


def coefficient(s, m, eps):
    """Local slope on the same-phase sublattice, with a central anchor."""
    ds, dm = at(s, r=2), at(m, r=2)
    var, cov = 4*eps*eps, 0
    for i, j in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        q = at(m, i, j, 2)-dm
        var = var+q*q
        cov = cov+q*(at(s, i, j, 2)-ds)
    return cov/var


def block(x, *, mode="simple", k=0.5, kd=0.5, floor=4, power=2, dreg=0.25,
          areg=0.25, alpha=0.5, relax=1.0, its=1, eps=0, direct=0, step=0.0,
          scale=0, strength=.75, sc=0, amount=.5, method="var", passes=1,
          cycles=1, inject=0, corr=0, cgain=1.0, interp=1.0):
    dp, wp = directional(x, 1, 1, kd, floor, power)
    dm, wm = directional(x, 1, -1, kd, floor, power)
    wd = wp+wm
    d = (dp*wp + dm*wm) / wd
    del dp, dm, wp, wm
    d, wd = regularize(d, wd, diag, dreg)
    h, wh = directional(x, 0, 1, k, floor, power)
    v, wv = directional(x, 1, 0, k, floor, power)
    h, wh = regularize(h, wh, lambda a: pair(a, 0, 1), areg)
    v, wv = regularize(v, wv, lambda a: pair(a, 1, 0), areg)
    y = at(x, r=3)
    if mode == "simple":
        s = ((1-alpha)*0.5)*d + (alpha*0.5)*(h+v)
    elif mode == "full":
        hh, vv = h, v
        for _ in range(int(step)):
            hh = 0.5*at(hh) + 0.25*pair(hh, 1, 0)
            vv = 0.5*at(vv) + 0.25*pair(vv, 0, 1)
        if step:
            h, v, d, y = (at(t, r=int(step)) for t in (h, v, d, y))
        s = ((1-alpha)*0.5)*d + (alpha*0.5)*(hh+vv)
    elif mode in ("axis", "cost", "graph"):
        ah = 0.25*pair(d, 0, 1)
        av = 0.25*pair(d, 1, 0)
        if mode == "cost":
            def cost(i, j):
                return floor + abs(at(d, i, j, 2)-at(d, -i, -j, 2)) + abs(
                    2*at(d, r=2)-pair(d, 2*i, 2*j, 2))
            ch, cv = cost(0, 1), cost(1, 0)
            if power != 1:
                ch **= power
                cv **= power
            w = cv / (ch+cv)
            ah, av = at(ah), at(av)
            h, v, d, y = (at(t, r=2) for t in (h, v, d, y))
        else:
            wh, wv = at(wh), at(wv)
            w = wh/(wh+wv)
            h, v, d, y = map(at, (h, v, d, y))
        t = w*ah - (1-w)*av
        if mode == "graph":
            pv = 0.5*d + t
            ph = 0.5*d - t
            h, v = w*h+(1-w)*ph, (1-w)*v+w*pv
            s = ((1-alpha)*0.5)*d + (alpha*0.5)*(h+v)
        else:
            s = ((1-alpha)*0.5)*d + alpha*(w*(h+ah)+(1-w)*(v+av))
            h, v = w*h + (1-w)*(v+2*av), (1-w)*v + w*(h+2*ah)
    else:
        raise ValueError(mode)
    for _ in range(its):
        s = at(s) - relax*binomial(s)
        h, v, d, y = map(at, (h, v, d, y))
    m = y-s
    g = None
    if sc:
        for _ in range(cycles):
            if corr:
                g = cgain*coefficient(s, m, corr)
            s = shrink(s, 2, sc, amount, method)
            if corr:
                s += g*amount*(at(m, r=2)-0.25*(pair(m, 2, 0, 2)+pair(m, 0, 2, 2)))
            h, v, d, y, m = (at(t, r=2) for t in (h, v, d, y, m))
        if inject:
            m += inject*(y-s-m)
    if scale:
        for _ in range(passes):
            m = shrink(m, 1, scale, strength, method)
            h, v, d, y, s = map(at, (h, v, d, y, s))
            if g is not None:
                g = at(g)
    ih, iv = refine(s, m, 0, 1, eps), refine(s, m, 1, 0, eps)
    if eps:
        idg = 0.5*(refine(s, m, 1, 1, eps) + refine(s, m, 1, -1, eps))
    else:
        idg = 0.25*diag(s)
    if g is not None and interp:
        gm = g*m
        for estimate, fn, wt in ((ih, lambda a: pair(a, 0, 1), .5),
                                 (iv, lambda a: pair(a, 1, 0), .5), (idg, diag, .25)):
            estimate += (interp*wt)*(at(m)*fn(g) - fn(gm))
    rh, rv, rd = at(m)+ih, at(m)+iv, at(m)+idg
    if direct:
        for pred, delta in ((rh, h), (rv, v), (rd, d)):
            pred += direct*(at(y) - at(delta) - pred)
    return rh, rv, rd


def predict(raw, tile=96, adaptive=0, **cfg):
    n, w = raw.shape
    pad = 12 + (2*cfg.get("cycles", 1) if cfg.get("sc") else 0)
    pad += cfg.get("passes", 1) if cfg.get("scale") else 0
    if adaptive:
        noise = (1-adaptive) + adaptive*noise_scale(raw)
        cfg["scale"] = cfg.get("scale", 0)*noise
        cfg["sc"] = cfg.get("sc", 0)*noise
    x = np.pad(np.asarray(raw, np.float32), pad, "reflect")
    out = np.empty((4, n, w), np.float32)
    channels = ((2, 1), (3, 0))
    for a in range(0, n, tile):
        b = min(a+tile, n)
        h, v, d = block(x[a:b+2*pad], **cfg)
        r = (h.shape[1]-w)//2
        fields = (raw[a:b], at(h, r=r), at(v, r=r), at(d, r=r))
        for i in range(2):
            for j in range(2):
                for t, plane in enumerate(fields):
                    out[channels[i^(t//2)][j^(t%2)], a+i:b:2, j::2] = plane[i::2, j::2]
    return np.clip(out, 0, 255, out=out)


COARSE = [
    {}, {"mode": "axis"}, {"mode": "cost"}, {"mode": "graph"},
    {"mode": "full", "step": 1}, {"mode": "full", "step": 2},
    {"mode": "axis", "alpha": .75, "k": 1, "dreg": 0},
    {"mode": "cost", "alpha": .5, "k": 1, "areg": 0, "dreg": 0},
    {"mode": "cost", "alpha": .5, "k": 1, "areg": 0, "dreg": 0, "its": 0},
    {"alpha": 0}, {"alpha": 1}, {"mode": "full", "step": 1, "alpha": 1},
]
GRID = {
    "alpha": [0, .25, .5, .75, 1],
    "kd": [.25, .5, .75, 1],
    "k": [.25, .5, .75, 1],
    "areg": [0, .125, .25, .5, 1],
    "dreg": [0, .125, .25, .5, 1],
    "floor": [1, 4, 10, 24],
    "power": [1, 2, 3],
    "its": [0, 1, 2, 3],
    "eps": [0, 8, 16, 32],
    "direct": [0, .125, .25, .5],
}

# Recorded coordinate sweeps. Order matters. `noise` starts from the simpler
# first-round solution (dropping the direct path cost less than 0.002).
SWEEPS = {
    "noise": (
        dict(mode="axis", kd=1, k=.25, dreg=.125, floor=10, eps=32),
        dict(scale=[.5, 1, 1.5, 2, 3, 4, 6, 8, 12], sc=[.5, 1, 1.5, 2, 3, 4, 6, 8, 12],
             adaptive=[.5, 1], method=["axis", "pair"], strength=[.25, .5, 1, 1.25],
             amount=[.25, .75, 1, 1.25], passes=[2, 3], alpha=[.32, .36, .4, .44, .48, .52, .56],
             direct=[.125, .25, .5], its=[0, 2, 3], relax=[.25, .5, .75, 1.25, 1.5],
             k=[0, .125, .5, .75, 1], kd=[0, .25, .5, .75, 1.25, 1.5],
             areg=[0, .125, .5, .75, 1], dreg=[0, .25, .5, .75, 1],
             floor=[2, 5, 7, 12, 16, 24], power=[1, 3, 4], eps=[0, 8, 16, 24]),
    ),
    "refine": (
        dict(mode="axis", kd=1, k=.5, dreg=.125, floor=12, eps=24, scale=2, sc=8,
             adaptive=1, method="axis", amount=1, alpha=.48),
        dict(adaptive=[0, .25, .5, .75], scale=[1, 1.25, 1.5, 1.75, 2.25, 2.5, 3, 4],
             strength=[.375, .5, .625, .875, 1], sc=[1, 2, 3, 4, 5, 6, 10, 12, 16, 24, 32],
             inject=[.125, .25, .5, .75, 1], cycles=[2, 3], amount=[.375, .5, .625, .75, .875, 1.125],
             corr=[2, 4, 6, 8, 12, 16, 24, 32], cgain=[.25, .5, .75], interp=[0, .25, .5, .75],
             eps=[0, 8, 12, 16, 20, 32], tile=[32, 48, 64, 128, 192]),
    ),
}


def measure(cfg, data, log):
    err, timings = [], []
    for raw, truth in data:
        start = time.monotonic()
        p = predict(raw, **cfg)
        timings.append(time.monotonic()-start)
        screen.check(p, raw)
        err.append(screen.rmse(p, truth))
    score = statistics.mean(err)
    print(f"{score:.6f} {statistics.median(timings):.4f} {max(timings):.4f}",
          json.dumps(cfg), flush=True)
    print(json.dumps(dict(cfg=cfg, E=score, errors=err, times=timings)), file=log, flush=True)
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("bootstrap", "coarse", "compare", "tune", *SWEEPS))
    p.add_argument("--tag")
    p.add_argument("--start", type=json.loads, default={})
    p.add_argument("--grid", type=json.loads, default={})
    p.add_argument("--configs", type=json.loads, default=[])
    p.add_argument("--reduced", action="store_true")
    args = p.parse_args()
    screen.setup()
    args.tag = args.tag or args.kind
    if not args.tag.isidentifier():
        p.error("tag must be an identifier")
    if args.kind in SWEEPS:
        args.start, args.grid = SWEEPS[args.kind]
    if args.kind == "bootstrap":
        screen.diagnose()
    paths = screen.paths()
    dev = screen.DEV[::2] if args.reduced else screen.DEV
    data = [screen.inputs(paths[s]) for s in dev]
    with (screen.WORK/(args.tag+".jsonl")).open("w") as log:
        print(json.dumps({"dev": dev}), file=log)
        if args.kind in ("coarse", "compare"):
            for cfg in COARSE if args.kind == "coarse" else args.configs:
                measure(cfg, data, log)
            return
        if args.kind == "bootstrap":
            best, cfg = min(((measure(c, data, log), c) for c in COARSE), key=lambda q: q[0])
            args.grid = GRID
        else:
            cfg = args.start
            best = measure(cfg, data, log)
        for name, values in args.grid.items():
            current = cfg.copy()
            for value in values:
                if current.get(name) == value:
                    continue
                trial = {**current, name: value}
                score = measure(trial, data, log)
                if score < best:
                    best, cfg = score, trial
            print("after", name, best, cfg, flush=True)


if __name__ == "__main__":
    main()
