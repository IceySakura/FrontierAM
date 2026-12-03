"""Error shapes for forced and nonlinear time stepping on reciprocal grids."""

import numpy as np


def forced_error(n, a, w, order):
    # y' = a*y + exp(i*w*t), y(0)=0. Sum the affine RK recurrence
    # in closed form, using extended precision for the final difference.
    unit = np.clongdouble(1j)
    a = a[:, None].astype(np.longdouble)
    w = w[:, None].astype(np.longdouble)
    h = n[None, :].astype(np.longdouble)**-1
    z = a*h
    v = unit*w*h
    hh = np.exp(v*.5)
    full = np.exp(v)
    e2 = hh+.5*z
    e3 = hh+.5*z*e2
    e4 = full+z*e3
    d3 = full+z*(2*e2-1)
    order = order[:, None]
    weight = np.where(order == 1, 1., np.where(order == 2, e2, np.where(
        order == 3, (1+4*e2+d3)/6, (1+2*e2+2*e3+e4)/6)))
    r = 1+z+(z*z/2)*(order>=2)+(z**3/6)*(order>=3)+(z**4/24)*(order>=4)
    rn = r ** n.astype(int)
    e = np.exp(unit*w)
    exact = (e-np.exp(a))/(unit*w-a)
    numerical = h*weight*(e-rn)/(full-r)
    homogeneous = rn-np.exp(a)
    return np.asarray(numerical-exact, dtype=np.complex128), np.asarray(homogeneous, dtype=float)


def add_forced(obs, n, mass):
    if mass <= 0:
        return
    lam = ([1, 2, 3, 4], [.27, .26, .085, .385])
    frequency = ([.45, .87, 1.52, 2.35, 3.34, 4.5, 5.82],
                 [.09, .13, .19, .23, .21, .11, .04])
    phase = ([0, 1, 2], [.37, .23, .40])
    broad = ([.0016, .029, .14, .48], [.135, .25, .385, .23])
    edges = np.linspace(-min(8., 1.24*n[-1]), min(5., 1.01*n[-1]), 101)
    mid = (edges[:-1]+edges[1:])*.5

    def density(a):
        return np.exp(-.5*((a+.8)/2.5)**2)

    grid = (mid, np.diff(edges)*density(mid), edges)
    k = np.arange(1., 5.)

    def model(a, p, w, ph, q):
        e, hom = forced_error(n,a,w,p)
        u, v = e.real, e.imag
        lead = np.where((ph == 1)[:, None], v, u)
        sec = np.where((ph == 2)[:, None], v, hom)
        f = lead / np.maximum(np.max(abs(lead), axis=1, keepdims=True), 1e-24)
        g = sec / np.maximum(np.max(abs(sec), axis=1, keepdims=True), 1e-24)
        g *= np.where((ph == 2)[:,None], .81, .49)
        r = np.minimum(.8, .043 + (q*.42) + 1.6/n[-1])
        tail = obs.pow(p[:, None]+k) * q[:, None, None] * (
            r[:, None, None]**(k[None, :, None]-1.))
        return np.concatenate((f[:, None, :], g[:, None, :], tail), axis=1)

    obs.family("forced-ode", mass, grid, (lam, frequency, phase, broad), model, density)


def riccati_profiles(n, a, b, order):
    # Initial value 1, autonomous y'=a*y+b*y**2. Parameters are chosen
    # below so the exact solution is bounded on the integration interval.
    a = a.astype(np.longdouble)
    b = b.astype(np.longdouble)
    exact = np.exp(a)/(1-b*np.expm1(a)/a)
    out = np.empty((len(a), len(n)))

    def f(y):
        # Clipping only limits arithmetic overflow at unstable parameter
        # choices. Those profiles are removed before they enter the model.
        y = np.clip(y, -1e6, 1e6)
        return y*(a+b*y)

    for j, steps in enumerate(n.astype(int)):
        y = np.ones(len(a), dtype=np.longdouble)
        h = np.longdouble(1.)/steps
        for _ in range(steps):
            k1 = h*f(y)
            k2 = h*f(y+.5*k1)
            k3 = h*f(y+.5*k2)
            k4 = h*f(y+k3)
            delta = np.where(order == 1, k1, np.where(order == 2, k2, np.where(
                order == 3, (k1+4*k2+h*f(y-k1+2*k2))/6, (k1+2*k2+2*k3+k4)/6)))
            y += delta
        out[:, j] = y-exact
    keep = np.max(np.abs(out), axis=1) < 1.8 * np.maximum(abs(exact), .3)
    return out, keep


def add_riccati(obs, n, mass):
    if mass <= 0 or n[0] > 380:
        return
    aa = np.array([-4.6, -3.2, -2., -1.1, -.38, .36, 1.05, 1.85, 2.7, 3.65])
    bb = np.array([-4.8, -3.1, -1.9, -1.18, -.74, -.43, -.2, -.068, .064, .17, .32, .51])
    pp = np.array([1, 2, 3, 4])
    a, b, p = [x.ravel() for x in np.meshgrid(aa, bb, pp, indexing="ij")]
    good = (1.-b*np.expm1(a)/a > .48) & (a/float(n[-1]) > -1.48)
    a, b, p = a[good], b[good], p[good]
    pred, keep = riccati_profiles(n,a,b,p)
    p, pred = p[keep], pred[keep]
    w = np.exp(-.5*((a[keep]-.26)/2.55)**2) * np.array([.25,.32,.087,.343])[p-1]
    keep = np.max(abs(pred), axis=1) > 2e-16
    p, pred, w = p[keep], pred[keep], w[keep]
    if not len(p):
        return
    v = pred / np.max(abs(pred), axis=1, keepdims=True)
    q = np.tile([.0025, .028, .145, .42], len(v))
    w = (w/w.sum())[:, None] * np.array([.095, .345, .37, .19])
    p = np.repeat(p, 4)
    k = np.arange(1., 6.)
    r = .045 + .44*q + .9/n[-1]
    tail = obs.pow(p[:, None]+k)*q[:, None, None] * r[:, None, None]**(k[None, :, None]-1.)
    base = np.concatenate((np.repeat(v, 4, axis=0)[:, None, :], tail), axis=1)
    obs.add("nonlinear-ode", mass, w.ravel(), obs.fit(base))


def add_models(obs, n, mass):
    if mass > 0.0:
        add_forced(obs, n, .61*mass)
        add_riccati(obs, n, .39*mass)
