"""HSS approximation from two-sided matrix products."""

import time
import sys

START = time.monotonic()

import numpy as np

from hss import (Layout, init_reuse, fit_core, fit_bases,
                 orthogonalize, factors, sq, act, up, flip, dense, greedy,
                 expand_proxy, embed_wide, fixed_projection, frob_distance)
from hss_client import HSSOracleClient
from structured import structured_candidates, sparse_correction, sparse_discover
from probes import querying_wavelets, decode_wavelets, querying_siblings
from gaussnewton import one_step


def simple_fallback(c, h, yh):
    """A diagonal backup available before any subspace computation."""
    lay = Layout(c.L, c.k, True)
    eye = np.eye(2 * c.k)[:, :c.k]
    U = [np.broadcast_to(eye, shape) for shape in lay.uv]
    est = (h[:, 0] * yh[:, 0]).reshape(-1, 2 * c.k).sum(axis=1)
    den = (h[:, 0] ** 2).reshape(-1, 2 * c.k).sum(axis=1)
    est /= np.maximum(den, 1e-300)
    D = [np.zeros(s) for s in lay.cd[:-1]] + [est[:, None, None] * np.eye(2 * c.k)]
    return factors(U, U, D)


def solve(c):
    n, L, k, q = c.N, c.L, c.k, c.budget
    rng = np.random.default_rng(0x7373 + 13 * n + 31 * q)
    h = rng.normal(size=(n, 1))
    yh = c.matvec(h)
    c.fallback = simple_fallback(c, h, yh)
    zh = c.rmatvec(h)
    symmetric = sq(yh - zh) <= 1e-24 * max(sq(yh), sq(zh), 1e-200)
    moderate = q >= 20 * k
    nv = 8 if moderate else 4
    fresh = None
    tag_data = None
    near_hint = None
    if moderate:
        nx = q - nv - 2 if symmetric else (q - nv - 2) // 2
        x, y, w, z, fresh, tag_data = querying_wavelets(rng, c, symmetric, nx, q - nv - 2 - nx)
    else:
        nx = q - nv - 2 if symmetric else (q - nv - 2 + 2*k) // 2
        x, y, w, z, near_hint = querying_siblings(rng, c, symmetric, nx, q - nv - 2 - nx)
    ya, za = y, z
    nscale = np.sqrt(max((sq(y) + (0 if symmetric else sq(z))) /
                        (sq(x) + (0 if symmetric else sq(w))), 1e-300))
    y, z, yh, zh = y / nscale, z / nscale, yh / nscale, zh / nscale
    p = 1 / np.sqrt(x.shape[1] + (0 if symmetric else w.shape[1]) + 2)
    v = rng.normal(size=(n, nv if symmetric else nv // 2))
    valid = [(v, c.matvec(v) / nscale, False)]
    if not symmetric:
        g = rng.normal(size=(n, nv - nv // 2))
        valid.append((g, c.rmatvec(g) / nscale, True))
    if symmetric:
        views = [(x * p, ya * (p / nscale), False), (h * (p * np.sqrt(2)), yh * (p * np.sqrt(2)), False)]
    else:
        views = [(x * p, ya * (p / nscale), False), (w * p, za * (p / nscale), True),
                 (h * p, yh * p, False), (h * p, zh * p, True)]
    end = lambda: time.monotonic() - START > min(22.8, 0.77 * c.time_limit_s)

    def predictions(model):
        u, v, cc = model
        ct = flip(cc)
        return [act(v, ct, up(u, a)) if rev else act(u, cc, up(v, a))
                for a, _, rev in valid]

    anchor, anchor_products = None, None
    def score(model):
        products = predictions(model)
        empirical = sum(sq(a - b) for a, (_, b, _) in zip(products, valid))
        if anchor is not None and len(model[0]) == L:
            correction = nv * frob_distance(model, anchor)
            correction -= sum(sq(a - b) for a, b in zip(products, anchor_products))
            empirical += 0.65 * correction
        return empirical

    layout = Layout(L, k, symmetric)
    U, V = init_reuse(x, y, w, z, L, k, symmetric)
    C = fit_core(layout, U, V, views, 36)
    best = (U, V, C)
    if all(np.isfinite(a).all() for a in U + V + C):
        c.fallback = factors(U, V, [a * nscale for a in C])
    anchor = best
    anchor_products = predictions(anchor)
    if fresh is not None and not end():
        fs = (*fresh, fit_core(layout, *fresh, views, 38))
        if score(fs) < score(best):
            best = fs
        if tag_data is not None and not end():
            a = decode_wavelets(*fresh, *tag_data, dense(*fs), nscale, symmetric)
            pri = fixed_projection(a, *fresh)
            cand = (*fresh, fit_core(layout, *fresh, views, 26, start=pri, ridge=0.22))
            if score(cand) < score(best):
                best = cand
    if near_hint is not None and not end():
        u, v, cc = greedy(near_hint / nscale, L, k, symmetric)
        cs = fit_core(layout, u, v, views, 26, start=cc, ridge=0.13)
        cand = (u, v, cs)
        if score(cand) < score(best):
            best = cand
    ridge = 0.01 if moderate else 0.06
    for it in ((75, 75) if moderate else (65, 70)):
        if end():
            break
        model = fit_bases(layout, *best, views, it, deadline=end, valid=score, ridge=ridge)
        best = orthogonalize(*model, symmetric)
    if moderate and L > 1 and not end():
        wide = Layout(L - 1, 2 * k, symmetric)
        a, b = init_reuse(x, y, w, z, L - 1, 2 * k, symmetric)
        d = fit_core(wide, a, b, views, 35)
        for it in (70, 90):
            if end():
                break
            a, b, d = orthogonalize(*fit_bases(wide, a, b, d, views, it, deadline=end,
                                              valid=valid, ridge=0.02), symmetric)
        if not end():
            proxy = expand_proxy(a, b, d, k)
            full = dense(a, b, d)
            simple = [(x * p, y * p, False)] if symmetric else [
                (x * p, y * p, False), (w * p, z * p, True)]
            strip = sparse_correction(simple, a, b, d, k, symmetric, 4 * k, 2 * k)
            wide_error = score((a, b, d))
            revised_error = sum(sq(
                act(b, flip(d), up(a, g)) + strip.T @ g - h) if rev else
                sq(act(a, d, up(b, g)) + strip @ g - h) for g, h, rev in valid)
            if revised_error < wide_error * 0.97 and not end():
                modified = [(g, h - (strip.T if rev else strip) @ g, rev) for g, h, rev in views]
                modvalid = [(g, h - (strip.T if rev else strip) @ g, rev) for g, h, rev in valid]
                aa, bb, dd = orthogonalize(*fit_bases(wide, a, b, d, modified, 55, deadline=end,
                                                      valid=modvalid, ridge=0.055), symmetric)
                mixed = dense(aa, bb, dd) + strip.toarray()
                alt = greedy(mixed, L - 1, 2 * k, symmetric)
                main = greedy(mixed, L, k, symmetric)
                m = orthogonalize(*fit_bases(layout, *main, [], 80, deadline=end,
                                              proxy=expand_proxy(*alt, k)), symmetric)
                if score(m) < score(best):
                    best = m
            for weights in (None, .68 ** np.arange(L)):
                if end():
                    break
                u, v, cc = greedy(full, L, k, symmetric, weights)
                u, v, cc = orthogonalize(*fit_bases(layout, u, v, cc, [], 90, deadline=end,
                                                    proxy=proxy), symmetric)
                model = (u, v, cc)
                if score(model) < score(best):
                    best = model
                if end():
                    break
    if not end():
        for full, raw_score in structured_candidates(x, y, w, z, valid, k, symmetric, moderate):
            if raw_score <= 1.1 * score(best):
                u, v, cc = greedy(full, L, k, symmetric)
                model = (u, v, cc)
                if score(model) < score(best):
                    best = model
                if not end():
                    model = fit_bases(layout, *model, views, 55, deadline=end, valid=score,
                                      ridge=0.14 if moderate else 0.22)
                    if score(model) < score(best):
                        best = orthogonalize(*model, symmetric)
            if end():
                break
    if symmetric and not end():
        for full in sparse_discover(x, y, valid, k, 0.92 * score(best), end):
            main = greedy(full, L, k, symmetric)
            if score(main) < score(best):
                best = main
            if not end():
                main = fit_bases(layout, *main, views, 58, deadline=end,
                                 valid=score, ridge=0.20)
                if score(main) < score(best):
                    best = orthogonalize(*main, symmetric)
    if not moderate and L > 1 and x.shape[1] >= 4 * k and w.shape[1] >= 4 * k and not end():
        wide = Layout(L - 1, 2 * k, symmetric)
        a, b = init_reuse(x, y, w, z, L - 1, 2 * k, symmetric)
        a, b, d = embed_wide(*best, a, b)
        d = fit_core(wide, a, b, views, 40, start=d, ridge=0.34)
        wide_model = (a, b, d)
        if score(wide_model) < score(best) * 1.12 and not end():
            a, b, d = orthogonalize(*fit_bases(wide, *wide_model, views, 60, deadline=end,
                                               valid=valid, ridge=0.32), symmetric)
            proxy = expand_proxy(a, b, d, k)
            full = dense(a, b, d)
            for weights in (None, 0.58 ** np.arange(L)):
                if end():
                    break
                candidate = greedy(full, L, k, symmetric, weights)
                u, v, c1 = fit_bases(layout, *candidate, [], 70, deadline=end, proxy=proxy)
                candidate = orthogonalize(u, v, c1, symmetric)
                if score(candidate) < score(best):
                    best = candidate
    if L >= 3 and not end():
        simple = [(x * p, y * p, False)] if symmetric else [
            (x * p, y * p, False), (w * p, z * p, True)]
        u, v, cc = best
        strip = sparse_correction(simple, u, v, cc, k, symmetric, 2 * k, 2 * k)
        prior = score(best)
        new = sum(sq((act(v, flip(cc), up(u, g)) + strip.T @ g if rev else
                      act(u, cc, up(v, g)) + strip @ g) - f) for g, f, rev in valid)
        if new < 0.90 * prior and not end():
            full = dense(*best) + strip.toarray()
            double = expand_proxy(*greedy(full, L - 2, 4 * k, symmetric), 2 * k)
            prox = expand_proxy(*double, k)
            for weights in (None, 0.72 ** np.arange(L)):
                if end():
                    break
                candidate = greedy(full, L, k, symmetric, weights)
                cand = fit_bases(layout, *candidate, [], 70, deadline=end, proxy=prox)
                if score(cand) < score(best):
                    best = orthogonalize(*cand, symmetric)
    for damp in ((0.08, 0.18) if moderate else (0.20, 0.35, 0.38)):
        if end():
            break
        prior = score(best)
        for model in one_step(layout, best, views, damp, 24, end):
            s = score(model)
            if s < prior:
                best, prior = model, s
    for it in (16,):
        if end():
            break
        combined = views + [(a * p, b * p, rev) for a, b, rev in valid]
        best = orthogonalize(*fit_bases(layout, *best, combined, it, deadline=end,
                                       ridge=0.15 if moderate else 0.23), symmetric)
    U, V, C = best
    if not all(np.isfinite(a).all() for a in U + V + C):
        raise FloatingPointError("nonfinite refined HSS factors")
    c.submit(*factors(U, V, [v * nscale for v in C]))


if __name__ == '__main__':
    client = HSSOracleClient()
    try:
        solve(client)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        if not hasattr(client, 'fallback'):
            raise
        print(f"Numerical fallback: {error}", file=sys.stderr)
        client.submit(*client.fallback)
