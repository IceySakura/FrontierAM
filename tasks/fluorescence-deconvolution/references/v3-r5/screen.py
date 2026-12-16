"""Sample-only, in-process paired sweeps. This program never opens feedback."""
import argparse
import json
import time

import numpy as np

from assemble import DEFAULT, PUBLIC, WORK, candidate, control, module

RELAXATIONS = (1.0, 0.5, 0.75, 0.85, 0.95, 1.05, 1.10, 1.2, 1.3, 1.5)
CORE = {
    'standard': {},
    'project': {'noise': 'project'},
    'project_keep': {'noise': 'project', 'old_cond': True},
    'moments': {'noise': 'moments'},
    'moments_keep': {'noise': 'moments', 'old_cond': True},
    'moments_half': {'noise': 'moments', 'mix': 0.5},
    'scale_lo': {'scale': 0.8}, 'scale_hi': {'scale': 1.25},
    'shot_lo': {'shot': 0.75}, 'shot_hi': {'shot': 1.3333333333333333},
    'read_lo': {'read': 0.75}, 'read_hi': {'read': 1.3333333333333333},
    'bank_lo': {'bank': 6}, 'bank_hi': {'bank': 10},
    'shifts_lo': {'shifts': 2 / 3}, 'shifts_hi': {'shifts': 1.5},
    'ridge_lo': {'ridge': 0.6}, 'ridge_hi': {'ridge': 5 / 3},
}


class Samples:
    def __init__(self):
        root = PUBLIC / 'samples'
        rows = json.loads((root / 'manifest.json').read_text())['cases']
        assert len(rows) == 32
        self.inputs = []
        for row in rows:
            with np.load(root / row['observed'], allow_pickle=False) as f:
                self.inputs.append((f['observed'], f['psf']))
        self.clean = np.stack([np.load(root / row['truth'], allow_pickle=False) for row in rows]).astype('d')
        self.denom = np.maximum((self.clean ** 2).mean(axis=(1, 2, 3)), 1e-12)

    def errors(self, x):
        if x.shape != self.clean.shape or not np.isfinite(x).all() or np.min(x) < 0:
            raise ValueError('Invalid screening prediction')
        return np.minimum(1., ((x - self.clean) ** 2).mean(axis=(1, 2, 3)) / self.denom)


def paired(e, baseline):
    delta = np.asarray(e) - np.asarray(baseline)
    return dict(E=float(np.mean(e)), delta=float(delta.mean()), wins=int((delta < 0).sum()),
                se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                worst_loo=float((delta.sum() - delta.min()) / (len(delta) - 1)))


def engine():
    base = control()
    return module(candidate(base, {}, WORK / 'screen', build=True) / 'solution.py')


def noise_diagnostics(model, inputs):
    rows = []
    for obs, _ in inputs:
        y = obs.astype('d')
        orig = model.estimate_pg_decensored(y)
        fit = model.moment_fit(y, orig, model._Phi)
        rows.append([np.sqrt(np.mean(y * y)), np.mean(y == 0), *orig, *fit])
    print('Quantiles [RMS(y), zero fraction, old a, old s, moment a, moment s]:\n',
          np.round(np.quantile(rows, [0, .25, .5, .75, 1], axis=0), 5), flush=True)


def stages_for_views(model, cfg, inputs, views):
    """Share the physical frontend, retain both stages to sweep relaxation cheaply."""
    model.CFG = DEFAULT | cfg
    meta, params = model._load_weights(model.WEIGHT_FILE)
    result = np.zeros((len(views), 2, len(inputs), 32, 32, 32), dtype=np.float32)
    original_relax = model.relax
    first = None

    def keep_stages(z, last, unused):
        nonlocal first
        first = z
        return last

    model.relax = keep_stages
    try:
        for i, (y, psf) in enumerate(inputs):
            if model.is_white_noise_null(y, psf):
                continue
            fe = model.build_frontend(y, psf, model.CFG['bank'])
            transform = model.apply_symmetry
            for j, sym in enumerate(views):
                last = model.forward_modl_np(
                    meta, params, transform(fe['feats'], sym),
                    transform(fe['cond'], sym, is_cond=True), transform(fe['y_norm'], sym),
                    transform(psf, sym), fe['alpha'], fe['sigma'], ops=fe['ops'] if not sym else None)
                for stage, x in enumerate((first, last)):
                    result[j, stage, i] = model.invert_symmetry(x, sym) * fe['scale']
    finally:
        model.relax = original_relax
    return result


def predict(pair, t):
    return np.maximum((1 - t) * pair[:, 0] + t * pair[:, 1], 0.).mean(axis=0, dtype='d')


def best_relax(samples, pair):
    errors = [samples.errors(predict(pair, t)) for t in RELAXATIONS]
    scores = [paired(e, errors[0]) for e in errors]
    best = min(range(len(scores)), key=lambda i: scores[i]['E'])
    if scores[best]['delta'] >= -1e-4 or scores[best]['worst_loo'] >= 0:
        best = 0
    return RELAXATIONS[best], errors[best], dict(zip(RELAXATIONS, scores))


def run_core(model, samples, configs, tag, log=None):
    if log is None:
        log = {}
    start = time.monotonic()
    if tag == 'core':
        noise_diagnostics(model, samples.inputs)
    else:
        baseline = json.loads((WORK / 'core.json').read_text())['standard']['errors']
    for name, cfg in configs.items():
        t0 = time.monotonic()
        pair = stages_for_views(model, cfg, samples.inputs, [0])
        relax, errors, curve = best_relax(samples, pair)
        if name == 'standard':
            baseline = errors
        stats = paired(errors, baseline)
        log[name] = dict(config=cfg | {'relax': relax}, stats=stats, errors=errors.tolist(),
                         relax=curve, wall_s=time.monotonic() - t0)
        (WORK / f'{tag}.json').write_text(json.dumps(log, indent=2) + '\n')
        print(f'{name:20s} E1={curve[1.0]["E"]:.7f} t={relax:.2f} E={stats["E"]:.7f} '
              f'Δ={stats["delta"]:+.7f} wins={stats["wins"]:2d} loo={stats["worst_loo"]:+.7f} '
              f'{log[name]["wall_s"]:.1f}s', flush=True)
    print('Elapsed', round(time.monotonic() - start, 2), flush=True)
    return log


def run_cross(model, samples):
    # The strongest one-factor direction was a smaller shot-noise weight.
    # Check it with a longer Krylov solve and with the old FiLM conditioning.
    first = {
        'half': {'shot': .5}, 'five_eighths': {'shot': .625},
        'half_keep': {'shot': .5, 'old_cond': True},
        'bank_half': {'shot': .5, 'bank': 10},
        'bank_five': {'shot': .625, 'bank': 10},
        'bank_three': {'shot': .75, 'bank': 10},
    }
    log = run_core(model, samples, first, 'cross')
    pool = json.loads((WORK / 'core.json').read_text()) | log
    chosen = min(pool.values(), key=lambda row: row['stats']['E'])
    seed = chosen['config']
    print('Cross-sweep seed', seed, flush=True)
    offsets = {
        'long': {'bank': 12}, 'low_read': {'read': .9}, 'high_read': {'read': 1.1},
        'less_scale': {'scale': .94}, 'more_scale': {'scale': 1.06},
        'less_shift': {'shifts': .85}, 'less_ridge': {'ridge': .5},
    }
    run_core(model, samples, {k: seed | v for k, v in offsets.items()}, 'cross', log)
    combined = seed.copy()
    for key in sorted(offsets, key=lambda k: log[k]['stats']['E'], reverse=True):
        stats = paired(log[key]['errors'], chosen['errors'])
        if stats['delta'] < -1e-4 and stats['worst_loo'] < 0:
            combined.update(offsets[key])
    if any(combined == seed | v for v in [{}, *offsets.values()]):
        # If no distinct combination won, refine the shot multiplier once.
        combined['shot'] = .55 if combined.get('shot') == .5 else .6875
    run_core(model, samples, {'joint': combined}, 'cross', log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['core', 'cross'])
    args = parser.parse_args()
    if args.phase == 'core':
        run_core(engine(), Samples(), CORE, args.phase)
    else:
        run_cross(engine(), Samples())
