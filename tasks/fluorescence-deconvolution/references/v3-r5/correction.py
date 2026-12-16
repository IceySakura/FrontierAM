"""Cheap projected consistency and bias-correction sweeps, samples only."""
import argparse
import itertools
import json
import time

import numpy as np

from assemble import DEFAULT, WORK
from screen import Samples, engine, paired

AMOUNTS = (0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
NEUTRAL = {'amount': 0., 'gain': 1., 'power': 1., 'axial': 0., 'lateral': 0., 'edge': 0.}


class Sweep:
    """Reuse sample-only stage images; apply all corrections in original units."""
    def __init__(self, model, samples, views):
        ens = json.loads((WORK / 'ensemble.json').read_text())
        self.cfg = ens['runs'][ens['chosen'][str(views)]]['config']
        self.x = np.load(WORK / f'prior-{views}.npy', allow_pickle=False)
        self.m, self.samples = model, samples
        model.CFG = DEFAULT | self.cfg
        self.fe = [model.build_frontend(y, p, model.CFG['bank']) for y, p in samples.inputs]
        self.rms = np.maximum(np.sqrt((self.x ** 2).mean(axis=(1, 2, 3), keepdims=True)), 1e-10)
        self.edge = 1. - np.stack([fe['feats'][10] for fe in self.fe])
        self.axial, self.lateral = np.stack(
            [model.details(x, model._smooth3_binomial) for x in self.x], axis=1)
        self.base = self.samples.errors(self.x)
        self.log = {}

    def delta(self, spec):
        return np.stack([self.m.data_update(x, y, fe, spec, self.m._Phi, self.m.inv_mills_neg)
                         for x, (y, _), fe in zip(self.x, self.samples.inputs, self.fe)])

    def trial(self, cfg, delta):
        x = self.x.copy()
        if cfg.get('amount'):
            x += cfg['amount'] * delta
        if cfg.get('axial'):
            x += cfg['axial'] * self.axial
        if cfg.get('lateral'):
            x += cfg['lateral'] * self.lateral
        np.maximum(x, 0., out=x)
        if cfg.get('power', 1.) != 1.:
            x = self.rms * (x / self.rms) ** cfg['power']
        if cfg.get('gain', 1.) != 1.:
            x *= cfg['gain']
        if cfg.get('edge'):
            x *= 1. + cfg['edge'] * self.edge
        return self.samples.errors(x)

    def search(self, label, initial, options, *, tol=1e-4):
        """One small grid using aggregate errors only; save all comparisons."""
        delta = self.delta(initial['data']) if initial.get('amount') else None
        ref = self.trial(initial, delta)
        key = initial.get('data')
        selected, best = initial, ref
        steps = []
        for diff in options:
            cfg = initial | diff
            if cfg.get('amount') and cfg['data'] != key:
                key = cfg['data']
                delta = self.delta(key)
            errors = self.trial(cfg, delta)
            stats = paired(errors, ref)
            steps.append((diff, stats))
            if (stats['delta'] < -tol and stats['worst_loo'] < 0. and stats['E'] < best.mean()):
                selected, best = cfg, errors
        stats = paired(best, self.base)
        self.log[label] = dict(selected=selected, stats=stats, trials=steps)
        print(f'{label:15s} E={stats["E"]:.7f} Δ={stats["delta"]:+.7f} '
              f'wins={stats["wins"]:2d} loo={stats["worst_loo"]:+.7f} {selected}', flush=True)
        return selected

    def consistency(self, initial):
        # A cheap backprojection and low-, medium- and high-ridge CG updates.
        def grids():
            methods = ((0, 0.), (3, .1)) if initial else ((0, 0.), (4, .015), (3, .1), (2, .6))
            for censor, weighted, mobile, sensor in itertools.product(
                    ('raw', 'tobit', 'poisson'), (False, True), (False, True), (False, True)):
                if sensor and not weighted and censor == 'raw':
                    continue  # Identical; no noise terms in this update.
                if initial and (not weighted or censor == 'raw'):
                    continue
                for steps, ridge in methods:
                    data = dict(censor=censor, weighted=weighted, mobile=mobile, sensor=sensor,
                                steps=steps, ridge=ridge)
                    for eta in AMOUNTS:
                        yield dict(data=data, amount=eta)

        tag = 'cal-forward' if initial else 'forward'
        cfg = self.search(tag, initial, grids())
        if cfg.get('amount'):
            def nearby():
                for k, reg in ((1, .1), (3, .04), (6, .005), (4, .25), (2, 1.0)):
                    for eta in AMOUNTS:
                        yield dict(data=cfg['data'] | dict(steps=k, ridge=reg), amount=eta)

            cfg = self.search(tag + '-tune', cfg, nearby())
        return cfg

    def calibrate(self, start, tag):
        # Sweep gain and power together since their effects are correlated.
        cfg = self.search(tag + 'gain', start, (
            dict(gain=g, power=p) for p in (1., .97, 1.03, .94, 1.06, .9, 1.1)
            for g in (1., .98, 1.02, .95, 1.05, .9, 1.1, .85, 1.15)))
        cfg = self.search(tag + 'edge', cfg, (
            dict(edge=h) for h in (-.5, -.3, -.2, -.1, -.05, .05, .1, .2, .3, .5)))
        details = (0., .05, -.05, .1, -.1, .2, -.2, .3, -.3, .4, .6)
        cfg = self.search(tag + 'detail', cfg, (
            dict(axial=z, lateral=xy) for z in details for xy in details))
        g0 = cfg.get('gain', 1.)
        return self.search(tag + 'fine', cfg, (
            dict(gain=round(g0 + g, 4), amount=eta)
            for eta in ((0., *AMOUNTS) if cfg.get('data') else (0.,))
            for g in (-.04, -.02, -.01, 0., .01, .02, .04)))

    def run(self, views):
        prior = self.calibrate({}, 'prior-')
        corr = self.consistency({})
        opts = [prior]
        if corr:
            opts.extend([corr, self.calibrate(corr, 'dc-')])
        if prior:
            opts.append(self.consistency(prior))
        selected = self.search('combined', {}, opts)
        selected = {k: v for k, v in selected.items() if v != NEUTRAL.get(k)}
        if 'amount' not in selected:
            selected.pop('data', None)
        final = np.stack([self.m.postprocess(x, y, fe, selected, self.m._Phi,
                                             self.m.inv_mills_neg, self.m._smooth3_binomial)
                          for x, (y, _), fe in zip(self.x, self.samples.inputs, self.fe)])
        errors = self.samples.errors(final)
        stats = paired(errors, self.base)
        assert abs(stats['E'] - self.log['combined']['stats']['E']) < 1e-7
        report = dict(config=self.cfg | {'post': selected}, stats=stats, errors=errors.tolist(),
                      prior_E=self.base.mean(), log=self.log)
        (WORK / f'post-{views}.json').write_text(json.dumps(report, indent=2) + '\n')

    def polish(self, views):
        """Local refinement of the positive diagonal on a winning backprojection."""
        prior = json.loads((WORK / f'post-{views}.json').read_text())
        cfg = prior['config']['post']
        spec = cfg.get('data', {})
        chosen = cfg
        if spec.get('mobile') and not spec['steps']:
            variants = (
                dict(data=spec | dict(exponent=p, cap=cap), amount=eta)
                for p in (.75, 1., 1.25, 1.5) for cap in (8., 20., 50., 100.)
                for eta in (.025, .05, .075, .1, .125, .15, .2, .25))
            chosen = self.search('mobility', cfg, variants)
        final = np.stack([self.m.postprocess(x, y, fe, chosen, self.m._Phi,
                                             self.m.inv_mills_neg, self.m._smooth3_binomial)
                          for x, (y, _), fe in zip(self.x, self.samples.inputs, self.fe)])
        errors = self.samples.errors(final)
        stats = paired(errors, prior['errors'])
        if chosen != cfg:
            assert stats['delta'] < -1e-4 and stats['worst_loo'] < 0.
        else:
            assert abs(stats['delta']) < 1e-7
        record = dict(config=self.cfg | {'post': chosen}, stats=stats, errors=errors.tolist(), log=self.log)
        (WORK / f'finalist-{views}.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--polish', action='store_true', help='refine selected mobility after the main sweep')
    parser.add_argument('views', choices=(2, 3, 4), type=int, nargs='+')
    args = parser.parse_args()
    net, data = engine(), Samples()
    for count in args.views:
        t0 = time.monotonic()
        sweep = Sweep(net, data, count)
        if args.polish:
            sweep.polish(count)
        else:
            sweep.run(count)
        print(f'{count} views elapsed {time.monotonic() - t0:.1f}s', flush=True)
