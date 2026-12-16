"""Recheck finalists with joint flips and lateral transpose, on samples only."""
import json
import time

import numpy as np

from assemble import WORK
from screen import Samples, best_relax, engine, paired, predict, stages_for_views

VIEWS = [0, 1, 6, 7, 10, 13]
SUBSETS = [
    [0, 1], [0, 7], [0, 13],
    [0, 1, 6], [0, 1, 10], [0, 7, 10],
    [0, 7, 10, 13], [0, 1, 6, 7], [0, 1, 10, 13],
]


def finalists():
    runs = {**json.loads((WORK / 'core.json').read_text()),
            **json.loads((WORK / 'cross.json').read_text())}
    out = {'standard': {}}
    for key in sorted(runs, key=lambda name: runs[name]['stats']['E']):
        entry = runs[key]
        if entry['stats']['delta'] < -0.0001 and entry['stats']['worst_loo'] < 0.:
            out[key] = entry['config']
        if len(out) == 3:
            break
    assert len(runs) + len(out) * len(VIEWS) <= 50
    return out


def main():
    model, samples = engine(), Samples()
    log, chosen, images = {}, {}, {}
    baseline = None
    for name, cfg in finalists().items():
        t0 = time.monotonic()
        pairs = stages_for_views(model, cfg, samples.inputs, VIEWS)
        for views in SUBSETS:
            sub = pairs[[VIEWS.index(v) for v in views]]
            if baseline is None:
                baseline = samples.errors(predict(sub, 1.))
            relax, errors, curve = best_relax(samples, sub)
            stats = paired(errors, baseline)
            key = name + ':' + ','.join(map(str, views))
            log[key] = dict(config=cfg | {'views': views, 'relax': relax}, stats=stats,
                            errors=errors.tolist(), relax=curve)
            k = len(views)
            if k in chosen:
                vs = paired(errors, log[chosen[k]]['errors'])
                if vs['delta'] >= -0.0001 or vs['worst_loo'] >= 0.:
                    continue
            chosen[k] = key
            images[k] = predict(sub, relax)
            print(f'{key:32s} E={stats["E"]:.7f} t={relax:.2f} Δ={stats["delta"]:+.7f} '
                  f'wins={stats["wins"]} loo={stats["worst_loo"]:+.7f}', flush=True)
        print(f'{name}: {time.monotonic() - t0:.1f}s', flush=True)
    for k, image in images.items():
        np.save(WORK / f'prior-{k}.npy', image, allow_pickle=False)
    (WORK / 'ensemble.json').write_text(json.dumps(dict(runs=log, chosen=chosen), indent=2) + '\n')
    print('Selected by view count', chosen)


if __name__ == '__main__':
    main()
