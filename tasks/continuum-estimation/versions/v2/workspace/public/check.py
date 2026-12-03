#!/usr/bin/env python3
"""Check one prediction: python3 check.py INPUT OUTPUT TRUTH -> {"status", "loss", "log10_loss"} (the scored
per-case quantities; an invalid output counts loss 1 here and invalidates the whole submission in the formal run)."""
import json
import math
import sys

from pathlib import Path


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def score(inp_path, pred_path, truth_path):
    inp, truth = load(inp_path), load(truth_path)['truth']
    if not isinstance(inp, dict) or set(inp) != {'x', 'y'}:
        raise ValueError('invalid input schema')
    try:
        if Path(pred_path).is_symlink() or Path(pred_path).stat().st_size > 65536:
            raise ValueError('output must be a bounded regular file')
        pred = load(pred_path)
        if not isinstance(pred, dict) or set(pred) != {'estimate'} or not number(pred['estimate']):
            raise ValueError('output requires exactly one finite numeric estimate')
        loss = min(1.0, max(1e-12, abs(pred['estimate'] - truth) / max(1.0, abs(truth))))
        return {'status': 'ok', 'loss': loss, 'log10_loss': math.log10(loss)}
    except (ValueError, TypeError, OSError, UnicodeError, OverflowError) as exc:
        return {'status': 'invalid', 'loss': 1.0, 'log10_loss': 0.0, 'reason': str(exc)}


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: check.py INPUT OUTPUT TRUTH')
    print(json.dumps(score(*sys.argv[1:]), allow_nan=False))
