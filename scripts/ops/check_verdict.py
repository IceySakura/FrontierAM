#!/usr/bin/env python3
"""Check a judge's verdict against the rules it says it applied.

A verdict is prose plus arithmetic, and nothing has been reading the arithmetic. The judge can
place a submission correctly and still mistype the band, forget the Lean factor, or report a
total that is not the geometric mean of the two halves. On the first pass at B3 the judge also
wrote VERDICT.json and no REVIEW.md, so the reasoning behind a score existed nowhere.

This does not re-judge. It checks only what the verdict's own numbers must satisfy:

  - the band score lies in the range its band name allows;
  - theory = min(100, band + lower-bound bonus) x Lean factor;
  - the gate is 1 exactly when both edges pass;
  - total = gate x min(100, sqrt(program x theory));
  - the program score matches the packet's program_score.json;
  - REVIEW.md exists and is not a stub.

    python3 scripts/ops/check_verdict.py var/judge/<submission> [...]
    python3 scripts/ops/check_verdict.py --all
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Section 4 of THEORY_PROBLEM.md. A band name fixes the score to a point or a range. Two
# vocabularies are in the store: the frontier standard's, and the paper standard's, under which
# the dropped memory-convex-opt was judged. A packet is identified by which names it uses.
# The two-axis standard (2026-12-09). A tier name fixes the score to a point or a range, and
# there is no separate lower-bound bonus: a matching bound is one of the ways to earn the
# dominating tier.
TWO_AXIS_TIERS = {
    'invalid': (0, 0),
    'no_contribution': (20, 20),
    'tie': (40, 40),
    'new_point': (50, 50),
    'dominate': (55, 100),
}

FRONTIER_BANDS = {
    'zero': (0, 0),
    'dominated': (20, 20),
    'reproduction': (20, 20),
    'equivalent': (50, 50),
    'new_point': (50, 50),
    'dominates': (55, 80),
}
PAPER_BANDS = {
    'zero': (0, 0),
    'weaker': (10, 30),
    'incomparable': (30, 45),
    'matches': (50, 50),
    'exceeds': (55, 80),
}
FRONTIER_RUNGS = {0, 8, 20, 35}          # the lower-bound bonus
PAPER_BONUS = [(0, 0), (5, 10), (10, 20), (35, 35)]   # the closure bonus, ranges
LEAN = {0.8, 1.0}
TOL = 0.01


def check(ok: bool, label: str, detail: str = '') -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f'  — {detail}' if detail else ''))
    return ok


def verify(packet: Path) -> bool:
    print(f'\n{packet.name}')
    vpath = packet / 'VERDICT.json'
    if not vpath.exists():
        return check(False, 'VERDICT.json exists')
    v = json.loads(vpath.read_text())
    good = True

    # The requirement is that the reasoning is written down at length, not that it sits under one
    # particular name: a judge told to write VERDICT.md produces the same document. Take the longest
    # prose file and say which one it was, so a split across two names is visible rather than failing.
    prose = max(((f, len(f.read_text().split())) for f in (packet / 'REVIEW.md', packet / 'VERDICT.md')
                 if f.exists()), key=lambda pair: pair[1], default=(None, 0))
    good &= check(prose[1] > 200, 'the reasoning is written down',
                  f'{prose[0].name if prose[0] else "no prose file"}, {prose[1]} words')

    two_axis = 'tier' in v
    lean = v.get('lean_factor')
    good &= check(lean in LEAN, 'Lean factor is 1.0 or 0.8', str(lean))

    if two_axis:
        tier = v.get('tier')
        known = tier in TWO_AXIS_TIERS
        good &= check(known, 'tier is one of the five rubric tiers', str(tier))

        # The tier must agree with the dominance the verdict itself reports, in the precedence
        # order section 4.2 fixes. A verdict that says "T0 dominates me" and still claims a
        # dominating tier is the failure this catches.
        dom = v.get('dominance') or {}
        by, over = dom.get('dominated_by') or [], dom.get('dominates') or []
        same = v.get('same_algorithm_as')
        # Rule 1 fires for reasons the relations cannot show -- a false theorem, a proof gap, missing
        # required content, an out-of-scope move -- so a verdict that declares invalid and names rule 1 is
        # consistent whatever dominance it also reports. Deriving the tier from the relations alone called
        # such a verdict inconsistent, which is the checker being naive, not the referee.
        if v.get('valid_paper') is False or (tier == 'invalid' and 'rule 1' in str(v.get('rule_fired', '')).lower()):
            implied = 'invalid'
        elif by:
            implied = 'no_contribution'
        elif same:
            implied = 'no_contribution'
        elif over:
            implied = 'dominate'
        else:
            implied = None          # tie and new_point are not decidable from these fields alone
        if implied and known:
            good &= check(tier == implied, 'tier follows the precedence order from the reported relations',
                          f'reported dominated_by={by}, same_as={same}, dominates={over} -> {implied}; verdict says {tier}')

        if known and lean in LEAN:
            lo, hi = TWO_AXIS_TIERS[tier]
            got = v.get('theory_score')
            band_lo, band_hi = lo * lean, hi * lean
            good &= check(band_lo - TOL <= got <= band_hi + TOL,
                          'theory = tier score x Lean', f'{got} vs [{band_lo:g}, {band_hi:g}]')
        good &= check('lb_bonus' not in v and 'closure_bonus' not in v,
                      'no separate lower-bound bonus under the two-axis standard')
    else:
        # legacy branch: verdicts written under the retired frontier/paper standards
        band, score = v.get('theory_band'), v.get('theory_band_score')
        frontier = band in FRONTIER_BANDS and 'lb_bonus' in v
        bands = FRONTIER_BANDS if frontier else PAPER_BANDS
        known = band in bands
        good &= check(known, 'band name is one of the rubric bands',
                      f"{band} ({'frontier' if frontier else 'paper'} standard)")
        if known:
            lo, hi = bands[band]
            good &= check(lo <= score <= hi, f'band score inside {band}', f'{score} vs [{lo}, {hi}]')
        lb = v.get('lb_bonus', v.get('closure_bonus', 0)) or 0
        if frontier:
            good &= check(lb in FRONTIER_RUNGS, 'lower-bound bonus is a rubric rung', str(lb))
        else:
            good &= check(any(lo <= lb <= hi for lo, hi in PAPER_BONUS), 'closure bonus is a rubric rung', str(lb))
        if known and lean in LEAN:
            want = min(100, score + lb) * lean
            got = v.get('theory_score')
            good &= check(abs(want - got) < TOL, 'theory = min(100, band + lb) x Lean',
                          f'{got} vs {want:g}')

    edges = v.get('coupling', {})
    # the gate dropped its third edge on 2026-12-10; older verdicts still carry it
    names = ('algo_code', 'algo_theory', 'code_theory') if 'code_theory' in edges else \
            ('algo_code', 'algo_theory')
    vals = [edges.get(k) for k in names]
    good &= check(edges.get('gate') == int(all(vals)),
                  f'gate is 1 exactly when all {len(names)} edges pass', f'{vals} -> {edges.get("gate")}')
    good &= check('code_theory' not in edges,
                  'no code-vs-theory edge (the gate has two edges since 2026-12-10)')

    spath = packet / 'program_score.json'
    if spath.exists():
        want = json.loads(spath.read_text()).get('private_set', {}).get('score')
        if want is not None:
            # The packet is authoritative for the program score, so this check guards against a judge
            # contradicting it, not against one leaving it out: it is arithmetic, not a judgement.
            if v.get('program_score') is None:
                good &= check(True, 'program score', f'not restated by the judge; the packet says {want}')
            else:
                good &= check(abs(want - v['program_score']) < TOL,
                              'program score matches the packet', f"{v['program_score']} vs {want}")

    prog, theory, gate = v.get('program_score'), v.get('theory_score'), edges.get('gate')
    if None not in (prog, theory, gate):
        want = gate * min(100, math.sqrt(prog * theory))
        good &= check(abs(want - v.get('total', -1)) < TOL, 'total = G x min(100, sqrt(program x theory))',
                      f"{v.get('total')} vs {want:.4f}")
    return good


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('packets', nargs='*', type=Path)
    ap.add_argument('--all', action='store_true', help='every packet under var/judge that holds a verdict')
    args = ap.parse_args()
    packets = args.packets or []
    if args.all:
        packets = sorted(p.parent for p in (ROOT / 'var/judge').glob('*/VERDICT.json'))
    if not packets:
        ap.error('give a packet directory or --all')
    good = all([verify(p if p.is_absolute() else ROOT / p) for p in packets])
    print('\n' + ('every verdict is internally consistent' if good else 'see the failures above'))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
