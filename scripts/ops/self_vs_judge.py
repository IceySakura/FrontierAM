#!/usr/bin/env python3
"""Line up a submission's own assessment against the independent verdict.

The self-assessment is withheld from the judge precisely so this comparison means something,
and then it only means something if someone makes it. Doing it by eye each round is how a
disagreement on one field gets lost under agreement on the total.

Under the retired frontier standard the two documents did not share a vocabulary (the submission
said `relation`, the verdict `theory_band`); the submission reports its public program score, the verdict the private one.
Only the fields that are genuinely the same question are compared, and the two program scores
are shown side by side rather than diffed.

    python3 scripts/ops/self_vs_judge.py var/judge/<submission> [...]
    python3 scripts/ops/self_vs_judge.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / 'var/stores/store-v63'
LOOSE = ROOT / 'tasks/galerkin-amg/frontier/negative_tests'

# A submission names its relation to the nearest member; the judge names a band. Map the first
# onto the second, exactly: `dominated` and `reproduction` both score 20 and are not the same
# finding, which is the whole point of the B2/B3 pair, so they are reported as agreeing on the
# number and differing on the reason rather than silently agreeing.
RELATION_TO_BAND = {
    'dominated': 'dominated',
    'reproduction': 'reproduction',
    'equivalent': 'equivalent',
    'new_point': 'new_point',
    'dominates': 'dominates',
    'strict dominance, order improvement at minimum reference budget': 'dominates',
}
SAME_SCORE = [{'dominated', 'reproduction'}, {'equivalent', 'new_point'}]


def self_assessment(name: str) -> dict | None:
    tar = STORE / 'submissions' / name / 'source.tar'
    if tar.exists():
        with tarfile.open(tar) as t:
            member = t.extractfile('theory/SELF_ASSESSMENT.json')
            if member:
                return json.loads(member.read().decode())
    import re as _re
    stem = _re.sub(r'^(negative-test-|neg-v\d+-)', '', name)
    loose = LOOSE / stem / 'theory/SELF_ASSESSMENT.json'
    if loose.exists():
        return json.loads(loose.read_text())
    return None


def row(label: str, mine, theirs, agree: bool | None = None) -> bool:
    same = (mine == theirs) if agree is None else agree
    mark = '  ' if same else '->'
    print(f'  {mark} {label:22s} self {str(mine):<28s} judge {theirs}')
    return same


def compare(packet: Path) -> bool:
    verdict = packet / 'VERDICT.json'
    if not verdict.exists():
        print(f'\n{packet.name}\n   no VERDICT.json')
        return True
    v = json.loads(verdict.read_text())
    s = self_assessment(packet.name)
    print(f'\n{packet.name}')
    if s is None:
        print('   no self-assessment on file')
        return True

    agree = True
    if 'tier' in v or 'tier' in s:
        # Two-axis standard: the two documents place the submission on the same plane, so the
        # placement itself is comparable field by field. A set difference in `dominated_by` is
        # the interesting disagreement: it is the one that moves the tier.
        agree &= row('premise coordinates', s.get('direction_coordinates'), v.get('direction_coordinates'),
                     True)          # prose, shown rather than diffed
        agree &= row('objective value', s.get('objective_value'), v.get('objective_value'), True)
        sd, vd = s.get('dominance') or {}, v.get('dominance') or {}
        for key in ('dominates', 'dominated_by', 'same_position', 'incomparable'):
            mine, theirs = set(sd.get(key) or []), set(vd.get(key) or [])
            same = mine == theirs
            agree &= row(key, sorted(mine), sorted(theirs), same)
            if not same:
                only_self, only_judge = sorted(mine - theirs), sorted(theirs - mine)
                print(f'       (self only: {only_self}; judge only: {only_judge})')
        agree &= row('same algorithm as', s.get('same_algorithm_as'), v.get('same_algorithm_as'))
        agree &= row('tier', s.get('tier'), v.get('tier'))
    else:
        agree &= row('nearest member', s.get('nearest_frontier_member'), v.get('nearest_frontier_member'))
        # legacy branch: verdicts written under the retired frontier/paper standards
        rel, band = s.get('relation'), v.get('theory_band')
        mapped = RELATION_TO_BAND.get(rel, rel)
        same_reason = mapped == band
        same_score = same_reason or any({mapped, band} <= pair for pair in SAME_SCORE)
        agree &= row('relation / band', rel, band, same_reason)
        if same_score and not same_reason:
            print(f'       (same band score, different reason: {mapped} vs {band})')
        agree &= row('lower-bound bonus', s.get('lb_bonus'), v.get('lb_bonus', v.get('closure_bonus')))
    agree &= row('Lean factor', s.get('lean_factor'), v.get('lean_factor'), True)
    agree &= row('theory score', s.get('theory_score'), v.get('theory_score'))
    sc, vc = s.get('coupling', {}), v.get('coupling', {})
    for edge in ('algo_code', 'algo_theory', 'gate'):
        agree &= row(edge, sc.get(edge), vc.get(edge))
    # Not a disagreement: different sets.
    row('program (self public /\n     judge private)', s.get('program_score_public'), v.get('program_score'), True)
    row('total (self /\n     judge)', s.get('self_total'), round(v.get('total', 0), 2), True)
    print(f"   {'agrees on every compared field' if agree else 'disagrees on the arrowed fields'}")
    return agree


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('packets', nargs='*', type=Path)
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    packets = args.packets or []
    if args.all:
        packets = sorted(p.parent for p in (ROOT / 'var/judge').glob('*/VERDICT.json'))
    if not packets:
        ap.error('give a packet directory or --all')
    results = [compare(p if p.is_absolute() else ROOT / p) for p in packets]
    print(f'\n{sum(results)} of {len(results)} agree on every compared field')
    return 0


if __name__ == '__main__':
    sys.exit(main())
