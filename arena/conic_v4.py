"""Conic v4: compute both anchors on the exact set of cases being reported."""
from __future__ import annotations


def score(p: float, p0: float, pb: float) -> float | None:
    if not 0 <= p <= 1 or not 0 <= p0 < pb <= 1:
        # A partial feedback category need not separate the anchors.
        return None
    if p <= p0:
        return 0.
    if p <= pb:
        return 50 * ((p - p0) / (pb - p0))
    return 50 + 50 * (p - pb) / (1 - pb)


def paired_rates(mine, weak, strong):
    """Candidate success indicators and two case-id -> success indicator maps."""
    if not mine or not mine.keys() <= weak.keys() or not mine.keys() <= strong.keys():
        return None
    return tuple(sum(result[key] for key in mine) / len(mine) for result in (mine, weak, strong))


def feedback_scorer(reference):
    weak, strong = ({r['id']: r['accuracy'] for r in reference[side]} for side in ('weak', 'rows'))

    def paired(mine, _theirs):
        # Preserve multiplicities when the feedback bootstrap samples a case twice.
        if not mine or any(r['id'] not in weak or r['id'] not in strong for r in mine):
            return None
        n = len(mine)
        p = sum(r['accuracy'] for r in mine) / n
        return score(p, sum(weak[r['id']] for r in mine) / n, sum(strong[r['id']] for r in mine) / n)

    return paired
