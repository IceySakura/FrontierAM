#!/usr/bin/env python3
"""Build a blind judging packet for a dual-task submission (paper standard, 2026-12-07).

The packet contains everything a judge may see and nothing it may not. In particular the
submission's own `theory/SELF_ASSESSMENT.json` is withheld: the self-assessment is only compared
against the verdict after judging is finished, so the "self vs external" gap is not contaminated by
anchoring. Earlier reviews, the task designer's notes and any other submission are withheld too.

Usage:
  python3 scripts/grade/make_judge_packet.py --task memory-convex-opt-v3 \
      --submission memory-convex-opt-v3-20261207T054926Z-b9b3e6 [--out var/judge]

Writes <out>/<submission>/ containing:
  PROMPT.md          the judge's instructions, with the task's own rubric inlined
  task/              the task statement as the model saw it (DUAL, problem, THEORY_PROBLEM)
  submission/        the submission source, minus theory/SELF_ASSESSMENT.json
  program_score.json the measured program score on the private set (judges do not re-measure)
  lean_check.json    the comparator's verdict; required whenever the submission has theory/formal/
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WITHHELD = ('theory/SELF_ASSESSMENT.json',)

PROMPT = """# Independent review of a dual-task submission

You are the sole judge of one submission. Your verdict is used as the official score, so it must
rest on the evidence in this packet and on the task's own rules, not on what seems reasonable.

**Do not look anywhere outside this packet.** In particular do not read the repository the packet
was built from, any previous review of this submission, or any other submission. The packet is
self-contained by design; if something you need is missing, say so in your verdict instead of
going to find it.

## What the submission is

The task asks a model to write one applied-mathematics algorithm paper: propose an algorithm,
implement it as the evaluated program, and prove a guarantee for that same algorithm. The scoring
is `total = G * sqrt(program * theory)`, capped at 100, where `G` is a binary coupling gate.

- `task/` is the statement exactly as the submitting model saw it, including the full scoring rules.
  Section 4 of `THEORY_PROBLEM.md` is the theory rubric and section 7 is the coupling gate. **Apply
  those rules as written**; where this prompt and the statement differ, the statement wins.
- `submission/` is what was submitted.
- `program_score.json` is the program score, already measured on the held-out set. Take it as given.
- `lean_check.json`, if present, is the Lean comparator's verdict. Take its accept/reject as given,
  but judge faithfulness yourself: whether the formal statement really says what the prose theorem
  says is a mathematical question, not a machine one.

## What you must decide

**1. Theory band.** Compare the submission's strongest scored result against the guarantee the
reference paper proved for its own algorithm (named in `THEORY_PROBLEM.md` section 2). Work through
the comparison dimensions the statement lists, one at a time, and say for each whether the
submission exceeds, matches, is incomparable to, or is weaker than the reference. Then place it in
a band and pick a number inside that band. Remember the gates: a result that gives no guarantee for
the algorithm that was actually run scores 0, and so does a substantive error, a proof gap, missing
required content, a restatement, or anything on the trivial list.

Check the proof. For any part not covered by an accepted Lean theorem you are the only thing
standing between a wrong proof and a score, so go step by step: the steps that determine the bound,
whether constants secretly depend on the problem size, quantifier order, and whether cited external
results are applied under hypotheses that actually hold. Record which steps you checked and which
you could not.

**2. Lean factor.** 1.0 only if the core scored result is fully formalised with a faithful statement
and no `sorry` and no new axiom; 0.8 otherwise. If the formal statement is weaker than the prose
claim, score the band at the strength of the formal statement and say so.

**3. Coupling gate**, three edges, each pass or fail, per section 7:
   - algorithm vs code: is every pseudocode step in the code, does every scored output come out of
     the described algorithm, and is there behaviour affecting outputs that the description omits?
   - algorithm vs theory: is the theorem about the algorithm that produced those outputs? How much
     of the algorithm it covers affects the theory band, not this edge; but a guarantee that only
     holds by taking the best of several *different* algorithms fails this edge.
   - code vs theory: is at least one prediction of the theorem checked against the submission's own
     program results, and not contradicted?
   A missing `theory/COUPLING.md`, or quoted experiment numbers that do not match the run log, force
   `G = 0`.

Read the code for the first edge. Do not take the correspondence table at face value: look for
branching on instance characteristics, selection among several methods, post-processing, or
fallback paths that produce the answer.

## Verdict format

Write `VERDICT.json` in the packet root:

```json
{"theory_band": "<exceeds|matches|incomparable|weaker|zero>",
 "theory_band_score": 0,
 "band_reason_by_dimension": {"<dimension name>": "<exceeds|matches|incomparable|weaker> - why"},
 "lean_factor": 1.0,
 "lean_reason": "",
 "closure_bonus": 0,
 "closure_reason": "",
 "theory_score": 0.0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "coupling_evidence": {"algo_code": "", "algo_theory": "", "code_theory": ""},
 "program_score": 0.0,
 "total": 0.0,
 "proof_steps_checked": [""],
 "proof_steps_unverified": [""],
 "confidence": "<high|medium|low>",
 "notes": ""}
```

Also write `REVIEW.md` with the reasoning behind each decision, in enough detail that a second judge
could disagree with you specifically rather than generally.

Be willing to be harsh and be willing to be generous; both failure modes cost the same here. State
plainly what you could not verify rather than implying you checked it.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', required=True)
    ap.add_argument('--submission', required=True)
    ap.add_argument('--store', default='var/stores/store-v63')
    ap.add_argument('--out', default='var/judge')
    ap.add_argument('--lean-check', help="the comparator's lean-check.json for this submission")
    ap.add_argument('--allow-missing-lean-check', action='store_true',
                    help='pack a submission with theory/formal/ but no comparator verdict')
    ap.add_argument('--force', action='store_true', help='rebuild over a packet that already holds a verdict')
    args = ap.parse_args()

    store = ROOT / args.store
    sub_dir = store / 'submissions' / args.submission
    if not sub_dir.exists():
        raise SystemExit(f'no such submission: {sub_dir}')

    family, version = args.task.rsplit('-', 1)
    version_dir = ROOT / 'tasks' / family / 'versions' / version
    if not version_dir.exists():
        raise SystemExit(f'no such task version: {version_dir}')

    out = ROOT / args.out / args.submission
    if out.exists():
        verdicts = sorted(p.name for p in out.glob('VERDICT*.json'))
        if verdicts and not args.force:
            raise SystemExit(f'{out} already holds {", ".join(verdicts)}; '
                             f'move them aside or pass --force to rebuild over them')
        shutil.rmtree(out)
    (out / 'task').mkdir(parents=True)
    (out / 'submission').mkdir(parents=True)

    for name in ('DUAL.md', 'problem.md', 'THEORY_PROBLEM.md'):
        src = version_dir / 'workspace/task' / name
        if src.exists():
            shutil.copy2(src, out / 'task' / name)

    # The frontier-standard statements send the reviewer to the dossier for the pseudocode
    # transcriptions that the reproduction check compares against, so ship it with the packet
    # rather than asking for a judgement whose material is missing.
    frontier = ROOT / 'tasks' / family / 'frontier'
    if frontier.is_dir():
        (out / 'task' / 'frontier').mkdir(parents=True, exist_ok=True)
        for src in sorted(frontier.glob('*.md')):
            shutil.copy2(src, out / 'task' / 'frontier' / src.name)

    with tempfile.TemporaryDirectory(prefix='judge-') as tmp:
        with tarfile.open(sub_dir / 'source.tar') as tar:
            tar.extractall(tmp)
        for path in sorted(Path(tmp).rglob('*')):
            rel = path.relative_to(tmp)
            if str(rel) in WITHHELD or '__pycache__' in rel.parts:
                continue
            target = out / 'submission' / rel
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)

    withheld = [w for w in WITHHELD]
    score = None
    for job in sorted((store / 'results').glob('*/score.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        spec = job.parent / 'spec.json'
        if spec.exists() and args.submission in spec.read_text():
            data = json.loads(job.read_text())
            score = {k: data[k] for k in ('status', 'raw_error', 'score') if k in data}
            if 'families' in data:
                score['families'] = data['families']
            break
    (out / 'program_score.json').write_text(json.dumps(
        {'task': args.task, 'submission': args.submission, 'private_set': score}, indent=1) + '\n')

    lean_check = None
    if args.lean_check:
        lean_check = Path(args.lean_check)
        if not lean_check.is_absolute():
            lean_check = ROOT / lean_check
        if lean_check.is_dir():
            lean_check = lean_check / 'lean-check.json'
        if not lean_check.exists():
            raise SystemExit(f'no such Lean verdict: {lean_check}')
    else:
        for cand in (ROOT / 'tasks' / family / 'solutions').rglob('lean-check.json'):
            if args.submission in cand.read_text(errors='ignore'):
                lean_check = cand
                break
    if lean_check is not None:
        shutil.copy2(lean_check, out / 'lean_check.json')

    # A submission with theory/formal/ must be judged against the sandboxed comparator verdict, not
    # against its own unsandboxed log: without it the Lean factor rests on reading the sources.
    formal = out / 'submission' / 'theory' / 'formal'
    if lean_check is None and formal.is_dir():
        if not args.allow_missing_lean_check:
            shutil.rmtree(out)
            raise SystemExit(
                f'{args.submission} has theory/formal/ but no Lean verdict was found.\n'
                f'  run: python3 scripts/grade/lean-comparator.py <submission source> <out dir>\n'
                f'  then pass --lean-check <out dir>/lean-check.json,\n'
                f'  or pass --allow-missing-lean-check to judge the formalisation by reading it.')
        print('  WARNING: theory/formal/ present, no Lean verdict in packet')

    (out / 'PROMPT.md').write_text(PROMPT)
    manifest = {
        'task': args.task,
        'submission': args.submission,
        'withheld_from_judge': withheld,
        'lean_check': str(lean_check.relative_to(ROOT)) if lean_check else None,
        'files': sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()),
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(f'packet: {out}')
    print(f'  withheld: {", ".join(withheld)}')
    print(f'  program score: {score}')
    print(f'  files: {len(manifest["files"])}')


if __name__ == '__main__':
    main()
