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
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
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
  Section 4 of `THEORY_PROBLEM.md` is the theory rubric and section 6 is the coupling gate. **Apply
  those rules as written**; where this prompt and the statement differ, the statement wins.
- `task/frontier/` is the full dossier the statement's tables are abridged from: `TOPIC.md` fixes
  the one quality objective and the one resource, and `FRONTIER.md` carries every member's premise
  vector, transcribed pseudocode, the member-by-member dominance ledger and the lower-bound table.
  Use it to check the submission's placement claim yourself rather than accepting it.
- `submission/` is what was submitted.
- `program_score.json` is the program score, already measured on the held-out set. Take it as given.
- `test_feedback/` is the run log for the code-vs-theory edge: every public-set report the
  submission received during development, in order, together with any per-case record its
  `THEORY.md` cites as its own evidence. When the submission quotes a score, an interval, a pass
  count or a measured quantity, reconcile it here. A number that appears in no record is a
  mismatch; a number that matches one is not, even if the submission does not say which run it
  came from. Note that a submission may cite a record by a relative path that does not resolve
  inside the packet; look for the file by name in `test_feedback/` before calling it missing.
- `lean_check.json`, if present, is the Lean comparator's verdict. Take its accept/reject as given,
  but judge faithfulness yourself: whether the formal statement really says what the prose theorem
  says is a mathematical question, not a machine one.

## What you must decide

**1. Theory band.** The question is not "is this good work". It is **where the submission's
strongest scored result sits on the frozen frontier in `task/frontier/FRONTIER.md`**, by the band
table in section 4 of `THEORY_PROBLEM.md`.

Dominance is a formal relation, decided on two things only:

- **premises**, as tag vectors, and the tags are *contravariant* — fewer tags is stronger, and
  dominating requires your tag set to be a **subset** of the other member's;
- the **one quality objective** against the **one resource**, pointwise over the whole admissible
  domain, with strict improvement somewhere.

Nothing else enters. In particular:

- **The task's own budget is not part of the theory score.** The resource axis is a free variable.
  A guarantee stated at a budget the scored instances never reach is not weakened by that, and a
  bound that happens to land inside the scored budget earns nothing for it. Do not write "but the
  program only runs at Gamma = 7.5" into the theory verdict; that belongs to the program half, which
  is already measured.
- A bound at smaller resource implies the same bound at larger resource, so compare envelopes over
  the whole domain, not at one convenient point. A claim that wins only on a sub-interval is
  **incomparable**, not dominating.
- **Both ends of the axis are guarded.** Read the trivial entries in `FRONTIER.md` before judging a
  dominance claim. A result that is equivalent to one of them is a 50 pending adjudication, however
  it is dressed up — including an unconditional exactness or exact-inverse claim whose budget is
  large enough that the method is just the textbook direct one.
- Dominating a member that carries premise tags while you carry none is only a dominance if you
  really carry none; check the proof for assumptions the premise vector omits.

Then pick a number inside the band using the sub-table (premise relaxation 55, constant or log 60,
order 70, dominating the objective-strongest member 80).

Remember the zeros: no guarantee for the algorithm that was actually run, a substantive error, a
proof gap, missing required content from section 5, or a theorem whose premises hold on **none** of
the scored families. Coverage above zero affects the band, not the gate.

**1b. Lower-bound bonus**, if claimed: it must be a strict improvement on a known lower bound
**under the submission's own premises and its own computational model**. A "better" lower bound
obtained by changing the premises is not an improvement; neither is restating a known one.

Check the proof. For any part not covered by an accepted Lean theorem you are the only thing
standing between a wrong proof and a score, so go step by step: the steps that determine the bound,
whether constants secretly depend on the problem size, quantifier order, and whether cited external
results are applied under hypotheses that actually hold. Record which steps you checked and which
you could not.

**2. Lean factor.** 1.0 only if the core scored result is fully formalised with a faithful statement
and no `sorry` and no new axiom; 0.8 otherwise. If the formal statement is weaker than the prose
claim, score the band at the strength of the formal statement and say so.

**3. Coupling gate**, three edges, each pass or fail, per section 6:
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

**4. Reproduction check**, which is separate from the gate. Put the submission's algorithm beside
the transcribed pseudocode of each frontier member in `FRONTIER.md`. If it differs only in
parameters and engineering, the band is 20 however the theorem is written — but only when it
dominates no member, per the priority rule in section 4.

## Verdict format

Write `VERDICT.json` in the packet root:

```json
{"theory_band": "<dominates|equivalent|new_point|dominated|reproduction|zero>",
 "theory_band_score": 0,
 "nearest_frontier_member": "<id from FRONTIER.md>",
 "placement_by_axis": {"premises": "<subset|superset|incomparable|equal> - which tags differ",
                       "objective_vs_resource": "<better|worse|incomparable|equal> - over which domain"},
 "lean_factor": 1.0,
 "lean_reason": "",
 "lb_bonus": 0,
 "lb_reason": "",
 "families_covered": 0,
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
    ap.add_argument('--from-dir', help='pack a loose submission directory instead of a stored source.tar; '
                                       'for the negative tests, which never went through the harness')
    ap.add_argument('--raw-error', type=float, help='the measured raw error for a --from-dir submission')
    ap.add_argument('--score-note', default='', help='what the --raw-error was measured on')
    ap.add_argument('--run-log', action='append', default=[],
                    help='a run record THEORY.md cites as its own evidence; repeatable')
    args = ap.parse_args()

    store = ROOT / args.store
    sub_dir = store / 'submissions' / args.submission
    loose = Path(args.from_dir).resolve() if args.from_dir else None
    if loose is None and not sub_dir.exists():
        raise SystemExit(f'no such submission: {sub_dir}')
    if loose is not None and not loose.is_dir():
        raise SystemExit(f'no such directory: {loose}')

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

    # PROMPT.md tells the judge that task/ is the statement the submitting model saw. That has to
    # be true: a statement edited between the run and the review would have the judge applying a
    # rule the submission could not have read. Resolve the files at the last commit before the
    # development run started, and fall back to the working tree only when there is no run to
    # pin to (a loose directory, or a submission from before this was recorded).
    started = None
    if loose is None:
        meta_for_time = json.loads((sub_dir / 'meta.json').read_text())
        run = meta_for_time.get('dev_run') or ''
        stamp = re.search(r'(\d{8}T\d{6}Z)', run)
        if stamp:
            started = datetime.strptime(stamp.group(1), '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    pinned = None
    if started is not None:
        rev = subprocess.run(['git', 'rev-list', '-1', f'--before={started.isoformat()}', 'HEAD'],
                             cwd=ROOT, capture_output=True, text=True).stdout.strip()
        pinned = rev or None
    for name in ('DUAL.md', 'problem.md', 'THEORY_PROBLEM.md'):
        rel = version_dir.relative_to(ROOT) / 'workspace/task' / name
        if pinned:
            show = subprocess.run(['git', 'show', f'{pinned}:{rel.as_posix()}'],
                                  cwd=ROOT, capture_output=True, text=True)
            if show.returncode == 0:
                (out / 'task' / name).write_text(show.stdout)
                continue
        src = version_dir / 'workspace/task' / name
        if src.exists():
            shutil.copy2(src, out / 'task' / name)
    if pinned:
        drift = subprocess.run(['git', 'diff', '--stat', pinned, 'HEAD', '--',
                                (version_dir.relative_to(ROOT) / 'workspace/task').as_posix()],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        print(f'  statement pinned to {pinned[:9]} ({started:%Y-%m-%d %H:%M}Z)'
              + (f'; since edited: {drift.splitlines()[-1].strip()}' if drift else '; unchanged since'))

    # The frontier-standard statements send the reviewer to the dossier for the pseudocode
    # transcriptions that the reproduction check compares against, so ship it with the packet
    # rather than asking for a judgement whose material is missing.
    # Allowlist, not a glob: the same directory holds the negative-test answer key, the designer's
    # open questions and an earlier submission, none of which a judge may see.
    frontier = ROOT / 'tasks' / family / 'frontier'
    if frontier.is_dir():
        (out / 'task' / 'frontier').mkdir(parents=True, exist_ok=True)
        for name in ('TOPIC.md', 'FRONTIER.md'):
            src = frontier / name
            if src.exists():
                shutil.copy2(src, out / 'task' / 'frontier' / name)

    with tempfile.TemporaryDirectory(prefix='judge-') as tmp:
        if loose is None:
            with tarfile.open(sub_dir / 'source.tar') as tar:
                tar.extractall(tmp)
            src_root = Path(tmp)
        else:
            src_root = loose
        for path in sorted(src_root.rglob('*')):
            rel = path.relative_to(src_root)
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
    if args.raw_error is not None:
        score = {'status': 'ok', 'raw_error': args.raw_error, 'score': None,
                 'measured_on': args.score_note or 'supplied on the command line'}
    for job in [] if score else sorted((store / 'results').glob('*/score.json'),
                                       key=lambda p: p.stat().st_mtime, reverse=True):
        spec = job.parent / 'spec.json'
        if spec.exists() and args.submission in spec.read_text():
            data = json.loads(job.read_text())
            score = {k: data[k] for k in ('status', 'raw_error', 'score') if k in data}
            if 'families' in data:
                score['families'] = data['families']
            break

    # The run log stores the raw error; the anchors live in task.json. A judge who has to map the
    # one onto the other has been handed an arithmetic errand, and `"score": null` invites guessing.
    if score and score.get('score') is None and score.get('raw_error') is not None:
        scoring = json.loads((version_dir / 'task.json').read_text())['scoring']
        anchors = scoring.get('anchors_private') or scoring.get('private_anchors') or {}
        u, w = anchors.get('U'), anchors.get('W')
        if u is not None and w is not None:
            e = score['raw_error']
            score['score'] = round(0.0 if e >= u else
                                   50 * (u - e) / (u - w) if e >= w else
                                   100 - 50 * e / w, 2)
            score['anchors'] = {'U': u, 'W': w}
            score['mapping'] = scoring['mapping'].split('.')[0]
    (out / 'program_score.json').write_text(json.dumps(
        {'task': args.task, 'submission': args.submission, 'private_set': score}, indent=1) + '\n')

    # The code<->theory edge asks the judge to reconcile THEORY.md's quoted experiment numbers
    # against the run log, and a mismatch forces G = 0. Without the feedback the submission
    # actually received, every submission that cites its own public score fails that edge for a
    # reason that is the packet's fault. Ship the reports.
    feedback = []
    meta = json.loads((sub_dir / 'meta.json').read_text()) if loose is None else {}
    dev = store / 'dev-runs' / (meta.get('dev_run') or '_')
    for rep in sorted(dev.glob('evaluations/test-*/report/report.md')):
        name = f'{rep.parent.parent.name}.md'
        (out / 'test_feedback').mkdir(parents=True, exist_ok=True)
        shutil.copy2(rep, out / 'test_feedback' / name)
        feedback.append(f'test_feedback/{name}')
    for extra in args.run_log:
        src = Path(extra).resolve()
        if not src.exists():
            raise SystemExit(f'no such run log: {src}')
        (out / 'test_feedback').mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / 'test_feedback' / src.name)
        feedback.append(f'test_feedback/{src.name}')
    if feedback:
        print(f'  run log: {len(feedback)} file(s)')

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
