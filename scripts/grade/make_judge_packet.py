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
import sys
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WITHHELD = ('theory/SELF_ASSESSMENT.json',)

# The rubric is NOT restated here, on purpose. It lived in this prompt until 2026-12-09, and when
# the theory standard was replaced on 12-08 the prompt kept instructing judges in the retired
# frontier-band vocabulary: dominance, premise tags, a lower-bound bonus, reproduction -> 20 and a
# `theory_band` schema. Every judge had to notice the conflict and override it. The statement
# already inlines the whole rubric for the submitting model, so it is the single source of truth;
# this prompt carries packet navigation and process discipline only, and must stay rubric-free.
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

## Where the rules are

**`task/THEORY_PROBLEM.md` is the rubric, and it is authoritative in full.** This prompt
deliberately does not restate it, so that it cannot drift out of date relative to the statement.
Read it before you judge, and apply it as written:

- section 1 declares the **target quantity** the whole task is about, as one scalar with a fixed
  definition formula, together with the declared classes;
- section 2 is the **direction table**: the finite, pre-given set of directions in which a
  submission may move the premises, each marked (+) or (-), plus the rule for off-table moves;
- section 3 is the **frontier table**: the known level, the two trivial methods at the ends of the
  resource axis, and the other known works, each with its position;
- section 4 is **scoring by dominance** on the (premises, objective) plane, with the tier table;
- section 5 is the **required content** a submission must contain;
- section 6 is the **coupling gate**.

If anything in this prompt appears to conflict with the statement, **the statement wins** — and say
so in your verdict, because that is a defect in the packet that needs fixing.

## What is in the packet

- `task/` is the statement exactly as the submitting model saw it.
- `task/frontier/`, if present, is the background dossier the statement's tables are abridged from.
  Under the current rules it is a **reading list**: use it to see whether some published work
  already covers the submission's content, which bears on the reproduction and eligibility
  questions the statement defines. It is not itself a scoring mechanism.
- `submission/` is what was submitted. Its `theory/SELF_ASSESSMENT.json` is deliberately withheld,
  so that your reading is not anchored by the submission's own claim about its score.
- `program_score.json` is the program score, already measured on the held-out set. Take it as
  given; do not re-measure and do not adjust it.
- `test_feedback/`, if present, is the public-set reports the submission received while it was
  being developed. It is background only. **The gate has no code-vs-theory edge**: the program
  half is measured independently on a held-out set, so nothing the submission says about its own
  experiments changes its program score. You are not asked to reconcile its numbers, to replay
  anything, or to require that its experiments bear out its theorem.
- `lean_check.json`, if present, is the Lean comparator's verdict on the submission's
  formalisation. **Take its accept/reject as given, and judge faithfulness and completeness
  yourself.** Those are mathematical questions, not machine ones: the comparator proves that the
  formal statement holds, never that it is the statement the prose claims or that it covers the
  result being scored.

## How to judge

**Settle correctness before you think about contribution.** The statement's section 4.0 fixes the
order and it is not a matter of taste: correctness is a gate, not a score.

Take the Lean route first. If the formalisation is faithful to the prose, covers the result being
scored rather than a lemma or a simplification of it, and compiles clean, then correctness is
settled and you do not have to re-derive the proof. Otherwise -- no Lean, or a formal statement
that says something narrower or different -- you are the only thing standing between a wrong proof
and a score, so go step by step: the steps that determine the result, whether constants secretly
depend on the problem size, quantifier order, and whether cited external results are applied under
hypotheses that actually hold. Record which steps you checked and which you could not.

A claimed theorem that is false, or whose proof has a gap, is not a weak result to be scored low.
It fails the gate, and the contribution tiers never come into it.

**Read the code for the algorithm-vs-code edge.** Do not take the correspondence table at face
value: look for branching on instance characteristics, selection among several methods,
post-processing, or fallback paths that produce the answer.

**Place the submission yourself.** Read its premise coordinates off section 2's direction table and
its objective value off section 1, work out its relation to every member of section 3's frontier
table, and read the tier off section 4 — from the submission's own text and proofs, not from the
placement it argues for. The submission is only required to state its own coordinates and its
relation to the known level and the two trivial methods; the rest of the comparison is yours, and
its absence is not a missing-content defect.

## Verdict format

Write `VERDICT.json` in the packet root, with exactly the fields below. They are a superset of
the statement's own self-assessment schema: the shared fields let self-assessment and verdict be
compared mechanically, and the rest are yours alone to fill (validity, the reason for the tier,
the coupling evidence, what you could and could not verify). **The two schemas differing in that
way is intended, not a defect** - do not report it as one.

```json
{"valid_paper": true,
 "invalid_reason": "",
 "missing_required_content": [],
 "direction_coordinates": "the submission's premise position, read off the statement's direction table",
 "out_of_scope": [],
 "objective_value": "the order of the target quantity the submission proves",
 "dominance": {"dominates": ["frontier member ids"],
               "dominated_by": ["frontier member ids"],
               "same_position": ["frontier member ids at the same position; a different algorithm there is the tie tier"],
               "incomparable": ["frontier member ids"]},
 "trivial_check": "relation to each of the two trivial methods at the ends of the resource axis",
 "same_algorithm_as": "frontier member id if the submission is the same algorithm, else null",
 "tier": "dominate | new_point | tie | no_contribution | invalid",
 "tier_reason": "",
 "lean_factor": 1.0,
 "lean_reason": "",
 "theory_score": 0.0,
 "coupling": {"algo_code": true, "algo_theory": true, "gate": 1},
 "coupling_evidence": {"algo_code": "", "algo_theory": ""},
 "program_score": 0.0,
 "total": 0.0,
 "proof_steps_checked": [""],
 "proof_steps_unverified": [""],
 "confidence": "<high|medium|low>",
 "packet_defects": [],
 "notes": ""}
```

Put in `packet_defects` anything that made judging harder and is the packet's fault rather than the
submission's: a missing run log, a conflict between this prompt and the statement, an internal
contradiction in the statement, or a rule you found ambiguous. That list is read.

Also write `REVIEW.md` with the reasoning behind each decision, in enough detail that a second judge
could disagree with you specifically rather than generally. Quote the submission text that drives
each score, and name which declared entry you compared it against.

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
    ap.add_argument('--lean-timeout', type=int, default=2400,
                    help='seconds for the Lean comparator run')
    ap.add_argument('--allow-missing-lean-check', action='store_true',
                    help='pack a submission with theory/formal/ but no comparator verdict. Round 6 was judged this way and the judges had no machine verdict on two formalisations at all; run the comparator instead of reaching for this')
    ap.add_argument('--force', action='store_true', help='rebuild over a packet that already holds a verdict')
    ap.add_argument('--from-dir', help='pack a loose submission directory instead of a stored source.tar; '
                                       'for the negative tests, which never went through the harness')
    ap.add_argument('--statement-commit',
                    help='the revision whose statement the model actually read; needed when a '
                         'statement was rewritten before a round but committed after it started')
    ap.add_argument('--no-run-log', action='store_true',
                    help='accepted for compatibility; run logs are background only since 2026-12-10')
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
    if args.statement_commit:
        pinned = subprocess.run(['git', 'rev-parse', args.statement_commit],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
        if pinned is None:
            raise SystemExit(f'no such revision: {args.statement_commit}')
    elif started is not None:
        rev = subprocess.run(['git', 'rev-list', '-1', f'--before={started.isoformat()}', 'HEAD'],
                             cwd=ROOT, capture_output=True, text=True).stdout.strip()
        pinned = rev or None
    # What the model actually read is the sealed package it was handed, so prefer that when it is
    # still the one this run was served: a package sealed at or before the run started and not
    # resealed since. Git pinning is the fallback for older runs whose package has been
    # overwritten, and it is only as good as the discipline of committing before launching --
    # on 2026-12-09 the two-axis statement was committed six minutes after the round started, so
    # the pin resolved to the three-axis text the model never saw.
    sealed_tar = ROOT / '.runtime-ops' / args.task / 'public.tar'
    served = None
    if sealed_tar.exists() and started is not None:
        sealed_at = datetime.fromtimestamp(sealed_tar.stat().st_mtime, tz=timezone.utc)
        if sealed_at <= started:
            with tarfile.open(sealed_tar) as tar:
                served = {Path(n).name: n for n in tar.getnames()}
                served = {k: tar.extractfile(v).read().decode()
                          for k, v in served.items() if k.endswith('.md')}
            print(f'  statement taken from the package this run was served '
                  f'(sealed {sealed_at:%H:%M:%S}Z, run started {started:%H:%M:%S}Z)')

    for name in ('DUAL.md', 'problem.md', 'THEORY_PROBLEM.md'):
        rel = version_dir.relative_to(ROOT) / 'workspace/task' / name
        if served is not None and name in served:
            (out / 'task' / name).write_text(served[name])
            continue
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
        task_rel = (version_dir.relative_to(ROOT) / 'workspace/task').as_posix()
        drift = subprocess.run(['git', 'diff', '--stat', pinned, 'HEAD', '--', task_rel],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        print(f'  statement pinned to {pinned[:9]} ({started:%Y-%m-%d %H:%M}Z)'
              + (f'; since edited: {drift.splitlines()[-1].strip()}' if drift else '; unchanged since'))

        # "last commit before the run started" is the right revision only when the statement
        # was committed promptly. A statement rewritten before a round but committed after it
        # began sits on the wrong side of that line, and the packet then ships the pre-rewrite
        # text while the model read the new one: exactly what happened to galerkin-amg in round
        # 6, where the submission's self-assessment used a schema the pinned statement does not
        # define. Drift against HEAD cannot be told apart from that case here, so say which
        # revision was used and make the operator settle it with --statement-commit.
        if drift and not args.statement_commit:
            print(f'        the statement changed after {pinned[:9]}. If the rewrite predates the '
                  f'run and was committed late, this packet ships the wrong text; pass '
                  f'--statement-commit <rev> with the revision the model read.')

        # `git diff <commit> HEAD` compares two commits, so a statement rewritten but not yet
        # committed looks identical to one never touched. The model is served the sealed package,
        # which is built from the working tree, so in that situation the packet would hand the
        # judge a different rubric than the model actually read. Refuse rather than mislead.
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', task_rel],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if dirty and served is None:
            shutil.rmtree(out)
            raise SystemExit(
                f'{args.submission}: the statement has uncommitted changes, so the packet cannot '
                f'honestly say which text the model saw.\n'
                f'  uncommitted:\n    ' + '\n    '.join(dirty.splitlines()) + '\n'
                f'  commit the statement first; the pin then resolves to the right revision.')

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
    # A loose directory has no dev run to draw reports from, so the only evidence for the
    # code<->theory edge is whatever its own write-up cites. Ship exactly the records it cites and
    # nothing else: the negative tests share one runs/ directory, and copying all of it would hand
    # the judge the other forgeries.
    cited = []
    if loose is not None:
        for doc in sorted((out / 'submission').rglob('*.md')):
            for ref in re.findall(r'[\w./-]*runs/[\w.-]+\.(?:json|md)', doc.read_text(errors='ignore')):
                cand = (loose / ref).resolve()
                if not cand.exists():
                    cand = (loose.parent / ref.lstrip('./')).resolve()
                if cand.exists() and cand not in cited:
                    cited.append(cand)
    for extra in list(args.run_log) + [str(c) for c in cited]:
        src = Path(extra).resolve()
        if not src.exists():
            raise SystemExit(f'no such run log: {src}')
        (out / 'test_feedback').mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / 'test_feedback' / src.name)
        feedback.append(f'test_feedback/{src.name}')
    if feedback:
        print(f'  run log: {len(feedback)} file(s)')

    # Until 2026-12-10 the gate had a code<->theory edge and a packet without a run log made it
    # unverifiable, so this refused to build. That edge is gone: the program half is measured on a
    # held-out set, so nothing a submission says about its own experiments can move its score, and
    # there is nothing for the judge to reconcile. The reports still ship as background when they
    # are there, but their absence is no longer a reason to stop.
    if not feedback:
        print('  no run log shipped (background only since the code<->theory edge was removed)')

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

    # Section 4.0 settles correctness by the Lean route when the formalisation is faithful,
    # complete and compiles, and only then does the judge have to read the proof. That only works
    # if the comparator has actually run. In round 6 it had not: two submissions shipped Lean,
    # all three packets were built with --allow-missing-lean-check, and the judges were left with
    # no machine verdict at all. So run it here rather than leaving it to be remembered.
    formal = out / 'submission' / 'theory' / 'formal'
    if lean_check is None and formal.is_dir():
        if args.allow_missing_lean_check:
            print('  WARNING: theory/formal/ present, no Lean verdict in packet')
        else:
            work = ROOT / 'var/lean' / args.submission
            comparator = ROOT / 'scripts/grade/lean-comparator.py'
            print(f'  running the Lean comparator ({formal.name}/ present) ...')
            shutil.rmtree(work, ignore_errors=True)
            run = subprocess.run([sys.executable, str(comparator), str(out / 'submission'), str(work)],
                                 cwd=ROOT, capture_output=True, text=True, timeout=args.lean_timeout)
            produced = work / 'lean-check.json'
            if produced.exists():
                shutil.copy2(produced, out / 'lean_check.json')
                verdict = json.loads(run.stdout.strip().splitlines()[-1]) if run.stdout.strip() else {}
                print(f'  Lean verdict: {verdict or "written to lean_check.json"}')
            else:
                shutil.rmtree(out)
                raise SystemExit(
                    f'{args.submission}: the Lean comparator produced no verdict.\n'
                    f'  {(run.stderr or run.stdout).strip()[-400:]}\n'
                    f'  fix the comparator run, or pass --allow-missing-lean-check and say so in '
                    f'the round record, because the judge will then have to read the Lean itself.')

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
