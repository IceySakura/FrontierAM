#!/usr/bin/env python3
"""Check that every asset a task version needs actually resolves, before a round burns hours.

A version that inherits its instances owns only a statement, and seven separate places in the
pipeline assumed a version owns everything: the sealing scripts, the task class's cases(), the
three graders, the sample services, the Lean wrapper mounts, the local evaluator and the judge
packet. Six of those were found by starting a run and watching it die four minutes later, each
time with the reason truncated out of the stored error.

This walks the same path without spending the hours. It does not grade anything; it answers
"would a round get as far as the agent" and "would the reviewer have what the statement asks
them to use".

    python3 scripts/ops/preflight_version.py galerkin-amg-v4 hss-approximation-v6
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS_PYTHON = ROOT / '.venv-ops/bin/python'
DRIVERS = {'galerkin-amg': ('galerkin_amg', 'FRONTIERAM_AMG_VERSION', 'FRONTIERAM_AMG_DATA'),
           'hss-approximation': ('hss_approximation', 'FRONTIERAM_HSS_VERSION', 'FRONTIERAM_HSS_DATA'),
           'sfm-query-complexity': ('sfm_query_complexity', 'FRONTIERAM_SFM_VERSION', 'FRONTIERAM_SFM_DATA')}


def check(name: str, ok: bool, detail: str = '') -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f'  — {detail}' if detail else ''))
    return ok


def preflight(task: str) -> bool:
    family, version = task.rsplit('-', 1)
    vdir = ROOT / 'tasks' / family / 'versions' / version
    print(f'\n{task}')
    good = True

    good &= check('version directory', vdir.is_dir(), str(vdir))
    if not vdir.is_dir():
        return False

    spec = json.loads((vdir / 'task.json').read_text())
    for key, rel in spec.get('data', {}).items():
        good &= check(f'data.{key}', (ROOT / 'tasks' / family / rel).exists(), rel)

    for part in ('workspace/task', 'workspace/tools', 'workspace/examples', 'lean'):
        good &= check(part, (vdir / part).is_dir())

    # The site builder owns statement.md: it rewrites the current version's copy on every publish.
    # Reuse its generator rather than restating the separator here, which is how this check came to
    # disagree with it by one blank line and fail every version in the repository.
    sys.path.insert(0, str(ROOT / 'scripts/site'))
    from build_task_pages import statement as build_statement  # noqa: E402
    meta = json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
    good &= check('meta.current_version', meta.get('current_version') == version,
                  f"meta says {meta.get('current_version')}")
    if meta.get('current_version') == version:
        good &= check('statement.md regenerates',
                      build_statement(meta['statement']) == (vdir / 'statement.md').read_text())

    # A rule lives in several files at once. Editing by file instead of by rule is how four
    # changes on 12-09 and 12-10 each landed in some of them and not the rest.
    import subprocess as _sp
    voc = _sp.run([sys.executable, str(Path(__file__).with_name('check_vocabulary.py'))],
                  capture_output=True, text=True)
    good &= check('every rule-bearing file states the current rules', voc.returncode == 0,
                  (voc.stdout.strip().splitlines() or [''])[-1] if voc.returncode else '')

    good &= check('no TODO in task.json', 'TODO' not in json.dumps(spec, ensure_ascii=False))

    # A round is served the sealed package at launch, so editing a statement mid-round silently
    # splits the round across two rubrics. That happened six times on 2026-12-09 before the rule
    # below was written down. Collect findings while a round is in flight; edit after it lands.
    import subprocess
    running = subprocess.run(['pgrep', '-af', f'develop --task {task}'],
                             capture_output=True, text=True).stdout.strip()
    if running:
        print(f'  NOTE  a development run for {task} is in flight; '
              f'do not edit the statement until it lands, or the round is split across rubrics')

    sealed = ROOT / '.runtime-ops' / task
    good &= check('sealed package', (sealed / 'lock.json').exists() and (sealed / 'public.tar').exists())

    # The model is served the sealed package, not the working tree. Editing a statement and
    # regenerating statement.md changes neither, so a whole round can run on the previous text
    # while every other check here passes. Round 3 did exactly that.
    if (sealed / 'public.tar').exists():
        import tarfile
        stale = []
        with tarfile.open(sealed / 'public.tar') as tar:
            members = {Path(n).name: n for n in tar.getnames()}
            for name in ('DUAL.md', 'problem.md', 'THEORY_PROBLEM.md'):
                src = vdir / 'workspace/task' / name
                if not src.exists():
                    continue
                if name not in members:
                    stale.append(f'{name} missing')
                    continue
                packed = tar.extractfile(members[name]).read().decode()
                if packed != src.read_text():
                    stale.append(name)
        good &= check('sealed package matches the statement sources',
                      not stale, ', '.join(stale) + ' differ' if stale else '')
        if stale:
            print(f'        the model is served the package, so a round would run on the old text')

    sys.path.insert(0, str(ROOT))
    from arena.tasks import TASKS  # noqa: E402
    from arena.native import HARNESS_IMAGES, SCORING_DISCLOSURE  # noqa: E402

    good &= check('registered in arena.tasks', task in TASKS)
    good &= check('harness image', task in HARNESS_IMAGES)
    good &= check('scoring disclosure', bool(SCORING_DISCLOSURE.get(task)))

    # Registering a task takes six edits, not four. The two in public_v63 have no import-time effect, so a
    # task missing them loads fine, passes every other check, and then dies in the baseline run: the rows
    # dispatch falls through to the default adapter, which calls task.root() and raises KeyError('operator').
    from arena.public_v63 import PUBLIC, _rows  # noqa: PLC0415
    source = (ROOT / 'arena/public_v63.py').read_text()
    good &= check('public v6.3 task entry', task in PUBLIC)
    good &= check('public_v63 rows adapter', f"'{family}': _" in source,
                  'in the _rows dispatch (missing: the baseline silently uses the default adapter)')
    is_public_list = source.split('def public_scope(', 1)[-1].split('def public_cases(', 1)[0]
    good &= check('public_v63 is_public family list', f"'{family}'" in is_public_list,
                  'in is_public (missing: public and private runs read the same)')

    mod, env_version, env_data = DRIVERS.get(family, (None, None, None))
    if mod:
        obj = TASKS.get(task)
        mod = Path(getattr(obj, 'driver_name', mod)).stem
        for split in ('samples', 'public', 'private'):
            os.environ[env_data] = split
            try:
                n = len(obj.cases()) if split != 'samples' else -1
                good &= check(f'cases() {split}', split == 'samples' or n > 0, '' if split == 'samples' else f'{n} cases')
            except Exception as exc:
                good &= check(f'cases() {split}', False, f'{type(exc).__name__}: {exc}')
        os.environ[env_version] = version
        done = subprocess.run([str(OPS_PYTHON), '-c', f'import sys; sys.path.insert(0, {str(ROOT)!r});'
                               f' import arena.operator_drivers.{mod}'],
                              capture_output=True, text=True, env={**os.environ, env_version: version})
        good &= check(f'driver {mod} imports', done.returncode == 0, done.stderr.strip().splitlines()[-1:][0]
                      if done.returncode else '')

    # A baseline that ran and failed leaves the same directory as one that succeeded, so existence
    # proves nothing: memory-convex-opt-v4 passed this check while `develop` refused to start,
    # saying it had no baseline. Require a qualified one.
    baseline = ROOT / 'var/stores/store-public-v63/baselines' / task
    qualified, why = False, 'no baseline directory'
    if baseline.is_dir():
        runs = sorted(baseline.glob('*'), key=lambda q: q.name, reverse=True)
        why = f'{len(runs)} run(s), none qualified' if runs else 'directory is empty'
        for run in runs:
            for meta in list(run.glob('*.json')) + list(run.glob('**/*.json'))[:8]:
                try:
                    doc = json.loads(meta.read_text())
                except Exception:
                    continue
                if isinstance(doc, dict) and doc.get('qualified') is True:
                    qualified, why = True, f'{run.name}'
                    break
            if qualified:
                break
    good &= check('public v6.3 baseline qualified', qualified, why)

    dossier = ROOT / 'tasks' / family / 'frontier'
    good &= check('frontier dossier for the judge', dossier.is_dir() and any(dossier.glob('*.md')))
    return bool(good)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tasks', nargs='+')
    args = ap.parse_args()
    return 0 if all([preflight(t) for t in args.tasks]) else 1


if __name__ == '__main__':
    raise SystemExit(main())
