"""Prepare offline research materials. Upload public zips as release assets, private files via databack.

Never traverse model traffic, general-purpose logs, the IDE, or a home directory. The source supplement
includes working copies of the site and the experimental research panel, without staging anyone's changes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ops.databack import SECRET, TRACKED

RELEASE = ROOT / 'var/dist/paper-release'
PRIVATE = ROOT / 'var/paper/reproducibility'
TYPES = {'.py', '.sh', '.md', '.cpp', '.inc', '.c', '.h', '.hpp', '.lean', '.toml', '.css', '.html',
         '.json', '.txt', '.svg', '.js', '.woff2', '.woff', '.ttf'}
REVIEW = {'audit.md', 'review.json', 'lean-check.json', 'decision.json', 'outcome.json',
          'first.json', 'second.json', 'adjudication.json', 'frontier.json', 'program_score.json'}


def safe_text(path):
    content = path.read_bytes()
    if SECRET.search(content):
        raise ValueError(f'credential-like text in {path.name}; not exporting')
    return content


def tracked_sources():
    """Explicit project components for the public supplement, never job stores or feedback inputs."""
    dual = {k.rsplit('-', 1)[0] for k in json.loads((ROOT / 'scripts/dual/panel.json').read_text())}
    roots = ['arena', 'scripts', 'dashboard', 'docs', 'README.md', 'tasks/README.md', 'results/paper']
    roots += [f'tasks/{slug}' for slug in sorted(dual)]
    files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard',
                                     '-z', '--', *roots], cwd=ROOT)
    for raw in sorted(set(files.decode().split('\0')) - {''}):
        p = ROOT / raw
        shim = re.fullmatch(r'tasks/[^/]+/versions/v[\d.]+/lean/(?:lean|lake|gitconfig)', raw)
        if p.is_symlink() or not p.is_file() or (p.suffix not in TYPES and not shim) or TRACKED.search('/' + raw):
            continue
        if any(w in Path(raw).parts for w in ('private', 'private_pilot', '__pycache__', '.git', 'data')):
            continue
        if raw.startswith('scripts/paper/'):
            continue  # versioned separately from the working code supplement
        if raw == 'docs/PLATFORM_MIGRATION_GUIDE.md' or p.name in ('seeds.json', 'inputs.json'):
            continue
        if raw.startswith('tasks/') and '/analysis/' in raw and p.suffix == '.json':
            if p.name not in {'first.json', 'second.json', 'record.json', 'empty.json', 'third.json',
                              'resolution.json', 'registration.json'} and not p.name.startswith('CALIBRATION-'):
                continue
        yield p
    for p in sorted((ROOT / 'tasks').glob('*/README.md')):
        if p.parent.name not in dual and not p.is_symlink():
            yield p
    for glob in ('DUAL*.md', 'TEN_DUAL*.md', 'COST_SCORE*.md', 'TCS_DUAL*.md', 'HY4_BEHAVIOR*.md', 'README.md'):
        yield from sorted((ROOT / 'results').glob(glob))


def public(site):
    RELEASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RELEASE) as temp:
        tmp = Path(temp)
        with zipfile.ZipFile(tmp / 'FrontierAM-paper.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            # Preserve the relative layout so the standard-library reader runs immediately.
            paths = ['docs/PAPER_ARCHIVE.md', 'results/PROTOCOL_V63.md', 'results/BASELINE_POLICY.md',
                     'results/TASK_HEALTH_20261215.md', 'results/EXPERIMENT_VARIANTS_20261216.md',
                     'results/EXPERIMENT_CHALLENGES_20261216.md', 'results/REFERENCE_CHECKS_20261216.md',
                     'results/EXPERIMENT_CALIBRATION_20261216.md', 'tasks/exponential/references/r3/README.md',
                     'tasks/exponential/references/r4/SELECTION.md', 'tasks/exponential/references/r4/REPORT.md',
                     'tasks/continuum-estimation/references/r4/CALIBRATION.md', 'tasks/continuum-estimation/references/r4/README.md',
                     'tasks/trajectory-covariance/references/r2/CALIBRATION.md',
                     'tasks/trajectory-covariance/references/r3/RESULTS.md', 'tasks/trajectory-covariance/references/r3/SELECTION.md',
                     'tasks/trajectory-covariance/references/r3/OBM_VALIDATION.md',
                     'tasks/ihvp-sequence/references/r5/README.md', 'tasks/ihvp-sequence/references/r5/SELECTION.md',
                     'tasks/fluorescence-deconvolution/references/v3-r5/README.md',
                     'tasks/fluorescence-deconvolution/references/v3-r5/SELECTION.md',
                     'tasks/polarization-demosaicking/references/r4/SCREENING.md',
                     'tasks/polarization-demosaicking/references/r4/SELECTION.md',
                     'tasks/blackbox-cubature/references/v6-r3/REPORT.md',
                     'tasks/blackbox-cubature/references/v6-r3/FROZEN.md',
                     'tasks/blackbox-cubature/references/v6-r3/PUBLIC.json',
                     'tasks/blackbox-cubature/references/v6-r3/SELECTION.md',
                     'results/CUBATURE_FEEDBACK_20261216.md', 'dashboard/scale.json',
                     'scripts/paper/reproduce.py', 'scripts/paper/summary_stats.py', 'scripts/paper/link_archive.py',
                     'scripts/paper/case_table.py',
                     'scripts/paper/EVALUATIONS.md', 'scripts/paper/SUBMISSIONS.md', 'scripts/paper/TRACES.md',
                     'results/paper/coverage.json']
            paths += [f'results/paper/{name}.csv' for name in
                      ('experiment', 'dual', 'behaviour', 'conditions', 'snapshots', 'exponential', 'tts', 'averages',
                       'models', 'tasks', 'paired_settings')]
            for label in paths:
                archive.writestr(label, safe_text(ROOT / label))
            print('standalone paper tables, data dictionary and offline readers', len(paths), flush=True)
        with zipfile.ZipFile(tmp / 'FrontierAM-code-supplement.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for p in tracked_sources():
                record = zipfile.ZipInfo.from_file(p, arcname=str(p.relative_to(ROOT)))
                archive.writestr(record, safe_text(p), compress_type=zipfile.ZIP_DEFLATED)
            print('public code and references', len(archive.filelist), flush=True)
        with zipfile.ZipFile(tmp / 'FrontierAM-dashboard.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(site.rglob('*')):
                if not p.is_file() or p.is_symlink() or p.name in ('monitor.html', 'status.json'):
                    continue
                if p.suffix not in TYPES:
                    continue
                data = safe_text(p)
                if p.suffix == '.html':
                    data = re.sub(rb'<a href="(?:\.\./)?monitor\.html">[^<]*</a>', b'', data)
                archive.writestr(str(p.relative_to(site)), data)
            print('static site pages and assets', len(archive.filelist), flush=True)
        for p in tmp.glob('*.zip'):
            p.replace(RELEASE / p.name)


def machine():
    """Host specifications and image identities; no environment, container config or credentials."""
    fields = {'Architecture', 'CPU(s)', 'Model name', 'Thread(s) per core', 'Core(s) per socket',
              'Socket(s)', 'L3 cache', 'Virtualization type', 'NUMA node(s)'}
    data = json.loads(subprocess.check_output(['lscpu', '--json'], env={'LC_ALL': 'C'}))
    cpu = {r['field'].strip().rstrip(':'): r['data'] for r in data['lscpu']
           if r['field'].strip().rstrip(':') in fields}
    locks = [*ROOT.glob('.runtime-conic-v*/runtime-lock.json'), *ROOT.glob('.runtime-exp*/lock.json'),
             ROOT / '.runtime-recal/runtime-lock.json']
    runtimes = {}
    for path in locks:
        if path.is_file():
            lock = json.loads(path.read_bytes())
            runtimes[path.parent.name] = {k: lock[k] for k in
                                          ('schema_version', 'port_version', 'codex_version', 'image', 'images')
                                          if k in lock}
    return dict(cpu=cpu, kernel=platform.release(), architecture=platform.machine(), runtimes=runtimes,
                tooling_python=platform.python_version())


def selection_history(archive):
    """Historical human-method searches, replay summaries and source questions. No run logs."""
    from scripts.paper.evaluations import clean, symbol

    root = ROOT / 'var/raw'
    # The conic pilot has its own store outside var/stores; its all-model index
    # is only written after the last job. Preserve completed individual shards too.
    variants = root / 'experiment-variants'
    for stage in ('conic-v4/calibration/store', 'conic-v4/replay/store', 'conic-v4-final/scored/measurements'):
        store = variants / stage
        for path in sorted((store / 'jobs/done').glob('job-*.json')):
            job = json.loads(path.read_bytes())
            summary = store / 'results' / path.stem / 'grade/verifier/summary.json'
            if summary.is_file():
                data = dict(job=path.stem, suite=symbol(job.get('suite')), verdict=clean(json.loads(summary.read_bytes())))
                archive.writestr(f'conic-addons/{stage}/{path.name}', json.dumps(data) + '\n')
    for glob in ('polarization-v[456]/bounds-*.json', 'polarization-v[456]/in-*.json', 'polarization-lab/*.json',
                 'cubature-v4/pilot/*/summary.json', 'continuum-v2/*.json', 'conic-regrade/*.json',
                 'exp-panel-r3/superseded-r2/*.json', 'experiment-variants/*/sample-smoke-dev.json',
                 'experiment-variants/conic-v4/*/task/tests/private/data/manifest.json',
                 'fluorescence-v2/private-*/*/summary.json', 'fluorescence-v2/private-*/*/records.json',
                 'fluorescence-v2-r4/work/*.py', 'cubature-v4-r2/work/*.py', 'experiment-variants/*.py'):
        for p in sorted(root.glob(glob)):
            if p.is_file() and not p.is_symlink():
                archive.writestr(str(p.relative_to(ROOT)), safe_text(p))
    for study in ('fluorescence-v2-r4', 'cubature-v4-r2'):
        for p in sorted((root / study / 'work').glob('*.jsonl')):
            if p.is_symlink():
                continue
            records = []
            for line in safe_text(p).splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                for key in ('stderr', 'stdout', 'log', 'command'):
                    entry.pop(key, None)
                records.append(json.dumps(entry, ensure_ascii=False))
            archive.writestr(str(p.relative_to(ROOT)), '\n'.join(records) + '\n')
    bank = ROOT / 'var/banks/opt_bench_new/opt_bench_new'
    for p in sorted(bank.rglob('*')):
        if (not p.is_symlink() and p.is_file() and not any(s.startswith('.') for s in p.relative_to(bank).parts)
                and p.suffix in ('.md', '.pdf', '.tex', '.tsv', '.json', '.sha256')):
            archive.writestr(str(p.relative_to(ROOT)), safe_text(p))


def private():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    packages = sorted((ROOT / '.runtime-ops').glob('*/public.tar'))
    packages += sorted(ROOT.glob('.runtime-conic-v*/conic-public.tar'))
    packages += sorted(ROOT.glob('.runtime-exp*/public.tar'))
    for src in packages:
        if src.is_symlink():
            continue
        name = str(src.relative_to(ROOT)).replace('/', '--').lstrip('.')
        dest = PRIVATE / 'workspaces' / (name + '.gz')
        if dest.is_file() and dest.stat().st_mtime >= src.stat().st_mtime:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open('rb') as f, gzip.open(dest, 'wb', compresslevel=1) as out:
            shutil.copyfileobj(f, out, 2**20)
    print('versioned solver workspaces', len(packages), flush=True)
    selections = []
    for folder in (ROOT / 'var/dual-ten', *(ROOT / 'var').glob('judge*')):
        for p in folder.rglob('*'):
            if (p.name in REVIEW or p.match('VERDICT*.json')) and p.is_file() and not p.is_symlink():
                selections.append(p)
    for name in ('results/runs', 'var/review', 'var/dual-ten/hardening'):
        selections.extend(p for p in (ROOT / name).rglob('*') if p.suffix in ('.py', '.cpp', '.json', '.md', '.csv'))
    for path in ('var/stores/store-v63/ihvp-v4/r3-tuning/rev3/selection.json',
                 'var/stores/store-v63/ihvp-v4/r4-tuning/selection.json'):
        selections.append(ROOT / path)
    for pattern in ('tasks/*/analysis/**/*.json', 'tasks/*/meta.json', 'tasks/*/solutions/v6.3/**/score*.json'):
        selections.extend(ROOT.glob(pattern))
    for p in (ROOT / '.runtime-ops').glob('*/lock.json'):
        selections.append(p)
    package = PRIVATE / 'decisions-and-calibrations.zip'
    with zipfile.ZipFile(package.with_suffix('.tmp'), 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('machine.json', json.dumps(machine(), indent=2) + '\n')
        selection_history(archive)
        for p in sorted(set(selections)):
            if not p.is_file() or p.is_symlink() or p.stat().st_size > 16*2**20 or 'submission' in p.parts:
                continue
            content = safe_text(p)
            archive.writestr(str(p.relative_to(ROOT)), content)
        print('reviews and measurements', len(archive.filelist), flush=True)
    package.with_suffix('.tmp').replace(package)
    for filename in ('FrontierOpt_Q08_Q20_20261126.zip', 'ULB-profile-63_profile_and_report(1).zip'):
        src = ROOT / 'var/raw' / filename
        if src.exists():
            shutil.copyfile(src, PRIVATE / filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('public', 'private'))
    parser.add_argument('--site', type=Path, default=Path('/srv/frontieram-dashboard'))
    args = parser.parse_args()
    if args.kind == 'public':
        public(args.site)
    else:
        private()
