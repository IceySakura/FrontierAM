"""Prepare offline research materials. Upload public zips as release assets, private files via databack.

Never traverse model traffic, general-purpose logs, the IDE, or a home directory. The source supplement
includes working copies of the site and the experimental research panel, without staging anyone's changes.
"""
from __future__ import annotations

import argparse
import gzip
import json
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
TYPES = {'.py', '.sh', '.md', '.cpp', '.inc', '.c', '.h', '.lean', '.toml', '.css', '.html',
         '.json', '.txt', '.svg', '.js', '.woff2', '.woff', '.ttf'}
REVIEW = {'audit.md', 'review.json', 'lean-check.json', 'decision.json', 'outcome.json',
          'first.json', 'second.json', 'adjudication.json', 'frontier.json'}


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
        if p.is_symlink() or not p.is_file() or p.suffix not in TYPES or TRACKED.search('/' + raw):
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
    for glob in ('DUAL*.md', 'TEN_DUAL*.md', 'COST_SCORE*.md', 'TCS_DUAL*.md'):
        yield from sorted((ROOT / 'results').glob(glob))


def public(site):
    RELEASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RELEASE) as temp:
        tmp = Path(temp)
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
            if p.name in REVIEW and p.is_file() and not p.is_symlink():
                selections.append(p)
    for name in ('results/runs', 'var/review', 'var/dual-ten/hardening'):
        selections.extend(p for p in (ROOT / name).rglob('*') if p.suffix in ('.py', '.cpp', '.json', '.md'))
    for path in ('var/stores/store-v63/ihvp-v4/r3-tuning/rev3/selection.json',
                 'var/stores/store-v63/ihvp-v4/r4-tuning/selection.json'):
        selections.append(ROOT / path)
    for p in (ROOT / 'tasks').glob('*/analysis/**/*.json'):
        selections.append(p)
    for p in ROOT.glob('tasks/*/solutions/v6.3/**/score*.json'):
        selections.append(p)
    for p in (ROOT / '.runtime-ops').glob('*/lock.json'):
        selections.append(p)
    with zipfile.ZipFile(PRIVATE / 'decisions-and-calibrations.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(selections)):
            if not p.is_file() or p.is_symlink() or p.stat().st_size > 16*2**20 or 'submission' in p.parts:
                continue
            content = safe_text(p)
            archive.writestr(str(p.relative_to(ROOT)), content)
        print('reviews and measurements', len(archive.filelist), flush=True)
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
