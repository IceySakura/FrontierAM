"""Store large, original evaluator packages as numbered parts on the *private* data repository.

Examples: python3 scripts/ops/package_release.py upload ihvp-v5
          python3 scripts/ops/package_release.py restore trajectory --out /path/to/raw
Only completed parts are retained on GitHub. No LFS or extra full local copy is needed.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = 'IceySakura/FrontierAM_databack'
PACKAGES = {
    'trajectory': 'mcmc-long-run-covariance-maintainer-v1.tar.gz',
    'ihvp-v5': 'ihvp-v5-data/EVALUATOR_ONLY_ihvp_balanced_15public_30private_statement_20261117.zip',
}
PART = 192 * 2**20


def gh(*args):
    return subprocess.check_output(['gh', *args], text=True).strip()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def assets(tag):
    release = json.loads(gh('api', f'repos/{PROJECT}/releases/tags/{tag}'))
    return {a['name']: a for a in release['assets']}


def upload_part(tag, target, checksum):
    # A disconnected transfer may still finish on GitHub. Never replace it or
    # retry permission/usage errors. A stalled upload should not block later parts.
    for attempt in range(3):
        try:
            subprocess.run(['gh', 'release', 'upload', tag, str(target), '-R', PROJECT],
                           check=True, timeout=180)
            return
        except subprocess.TimeoutExpired:
            remote = assets(tag).get(target.name)
            if remote:
                if remote.get('digest') == 'sha256:' + checksum:
                    return
                raise SystemExit(f'Unexpected remote asset: {target.name}')
            if attempt == 2:
                raise
            print(f'{target.name}: transfer timed out, resuming this part', flush=True)


def upload(tag, package, work):
    repo = json.loads(gh('api', f'repos/{PROJECT}'))
    if not repo['private'] or not repo['permissions']['push']:
        raise SystemExit('A writable private data repository is required')
    src = ROOT / 'var/raw' / PACKAGES[package]
    size = src.stat().st_size
    available = gh('release', 'list', '-R', PROJECT, '--limit', '100', '--json', 'tagName', '--jq', '.[].tagName')
    if tag not in available.splitlines():
        gh('release', 'create', tag, '-R', PROJECT, '--target', 'main', '--latest=false',
           '--title', f'Private evaluator package: {package}', '--notes',
           f'Private benchmark material. Do not distribute to solvers. Restore with '
           f'`python3 scripts/ops/package_release.py restore {package} --out var/raw` '
           'from FrontierAM. The upload is complete when manifest.json is present.')
    remote = assets(tag)
    manifest = dict(relative_path=PACKAGES[package], bytes=size, parts=[])
    with src.open('rb') as original:
        for i, start in enumerate(range(0, size, PART)):
            name = f'{package}.part-{i:04d}'
            target = work / name
            length = min(PART, size - start)
            if name in remote and remote[name]['size'] == length and remote[name].get('digest'):
                checksum = remote[name]['digest'].removeprefix('sha256:')
                original.seek(start + length)
            else:
                with target.open('wb') as out:
                    remaining = length
                    while remaining:
                        block = original.read(min(remaining, 2**20))
                        if not block:
                            raise EOFError(name)
                        out.write(block)
                        remaining -= len(block)
                checksum = digest(target)
                if name in remote:
                    raise SystemExit(f'{name} already exists without a matching size or digest; not overwriting')
                upload_part(tag, target, checksum)
                target.unlink()
                print(f'{name}: uploaded {start + length:,}/{size:,} bytes', flush=True)
            manifest['parts'].append(dict(name=name, bytes=length, sha256=checksum))
    remote = assets(tag)
    for item in manifest['parts']:
        asset = remote[item['name']]
        if asset['size'] != item['bytes'] or asset['digest'] != 'sha256:' + item['sha256']:
            raise SystemExit(f"Incomplete upload: {item['name']}")
    if 'manifest.json' not in remote:
        index = work / 'manifest.json'
        index.write_text(json.dumps(manifest, indent=2) + '\n')
        gh('release', 'upload', tag, str(index), '-R', PROJECT)
    print(gh('release', 'view', tag, '-R', PROJECT, '--json', 'url', '--jq', '.url'))


def restore(tag, package, work, out):
    def download(name):
        gh('release', 'download', tag, '-R', PROJECT, '--pattern', name, '--dir', str(work))
        return work / name

    manifest = json.loads(download('manifest.json').read_text())
    target = out / PACKAGES[package]
    if target.exists() or manifest['relative_path'] != PACKAGES[package]:
        raise SystemExit(f'Not replacing {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / target.name
        with staging.open('wb') as stream:
            for i, item in enumerate(manifest['parts']):
                name = f'{package}.part-{i:04d}'
                part = download(name)
                if item['name'] != name or part.stat().st_size != item['bytes'] or digest(part) != item['sha256']:
                    raise ValueError(f'Incomplete part {name}')
                with part.open('rb') as f:
                    shutil.copyfileobj(f, stream)
                part.unlink()
        if staging.stat().st_size != manifest['bytes']:
            raise ValueError('Incomplete package')
        staging.rename(target)
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('upload', 'restore'))
    parser.add_argument('package', choices=PACKAGES)
    parser.add_argument('--out', type=Path, default=ROOT / 'var/raw')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = 'archive-20261216-' + args.package
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        if args.command == 'upload':
            upload(tag, args.package, Path(tmp))
        else:
            restore(tag, args.package, Path(tmp), args.out)
