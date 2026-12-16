"""Build the independent conic extension, measure its references and publish two v3-compatible seals.

Run from the repo root with PYTHONDONTWRITEBYTECODE=1 nexus/.venv/bin/python scripts/seal/prepare_conic_v4.py.
Individual steps (in order): calibrate, public, references, scored. Reruns reuse frozen measurements.
Data preparation runs under a pinned dev lease; reference jobs use one brokered grade slot, never a
candidate panel. The two temporary measurement packages live only for the duration of their jobs.
"""
import argparse
import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.conic_addon import BASE, WEAK, budgets, read, write
from scripts.seal.prepare_conic_v3 import SAMPLES, UNSOLVED_LIMIT, once, rechain, rewrite, sha

PUBLIC = ROOT / '.runtime-conic-v3-public'
VERSION = ROOT / 'tasks/conic/versions/v4'
GENERATION = VERSION / 'data/private/generation'
RAW = ROOT / 'var/raw/experiment-variants/conic-v4-final'
TASK = Path('tasks/conic/original')
DATA = Path('tests/private/data')
POOLS = {'samples': 6, 'feedback': 24, 'scored': 120}
CORE = {'count': 650, 'weak': 165, 'strong': 513}


def dev(*args):
    python = '.venv-ops/bin/python'
    env = dict(os.environ, PYTHONPATH='.', FRONTIERAM_RUNTIME=str(ROOT / '.runtime-recal'),
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(['nice', '-n', '19', python, 'scripts/ops/with_lease.py', '--kind', 'dev', '--pin',
                    '--memory-gib', '2', '--label', 'conic v4 data', '--', python, __file__, *args],
                   env=env, cwd=ROOT, check=True)


def generate():
    import numpy as np
    sys.path.insert(0, str(GENERATION))
    import generate_final

    RAW.mkdir(parents=True, exist_ok=True)
    seed = RAW / '.seed'
    if not seed.exists():
        with seed.open('x') as stream:
            stream.write(secrets.token_hex(16))
    streams = np.random.SeedSequence(int(seed.read_text(), 16)).spawn(len(POOLS))
    for split, stream in zip(POOLS, streams):
        target = RAW / split
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                dest = Path(tmp) / split
                rows, labels = generate_final.generate(dest, split, stream)
                write(dest / 'inputs.json', {'instances': rows})
                write(dest / 'labels.json', labels)
                dest.rename(target)
            print(f'{split}: {len(rows)} round-trip witnesses accepted', flush=True)
    if not (RAW / 'lock.json').exists():
        write(RAW / 'lock.json', input_lock())


def input_lock():
    files = [GENERATION / 'generate_final.py', GENERATION / 'FINAL_PLAN.md',
             BASE / 'runtime-lock.json', PUBLIC / 'runtime-lock.json']
    files += [RAW / split / name for split in POOLS for name in ('inputs.json', 'labels.json')]
    return {str(path.relative_to(ROOT)): sha(path) for path in files}


def inputs():
    if read(RAW / 'lock.json') != input_lock():
        raise ValueError('generation inputs no longer match the frozen pool')
    pools = {split: read(RAW / split / 'inputs.json')['instances'] for split in POOLS}
    ids, digests = set(), set()
    for split, rows in pools.items():
        if len(rows) != POOLS[split]:
            raise ValueError(f'{split}: incorrect count')
        for row in rows:
            digest = sha(RAW / split / row['path'])
            if digest != row['sha256'] or row['id'] in ids or digest in digests:
                raise ValueError(f'{split}: changed or duplicate input')
            ids.add(row['id'])
            digests.add(digest)
    return pools


def frozen_pools():
    pools = inputs()
    result = read(RAW / 'calibration.json')
    limits = budgets(result['cases'])
    if result['lock_sha256'] != sha(RAW / 'lock.json') or set(limits) != {r['id'] for p in pools.values() for r in p}:
        raise ValueError('calibration does not cover this batch')
    for split, rows in pools.items():
        for row in rows:
            row['time_limit_seconds'] = limits[row['id']]
        path = RAW / split / 'manifest.json'
        if not path.exists():
            write(path, {'instances': rows})
        if read(path)['instances'] != rows:
            raise ValueError(f'{split}: frozen limits differ')
    return pools


def install_data(task, profile, pairs, anchor):
    """Install only selected inputs. All copied metadata is replaced, never written through a hard link."""
    directory = task / DATA
    (directory / 'inputs').mkdir()
    package = task / 'tests/private/package-lock.json'
    lock = read(package)
    lock['hidden_input_count'] = len(pairs)
    lock['files'] = {k: v for k, v in lock['files'].items() if not k.startswith('private/data/inputs/')}
    locked = profile['locked_files'] = {k: v for k, v in profile['locked_files'].items()
                                        if not k.startswith('tests/private/data/inputs/')}
    for row, root in pairs:
        path = directory / row['path']
        os.link(root / row['path'], path)
        key = str(path.relative_to(task / 'tests'))
        lock['files'][key] = {'sha256': row['sha256'], 'size_bytes': path.stat().st_size}
        locked['tests/' + key] = row['sha256']
    write(package, lock)
    manifest = directory / 'manifest.json'
    data = read(manifest)
    data.update(instances=[r for r, _ in pairs], maintainer_only=True, source_manifest_sha256=sha(manifest),
                time_budget_policy={'reference_repetitions': 3, 'minimum_seconds': 1., 'maximum_seconds': 300.,
                                    'successful_reference_multiplier': 1.2,
                                    'unsuccessful_reference_seconds': UNSOLVED_LIMIT})
    data.pop('purpose', None)
    write(manifest, data)
    write(task / 'tests/private/score-anchor.json', anchor)
    rechain(task, profile)
    profile.pop('manifest_override', None)
    if not set(profile['case_ids']) <= {r['id'] for r, _ in pairs}:
        profile.pop('selection_seed', None)
        profile.update(case_ids=[r['id'] for r, _ in pairs[:20]],
                       selection_method='first 20 for Nexus compatibility; suites use explicit case_ids')
    profile['v63'].update(instances=len(pairs), changed_limits=sum(r['time_limit_seconds'] == UNSOLVED_LIMIT
                                                                 for r, _ in pairs))


def profile_for(base):
    runtime = read(base / 'runtime-lock.json')
    if runtime['profile_sha256'] != sha(base / 'conic-profile.json'):
        raise ValueError('parent profile drift')
    return runtime, read(base / 'conic-profile.json')


def finish_runtime(dest, target, runtime, profile):
    profile.update(task_root=str(target / TASK))
    write(dest / 'conic-profile.json', profile)
    runtime.update(profile_path=str(target / 'conic-profile.json'), profile_sha256=sha(dest / 'conic-profile.json'))
    write(dest / 'runtime-lock.json', runtime)
    (dest / 'READY').touch(exist_ok=False)


def pilot_anchor():
    # Nexus always validates a p_B, even in case-list mode where it never calculates a score.
    parent = read(BASE / TASK / 'tests/private/score-anchor.json')
    return {k: parent[k] for k in ('schema_version', 'scoring_version', 'runtime_version', 'p_B')} | {
        'runtime_recalibrated': False, 'calibration_status': 'pilot_only_no_score',
        'note': 'Parent p_B is an unused verifier field, not an anchor for this subset.'}


def stage(mode, dest):
    if mode == 'calibrate':
        generate()
        pools = inputs()
    else:
        pools = {'scored': frozen_pools()['scored']}
    runtime, profile = profile_for(BASE)
    old, task = BASE / TASK, dest / TASK

    def ignore(folder, names):
        return ['inputs'] if Path(folder) == old / DATA else ['__pycache__']

    shutil.copytree(old, task, ignore=ignore, copy_function=os.link, symlinks=True)
    if mode == 'calibrate':
        # Use the unshortcutted loop in v3-public, with the v3 *formal* config (3) and 3-repeat scorer.
        # This measures all 450 executions, even on instances where Clarabel fails the first repeat.
        driver = task / 'tests/grade.py'
        driver.unlink()
        os.link(PUBLIC / TASK / 'tests/grade.py', driver)
        profile['locked_files']['tests/grade.py'] = sha(driver)
        profile.pop('skip_failed_repeats', None)
    pairs = [(row, RAW / split) for split, rows in pools.items() for row in rows]
    install_data(task, profile, pairs, pilot_anchor())
    (dest / 'nexus').symlink_to(BASE / 'nexus', target_is_directory=True)
    finish_runtime(dest, dest, runtime, profile)


def measure(mode):
    # Run in a fresh interpreter so arena.runtime sees this temporary package on its first import.
    RAW.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RAW) as tmp:
        dev('stage', mode, tmp)
        os.environ['FRONTIERAM_RUNTIME'] = tmp
        from arena.cli import context, run_workers
        from arena.store import Store
        from arena.tasks import TASKS, tar_directory

        _, _, runtime = context()
        task = TASKS['conic']
        expected = {r['id']: r['time_limit_seconds'] for r in task.suite(runtime)}
        store = Store(RAW / 'scored/measurements')
        sources = {'strong': Path(runtime['conic_reference_root'])}
        if mode == 'references':
            sources['weak'] = WEAK
        for label, source in sources.items():
            dest = RAW / 'calibration.json' if mode == 'calibrate' else RAW / 'scored' / f'{label}.json'
            if dest.exists():
                continue
            sub, folder = store.new_submission('conic', {'origin': 'conic-v4', 'label': label})
            archive = tar_directory(source, folder / 'source.tar')
            digest = sha(archive)
            store.update_submission(sub, status='frozen', source_sha256=digest)
            job = store.enqueue(sub, kind='shard', isolation='shared',
                                extra={'case_ids': list(expected), 'suite': f'v4-{mode}-{label}', 'cap_s': 3600})
            run_workers(SimpleNamespace(store=store.root, workers=1, drain=True), job_ids=[job])
            path = store.result_dir(job) / 'grade/metrics.json'
            metrics = read(path) if path.exists() else {}
            rows = metrics.get('cases', [])
            if (not (store.root / 'jobs/done' / f'{job}.json').exists()
                    or (metrics.get('raw') or {}).get('exit_status') != 'finished'
                    or metrics.get('total_runs') != 3 * len(expected) or len(rows) != len(expected)
                    or {r['case_id']: r['time_limit_seconds'] for r in rows} != expected
                    or any(type(r['success']) is not bool for r in rows)):
                raise RuntimeError(f'unmeasured: inspect {job}')
            success = sum(r['success'] for r in rows)
            write(dest, {'job': job, 'source_sha256': digest, 'lock_sha256': sha(RAW / 'lock.json'),
                         'successes': success, 'cases': rows})
            print(f'{mode}/{label}: {success} of {len(rows)} passed', flush=True)


def formal_anchor(scored):
    expected = {r['id']: r['time_limit_seconds'] for r in scored}
    extension = {'count': len(scored)}
    evidence = {'calibration': sha(RAW / 'calibration.json')}
    for label in ('weak', 'strong'):
        path = RAW / 'scored' / f'{label}.json'
        record = read(path)
        rows = record['cases']
        if (record['lock_sha256'] != sha(RAW / 'lock.json') or len(rows) != len(expected)
                or {r['case_id']: r['time_limit_seconds'] for r in rows} != expected
                or any(type(r['success']) is not bool for r in rows)):
            raise ValueError(f'{label} did not measure the frozen scored extension')
        extension[label] = sum(r['success'] for r in rows)
        evidence[label] = sha(path)
    n, weak, strong = (CORE[key] + extension[key] for key in ('count', 'weak', 'strong'))
    return {'schema_version': 2, 'scoring_version': 'success-v2', 'runtime_version': 'standard-v1',
            'total_cases': n, 'successful_cases': strong, 'weak_successful_cases': weak,
            'p_B': strong / n, 'p_W': weak / n, 'p_0': weak / n, 'zero_score_success_rate': weak / n,
            'core': CORE, 'extension': extension, 'evidence_sha256': evidence,
            'calibration_status': 'v3_local_core_plus_v4_measured_extension', 'runtime_recalibrated': False,
            'note': 'Use explicit case IDs and the external two-anchor mapping. No Nexus candidate-mode scoring.'}


def workspace(samples):
    with tarfile.open(BASE / 'conic-public.tar') as archive:
        members = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    manifest = json.loads(members['samples/manifest.json'])
    if {r['id'] for r in manifest['instances']} != set(SAMPLES):
        raise ValueError('unexpected v3 samples')
    for row in samples:
        manifest['instances'].append(dict(row, status='converted'))
        members['samples/' + row['path']] = (RAW / 'samples' / row['path']).read_bytes()
    manifest['data_version'] = 'conic-v4'
    members['samples/manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    resources = json.loads(members['resources.yaml'].replace(b'public-dev/', b'samples/'))
    development, = (r for r in resources['resources'] if r['id'] == 'development-inputs')
    development.update(count=len(manifest['instances']),
                       size_bytes=sum(len(members['samples/' + r['path']]) for r in manifest['instances']),
                       manifest_sha256=hashlib.sha256(members['samples/manifest.json']).hexdigest())
    members['resources.yaml'] = (json.dumps(resources, indent=2) + '\n').encode()
    edits = {
        'INSTRUCTION.md': [
            ('650 个留出实例', '770 个留出实例'), ('N=650', 'N=770'),
            ('5 个样例实例供开发', '11 个样例实例供开发'), ('列出 5 个样例输入', '列出 11 个样例输入'),
            ('各类别另报指标，不先按类别打分再平均。', '各类别另报指标，不先按类别打分再平均。\n\n'
             '在允许请求反馈的开发设置下，另用与样例和正式评测均不重合的 165 个实例，每例运行一次。'
             '反馈使用该集合单独测量的强弱参照，按相同映射计分，不计入正式成绩。'),
            ('## 0–10 分映射', '## 0–100 分映射'),
            (r'5\dfrac{p-p_W}', r'50\dfrac{p-p_W}'), (r'5+5\dfrac{p-p_B}', r'50+50\dfrac{p-p_B}'),
            ('参考成功率对应 5 分，弱参照的成功率及以下对应 0 分，100% 成功率对应 10 分'
             '（2026-11-26 起；此前 0 分点为参考成功率的 90%）。',
             '参考成功率对应 50 分，弱参照的成功率及以下对应 0 分，100% 成功率对应 100 分。'),
            (r'\(S/10\)', r'\(S/100\)'),
        ],
        'samples/README.md': [('5 个样例实例', '11 个样例实例'), ('650 个实例', '770 个实例'),
                              ('5 个问题的 NPZ 输入（每个锥类型 1 个）', '11 个问题的 NPZ 输入')],
        'samples/examples/README.md': [('`public-dev`', '`samples`')],
    }
    for name, replacements in edits.items():
        text = members[name].decode()
        for old, new in replacements:
            text = once(text, old, new, name)
        members[name] = text.encode()
    host = members['PILOT.md'].decode().split('## Host migration profile')[1]
    members['PILOT.md'] = (
        '# Conic v4 — offline workspace\n\n'
        'Read INSTRUCTION.md, resources.yaml and samples/README.md. The attempt budget and feedback availability '
        'are set by the host protocol. Work offline using the supplied resources and your own knowledge; no online '
        'literature search or package download is required. Put your submission in /workspace/submission.\n\n'
        'The 11 samples are for development only. Where feedback is enabled it uses a separate set of 165 cases, '
        'one run per case and anchors measured on that set. The final score uses 770 held-out cases; '
        'each case requires three successful runs with consistent status.\n\n'
        '## Host migration profile' + host).encode()
    return members


def install_workspace(dest, profile, members):
    task = dest / TASK
    rewrite(task / 'instruction.md', members['INSTRUCTION.md'])
    rewrite(task / 'environment/resources.yaml', members['resources.yaml'].replace(b'samples/', b'public-dev/'))
    locked = profile['locked_files'] = {k: v for k, v in profile['locked_files'].items()
                                        if not k.startswith('environment/public-dev/')}
    locked['instruction.md'] = sha(task / 'instruction.md')
    locked['environment/resources.yaml'] = sha(task / 'environment/resources.yaml')
    # The new workspace contains only the 11 samples and v3's existing I/O examples and tools.
    with tarfile.open(dest / 'conic-public.tar', 'x', format=tarfile.PAX_FORMAT) as archive:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.uid, info.gid = len(data), 1000, 1000
            archive.addfile(info, io.BytesIO(data))
            if name.startswith('samples/'):
                path = task / 'environment/public-dev' / name.removeprefix('samples/')
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as stream:
                    stream.write(data)
                locked[str(path.relative_to(task))] = sha(path)
    profile['public_tar_sha256'] = sha(dest / 'conic-public.tar')


def export_samples(members):
    """Keep the version's statement and public examples byte-identical to the distributed files."""
    files = {VERSION / 'statement.md': members['INSTRUCTION.md']}
    files.update({VERSION / 'data' / name: data for name, data in members.items() if name.startswith('samples/')})
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f'workspace and version disagree: {path}')


def publish(split):
    public = split == 'feedback'
    parent = PUBLIC if public else BASE
    target = ROOT / ('.runtime-conic-v4-public' if public else '.runtime-conic-v4')
    runtime, profile = profile_for(parent)
    pools = frozen_pools()
    members = workspace(pools['samples'])
    samples = json.loads(members['samples/manifest.json'])['instances']
    core = read(parent / TASK / DATA / 'manifest.json')['instances']
    if public:
        if len(core) != 145:
            raise ValueError('unexpected feedback parent')
        core = [r for r in core if r['id'] not in SAMPLES]
    pairs = [(r, parent / TASK / DATA) for r in core] + [(r, RAW / split) for r in pools[split]]
    if len(pairs) != (165 if public else 770):
        raise ValueError('unexpected suite size')
    rows = [r for r, _ in pairs] + samples
    if any(len({r[key] for r in rows}) != len(rows) for key in ('id', 'sha256')):
        raise ValueError('duplicate cases or sample overlap')
    anchor = pilot_anchor() if public else formal_anchor(pools[split])
    export_samples(members)
    if target.exists():
        if read(target / TASK / DATA / 'manifest.json')['instances'] != [r for r, _ in pairs]:
            raise ValueError(f'{target} differs; refusing to overwrite')
        print(f'{target.name} already sealed')
        return

    def ignore(folder, names):
        return {parent: ['READY', 'conic-public.tar'], parent / TASK / DATA: ['inputs'],
                parent / TASK / 'environment': ['public-dev']}.get(Path(folder), ['__pycache__'])

    with tempfile.TemporaryDirectory(dir=RAW) as tmp:
        dest = Path(tmp) / target.name
        shutil.copytree(parent, dest, symlinks=True, copy_function=os.link, ignore=ignore)
        install_workspace(dest, profile, members)
        install_data(dest / TASK, profile, pairs, anchor)
        profile.update(public_tar=str(target / 'conic-public.tar'), revision_note='conic-v4, v3 verifier')
        profile['v63'].update(samples=[r['id'] for r in samples], derived_from=parent.name)
        if public:
            profile['public_feedback'].update(instances=len(pairs), manifest_sha256=sha(dest / TASK / DATA / 'manifest.json'),
                                               public_manifest_sha256=sha(dest / TASK / 'environment/public-dev/manifest.json'))
            profile['v63']['public_unsolved_kept'] = [r['id'] for r, _ in pairs
                                                       if r['time_limit_seconds'] == UNSOLVED_LIMIT]
        else:
            write(RAW / 'scored/anchors.json', read(dest / TASK / 'tests/private/score-anchor.json'))
        for key in ('source_root', 'conic_reference_root'):
            runtime[key] = runtime[key].replace(str(parent), str(target))
        portable = dest / 'tasks/exponential/docker_eval/PORTABLE.json'
        write(portable, {**read(portable), 'profile': str(target / 'runtime-lock.json')})
        finish_runtime(dest, target, runtime, profile)
        dest.rename(target)
    print(f'{target.name}: {len(pairs)} instances, {len(samples)} samples', flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    steps = ['calibrate', 'public', 'references', 'scored']
    parser.add_argument('step', nargs='?', default='all', choices=['all', 'stage', 'publish', *steps])
    parser.add_argument('args', nargs='*')
    args = parser.parse_args()
    if args.step == 'all':
        for step in steps:
            subprocess.run([sys.executable, __file__, step], cwd=ROOT, check=True)
    elif args.step == 'stage':
        stage(args.args[0], Path(args.args[1]))
    elif args.step == 'publish':
        publish(args.args[0])
    elif args.step in ('public', 'scored'):
        dev('publish', 'feedback' if args.step == 'public' else 'scored')
    else:
        measure(args.step)


if __name__ == '__main__':
    main()
