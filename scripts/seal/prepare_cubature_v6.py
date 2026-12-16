"""Build the v6 query-only workspace from the three frozen pools and the local v4 image.

    PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal .venv-ops/bin/python \
        scripts/seal/prepare_cubature_v6.py --rebuild-samples [--force]

Uses a single grade lease, or the existing pinned dev lease when called via with_lease.py.
Only sample cases are evaluated. Without --rebuild-samples the checked-in public listing is reused.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.cli import context, placement_for  # noqa: E402
from arena.operator_drivers.blackbox_cubature import case_id, clipped_error, grade, load_oracle, paired_result  # noqa: E402
from arena.operator_drivers.blackbox_cubature_v6 import FILES, VERSION  # noqa: E402
from arena.runtime import sha  # noqa: E402
from arena.tasks import Placement  # noqa: E402
from scripts.seal.experiment_variants import verify  # noqa: E402

SEALED = ROOT / '.runtime-ops/blackbox-cubature-v6'
WORKSPACE = VERSION / 'workspace'
LISTING = WORKSPACE / 'samples/samples.json'
PUBLIC_FILES = ('problem.md', 'samples/samples.json', 'tools/local_eval.py', 'tools/oracle_client.py',
                'examples/mc_submission/README.md', 'examples/mc_submission/mc.py', 'examples/mc_submission/run.sh')
SPLITS = {'samples': 'samples', 'public': 'feedback', 'private': 'scored'}


def measure(samples, task, image, placement):
    """Run the unchanged reference entry points in the task image, through the actual interactive grader."""
    sys.path.insert(0, str(WORKSPACE / 'tools'))
    from local_eval import sample_seed

    oracle = load_oracle(FILES['oracle'])
    cases = [dict(c, seed=sample_seed(c['case_id'])) for c in samples]
    rows = {}
    for role in ('weak', 'strong'):
        source = ROOT / task['references'][role].removeprefix('repo:')
        with tempfile.TemporaryDirectory() as scratch:
            result = grade(source, cases, oracle, docker_host=placement.docker_host, image=image['id'],
                           cpuset=placement.cpuset, cgroup_parent=placement.cgroup_parent,
                           scratch=Path(scratch), case_limit=task['case_limit_s'])
        if result['status'] != 'ok':
            raise RuntimeError(f"{role}: {result['reason']}")
        rows[role] = result['rows']
        print(f"{role}: {result['cases']} samples, max {result['max_wall_s']:.2f}s, {result['failures']} failures",
              flush=True)
    paired = paired_result(rows['weak'], rows['weak'], rows['strong'], guard=set())
    print(f"Samples only: G0={paired['raw_error']:.8f}; G<0: max(0,50*(G-G0)/-G0), otherwise 50+25*G; "
          "MC 0/100, reference G=0: 50/100", flush=True)
    errors = {role: {r['id']: clipped_error(r) for r in part} for role, part in rows.items()}
    return {
        'note': 'Sample functions are available only through tools/oracle_client.py. reference_value is the exact '
                'integral; e_reference and e_mc are the clipped log10 relative errors of the strong reference and '
                'plain Monte Carlo using the same init messages as tools/local_eval.py.',
        'instances': [{'id': c['case_id'], 'dimension': c['dimension'],
                       'reference_value': oracle(c, [0.] * c['dimension'])[1],
                       'e_reference': errors['strong'][case_id(c)], 'e_mc': errors['weak'][case_id(c)]} for c in cases],
    }


def public_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for name in PUBLIC_FILES:
            path = WORKSPACE / name
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mode = 0o755 if path.name in ('run.sh', 'local_eval.py') else 0o644
            with path.open('rb') as stream:
                tar.addfile(info, stream)
    return buffer.getvalue()


def prepare(placement, rebuild_samples):
    frozen = verify('blackbox-cubature', pools=tuple(SPLITS.values()))
    counts = {k: frozen['pools'][split]['count'] for k, split in SPLITS.items()}
    if counts != {'samples': 32, 'public': 128, 'private': 256}:
        raise ValueError('incorrect v6 pools')
    task = json.loads((VERSION / 'task.json').read_text())
    image = json.loads((SEALED.parent / 'blackbox-cubature-v4/lock.json').read_text())['image']
    if task['images']['task']['tag'] != image['tag']:
        raise ValueError('v6 must use the v4 task image')
    samples = json.loads(FILES['samples'].read_text())['cases']
    if rebuild_samples:
        listing = measure(samples, task, image, placement)
        LISTING.parent.mkdir(parents=True, exist_ok=True)
        LISTING.write_text(json.dumps(listing, indent=1, allow_nan=False) + '\n')
    listing = json.loads(LISTING.read_text())
    if ([(i['id'], i['dimension']) for i in listing['instances']] != [(c['case_id'], c['dimension']) for c in samples]
            or any(set(i) != {'id', 'dimension', 'reference_value', 'e_reference', 'e_mc'} for i in listing['instances'])):
        raise ValueError('wrong public listing; use --rebuild-samples')
    SEALED.mkdir(parents=True, exist_ok=True)
    (SEALED / 'public.tar').write_bytes(public_tar())
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': image, 'public_tar_sha256': sha(SEALED / 'public.tar'),
            'data': {k: str(p.relative_to(ROOT)) for k, p in FILES.items()},
            'data_sha256': {k: sha(p) for k, p in FILES.items()}, 'cases': counts, 'roots': {}, 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'cases': counts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--rebuild-samples', action='store_true')
    args = parser.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')
    layout, broker, _ = context()
    if 'LEASE_CPUSET' in os.environ:
        dev = Placement(os.environ['LEASE_CPUSET'], os.environ['LEASE_CGROUP'], layout['docker_hosts']['dev'], 'dev')
        prepare(dev, args.rebuild_samples)
    else:
        with broker.acquire('grade', 2 * 2**30, 'cubature v6 samples') as lease:
            prepare(placement_for(lease, layout), args.rebuild_samples)


if __name__ == '__main__':
    main()
