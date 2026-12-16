"""fluorescence-deconvolution v2 (tasks/fluorescence-deconvolution/versions/v2/): random biologically inspired volumes,
random PSFs and continuous noise levels (data/private/generation/generate.py).

Graded exactly as v1 (arena/operator_drivers/fluorescence.py with the author's runtime from the v1 package: one
container per case, the docker shim, the warmed image), on v2's data: the 96 scored cases (data/private/dataset, the
formal format) or, with FRONTIERAM_FLUOR_V2_DATA=feedback, the 96 held-out feedback cases (data/public, the public
format). The lock's roots point at the v1 package. Raw error: the mean over the cases of the nMSE capped at 1 (the
error of an all-zero output), recomputed from the driver's per-case records.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

from pathlib import Path

from ..operator_tasks import GRADER_PYTHON, ROOT, FluorescenceDeconvolution

VERSION = ROOT / 'tasks/fluorescence-deconvolution/versions/v2'
DATA = {'scored': VERSION / 'data/private/dataset', 'feedback': VERSION / 'data/public'}


def tree_sha(path: Path) -> str:
    """SHA-256 over the sorted relative paths and contents of every file below path."""
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(str(file.relative_to(path)).encode() + b'\0' + hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


class FluorescenceDeconvolutionV2(FluorescenceDeconvolution):
    case_paths = DATA

    def data_set(self) -> str:
        return 'feedback' if os.environ.get('FRONTIERAM_FLUOR_V2_DATA') == 'feedback' else 'scored'

    def run_grader(self, source, out, placement):
        out.parent.mkdir(parents=True, exist_ok=True)
        which = self.data_set()
        if tree_sha(self.case_paths[which]) != self.lock()['data_sha256'][which]:
            return {'status': 'infrastructure_failure', 'raw_error': None,
                    'reason': f'{self.name}: {self.case_paths[which]} differs from the sealed cases'}
        self.warm_image(placement, out.parent / f'{out.name}-warmup.json')
        command = [str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/fluorescence.py'), str(self.root() / 'runtime'),
                   str(self.case_paths['scored']), str(source), str(out)]
        if which == 'feedback':
            command += ['--public', str(self.case_paths['feedback'])]
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        rows = json.loads((out / 'records.json').read_text()) if (out / 'records.json').exists() else []
        failed = [r for r in rows if r.get('status') != 'ok']
        status = summary.get('status', 'infrastructure_failure')
        raw = (sum(min(float(r['nmse']), 1.0) for r in rows) / len(rows)
               if status == 'ok' and rows and not failed else None)
        reason = summary.get('reason') or (f'{len(failed)} cases failed; first {failed[0]["case_id"]}: {failed[0].get("reason")}'
                                           if failed else (summary.get('build') or {}).get('reason'))
        return {'status': status, 'raw_error': raw, 'reason': reason, 'package_score': None,
                'cases': summary.get('case_count'), 'failures': summary.get('failure_cases'), 'scope': summary.get('scope'),
                'mean_nmse_uncapped': summary.get('mean_nmse'), 'data': which,
                'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None),
                'stratum_means': summary.get('stratum_means')}
