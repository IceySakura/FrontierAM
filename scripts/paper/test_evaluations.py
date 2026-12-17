"""Offline fixtures only. Test scratch space stays under var/paper/evaluations/."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.paper import evaluations as ev


class EvaluationEvidence(unittest.TestCase):
    def setUp(self):
        ev.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=ev.OUT)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.store = self.root / 'var/stores/store-v63'
        self.out = self.root / 'export'

    @staticmethod
    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    def rows(self):
        ev.export(self.root, self.out)
        ev.verify(self.out)
        rows = []
        for path in self.out.glob('*.jsonl.gz'):
            self.assertLess(path.stat().st_size, 80 << 20)
            with gzip.open(path, 'rt') as stream:
                rows.extend(map(json.loads, stream))
        return rows

    def test_projection(self):
        raw = {
            'id': 'case-1', 'accuracy': 1, 'reason': 'wall limit exceeded /home/EXCLUDED',
            'error': 'Traceback EXCLUDED', 'api_key': 'EXCLUDED', 'notes': 'EXCLUDED',
            'groups': {'group-2': {'cases': 1, 'headers': {'id': 'EXCLUDED'}, 'owner': 'EXCLUDED'},
                       'password': {'score': 123}, '/root/EXCLUDED': 4},
            'cases': [{'loss': 0.2, 'debug': {'loss': 7}, 'status': '/home/EXCLUDED',
                       'diagnostics': {'id': 'EXCLUDED'}, 'case_id': 'x', 'response': 'EXCLUDED'}],
            'weak': {'raw_error': 1.1, 'score': float('nan')},
            'strong': {'raw_error': 0.2, 'unrecognized': 2},
        }
        kept = ev.clean(raw)
        self.assertEqual(kept['accuracy'], 1)
        self.assertEqual(kept['groups']['group-2'], {'cases': 1})
        self.assertEqual(kept['cases'][0]['loss'], 0.2)
        self.assertEqual(kept['weak']['raw_error'], 1.1)
        text = json.dumps(kept, allow_nan=False)
        for forbidden in ('EXCLUDED', 'password', 'diagnostics', 'unrecognized', 'debug'):
            self.assertNotIn(forbidden, text)

    def test_case_label_is_not_a_path(self):
        self.assertEqual(ev.clean({'id': 'random_max/24/tight/1'}), {'id': 'random_max/24/tight/1'})
        for name in ('/data/workspace/a', 'someone/other/file.txt/more', '../x', 'root/24/tight/1'):
            self.assertNotIn('id', ev.clean({'id': name}))

    def test_matrix_names_survive_the_exponential_delta(self):
        mother = 'standard_TEST_email-graph'
        names = [f'{mother}_p{p}_k{k}' for p in (4, 7, 10) for k in (1, 16)]
        projected = ev.clean(dict(mother=mother, case_results={name: {'valid': True} for name in names}))
        self.assertEqual(projected['mother'], mother)
        self.assertEqual(set(projected['case_results']), set(names))
        self.assertIsNone(ev.category('email-contact'))
        self.assertIsNone(ev.category('standard_TEST_email-contact@domain'))
        job = 'job-20261213T010004Z-123abc'
        self.write(self.store / f'jobs/done/{job}.json', {'task': 'exponential-v3'})
        args = (self.store, {}, {job: {'task': 'exponential-v3'}}, 1e11, ev.Counter())
        self.assertEqual(list(ev.job_items(*args)), [])
        self.assertEqual([rec[1] for rec in ev.job_items(*args, refresh_exponential=True)], [job])

    def test_mixed_artifact(self):
        raw = {'id': 'example', 'stderr': 'omitted', 'log_tail': ['omitted', {'status': 'omitted'}],
               'headers': {'nested': ['omitted', None, 1]},
               'records': [{'diagnostics': {'q': '"}{][', 'a': 'omitted'}, 'energy_loss': 1e-6}]}
        parsed = ev.project_json(json.dumps(raw).encode())
        self.assertNotIn('omitted', json.dumps(parsed))
        self.assertEqual(ev.clean(parsed), {'id': 'example', 'records': [{'energy_loss': 1e-6}]})

    def test_verdict(self):
        self.assertEqual(ev.verdict({'status': 'invalid_submission', 'score': 0}), 'invalid_submission')
        self.assertEqual(ev.verdict({'status': 'ok', 'score': 0}), 'measured')
        self.assertEqual(ev.verdict({'status': 'unmeasured', 'score': None}), 'unmeasured')
        self.assertEqual(ev.verdict({'status': 'submission_failure'}), 'invalid_submission')
        self.assertEqual(ev.verdict({'status': 'infrastructure_failure'}), 'unmeasured')

    def test_suite_trajectory_and_feedback(self):
        stamp = '20261213T010001Z-c0ffee'
        task = 'trajectory-covariance-v2'
        sub = f'{task}-{stamp}'
        job = f'job-{stamp}'
        run = f'dev-{sub}'
        suite = f'suite-{sub}'
        self.write(self.store / f'submissions/{sub}/meta.json',
                   dict(task=task, id=sub, origin='agent', dev_run=run, status='frozen', model='gpt-6.2-sol'))
        self.write(self.store / f'jobs/done/{job}.json',
                   dict(id=job, task=task, submission=sub, suite=suite, kind='shard', status='shard', case_ids=['a']))
        self.write(self.store / f'suites/{suite}.json',
                   dict(id=suite, task=task, submission=sub, reference=False, shards=[dict(job=job, cases=1)]))
        grade = self.store / f'results/{job}/grade'
        summary = dict(status='ok', cases=1, cell_sums={'cell/3': [0.4, 1]}, raw_error=0.4)
        self.write(grade / 'metrics.json', {'parts': {'candidate': summary}})
        self.write(grade / 'candidate/summary.json', summary)
        self.write(grade / 'candidate/verifier/receipt.json',
                   {'cases': [dict(id='a', model='cell', parent='p1', length=3, loss=0.4, status='ok', wall_s=2.1)]})
        self.write(self.store / f'dev-runs/{run}/evaluations/test-03/report/report.json',
                   dict(status='ok', task=task, score=61, total={'cases': 1, 'passed': 1}))
        self.write(self.store.parent / f'store-public-v63/submissions/{sub}/meta.json',
                   dict(id=sub, task=task, origin='v6.3 test', label=f'{run} test 3'))
        self.write(self.root / 'tasks/trajectory-covariance/solutions/v6.3/gpt-6.2-sol-iterative-1/score.json',
                   {'candidate_suite': suite, 'score': 59, 'candidate': summary})
        rows = self.rows()
        job_row, = (r for r in rows if r['type'] == 'job')
        self.assertEqual(job_row['dev_run'], run)
        self.assertEqual(job_row['suite'], suite)
        self.assertEqual(job_row['parts']['candidate']['cases'][0]['loss'], 0.4)
        self.assertEqual(job_row['parts']['candidate']['cases'][0]['parent'], 'p1')
        feedback, = (r for r in rows if r['type'] == 'feedback')
        self.assertEqual((feedback['split'], feedback['dev_run'], feedback['test']), ('public', run, 3))
        pub, = (r for r in rows if r['type'] == 'submission' and r['split'] == 'public')
        self.assertEqual((pub['dev_run'], pub['test']), (run, 3))
        score, = (r for r in rows if r['type'] == 'solution_score')
        self.assertEqual((score['suite'], score['submission']), (suite, sub))

    def test_ihvp_and_exclusions(self):
        folder = self.store / 'ihvp-v4/cg-private'
        self.write(folder / 'summary.json', {'status': 'ok', 'raw_error': 2.0,
                                            'records': [{'case': 's1', 'family': 'a', 'energy_loss': 2.0, 'status': 'ok'}]})
        self.write(folder / 'run/s1__candidate__r0.json',
                   dict(case='s1', hvp_calls=45, memory_limit_mib=256,
                        records=[dict(step=0, energy_loss=2.0, diagnostics={'score': 98765}, hvp_vectors=45)]))
        self.write(folder / 'sources/x/summary.json', {'raw_error': 98765})
        (folder / 'run/s2__candidate__r0.json').symlink_to(folder / 'sources/x/summary.json')
        (folder.parent / 'alias-public').symlink_to(folder, target_is_directory=True)
        rows = self.rows()
        direct, = (r for r in rows if r['type'] == 'direct')
        self.assertEqual(direct['split'], 'private')
        self.assertIn('"hvp_calls": 45', json.dumps(direct))
        self.assertNotIn('98765', json.dumps(rows))

    def test_partial_curve_is_not_a_score(self):
        sub = 'ihvp-sequence-v4-20261214T110101Z-9a9a9a'
        folder = self.store.parent / 'store-curves/ihvp-v4' / f'{sub}-private'
        self.write(folder / 'summary.json', dict(status='infrastructure_failure', records=[
            dict(case='one', energy_loss=0.01, status='ok')]))
        curve = self.root / 'var/raw/scale-curves'
        key = f'dev-{sub}/test-04'
        self.write(curve / 'registry.json', {key: sub})
        self.write(curve / 'queued.json', {sub: {'direct': f'ihvp-v4/{sub}-private'}})
        self.write(curve / 'scores.json', {key: dict(submission=sub, status='ok', score=47.1)})
        ev.export(self.root, self.out)
        ev.checks(self.root, self.out, ev.MAX_BYTES)
        manifest = ev.verify(self.out)
        self.assertEqual(manifest['stats']['direct_infra_conflicts'], 1)
        self.assertEqual(manifest['stats']['excluded_score_records'], 2)
        for piece in manifest['volumes']:
            with gzip.open(self.out / piece['file']) as fh:
                for row in map(json.loads, fh):
                    self.assertEqual(row['measurement'], 'unmeasured')
                    self.assertEqual(row['recorded_score'], 47.1)
                    self.assertIsNone(row.get('score'))

    def test_retry_is_linked_to_the_new_direct_measurement(self):
        sub = 'ihvp-sequence-v4-20261214T110101Z-9a9a9a'
        original, retry = f'ihvp-v4/{sub}-private', f'ihvp-v4/{sub}-retry-20261216-private'
        store = self.store.parent / 'store-curves'
        self.write(store / original / 'summary.json', {'status': 'infrastructure_failure'})
        self.write(store / retry / 'summary.json', {'status': 'ok', 'raw_error': .2})
        key = f'dev-{sub}/test-04'
        curves = self.root / 'var/raw/scale-curves'
        self.write(curves / 'registry.json', {key: sub})
        self.write(curves / 'queued.json', {sub: dict(direct=retry, superseded_direct=original)})
        self.write(curves / 'scores.json', {key: dict(submission=sub, status='ok', score=49.)})
        rows = self.rows()
        curve, = (r for r in rows if r['type'] == 'curve_score')
        self.assertEqual((curve['direct_id'], curve['superseded_direct']), (retry, original))
        direct = {r['direct_id']: r for r in rows if r['type'] == 'direct'}
        self.assertEqual(direct[retry]['score'], curve['score'])
        self.assertEqual(direct[original]['measurement'], 'unmeasured')
        self.assertNotIn('score', direct[original])

    def test_panel_versions_keep_feedback_separate(self):
        base = self.root / 'tasks/exponential/references'
        for version in ('r2', 'r3'):
            self.write(base / version / 'private-measurement.json', {'members': {'m': 'private-' + version}})
        self.write(base / 'r3/public-members.json', {'members': {'m': 'feedback'}})
        self.store.mkdir(parents=True)
        panels = {(r['method'], r['split']): r['evidence']['members']['m']
                  for r in self.rows() if r['type'] == 'calibration'}
        self.assertEqual(panels, {('panel-r2', 'private'): 'private-r2', ('panel-r3', 'private'): 'private-r3',
                                 ('panel-r3', 'public'): 'feedback'})
        self.write(base / 'r3/public-members.r3.json', {'members': {'m': 'feedback'}})
        self.write(base / 'r3/public-members.json', {'members': {'m': 'new-feedback'}, 'active': 'r4'})
        self.write(base / 'r4/public-members.json', {'members': {'m': 'new-feedback'}})
        self.write(base / 'r4/private-measurement.json', {'members': {'m': 'private-r4'}})
        self.out = self.root / 'revised'
        revised = {(r['method'], r['split']): r['evidence']['members']['m']
                   for r in self.rows() if r['type'] == 'calibration'}
        self.assertEqual(revised, {**panels, ('panel-r4', 'private'): 'private-r4',
                                   ('panel-r4', 'public'): 'new-feedback'})

    def test_failed_and_repeated_shard(self):
        stamp = '20261213T010002Z-c0ffee'
        task, job, sub = 'conic', f'job-{stamp}', f'conic-{stamp}'
        self.write(self.store / f'submissions/{sub}/meta.json', dict(id=sub, task=task, kind='suite', origin='reference'))
        self.write(self.store / f'jobs/done/{job}.json', dict(id=job, submission=sub, task=task, kind='shard', status='shard'))
        grade = self.store / f'results/{job}/grade'
        case = dict(case_id='test', success=False, status='timeout', repeats_observed=3,
                    time_limit_seconds=1.0, elapsed_seconds=[1., 0., 0.], repeat_outcomes={'rejected': 1, 'skipped': 2})
        self.write(grade / 'metrics.json', dict(success_rate=0, summary={'cases': [case]}))
        self.write(grade / 'verifier/cases/test/repeat-1/record.json',
                   dict(case_id='test', reason='time_limit', repeat=1,
                        process={'kernel_peak_rss_bytes': 1024, 'command': ['omitted']}))
        other = 'job-20261213T010003Z-c0ffee'
        self.write(self.store / f'jobs/failed/{other}.json', dict(id=other, task=task, kind='shard',
                                                                 status='unmeasured', reason='grading_job_failed'))
        rows = self.rows()
        done, = (r for r in rows if r['type'] == 'job' and r['state'] == 'done')
        self.assertEqual((done['failed'], done['repeat_rows']), (1, 3))
        failed, = (r for r in rows if r['type'] == 'job' and r['state'] == 'failed')
        self.assertEqual(failed['measurement'], 'unmeasured')
        self.assertIsNone(failed.get('score'))
        repeats, = (r for r in rows if r['type'] == 'conic_repeats')
        self.assertEqual(repeats['runs'][0]['process'], {'kernel_peak_rss_bytes': 1024})
        self.assertEqual(repeats['runs'][0]['reason_code'], 'time_limit')

    def test_exponential_and_incremental(self):
        job = 'job-20261213T010004Z-123abc'
        task = 'exponential-v3'
        self.write(self.store / f'jobs/done/{job}.json', dict(id=job, task=task, kind='baseline'))
        grade = self.store / f'results/{job}/grade'
        data = {'aggregates': {'x': {'time_seconds': 4.1, 'repeat_count': 3, 'valid': True}}}
        self.write(grade / 'metrics.json', {'parts': {'member': data}})
        self.write(grade / 'panel/member/evaluation.json',
                   dict(data, runs=[dict(id='x', time_seconds=t, stderr='omitted', repeat=i, errors=[
                       dict(error_inf=1e-4, scaled_error=0.5, passed=True, note='omitted')])
                       for i, t in enumerate((2, 4.1, 5), 1)]))
        self.write(grade / 'shard-manifest.json', {'cases': [{'id': 'x', 'scenario': 'fast', 'file': 'omitted'}]})
        self.write(self.store / 'baselines/exponential-v3/example/baseline.json', dict(job=job, task=task, qualified=True))
        (self.store / 'baselines/exponential-v3/ACTIVE').write_text('example\n')
        rows = self.rows()
        self.assertNotIn('omitted', json.dumps(rows))
        row, = (r for r in rows if r['type'] == 'job')
        self.assertEqual((row['passed'], row['repeat_rows']), (1, 3))
        self.assertEqual(row['parts']['member']['cases'][0]['time_seconds'], 4.1)
        self.assertTrue(next(r for r in rows if r['type'] == 'baseline')['active'])
        detail = ev.checks(self.root, self.out, ev.MAX_BYTES)
        self.assertEqual(detail['stats']['exponential_checks'], 3)
        with gzip.open(self.out / 'checks' / detail['volumes'][0]['file']) as stream:
            extra = json.loads(next(stream))
        self.assertEqual(extra['parts']['member'][0]['errors'][0]['inferred_threshold'], 2e-4)
        self.assertNotIn('omitted', json.dumps(extra))
        delta = self.out / 'delta'
        ev.export(self.root, delta, since='2100-01-01T00:00:00+00:00')
        self.assertNotIn('job', ev.verify(delta)['counts'])
        with self.assertRaises(ValueError):
            ev.export(self.root, self.out)

    def test_volume_integrity(self):
        archive = ev.Archive(self.out, ev.MAX_BYTES, None)
        with patch.object(ev, 'MAX_VOLUME', 150):
            for n in range(3):
                archive.write(dict(type='job', state='done', store='store', task='test', split='private', n=n))
            archive.finish(['store'])
        volumes = ev.verify(self.out)['volumes']
        self.assertEqual(len(volumes), 3)
        (self.out / volumes[0]['file']).write_bytes(b'incomplete')
        with self.assertRaises(ValueError):
            ev.verify(self.out)
        with self.assertRaises(RuntimeError):
            archive.reserve(ev.MAX_BYTES + 1)


if __name__ == '__main__':
    unittest.main()
