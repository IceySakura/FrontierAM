"""Synthetic-only regression tests for projection, chronology and bundle integrity."""
from collections import Counter
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.paper import traces as tr


class Records:
    """In-memory JSONL; no raw test conversation or credentials on disk."""
    def __init__(self, *rows):
        self.raw = b''.join(r if isinstance(r, bytes) else tr.encode(r) for r in rows)

    def open(self, mode, **kwargs):
        return io.BytesIO(self.raw)


def message(role, *blocks):
    return dict(type=role, message=dict(role=role, content=list(blocks)))


def item(kind, uid, phase='completed', **kwargs):
    return dict(type='item.'+phase, item=dict(type=kind, id=uid, **kwargs))


class Projection(unittest.TestCase):
    def cli(self, *events):
        self.stats = Counter()
        rows = list(tr.Cli(self.stats).parse(Records(*events)))
        self.assertFalse(b'OMITTED' in tr.encode(rows))
        for row in rows:
            for k in ('args', 'output', 'text'):
                tr.verify_text(row.get(k))
        return rows

    def test_codex(self):
        rows = self.cli(
            item('reasoning', 'ignored', text='OMITTED'),
            item('agent_message', 'ignored', text='OMITTED', channel='analysis'),
            item('agent_message', 'intro', text='Running checks.'),
            item('command_execution', 'OMITTED', 'started', command='pytest -q', status='in_progress'),
            item('command_execution', 'OMITTED', command='pytest -q', status='failed', exit_code=1,
                 aggregated_output='1 failed\n', nested={'reasoning': 'OMITTED'}),
            item('file_change', 'f', changes=[dict(path='/workspace/submission/x.py', kind='add')]),
            item('command_execution', 'a', 'started', command='make'),
            dict(type='turn.failed', error={'message': 'OMITTED'}))
        answer, call, result, edit, _, unfinished, turn = rows
        self.assertEqual(answer['text'], 'Running checks.')
        self.assertEqual(call['call'], result['call'])
        self.assertEqual(call['action'], 'local_test')
        self.assertTrue(result['failed'])
        self.assertEqual(result['output'], '1 failed\n')
        self.assertEqual(edit['change_content'], 'paths_only')
        self.assertEqual(unfinished['timing'], 'missing')
        self.assertEqual(turn['status'], 'failed')
        self.assertEqual(self.stats['open_tools'], 1)

    def test_old_workspace_exec(self):
        payload = dict(exit_code=0, output='worked', timed_out=False, output_truncated=True,
                       development_deadline_monotonic=99999, extra='OMITTED')
        call, result = self.cli(item('mcp_tool_call', 'x', server='workspace', tool='exec',
                                     arguments=json.dumps(dict(command='ls', timeout_seconds=30)),
                                     result=dict(content=[dict(type='text', text=json.dumps(payload))])))
        self.assertEqual(call['args'], {'command': 'ls', 'timeout_seconds': 30})
        self.assertTrue(result['output_truncated'])
        self.assertEqual(result['output'], 'worked')
        self.assertNotIn('development_deadline_monotonic', result)

    def test_claude(self):
        begin = message('assistant', dict(type='thinking', thinking='OMITTED', signature='OMITTED'),
                        dict(type='text', text='Updated implementation.'),
                        dict(type='tool_use', name='Edit', id='OMITTED',
                             input=dict(file_path='/workspace/submission/a.py', old_string='x', new_string='y',
                                        replace_all=False, signature='OMITTED')))
        begin['timestamp'] = '2026-12-10T12:00:00Z'
        end = message('user', dict(type='text', text='OMITTED'),
                      dict(type='tool_result', tool_use_id='OMITTED', is_error=False,
                           content=[dict(type='image', data='OMITTED'), dict(type='text', text='wrote file')]))
        end['timestamp'] = '2026-12-10T12:00:01.120Z'
        answer, tool, output, turn = self.cli(
            message('system', dict(type='text', text='OMITTED')),
            message('developer', dict(type='text', text='OMITTED')), begin, end,
            dict(type='result', subtype='success', result='Updated implementation.',
                 usage=dict(input_tokens=42, output_tokens=1, reasoning_tokens='OMITTED')))
        self.assertEqual(answer['text'], 'Updated implementation.')
        self.assertEqual(tool['args']['new_string'], 'y')
        self.assertEqual(tool['call'], output['call'])
        self.assertEqual(output['duration_s'], 1.12)
        self.assertEqual(output['duration_timing'], 'cli_span_estimate')
        self.assertEqual(output['output'], 'wrote file')
        self.assertEqual(turn['usage'], {'input': 42, 'output': 1})
        self.assertEqual(self.stats['duplicate_finals'], 1)

    def test_suspicious_command_blocks_result(self):
        rows = self.cli(
            item('command_execution', 'a', command="bash -lc 'env'", aggregated_output='OMITTED'),
            message('assistant', dict(type='tool_use', id='b', name='Bash', input=dict(command='printenv'))),
            message('user', dict(type='tool_result', tool_use_id='b', content='OMITTED')),
            message('user', dict(type='tool_result', tool_use_id='c', content='OMITTED')),
            item('command_execution', 'd', command='cat README', aggregated_output='ok\n<system-reminder>OMITTED'))
        self.assertEqual(rows[-1]['output'], 'ok\n')
        self.assertEqual(self.stats['orphan_results'], 1)
        self.assertEqual(self.stats['omitted_outputs'], 3)

    def test_separate_hidden_span_and_nested_metadata(self):
        rows = self.cli(
            message('assistant', dict(type='text', text='<think>'), dict(type='text', text='OMITTED'),
                    dict(type='text', text='</think>'), dict(type='text', text='Visible')),
            item('file_change', 'f', 'started'),
            item('file_change', 'f', changes=[dict(kind='modify', path='a.cc', diff='-a\n+b'),
                                             dict(type='thinking', text='OMITTED')]),
            message('assistant', dict(type='tool_use', id='a', name='Read',
                                      input={'file_path': '/home/OMITTED/x'})),
            message('user', dict(type='tool_result', tool_use_id='a', content='OMITTED')))
        self.assertEqual(rows[0]['text'], 'Visible')
        self.assertEqual(rows[2]['args']['changes'][0]['diff'], '-a\n+b')
        self.assertNotIn('output', rows[-1])

    def test_name_only_and_default_setting(self):
        call, result = self.cli(message('assistant', dict(type='tool_use', id='m', name='SendMessage',
                                                         input=dict(message='OMITTED'))),
                                message('user', dict(type='tool_result', tool_use_id='m', content='OMITTED')))
        self.assertEqual(call['tool'], 'SendMessage')
        self.assertEqual(call['args'], {})
        self.assertNotIn('output', result)
        header, _, _ = tr.describe(Path('store'), Path('dev-conic-20260101T010203Z-abcdef'),
                                   {'task/agent/codex_events.jsonl': Records()}, [])
        self.assertEqual((header['protocol'], header['setting']), ('v4', 'single'))
        self.assertTrue(header['default_protocol'] and header['legacy_default'])

    def test_redaction(self):
        stats = Counter()
        for text in ('<think>OMITTED</think>', 'Authorization: OMITTED', 'password = OMITTED',
                     'token: OMITTED', 'Cookie: OMITTED', 'http://OMITTED', '10.20.30.40:5555',
                     'me@OMITTED.org', 'Key: OMITTED', 'sk-'+'A'*30, 'ghp_'+'b'*32, '<analysis>OMITTED',
                     '{"role":"developer","content":"OMITTED"}', 'foo.woa.invalid', 'raw_response OMITTED'):
            self.assertIsNone(tr.clean(text, stats))
        for path in ('/home/OMITTED/x', '/Users/OMITTED', '/data/workspace/OMITTED/a',
                     '/root/OMITTED/.x', 'C:\\Users\\OMITTED', '~/OMITTED', 'a'*90):
            cleaned = tr.clean(path, stats)
            self.assertTrue(cleaned is None or ('OMITTED' not in cleaned and path not in cleaned))
        self.assertEqual(tr.clean('a[0] = np.dot(x, y)', stats), 'a[0] = np.dot(x, y)')
        cmd = 'sorted(points, key=lambda x: x[1])'
        self.assertEqual(tr.clean(cmd, stats), cmd)

    def test_retry_and_malformed(self):
        first, second = self.cli(b'OMITTED\n', b'{"bad":\n',
                                 dict(type='error', message='Reconnecting... 2/30 (OMITTED)'),
                                 dict(type='system', subtype='api_retry', attempt=3, retry_delay_ms=1234,
                                      error_status=503, error='OMITTED'))
        self.assertEqual(first['attempt'], 2)
        self.assertEqual(second['wait_s'], 1.234)
        self.assertEqual(self.stats['cli_malformed'], 1)
        self.assertEqual(self.stats['cli_nonjson'], 1)

    def test_atr_relative_and_usage(self):
        atr = Records(
            dict(kind='request', trace_id='aaabcd', ts=100.5, other='OMITTED'*500),
            dict(kind='progress', trace_id='aaabcd', ts=100.6, usage={'output': 999}),
            dict(kind='response', trace_id='aaabcd', ts=102.5, status=429, outcome='error',
                 headers={'other': 'OMITTED'}, reasoning='OMITTED'),
            dict(kind='request', trace_id='bbbbba', ts=103.5),
            dict(kind='response', trace_id='bbbbba', ts=105, status=200, outcome='ok',
                 usage=dict(input=50, output=40, prompt=50, reasoning=6, cache_read=9, cache_write=0,
                            present=['input', 'output', 'reasoning', 'cache_read', 'OMITTED'], thinking='OMITTED')),
            dict(kind='request', trace_id='zzzz', ts=107))
        retry = Records(dict(event='rate_limit_retry', time=102.5, status=429, attempt=1, wait_s=1))
        a, b, c, r = tr.request_events({'atr1': atr, 'relay.jsonl': retry}, None, Counter())
        self.assertEqual([a['start_s'], b['start_s'], c['start_s']], [0, 3, 6.5])
        self.assertEqual(b['duration_s'], 1.5)
        self.assertEqual(b['retry_basis'], 'relay_time_estimate')
        self.assertEqual(r['after'], 1)
        self.assertFalse(c['response_seen'])
        self.assertNotIn('cache_write', tr.project_usage(b))
        self.assertEqual(tr.project_usage(b)['reasoning'], 6)
        self.assertFalse(b'OMITTED' in tr.encode([a, b, c, r]))

    def test_non_numeric_usage_and_orphan_response(self):
        atr = Records(dict(kind='response', trace_id='abc', ts=10, usage=dict(input=True,
                      output=123, cache_write=-2, reasoning='OMITTED', cache_read=1.5)))
        row, = tr.request_events({'atr1': atr}, None, Counter())
        self.assertIsNone(row['start_s'])
        self.assertIsNone(row['end_s'])
        self.assertEqual(row['usage'], {'output': 123})
        self.assertEqual(row['timing'], 'missing')

    def test_legacy_audit(self):
        audit = Records(dict(kind='http_attempt', at_monotonic=32.2, attempt=1, payload_sha256='OMITTED'),
                        dict(kind='http_response', at_monotonic=33.2, attempt=1, status=500),
                        dict(kind='retry', at_monotonic=33.4, retry=1, delay=.1),
                        dict(kind='http_attempt', at_monotonic=33.5, attempt=2),
                        dict(kind='http_response', at_monotonic=34, attempt=2, status=200),
                        dict(kind='incomplete_response', usage=dict(input_tokens=4, output_tokens=10,
                             output_tokens_details={'reasoning_tokens': 2}, other='OMITTED')))
        first, second, retry = tr.request_events({'task/agent/http_audit.jsonl': audit}, None, Counter())
        self.assertEqual(second['retry_of'], first['n'])
        self.assertEqual(second['retry_basis'], 'audit')
        self.assertIsNone(first['usage'])
        self.assertEqual(second['usage'], {'input': 4, 'output': 10, 'reasoning': 2})
        self.assertEqual(first['duration_s'], 1.0)
        self.assertEqual(retry['t_s'], 1.2)

    def test_harness_clock(self):
        data = dict(development_seconds=20, evaluations=[
            dict(kind='test', requested_at_seconds=9, finished_at_seconds=18, n=1, status='ok', score=0),
            dict(kind='test', requested_at_seconds=19, n=2, status='evaluation_error', reason='OMITTED'),
            dict(kind='final', at_seconds=20)])
        a, b, c = tr.test_events(data, {})
        self.assertEqual(a['duration_s'], 9)
        self.assertTrue(a['ready_by_end'])
        self.assertEqual(a['public_score'], 0)
        self.assertEqual(b['timing'], 'partial')
        self.assertIsNone(b['ready_by_end'])
        self.assertEqual(c['clock'], 'development')
        self.assertFalse(b'OMITTED' in tr.encode([a, b, c]))

    def test_incremental_bundle(self):
        tr.OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.tests-', dir=tr.OUT) as name, redirect_stdout(io.StringIO()):
            root = Path(name)
            run_id = 'dev-conic-20260101T010203Z-abcdef'
            sub_id = 'conic-20260101T010403Z-abcdef'
            store = root/'stores/store-test'
            dev = store/'dev-runs'/run_id
            sub = store/'submissions'/sub_id
            sub.mkdir(parents=True)
            (dev/'atr/one').mkdir(parents=True)
            (dev/'spec.json').write_bytes(tr.encode(dict(model='hy4', protocol='v6.3', setting='single')))
            (dev/'develop_result.json').write_bytes(tr.encode(dict(task_status='unmeasured')))
            (sub/'meta.json').write_bytes(tr.encode(dict(id=sub_id, origin='agent', dev_run=run_id, task='conic')))
            (dev/'cli.log').write_bytes(tr.encode(message('assistant', dict(type='text', text='Done.'))))
            atr = dev/'atr/one/events.jsonl'
            atr.write_bytes(tr.encode(dict(kind='request', trace_id='a', ts=1)))
            ledgers = root/'ledgers'
            ledgers.mkdir()
            metadata = dict(fingerprint=[3, 'hy4', atr.stat().st_size, atr.stat().st_mtime_ns],
                            calls=[dict(start=2, end=4, status=200, usage=dict(input=5, output=4))])
            (ledgers/(run_id+'.json')).write_bytes(tr.encode(metadata))
            with patch.multiple(tr, OUT=root/'bundle', STORES=root/'stores', LEDGERS=ledgers):
                tr.numeric()
                tr.export()
                tr.verify(clear_numeric=True)
                entry, = json.loads((tr.OUT/'index.json').read_bytes())
                self.assertEqual(entry['counts']['ledger_requests'], 1)
                self.assertEqual(entry['submission'], sub_id)
                path = tr.OUT/entry['path']
                before = path.stat().st_ino
                second = store/'dev-runs'/run_id.replace('abcdef', '123456')
                second.mkdir()
                (second/'cli.log').symlink_to(dev/'cli.log')
                tr.export()
                self.assertEqual(before, path.stat().st_ino)
                self.assertEqual(tr.read(tr.OUT/'coverage.json')['all']['states']['no_start_record'], 1)
                (dev/'cli.log').write_bytes(tr.encode(item('agent_message', 'x', text='Updated.')))
                tr.export()
                tr.verify()
                with gzip.open(path) as f:
                    records = [json.loads(line) for line in f]
                self.assertEqual(records[2]['text'], 'Updated.')
                self.assertFalse((tr.OUT/'.numeric').exists())


if __name__ == '__main__':
    unittest.main()
