"""Synthetic and offline checks for the source-only archive. No model code is loaded."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.paper import submissions as s


def make_tar(files, mode='w', *, link=False):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode=mode) as tar:
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(body), 0o555 if name.endswith('.sh') else 0o444
            tar.addfile(info, io.BytesIO(body))
        if link:
            m = tarfile.TarInfo('alias.py')
            m.type, m.linkname = tarfile.SYMTYPE, 'source.py'
            tar.addfile(m)
    return b.getvalue()


def freeze(folder, files, *, link=False):
    folder.mkdir(parents=True, exist_ok=True)
    raw = make_tar(files, link=link)
    (folder / 'source.tar').write_bytes(raw)
    (folder / 'source_manifest.json').write_text(json.dumps(dict(
        files={p: sha256(data).hexdigest() for p, data in files.items()},
        archive_sha256=sha256(raw).hexdigest())))
    return raw


class SourceTest(unittest.TestCase):
    def setUp(self):
        s.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=s.OUT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / 'archive'
        self.pack.mkdir()
        self.store = self.root / 'var/stores/store-v63'
        self.sub = self.store / 'submissions/task-20261010T120000Z-ab12ff'
        self.run = self.store / 'dev-runs/dev-task-20261010T100000Z-ab12ff'
        self.run.mkdir(parents=True)
        self.sub.mkdir(parents=True)
        (self.sub / 'meta.json').write_text(json.dumps(dict(origin='agent', model='example',
            dev_run=self.run.name, status='invalid_submission', task='task', setting='iterative',
            development={'not_exported': 'sentinel'})))

    def build(self, retry=False):
        with patch.multiple(s, OUT=self.pack, ROOT=self.root, STORES=self.root / 'var/stores'):
            with redirect_stdout(io.StringIO()):
                return s.build(retry=retry)

    def test_failures_tests_copies_increment_and_restore(self):
        body = b'raise SystemExit("never run")\n'
        original = freeze(self.run / 'task', {'source.py': body, 'run.sh': b'#!/bin/sh\nexit 2\n'})
        freeze(self.run / 'evaluations/test-01', {'copy.py': body})
        freeze(self.run / 'evaluations/dry-02', {'discard.py': b'ignored'})
        nonmodel = self.store / 'submissions/task-20261010T100000Z-123456'
        freeze(nonmodel, {'discard.py': b'ignored'})
        (nonmodel / 'meta.json').write_text('{"origin":"manual"}')
        (self.run / 'evaluations/test-01/report.json').write_text('sentinel')
        first = self.build()
        self.assertEqual(first['verified_blobs'], 2)
        self.assertEqual(first['test']['attempts'], 1)
        self.assertNotIn('sentinel', (self.pack / 'index.json').read_text())
        data = s.load_index(self.pack)
        row = data['sources'][0]
        s.restore(self.pack, data, row, self.root / 'tree')
        self.assertEqual((self.root / 'tree/run.sh').stat().st_mode & 0o777, 0o555)
        self.assertEqual((self.root / 'tree/source.py').read_bytes(), body)
        s.restore(self.pack, data, row, self.root / 'out.tar', as_tar=True)
        self.assertEqual((self.root / 'out.tar').read_bytes(), original)
        self.assertEqual(first, self.build())
        freeze(self.run / 'evaluations/test-02', {'new.lean': b'def x : Nat := 0'})
        third = self.build()
        self.assertEqual(third['verified_blobs'], 3)
        self.assertEqual(third['test']['attempts'], 2)
        self.assertEqual(third['volumes'], first['volumes'] + 1)

    def test_only_active_deliverables(self):
        suspect = b'gh' + b'p_' + b'X' * 32
        files = {'source.py': b'pass', 'secret.py': b'pass', 'a.md': suspect,
                 'b.txt': b'X' * (s.MIB - 8) + suspect, 'request.json': b'{}',
                 'c.md': b'{"role":"system"}', 'd.py': b'# /data/workspace/fake',
                 'e.py': b'HTTP/1.1', 'public/thing.py': b'pass', 'private.npy': b'raw',
                 '.env': b'synthetic', 'a.log': b'ignored', 'a.jsonl': b'{}',
                 'e.pyc': b'ignored', 'a.npz': b'not an array', '../escape.py': b'bad',
                 'x.sh': b'#!/bin/sh\n# Authorization: synthetic', '/absolute.py': b'bad',
                 'src.tar.gz': make_tar({'file.py': b'pass'}, 'w:gz'),
                 'bad.tar.gz': make_tar({'file.py': suspect}, 'w:gz')}
        freeze(self.sub, files, link=True)
        self.build()
        row = s.load_index(self.pack)['sources'][0]
        self.assertEqual({p for p, _, _ in row['files']}, {'source.py', 'src.tar.gz'})
        self.assertNotIn(suspect, (self.pack / 'index.json').read_bytes())
        self.assertFalse((self.root / 'escape.py').exists())

    def test_lean_declarations_not_evaluation_manifests(self):
        claims = b'{"results":[{"id":"T1","claim":"Lemma","lean":["T"],"status":"proved"}]}'
        freeze(self.sub, {'theory/formal/manifest.json': claims, 'manifest.json': claims,
                          'settings.json': b'{"cases": [{"id": 1}]}', 'theory/Proof.lean': b'def x := 1'})
        freeze(self.run / 'evaluations/test-01', {'theory/formal/manifest.json': b'{"cases":[]}'})
        summary = self.build()
        self.assertEqual(summary['final']['files'], 2)
        self.assertEqual(summary['test'].get('files', 0), 0)
        row = s.load_index(self.pack)['sources'][0]
        self.assertEqual({n for n, _, _ in row['files']}, {'theory/formal/manifest.json', 'theory/Proof.lean'})

    def test_weights_and_passive_labels_only(self):
        def npz(dtype, label=None):
            b = io.BytesIO()
            header = b"{'descr': '" + dtype + b"', 'fortran_order': False, 'shape': (4,), }\n"
            magic = b'\x93NUMPY\1\0' + len(header).to_bytes(2, 'little')
            with zipfile.ZipFile(b, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('layer.npy', magic + header + b'\0' * 16)
                if label is not None:
                    h = f"{{'descr': '<U{len(label)}', 'fortran_order': False, 'shape': (), }}\n".encode()
                    z.writestr('name.npy', magic[:8] + len(h).to_bytes(2, 'little') + h + label.encode('utf-32-le'))
            return b.getvalue()
        freeze(self.sub, {'weights.npz': npz(b'<f4'), 'object.npz': npz(b'|O4'),
                          'names.npz': npz(b'<f4', 'filter_0*2'), 'bad.npz': npz(b'<f4', 'public_cases')})
        self.assertEqual(self.build()['verified_blobs'], 2)
        row = s.load_index(self.pack)['sources'][0]
        self.assertEqual({e[0] for e in row['files']}, {'weights.npz', 'names.npz'})

    def test_retry_gaps_after_format_support(self):
        freeze(self.sub, {'run.py': b'pass', 'demo.lean': b'def x := 1'})
        with patch.object(s, 'TEXT', s.TEXT - {'.lean'}):
            self.assertEqual(self.build()['final']['files'], 1)
        self.assertEqual(self.build()['final']['files'], 1)
        self.assertEqual(self.build(retry=True)['final']['files'], 2)
        (self.sub / 'source.tar').unlink()
        self.assertEqual(self.build(retry=True)['final']['files'], 2)

    def test_session_markers_and_parser_variables(self):
        self.assertTrue(s.sensitive(b'\nPATH=/tmp/example', binary=True))
        self.assertTrue(s.sensitive(b'token="synthetic-value"'))
        self.assertTrue(s.sensitive(b'access_token=synthetic-value'))
        self.assertFalse(s.sensitive(b'token=read_word()'))
        self.assertFalse(s.sensitive(b'\x93\nPWD=\x82\x00', binary=True))
        self.assertTrue(s.sensitive(b'\x93\nPWD=\x82\x00\nPATH=/usr/local/bin', binary=True))

    def test_solver_source_and_build_inputs(self):
        sample = b'```sh\nPATH=/workspace/venv/bin:$PATH python run.py\n```\n'
        keep = {'README.md': sample, 'kkt.hpp': b'std::unique_ptr<System> sys;',
                'profile.py': b'print(0)', 'final_eval.py': b'pass',
                'mem.c': b'fopen("/proc/self/smaps_rollup", "r");',
                '.buildstamp': b'x86_64-linux-gnu-' + 64 * b'f' + b'\n',
                'fftw.wisdom': b'(fftw-3.3.10 fftw_wisdom #x123 (plan 0))\n'}
        freeze(self.sub, {**keep, 'a.py': sample, 'b.c': b'fopen("/proc/self/environ", "r");',
                          'c.cpp': b'auto sys = make_unique<System>();\n<system>omit',
                          'd.py': b'<system>omit', 'profile.log': b'example'})
        freeze(self.run / 'evaluations/test-02', {'.buildstamp': b'other text', 'fftw.wisdom': b'other text',
                                                 'README.md': sample + b'\nPATH=/root/other'})
        self.build()
        final, snapshot = sorted(s.load_index(self.pack)['sources'], key=lambda r: bool(r.get('test')))
        self.assertEqual({name for name, _, _ in final['files']}, set(keep))
        self.assertFalse(snapshot['files'])

    def test_small_volumes_corruption_and_safe_destination(self):
        import random
        content = random.Random(23).randbytes(26000)
        freeze(self.sub, {'weights.bin': content})
        with patch.multiple(s, PART=12000, CHUNK=8000):
            self.assertGreater(self.build()['volumes'], 1)
            data = s.load_index(self.pack)
            row = data['sources'][0]
            with self.assertRaises(ValueError):
                s.restore(self.pack, data, row, self.pack)
            bad = dict(row, files=[['../evil', *row['files'][0][1:]]])
            with self.assertRaises(ValueError):
                s.restore(self.pack, data, bad, self.root / 'unsafe')
            s.restore(self.pack, data, row, self.root / 'fresh')
            self.assertEqual((self.root / 'fresh/weights.bin').read_bytes(), content)
            path = s.part_path(self.pack, 1)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                s.verify(self.pack, data)

    def test_missing_and_orphan_are_not_silently_dropped(self):
        orphan = self.run.with_name('dev-task-20261010T100000Z-bb0001')
        freeze(orphan / 'evaluations/test-12', {'run.py': b'pass'})
        (orphan / 'v6_conditions.json').write_text('{"setting":"iterative"}')
        (self.run / 'evaluations/test-01').mkdir(parents=True)
        finals, tests = s.inventory(self.store, Counter())
        self.assertEqual((len(finals), len(tests)), (2, 2))
        first = self.build()
        self.assertEqual(first['test']['available'], 1)
        self.assertEqual(first['final']['gaps']['no_tar'], 2)
        freeze(self.sub, {'main.cpp': b'int main() {}'})
        self.assertEqual(self.build()['final']['available'], 1)

    def test_more_than_one_final_and_orphan_link(self):
        freeze(self.run / 'task', {'main.py': b'pass'})
        freeze(self.run / 'evaluations/test-01', {'probe.py': b'pass'})
        meta = self.sub / 'meta.json'
        original = meta.read_bytes()
        meta.unlink()
        self.assertEqual(self.build()['final']['no_submission_id'], 1)
        meta.write_bytes(original)
        self.assertEqual(self.build()['final']['attempts'], 1)
        other = self.sub.with_name('task-20261010T100000Z-111111')
        freeze(other, {'run.py': b'pass'})
        (other / 'meta.json').write_bytes(original)
        summary = self.build()
        self.assertEqual(summary['final']['attempts'], 2)
        self.assertEqual(summary['test']['attempts'], 1)


def check_saved():
    """Exercise canonical tar and directory restoration on small actual examples, with no names in stdout."""
    data = s.load_index(s.OUT)
    reader = Path(s.__file__).read_text().split('# End of self-contained offline reader.')[0]
    s.check((s.OUT / 'restore.py').read_text() == reader + "if __name__ == '__main__':\n    cli()\n")
    chosen, counts = {}, Counter()
    counts['bundle_bytes'] = sum(p.stat().st_size for p in s.OUT.iterdir())
    counts['max_file_bytes'] = max(p.stat().st_size for p in s.OUT.iterdir())
    counts['multi_volume_blobs'] = sum(len({idx for idx, _, _ in chunks}) > 1 for _, chunks in data['blobs'].values())
    for row in data['sources']:
        counts['lean_manifests'] += any(n == 'theory/formal/manifest.json' for n, _, _ in row['files'])
        if not row['files'] or row['store'] not in s.PRIORITY:
            continue
        n = sum(data['blobs'][key][0] for _, _, key in row['files'])
        if n > 4 * s.MIB:
            continue
        key = row['store'], bool(row.get('test')), bool(row.get('archive_sha256'))
        if key not in chosen or n > chosen[key][0]:
            chosen[key] = n, row
    s.check(chosen)
    for (_, test, complete), (_, row) in chosen.items():
        with tempfile.TemporaryDirectory(dir=s.OUT) as tmp:
            dest = Path(tmp) / 'restored'
            result = s.restore(s.OUT, data, row, dest, complete)
            if complete:
                counts['tar_roundtrips'] += 1
                s.check(not result['omitted'])
            else:
                counts['directory_roundtrips'] += 1
                for name, mode, _ in row['files']:
                    s.check((dest / name).stat().st_mode & 0o777 == mode)
            counts['tests' if test else 'finals'] += 1
            counts['restored_files'] += result['restored_files']
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    try:
        if '--saved' in sys.argv:
            sys.argv.remove('--saved')
            check_saved()
    except Exception as exc:
        sys.exit(json.dumps(dict(errors=1, type=type(exc).__name__)))
    unittest.main()
