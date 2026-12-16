"""Offline, content-addressed backup of frozen FrontierAM model submissions only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
import tempfile
import zlib


MIB = 2 ** 20
CHUNK = 8 * MIB
PART = 64 * MIB
LIMIT = 8 * 2**30
HEX = re.compile('[0-9a-f]{64}')
FORMAT = 1


def check(valid):
    if not valid:
        raise ValueError('invalid archive')


def safe_path(name):
    return (isinstance(name, str) and 0 < len(name) <= 2048 and '\\' not in name and ':' not in name
            and name.isprintable() and all(p not in ('', '.', '..') and len(p.encode()) <= 255
                                           for p in name.split('/')))


def regular(p):
    try:
        return stat.S_ISREG(p.lstat().st_mode)
    except FileNotFoundError:
        return False


def part_path(folder, n):
    check(type(n) is int and 0 < n < 1_000_000)
    return folder / f'blobs-{n:06d}.gz'


def load_index(folder):
    path = folder / 'index.json'
    check(regular(path) and path.stat().st_size < PART)
    data = json.loads(path.read_bytes())
    check(data['format'] == FORMAT)
    return data


def stream_blob(folder, digest, blob):
    size, spans = blob
    check(HEX.fullmatch(digest) and type(size) is int and 0 <= size <= 2**30)
    check(len(spans) == max(1, (size + CHUNK - 1) // CHUNK))
    sha = hashlib.sha256()
    for n, offset, length in spans:
        path = part_path(folder, n)
        check(regular(path) and 0 <= offset < PART and 0 < length <= CHUNK + MIB)
        with path.open('rb') as f:
            f.seek(offset)
            compressed = f.read(length)
        z = zlib.decompressobj(31)
        block = z.decompress(compressed, CHUNK + 1)
        check(len(compressed) == length and z.eof and not z.unused_data and len(block) == min(size, CHUNK))
        sha.update(block)
        size -= len(block)
        yield block
    check(not size and sha.hexdigest() == digest)


def verify(folder, data):
    blobs = data['blobs']
    refs, spans = set(), {}
    logical = 0
    for row in data['sources']:
        names = set()
        for name, mode, digest in row['files']:
            check(safe_path(name) and name not in names and type(mode) is int and 0 <= mode <= 0o777)
            names.add(name)
            refs.add(digest)
            logical += blobs[digest][0]
        check(all(str(parent) not in names for name in names for parent in Path(name).parents))
    check(refs == blobs.keys())
    for digest, blob in blobs.items():
        for n, start, length in blob[1]:
            spans.setdefault(n, []).append((start, length))
        for _ in stream_blob(folder, digest, blob):
            pass
    total = largest = 0
    for n, seq in spans.items():
        end = 0
        for start, length in sorted(seq):
            check(start == end)
            end += length
        check(part_path(folder, n).stat().st_size == end <= PART)
        total += end
        largest = max(largest, end)
    check(set(folder.glob('blobs-*.gz')) == {part_path(folder, n) for n in spans})
    check(all(regular(p) and p.stat().st_size < 80 * MIB for p in folder.iterdir()))
    check(sum(p.stat().st_size for p in folder.iterdir()) <= LIMIT)
    return dict(verified_blobs=len(blobs), volumes=len(spans), packed_bytes=total,
                max_volume_bytes=largest, index_bytes=(folder / 'index.json').stat().st_size,
                unique_bytes=sum(b[0] for b in blobs.values()), logical_bytes=logical)


def restore(folder, data, row, destination, as_tar=False):
    """Restore only regular files into a fresh private directory. Never invoke model code."""
    dest = Path(destination).absolute()
    check(row['files'] and not dest.exists() and not dest.is_symlink())
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'source'
        root.mkdir(mode=0o700)
        for name, mode, digest in row['files']:
            check(safe_path(name) and type(mode) is int and 0 <= mode <= 0o777)
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                for block in stream_blob(folder, digest, data['blobs'][digest]):
                    f.write(block)
            path.chmod(mode)
        if as_tar:
            output = Path(tmp) / 'source.tar'
            with tarfile.open(output, 'x:') as archive:
                for name, mode, digest in row['files']:
                    info = tarfile.TarInfo(name)
                    info.mode, info.size = mode, data['blobs'][digest][0]
                    with (root / name).open('rb') as f:
                        archive.addfile(info, f)
            if row.get('archive_sha256'):
                sha = hashlib.sha256()
                with output.open('rb') as f:
                    while block := f.read(CHUNK):
                        sha.update(block)
                check(sha.hexdigest() == row['archive_sha256'])
            output.rename(dest)
        else:
            root.rename(dest)
    return dict(restored_files=len(row['files']), omitted=sum(row['gaps'].values()))


def offline(args, folder):
    data = load_index(folder)
    if args.command == 'verify':
        return verify(folder, data)
    check(args.run or args.submission)
    matches = [r for r in data['sources'] if r.get('test') == args.test
               and (not args.run or args.run == r['run'])
               and (not args.submission or args.submission == r.get('submission'))
               and (not args.store or args.store == r['store'])]
    check(args.out and len(matches) == 1)
    return restore(folder, data, matches[0], args.out, args.tar)


def cli(export=None, default_folder=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['restore', 'verify'] + (['export'] if export else []))
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--store')
    parser.add_argument('--run')
    parser.add_argument('--submission')
    parser.add_argument('--test', help='test-NN; omit for the final')
    parser.add_argument('--out', type=Path, help='new directory, or new file with --tar')
    parser.add_argument('--tar', action='store_true')
    if export:
        parser.add_argument('--retry-gaps', action='store_true', help='recheck omissions against unchanged manifests')
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command in ('restore', 'verify'):
            folder = args.bundle or default_folder or Path(__file__).resolve().parent
            result = offline(args, folder)
        else:
            result = export(retry=args.retry_gaps)
        if result:
            print(json.dumps(result), flush=True)
    except Exception as exc:
        # A malformed member or metadata value must never be echoed by a traceback.
        print(json.dumps({'errors': 1, 'type': type(exc).__name__}), file=sys.stderr)
        sys.exit(1)


# End of self-contained offline reader.
from dataclasses import dataclass
import fcntl
import gzip
import zipfile


ROOT = Path(__file__).resolve().parents[2]
STORES = ROOT / 'var/stores'
OUT = ROOT / 'var/paper/submissions'
PRIORITY = ('store-v63', 'store-dual-ten', 'store', 'store-v62')
RUN = re.compile(r'dev-([a-z0-9.-]+)-\d{8}T\d{6}Z-[a-f0-9]{6}')
SUB = re.compile(r'[a-z0-9.-]+-\d{8}T\d{6}Z-[a-f0-9]{6}')
TEST = re.compile(r'test-\d{1,8}')


# The tar is the only content source. File extensions do not by themselves
# authorize a binary: inspect the envelope, never load/deserialise a model.
TEXT = set(('.c .h .cc .cpp .hpp .cxx .hxx .hh .cu .cuh .inc .tpp .ipp .py .pyi .pyx .pxd .jl '
            '.f .f90 .rs .go .java .lean .sh .bash .md .rst .tex .bib .txt .toml .json .yaml .yml '
            '.cfg .ini .cmake .mk .s .m .r .js .ts').split())
NAMES = {'readme', 'makefile', 'license', 'copying', 'notice', 'lean-toolchain', 'dockerfile'}
EXCLUDE = re.compile(
    r'(?i)(?:^|[/._ -])(?:__pycache__|cache|pycache|logs?|stdout|stderr|trace|transcript|events?|'
    r'prompts?|reasoning|thinking|chain.of.thought|cot|system|assistant|messages?|conversation|'
    r'private|public|heldout|hidden|manifest|inputs?|outputs?|datasets?|samples?|examples?|instances?|'
    r'cases?|ground.?truth|evals?|evaluations?|reports?|results?|feedback|benchmarks?|metrics|'
    r'credentials?|secrets?|password|api.?key|auth|cookies?|sessions?|env|environ(?:ment)?|'
    r'http|requests?|responses?|headers?|client|har|history|profile|debug|dump|backup|'
    r'node_modules|venv|site-packages|dist-info)(?:$|[/._ -])')
RAW = re.compile(r'(?i)(?:^|[/._ -])(?:raw|data|test|valid|validation|train|labels?|seeds?|images?|'
                 r'matrices|observations|predictions?|records?|metadata|payload|samples?\d+)(?:$|[/._ -])')
RAW_JSON = re.compile(rb'(?i)"(?:case_id|cases|raw|private|public|instances|observations|inputs?|labels|'
                      rb'dataset|prompts?|sessions?|credentials|request|response|http|token|headers|messages)"\s*:')
SECRET = re.compile(
    rb'(?<![a-z0-9])sk-[a-z0-9_-]{14}|gh[pousr]_[a-z0-9]{14}|github_pat_[a-z0-9_]{12}|tai_pat_[a-z0-9]{10}'
    rb'|(?:akia|asia)[a-z0-9]{16}|aiza[a-z0-9_-]{30}|xox[baprs]-[a-z0-9-]{10}|-----begin [a-z ]*private key'
    rb'|eyj[a-z0-9_-]{8,}\.eyj|(?:api[_-]?key|access[_-]?(?:token|key)|secret|password|sessionid|'
    rb'auth[_-]?token|client[_-]?secret)["\']?\s*[:=]\s*["\']?[^\s,"\']{5}'
    # Program parsers use 'token' as a local variable; calls and indexing are not credentials.
    rb'|token["\']?\s*[:=](?!=)\s*(?:["\'][^\s"\']{5}|[a-z0-9_+~./=-]{5,}(?=$|[\s;,]))'
    rb'|https?://[^ /\r\n]{1,150}@|(?:authorization|proxy-authorization|set-cookie|cookie|user-agent|'
    rb'content-type|x-api-key|x-request-id)["\']?\s*:|\bbearer\s+[a-z0-9_.-]{6}'
    rb'|http/[12](?:\.[01])?\b|["\'](?:headers|tool_calls|reasoning_content|system_prompt|'
    rb'chain_of_thought|input_tokens|output_tokens|messages|environ|session_id|request_id)["\']\s*:'
    rb'|["\']role["\']\s*:\s*["\'](?:assistant|system|user|tool|developer)|<\|im_start\|>'
    rb'|<(?:think|thinking|reasoning|analysis|system|system_prompt|tool_call)>'
    rb'|(?:^|[\r\n])(?:system(?: prompt)?|assistant|chain.of.thought|reasoning|user):'
    rb'|/(?:data/workspace|root|home|users|mnt|run/secrets|var/log|proc/self|var/lib/docker)/'
    rb'|(?:^|[\r\n])(?:home|path|pwd|shell|pythonpath|ssh_auth_sock)=')


HINTS = (b'sk- ghp_ gho_ ghu_ ghs_ ghr_ github_pat tai_pat akia asia aiza xoxb xoxa xoxp xoxr xoxs '
         b'accesskey access-key access_key '
         b'-----begin .eyj apikey api-key api_key token secret password sessionid http authorization cookie user-agent '
         b'content-type x-request-id bearer headers tool_calls reasoning system chain_of_thought messages '
         b'environ session_id request_id role im_start <think <analysis <tool_call assistant chain user: '
         b'/data/workspace /root/ /home/ /users/ /mnt/ /run/secrets /var/log /proc/self /var/lib/docker '
         b'home= path= pwd= shell= ssh_auth_sock=').split()


def sensitive(block, *, binary=False, artifact=None):
    low = block.lower()
    # Avoid running a large regex over every byte of a floating-point tensor.
    if len(low) > 4096 and not any(hint in low for hint in HINTS):
        return False
    for hit in SECRET.finditer(low):
        # Solver code may contain these literal strings, never the contents of
        # the referenced files. Keep looking for other matches in the same file.
        if artifact in ('elf', 'text') and hit[0] == b'/proc/self/':
            if re.match(rb'(?:status|smaps_rollup|exe)(?=["\x00])', low[hit.end():]):
                continue
        if artifact == 'text' and hit[0] == b'<system>' and low[:hit.start()].endswith(
                (b'unique_ptr', b'make_unique')):
            continue
        if artifact == 'readme' and hit[0].strip() == b'path=' and re.match(
                rb'"?/workspace/[a-z0-9_.-]{1,32}/bin:\$path"?[ \t]', low[hit.end():]):
            continue  # Public workspace command in a README, not an environment dump.
        # Random tensor bytes sometimes contain a short environment *name*.
        # Without a printable value this is not a serialized environment line.
        if (binary and hit[0].strip() in (b'home=', b'path=', b'pwd=', b'shell=', b'pythonpath=', b'ssh_auth_sock=')
                and hit.end() < len(low) and not 32 <= low[hit.end()] <= 126):
            continue
        return True
    return False


def kind_for(name):
    path = Path(name.lower())
    if name == '.buildstamp':
        return 'buildstamp'
    if name == 'fftw.wisdom':
        return 'fftw'
    # The task's Lean declaration list is itself a required solver deliverable,
    # distinct from an evaluator, dataset or frozen-source manifest.
    declarations = path.as_posix() == 'theory/formal/manifest.json'
    source = name in ('build_cache.py', 'profile.py', 'final_eval.py')
    policy_path = str(path.parent) if declarations or source or path.name == 'lake-manifest.json' else name
    if (not safe_path(name) or any(p.startswith('.') for p in name.split('/'))
            or EXCLUDE.search(policy_path) or sensitive(name.encode())):
        return None
    if declarations:
        return 'lean_claims'
    if path.name == 'lake-manifest.json':
        return 'lean_lock'
    ext = path.suffix
    if ext in ('.npz', '.npy', '.bin', '.dat', '.json', '.txt') and RAW.search(name):
        return None
    if ext in TEXT or path.name in NAMES:
        return 'text'
    if ext in ('.npz', '.npy'):
        return ext[1:]
    if ext in ('.so', '.o', '.out') or re.search(r'\.so(?:\.\d+)+$', path.name):
        return 'elf'
    if ext in ('.bin', '.dat') and re.search(
            'model|weight|net|kernel|coeff|train|predict|bias|filter|mlp|cnn|param|checkpoint|refin|lut|lib|[wr][0-9]', str(path)):
        return 'weight'
    if str(path).endswith(('.tar.gz', '.tgz', '.tar', '.zip')):
        return 'archive'
    if not ext:
        return 'program'
    return None


def checked_array(f, size, *, allow_labels=False):
    """Validate .npy primitives without parsing Python objects or loading pickle."""
    magic = f.read(8)
    check(magic in (b'\x93NUMPY\1\0', b'\x93NUMPY\2\0', b'\x93NUMPY\3\0'))
    width = 2 if magic[6] == 1 else 4
    n = int.from_bytes(f.read(width), 'little')
    check(0 < n <= 65536)
    header = f.read(n)
    dtype = re.search(rb"'descr':\s*'([<>|=]?)([buifcSU])(\d{1,5})'", header)
    shape = re.search(rb"'shape':\s*\(([0-9, ]*)\)", header)
    check(len(header) == n and dtype and shape and not sensitive(header))
    scalar = dtype[2]
    length = int(dtype[3]) * (4 if scalar == b'U' else 1)
    if scalar not in (b'S', b'U'):
        check(length in (1, 2, 4, 8, 16, 32))
    for d in shape[1].split(b','):
        if d.strip():
            length *= int(d)
            check(length <= 2**31)
    check(size == 8 + width + n + length)
    if scalar not in (b'S', b'U'):
        return True
    # Some model packs include short feature names or layer identifiers.
    # Accept only passive labels next to numeric arrays; inspect decoded Unicode.
    check(allow_labels and 0 < length <= 16384)
    encoding = 'ascii' if scalar == b'S' else ('utf-32-be' if dtype[1] == b'>' else 'utf-32-le')
    labels = f.read(length).decode(encoding).replace('\0', ' ')
    check(re.fullmatch(r'[A-Za-z0-9 .,+_()*:;-]+', labels) and not sensitive(labels.encode()))
    check(not re.search(r'(?i)public|private|session|password|secret|credential|http|case[_-]?\d+', labels))
    return False


def scan_stream(f, size, kind, *, digest=True):
    """Bounded streaming, including cross-block matches; no temporary plaintext files."""
    sha = hashlib.sha256() if digest else None
    carry = b''
    while size:
        block = f.read(min(size, MIB))
        check(block)
        raw = carry + block
        if sensitive(raw, binary=kind in ('weight', 'npy', 'npz'), artifact=kind):
            return None
        if kind in ('text', 'readme') and b'\0' in block:
            return None
        if sha:
            sha.update(block)
        carry = raw[-512:]
        size -= len(block)
    return sha.hexdigest() if sha else True


def checked_zip(f, npz):
    """Inspect bounded ZIP members (numeric arrays or source only), not just compressed bytes."""
    with zipfile.ZipFile(f) as z:
        files = z.infolist()
        check(0 < len(files) <= 10000 and not z.comment and sum(i.file_size for i in files) <= 2**31)
        names, numeric = set(), False
        for item in files:
            name = item.filename
            check(not item.flag_bits & 1 and not stat.S_ISLNK(item.external_attr >> 16)
                  and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                  and not item.comment and name not in names and safe_path(name.rstrip('/')))
            names.add(name)
            if item.is_dir():
                continue
            with z.open(item) as data:
                if npz:
                    check(name.lower().endswith('.npy') and not sensitive(name.encode()))
                    check(not re.search('(?i)(?:^|[/.-])(?:case_id|cases|private|public|instance|observation|'
                                        'inputs?|labels?|dataset|targets?|images?|ground_truth|raw)(?:$|[/.-])', name))
                    numeric |= checked_array(data, item.file_size, allow_labels=True)
                    # ZIP_STORED payloads are scanned by the outer stream.
                    if item.compress_type == zipfile.ZIP_STORED:
                        continue
                    data.seek(0)
                    check(scan_stream(data, item.file_size, 'npy', digest=False))
                else:
                    check(kind_for(name) == 'text' and scan_stream(data, item.file_size, 'text', digest=False))
        check(not npz or numeric)


def checked_archive(f, name):
    if name.lower().endswith('.zip'):
        return checked_zip(f, False)
    # Nested source distributions: reject the entire blob on a link, data,
    # cache, suspicious member, or uninspectable nested format.
    total, seen = 0, set()
    with tarfile.open(fileobj=f, mode='r|gz' if name.lower().endswith(('tgz', '.gz')) else 'r|') as tar:
        for info in tar:
            rel = info.name.removeprefix('./')
            if info.isdir() and rel in ('', '.'):
                continue
            check(safe_path(rel) and rel not in seen and len(seen) < 20000)
            seen.add(rel)
            if info.isdir():
                continue
            total += info.size
            check(info.isfile() and info.sparse is None and 0 <= info.size and total <= 256 * MIB)
            kind = kind_for(rel)
            check(kind in ('text', 'elf', 'program'))
            stream = tar.extractfile(info)
            if kind != 'text':
                magic = stream.read(4)
                check(magic == b'\x7fELF' or (kind == 'program' and magic.startswith(b'#!')))
                check(scan_stream(stream, info.size - 4, 'elf', digest=False))
            else:
                check(scan_stream(stream, info.size, 'text', digest=False))
    check(total)


def inspect_file(f, name, size, kind):
    head = f.read(32)
    f.seek(0)
    if kind in ('buildstamp', 'fftw'):
        check(size < MIB)
        if kind == 'buildstamp':
            check(re.fullmatch(rb'x86_64-linux-gnu-[a-f0-9]{64}\n?', f.read()))
        else:
            check(re.fullmatch(rb'\(fftw[f]?-3\.[0-9.]+ [a-z0-9_]+ [a-zA-Z0-9 #()._\n-]+\)\s*', f.read()))
        kind = 'text'
    if kind == 'text' and name == 'README.md':
        kind = 'readme'
    if kind == 'program':
        if head.startswith(b'\x7fELF'):
            kind = 'elf'
        elif head.startswith(b'#!'):
            kind = 'text'
        else:
            return None
    if kind == 'elf' and not head.startswith(b'\x7fELF'):
        return None
    if kind == 'weight' and head.startswith((b'PK\x03\x04', b'\x1f\x8b', b'\x80\x04', b'\x80\x05')):
        return None
    if kind == 'npz':
        checked_zip(f, True)
    if kind == 'npy':
        checked_array(f, size)
    if kind == 'archive':
        checked_archive(f, name)
    if name.lower().endswith('.json'):
        check(size <= 8 * MIB)
        raw = f.read()
        if RAW_JSON.search(raw):
            return None
        if kind == 'lean_lock':
            lock = json.loads(raw)
            check(isinstance(lock, dict) and isinstance(lock.get('packages'), list)
                  and all(isinstance(p, dict) and p.get('type') == 'git' for p in lock['packages']))
        elif kind == 'lean_claims':
            obj = json.loads(raw)
            rows = obj.get('results') if isinstance(obj, dict) else obj
            check(isinstance(rows, list) and all(isinstance(r, dict) and ('lean' in r or 'claim' in r)
                                                 for r in rows))
        kind = 'text'
    f.seek(0)
    return scan_stream(f, size, kind)


def dirs(root):
    if root.is_symlink() or not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if not p.is_symlink() and p.is_dir())


def metadata(p):
    """Never read reports, job specifications, sessions, logs or arbitrary store files."""
    try:
        if regular(p) and p.stat().st_size <= 8 * MIB:
            obj = json.loads(p.read_bytes())
            if isinstance(obj, dict):
                return obj
    except (ValueError, OSError, RecursionError):
        pass
    return {}


def stores():
    all_stores = [s for s in dirs(STORES) if re.fullmatch(r'store(?:-[a-z0-9-]+)?', s.name)
                  and not s.name.startswith(('store-curves', 'store-public', 'store-dual-tts'))
                  and not sensitive(s.name.encode())]
    return sorted(all_stores, key=lambda s: PRIORITY.index(s.name) if s.name in PRIORITY else len(PRIORITY))


@dataclass
class Item:
    folder: Path
    fields: dict

    @property
    def tar(self):
        return self.folder / 'source.tar'

    @property
    def manifest(self):
        return metadata(self.folder / 'source_manifest.json')


def label(value):
    if isinstance(value, str) and re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9+_.:-]{0,95}', value):
        if not sensitive(value.encode()):
            return value
    return None


def identity(store, run, task, meta, submission=None):
    return dict(store=store, submission=submission, run=run, task=label(task),
                model=label(meta.get('model')), protocol=label(meta.get('protocol')),
                setting=meta.get('setting') if meta.get('setting') in ('single', 'iterative') else None)


def inventory(store, counts):
    """Use the agent origin, never a board or a success/score filter."""
    finals, tests, by_run, ignored = [], [], {}, set()
    for sub in dirs(store / 'submissions'):
        meta = metadata(sub / 'meta.json')
        origin = meta.get('origin')
        run = meta.get('dev_run')
        if origin != 'agent':
            k = origin if origin in ('reference', 'manual', 'archive', 'dual-tts') else 'other'
            counts[k] += 1
            continue
        if not SUB.fullmatch(sub.name) or sensitive(sub.name.encode()):
            counts['unmatched_id'] += 1
            continue
        if not RUN.fullmatch(run or '') or sensitive(run.encode()):
            run = None
        dev_result = meta.get('development') or {}
        # Custom shorter real-model budgets also set "smoke". Old fixture
        # runs have a tool-history flag; native scripted validations a script flag.
        if ((dev_result.get('route') or {}).get('script')
                or (meta.get('smoke') and not str(meta.get('protocol')).startswith('v6')
                    and dev_result.get('fixture_tool_history_ok', True) is not None)):
            counts['fixture'] += 1
            ignored.add(run)
            continue
        fields = identity(store.name, run, meta.get('task'), meta, sub.name)
        item = Item(sub, fields)
        finals.append(item)
        if run:
            by_run[run] = item
    for dev in dirs(store / 'dev-runs'):
        match = RUN.fullmatch(dev.name)
        if not match or dev.name in ignored or sensitive(dev.name.encode()):
            counts['unlinked_test_tars'] += sum(regular(p / 'source.tar') for p in dirs(dev / 'evaluations')
                                                if p.name.startswith('test-'))
            continue
        final = by_run.get(dev.name)
        evaluations = [p for p in dirs(dev / 'evaluations') if TEST.fullmatch(p.name)]
        task = dev / 'task'
        frozen = not task.is_symlink() and regular(task / 'source.tar')
        if final:
            if not regular(final.tar) and frozen:
                counts['fallback'] += 1
                final.folder = task
            fields = final.fields
        else:
            counts['orphan'] += 1
            conditions = metadata(dev / 'v6_conditions.json')
            if (conditions.get('route') or {}).get('script'):
                counts['script'] += 1
                continue
            fields = identity(store.name, dev.name, match[1], conditions)
            if frozen or evaluations or conditions.get('protocol'):
                counts['orphan_frozen'] += frozen
                finals.append(Item(task, fields))
            counts['orphan_tests'] += len(evaluations)
        tests.extend(Item(folder, dict(fields, test=folder.name)) for folder in evaluations)
    return finals, tests


def dual_copies(store, finals, tests, counts):
    """Use existing TTS copies only for missing cases, never the grading store's reports."""
    known = {(i.fields['run'], i.fields.get('test')): i for i in finals + tests}
    links = {i.fields['run']: i.fields for i in finals + tests}

    def add(folder, run, test):
        m = RUN.fullmatch(run or '')
        if not m or sensitive(run.encode()) or (test is not None and not TEST.fullmatch(test)) or folder.is_symlink():
            return
        if not regular(folder / 'source.tar'):
            return
        item = known.get((run, test))
        if item is not None and regular(item.tar):
            counts['duplicate_tts'] += 1
            return
        if item is not None:
            item.folder = folder
        else:
            fields = dict(links.get(run) or identity(store.name, run, m[1], dict(setting='iterative')))
            fields.pop('test', None)
            if test:
                fields['test'] = test
            item = Item(folder, fields)
            known[run, test] = item
            (tests if test else finals).append(item)
        counts['extra_tts'] += 1

    for dev in dirs(ROOT / 'var/raw/tts/dual'):
        if RUN.fullmatch(dev.name):
            add(dev / 'final', dev.name, None)
            for test in dirs(dev):
                if TEST.fullmatch(test.name):
                    add(test, dev.name, test.name)
    for sub in dirs(STORES / 'store-dual-tts/submissions'):
        meta = metadata(sub / 'meta.json')
        if meta.get('origin') == 'dual-tts' and meta.get('test'):
            add(sub, meta.get('run'), meta.get('test'))


def atomic(path, content):
    check(len(content) < PART)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


class Pack:
    """Append-only gzip members, committed by atomically replacing one compact JSON index."""
    def __init__(self, folder):
        self.folder = folder
        self.index = folder / 'index.json'
        self.data = load_index(folder) if self.index.exists() else dict(format=FORMAT, blobs={}, sources=[])
        self.blobs = self.data['blobs']
        self.rows = {self.key(r): r for r in self.data['sources']}
        self.n = max((p for _, spans in self.blobs.values() for p, _, _ in spans), default=0)
        self.current = None
        # Storage is deduplicated by content, but admissible syntax also depends
        # on the filename (e.g. a README command is not a script).
        self.checked = {(digest, name) for r in self.rows.values() for name, _, digest in r['files']}
        self.rejected = {}
        # A killed export can leave unpublished volumes after the last checkpoint.
        # Only touch our reserved numeric names, never a published volume.
        for p in folder.iterdir():
            m = re.fullmatch(r'blobs-(\d{6})\.gz', p.name)
            check(regular(p))
            if (m and int(m[1]) > self.n) or p.name.startswith('.pending-'):
                p.unlink()
        self.used = sum(part_path(folder, i).stat().st_size for i in range(1, self.n + 1))

    @staticmethod
    def key(row):
        # One run can be registered as more than one submission. Its numbered
        # tests, in contrast, belong to the run and must not be duplicated.
        return row['store'], row['run'], row.get('test') or row['submission']

    def close(self):
        if self.current:
            self.current.close()
            self.current = None

    def checkpoint(self):
        self.close()
        self.data['sources'] = list(self.rows.values())
        atomic(self.index, (json.dumps(self.data, separators=(',', ':')) + '\n').encode())

    def put(self, stream, size, digest):
        if digest in self.blobs:
            check(self.blobs[digest][0] == size)
            return
        # Reserve space for two generations of the index, the reader and filesystem overhead.
        check(self.used + size + size // 100 + 4096 < LIMIT - 3 * PART)
        spans = []
        stream.seek(0)
        for start in range(0, max(size, 1), CHUNK):
            length = min(CHUNK, size - start)
            block = stream.read(length)
            check(len(block) == length)
            compressed = gzip.compress(block, compresslevel=3, mtime=0)
            check(len(compressed) <= PART)
            if self.current is None or self.current.tell() + len(compressed) > PART:
                self.close()
                self.n += 1
                self.current = part_path(self.folder, self.n).open('xb')
            spans.append([self.n, self.current.tell(), len(compressed)])
            self.current.write(compressed)
            self.used += len(compressed)
        self.blobs[digest] = [size, spans]

    def ingest(self, item, retry=False):
        key = self.key(item.fields)
        if key not in self.rows and item.fields.get('submission') and not item.fields.get('test'):
            orphan = (*key[:2], None)
            if orphan in self.rows:
                old = self.rows[orphan]
                expected = item.manifest.get('files', {})
                if all(expected.get(name) == digest for name, _, digest in old['files']):
                    self.rows[key] = self.rows.pop(orphan)
        old = self.rows.get(key)
        if old and old['files']:
            # Frozen run keys are immutable. An in-flight orphan can gain its ID later.
            old.update({k: v for k, v in item.fields.items() if v is not None})
            if not retry or not set(old['gaps']) - {'cache'} or not regular(item.tar):
                return
            current = item.manifest.get('files', {})
            if any(current.get(path) != digest for path, _, digest in old['files']):
                return
        gaps, files = Counter(), []
        row = dict(item.fields, gaps=gaps, files=files)
        if not regular(item.tar):
            gaps['no_tar'] += 1
            self.rows[key] = row
            return
        manifest = item.manifest
        hashes = manifest.get('files', {})
        try:
            if item.tar.stat().st_size > 2**30 + 32 * MIB:
                gaps['invalid_tar'] += 1
                if not old or not old['files']:
                    self.rows[key] = row
                return
            with tarfile.open(item.tar, 'r:') as tar:
                seen = set()
                for m in tar:
                    if m.isdir():
                        continue
                    if (not m.isfile() or m.sparse is not None or not 0 <= m.size <= 2**30
                            or m.name in seen or not safe_path(m.name)):
                        gaps['unsafe_member'] += 1
                        continue
                    seen.add(m.name)
                    kind = kind_for(m.name)
                    if not kind:
                        ext = Path(m.name).suffix.lower()
                        if ext in ('.pyc', '.olean') or '__pycache__' in m.name:
                            gaps['cache'] += 1
                        elif ext in ('.log', '.jsonl') or EXCLUDE.search(m.name):
                            gaps['excluded'] += 1
                        else:
                            subtype = ext[1:] if ext in ('.npz', '.npy', '.bin', '.gz', '.json') else 'other'
                            gaps['not_allowlisted_' + subtype] += 1
                        continue
                    expected = hashes.get(m.name)
                    if hashes and (not isinstance(expected, str) or not HEX.fullmatch(expected)):
                        gaps['manifest_mismatch'] += 1
                        continue
                    if (expected, m.name) in self.checked and self.blobs[expected][0] == m.size:
                        digest = expected
                    elif (expected, m.name) in self.rejected:
                        gaps[self.rejected[expected, m.name]] += 1
                        continue
                    else:
                        stream = tar.extractfile(m)
                        try:
                            digest = inspect_file(stream, m.name, m.size, kind)
                            issue = 'suspicious' if not digest else None
                        except (ValueError, OSError, EOFError, RuntimeError, tarfile.TarError,
                                zipfile.BadZipFile, zlib.error, OverflowError, RecursionError):
                            issue = 'invalid_format'
                        if issue:
                            issue += '_' + kind
                            gaps[issue] += 1
                            if expected:
                                self.rejected[expected, m.name] = issue
                            continue
                        if expected and digest != expected:
                            gaps['manifest_mismatch'] += 1
                            continue
                        self.put(stream, m.size, digest)
                        self.checked.add((digest, m.name))
                    files.append([m.name, m.mode & 0o777, digest])
                missing = len(hashes.keys() - seen)
                if missing:
                    gaps['missing_member'] += missing
        except (tarfile.TarError, EOFError):
            gaps['invalid_tar'] += 1
        if not gaps and files and HEX.fullmatch(manifest.get('archive_sha256', '')):
            row['archive_sha256'] = manifest['archive_sha256']
        if not files and not gaps:
            gaps['empty'] += 1
        if old:
            # Updating an index may add members, never discard a stored version.
            check(set(map(tuple, old['files'])) <= set(map(tuple, files)))
        self.rows[key] = row


def coverage(rows):
    counts, gaps = Counter(), Counter()
    for row in rows:
        counts['attempts'] += 1
        gaps.update(row['gaps'])
        if not row['gaps'].get('no_tar'):
            counts['present'] += 1
        if row['files']:
            counts['available'] += 1
            counts['files'] += len(row['files'])
            if not row['gaps']:
                counts['complete'] += 1
            elif set(row['gaps']) == {'cache'}:
                counts['cache_only'] += 1
            if not row.get('submission'):
                counts['no_submission_id'] += 1
    return dict(counts, gaps=gaps)


def build(retry=False):
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(not OUT.is_symlink())
    fd = os.open(OUT, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return export_locked(retry)
    finally:
        os.close(fd)


def export_locked(retry):
    pack = Pack(OUT)
    code = Path(__file__).read_text().split('# End of self-contained offline reader.')[0]
    atomic(OUT / 'restore.py', (code + "if __name__ == '__main__':\n    cli()\n").encode())
    queue, extra = [], Counter()
    for store in stores():
        counts = Counter()
        finals, tests = inventory(store, counts)
        if store.name == 'store-dual-ten':
            dual_copies(store, finals, tests, counts)
        extra.update({k: counts[k] for k in ('fallback', 'orphan_frozen', 'orphan_tests', 'unlinked_test_tars',
                                             'extra_tts', 'duplicate_tts')})
        if finals or tests:
            queue.append((store.name, finals, tests))
    check(queue)
    try:
        for phase, name in [(1, 'final'), (2, 'test')]:
            for group in queue:
                if not group[phase]:
                    continue
                # Commit the many small finals before a single near-GiB model.
                items = sorted(group[phase], key=lambda x: x.tar.stat().st_size if regular(x.tar) else 0)
                for i, item in enumerate(items, 1):
                    pack.ingest(item, retry)
                    if i % 500 == 0:
                        pack.checkpoint()
                        print(json.dumps(dict(store=group[0], phase=name, rows=i, packed_bytes=pack.used)), flush=True)
                pack.checkpoint()
                print(json.dumps(dict(store=group[0], phase=name, packed_bytes=pack.used,
                                      **coverage(pack.rows[pack.key(x.fields)] for x in group[phase]))), flush=True)
    finally:
        pack.close()
    data = load_index(OUT)
    rows = data['sources']
    summary = dict(final=coverage(r for r in rows if not r.get('test')),
                   test=coverage(r for r in rows if r.get('test')), inventory=extra,
                   runs=len({r['run'] for r in rows if r['run'] and r['files']}),
                   models=len({r['model'] for r in rows if r.get('model') and r['files']}),
                   **verify(OUT, data))
    by_store = {name: {kind: coverage(r for r in rows if r['store'] == name and bool(r.get('test')) == test)
                       for kind, test in (('final', False), ('test', True))}
                for name in sorted({r['store'] for r in rows})}
    atomic(OUT / 'summary.json', (json.dumps(dict(summary, stores=by_store), indent=2) + '\n').encode())
    return summary


if __name__ == '__main__':
    cli(build, OUT)
