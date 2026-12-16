"""Extract allowlisted development events. No model calls or network; see TRACES.md."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
STORES = ROOT / 'var/stores'
LEDGERS = ROOT / 'var/raw/tts/cost/usage'
OUT = ROOT / 'var/paper/traces'
MIB = 1024**2
MAX_FILE = 78*MIB
MAX_TOTAL = 2048*MIB
VERSION = 1
STORE = re.compile(r'store(?:-[a-z0-9-]+)?')
RUN = re.compile(r'dev-([a-z0-9.-]+)-\d{8}T\d{6}Z-[0-9a-f]{6}')
SUB = re.compile(r'[a-z0-9.-]+-\d{8}T\d{6}Z-[0-9a-f]{6}')
SHELL = ('Bash', 'command_execution', 'exec', 'exec_command', 'shell', 'mcp__workspace__exec')
EDITS = ('Write', 'Edit', 'MultiEdit', 'NotebookEdit', 'file_change', 'apply_patch')
TOOLS = (*SHELL, *EDITS, 'Read', 'Glob', 'Grep', 'TodoWrite', 'Task', 'TaskCreate', 'TaskGet', 'TaskList',
         'TaskUpdate', 'TaskOutput', 'TaskStop', 'BashOutput', 'KillShell', 'Agent', 'ToolSearch', 'Sleep',
         'WebFetch', 'WebSearch', 'web_search', 'todo_list', 'update_plan', 'write_stdin', 'ListMcpResourcesTool',
         'LS', 'ReadMcpResourceTool', 'ExitPlanMode', 'EnterPlanMode', 'AskUserQuestion', 'Skill',
         'SendMessage', 'CronCreate', 'CronDelete')
NAME_ONLY = ('other', 'SendMessage', 'CronCreate', 'CronDelete')
TEXT_ARGS = ('command', 'cmd', 'file_path', 'path', 'old_string', 'new_string', 'content', 'pattern', 'glob',
             'description', 'output_mode', 'notebook_path', 'new_source', 'cell_type', 'edit_mode', 'patch',
             'diff', 'workdir', 'cwd', 'chars', 'query', 'pages', 'type', 'subject', 'status', 'activeForm',
             'step', 'text', 'kind')
NUMBER_ARGS = ('timeout', 'timeout_seconds', 'max_output_chars', 'max_output_tokens', 'offset', 'limit', 'head_limit',
               '-A', '-B', '-C', 'context', 'yield_time_ms', 'seconds')
BOOL_ARGS = ('replace_all', 'run_in_background', 'multiline', '-i', '-n', 'block', 'completed')
TOKENS = ('input', 'output', 'cache_read', 'cache_write', 'reasoning', 'prompt')
PARAMS = {
    'command_execution': 'command', 'Bash': 'command description timeout run_in_background',
    'exec': 'command timeout_seconds max_output_chars', 'mcp__workspace__exec': 'command timeout_seconds max_output_chars',
    'exec_command': 'cmd workdir yield_time_ms max_output_tokens', 'shell': 'command cmd timeout workdir',
    'write_stdin': 'chars yield_time_ms max_output_tokens', 'file_change': 'changes', 'apply_patch': 'patch',
    'Write': 'file_path content', 'Edit': 'file_path old_string new_string replace_all', 'MultiEdit': 'file_path edits',
    'NotebookEdit': 'notebook_path new_source cell_type edit_mode',
    'Read': 'file_path limit offset pages', 'Glob': 'path pattern', 'LS': 'path',
    'Grep': 'pattern path glob type output_mode -A -B -C -i -n multiline offset head_limit context',
    'TodoWrite': 'todos', 'todo_list': 'items', 'update_plan': 'plan', 'ToolSearch': 'query',
    'web_search': 'query', 'WebSearch': 'query', 'Task': 'description run_in_background',
    'Agent': 'description run_in_background', 'TaskCreate': 'subject description activeForm',
    'TaskUpdate': 'subject description activeForm status', 'TaskOutput': 'block timeout', 'Sleep': 'seconds',
    # Permitted structure inside the five array arguments; no recursive object passthrough.
    'changes': 'path kind diff patch', 'edits': 'old_string new_string replace_all',
    'todos': 'content status activeForm', 'items': 'text completed status', 'plan': 'step status',
}
PARAMS = {name: frozenset(fields.split()) for name, fields in PARAMS.items()}


def number(x, minimum=0):
    if type(x) in (int, float) and minimum <= x < 10**15:
        return x


def count(x, minimum=0):
    if type(x) is int:
        return number(x, minimum)


def flag(x):
    return x if type(x) is bool else None


def enum(value, choices):
    return value if isinstance(value, str) and value in choices else None


def compact(data):
    return {k: v for k, v in data.items() if v is not None}


def obj(x):
    return x if isinstance(x, dict) else {}


def array(x):
    return x if isinstance(x, list) else []


def read(path):
    if path is None or path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * MIB:
        return {}
    try:
        return obj(json.loads(path.read_bytes()))
    except (OSError, ValueError, RecursionError):
        return {}


def dirs(path):
    if not path.is_symlink() and path.is_dir():
        return sorted(d for d in path.iterdir() if not d.is_symlink() and d.is_dir())
    return []


def files_in(run):
    files = {}

    def include(key, path):
        if not path.is_symlink() and path.is_file():
            files[key] = path

    for name in ('spec.json', 'develop_result.json', 'CANCELLED.json', 'cli.log', 'v6_conditions.json', 'relay.jsonl'):
        include(name, run / name)
    if not (run / 'task').is_symlink() and not (run / 'task/agent').is_symlink():
        for name in ('task/agent/codex_events.jsonl', 'task/agent/http_audit.jsonl'):
            include(name, run / name)
    atr = run / 'atr'
    if not atr.is_symlink():
        include('atr0', atr / 'events.jsonl')
    for n, folder in enumerate(dirs(atr), 1):
        if folder.name == 'bodies':
            continue
        path = folder / 'events.jsonl'
        include(f'atr{n}', path)
    return files


def lines(path, stats, source, limit=8*MIB):
    """Read at most one bounded record. Never log a parse error's message or data."""
    with path.open('rb') as stream:
        n = 0
        while raw := stream.readline(limit+1):
            n += 1
            if len(raw) > limit:
                while not raw.endswith(b'\n') and (raw := stream.readline(limit)):
                    pass
                stats[source+'_oversize'] += 1
                continue
            if not raw.lstrip().startswith(b'{'):
                stats[source+'_nonjson'] += 1
                continue
            try:
                event = json.loads(raw)
            except (ValueError, RecursionError):
                stats[source+'_malformed'] += 1
                continue
            if isinstance(event, dict):
                yield n, event


# Only call clean() on *visible*, explicitly selected text fields. A suspected
# nested transcript or credential drops the whole field, not the matching word.
FORBIDDEN = (
    'reasoning', 'thinking', '<think', '</think', 'chain_of_thought', 'chain-of-thought', 'signature',
    '<analysis', '</analysis', '<|', 'assistant to=', 'analysis to=', 'system message', 'developer message',
    'system prompt', 'developer prompt', '<system', '</system', '<developer', '</developer', 'instructions>',
    'system_prompt', 'developer_instructions', 'session_id', 'sessionid', 'session-key', 'session_key', 'thread_id',
    'trace_id', 'encrypted_content', 'tool_use_id', '"role"', "'role'", '"messages"', '"headers"', '"request"',
    "'messages'", "'headers'", "'request'", "'response'", 'tool_calls', 'request_id', '<tool_call', 'http/1', 'http/2',
    '"response"', 'api_error', 'response.output', 'item.completed', 'item.started', 'data: {', 'event: response',
    'authorization', 'bearer', 'cookie', 'private key', 'ssh-rsa', 'ssh-ed25519', 'password', 'passwd', 'secret',
    'api-key', 'apikey', 'api_key', 'access_key', 'access-key', 'accesskey', 'credential', 'ssh_auth_sock',
    'x-auth', 'oauth', 'jwt ', 'token', 'auth_key', 'auth-key', 'authkey', 'api key', 'passphrase', 'basic auth',
    'github_pat_', 'ghp_', 'gho_', 'ghs_', 'ghu_', 'ghr_', 'tai_pat_', 'xoxb-', 'xoxp-', 'xoxa-', 'sk-ant-', 'aiza',
    'user-agent:', 'content-type:', 'x-request-id', 'x-forwarded-', 'set-cookie', 'proxy=', 'base_url', 'endpoint=',
    '.woa.', '.internal', '.intranet', '.corp.', 'localhost', '.local:', 'fcgi:', '://', 'api.aihub', 'api.taiji',
    '/run/atr', '/proc/', '/environ', 'printenv', '/.ssh', '.netrc', '.env', '.npmrc', '/.config/', '/.aws/',
    '/var/log/', '/var/lib/docker/', 'ssh_', '-----end ', 'raw_response', 'raw_request', 'message_start',
    '/.claude', '/.codex', '/.cursor', 'cli.log', 'events.jsonl', 'codex_events.jsonl', 'agent-transcripts',
    'http_audit.jsonl', 'codex_home', 'git remote', 'git config', 'auth.json', 'agent-stores', '-----begin ',
    '%2f', '\\u002f', '\\x2f', '\\/', '\ufffd', '.bash_history', '.zsh_history', 'x-api-', 'request body',
    'response body', '思维链', '密钥', '令牌', '私钥', '系统提示词', '开发者消息', '签名',
)
SENSITIVE = re.compile(
    r'(?:^|[^\w])(?:sk-[a-z0-9_-]{8,}|akia[a-z0-9]{16}|asia[a-z0-9]{16}|eyj[a-z0-9_-]{8,}\.'
    r'|(?:auth|key(?!\s*=\s*lambda\s+[a-z_]\w*\s*:)|pwd|pass|pat|session|headers?)["\']?\s*[:=]\s*["\']?[a-z0-9_+./=-]{5,}'
    r'|(?:system|developer|analysis|assistant|user)\s*:|(?:http|https)/[12]\.[01]\s+\d{3}'
    r'|(?:\d{1,3}\.){3}\d{1,3}(?:\D|$)|\[(?:[a-f0-9]*:){2,}[a-f0-9]*\])')
EMAIL = re.compile(r'@[\w.-]{1,180}\.[a-z]{2,}')
PERSONAL = re.compile(r'(?i)(?:/(?:users|home|root|mnt|data/workspace|private|run/user|var/home|opt/users|export/home|scratch)'
                      r'(?=/|\b)|[a-z]:[\\/]|~\w*/)[^\s"\'`,;:()<>|{}\[\]]*')
# Opaque encodings, including base64, random identifiers and hex digests. Keep
# long numerical test results but do not rely solely on token prefixes.
OPAQUE = re.compile(r'[A-Za-z0-9_+-]{32,}={0,2}|[A-Za-z0-9+/]{64,}={0,2}')
UNSAFE_SHELL = re.compile(r'(?:^|[\n;|&\'"(`])\s*(?:/usr/bin/)?(?:env|set|export|declare|ps|history)(?=\s*(?:$|[\n;|&\'"`)]))')
CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ud800-\udfff]')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
PRIVATE_SPAN = re.compile(r'<(think|thinking|reasoning|analysis|system|developer)(?:\s[^>]*)?>', re.I)


def clean(value, stats, *, command=False):
    if not isinstance(value, str):
        return None
    text = CONTROL.sub('', ANSI.sub('', value) if '\x1b' in value else value)
    # Read results can end with a separate harness reminder; never keep it.
    cut = text.find('<system-reminder>')
    if cut >= 0:
        stats['removed_reminders'] += 1
        text = text[:cut]
    lower = text.lower()
    if ('\x00' in value or len(text) > MIB or any(part in lower for part in FORBIDDEN) or SENSITIVE.search(lower)
            or ('@' in lower and EMAIL.search(lower)) or (command and UNSAFE_SHELL.search(lower))):
        stats['redacted_fields'] += 1
        stats['redacted_chars'] += len(text)
        return None
    if '/' in text or '\\' in text:
        text, n = PERSONAL.subn('[path]', text)
        stats['path_masks'] += n
    text, n = OPAQUE.subn('[opaque]', text)
    stats['opaque_masks'] += n
    stats['visible_chars'] += len(text)
    return text


def arguments(data, stats, tool):
    out = {}
    if not public_block(obj(data)):
        stats['skipped_args'] += 1
        return out
    for k, v in obj(data).items():
        if k not in PARAMS.get(tool, ()):
            stats['skipped_args'] += 1
        elif k in TEXT_ARGS and isinstance(v, str):
            out[k] = clean(v, stats, command=k in ('command', 'cmd'))
        elif k in NUMBER_ARGS:
            out[k] = number(v)
        elif k in BOOL_ARGS:
            out[k] = flag(v)
        elif k in ('changes', 'edits', 'todos', 'items', 'plan') and isinstance(v, list):
            out[k] = [arguments(entry, stats, k) for entry in v if isinstance(entry, dict)]
        else:
            stats['skipped_args'] += 1
    return compact(out)


def json_obj(data):
    if isinstance(data, str):
        try:
            return obj(json.loads(data))
        except (ValueError, RecursionError):
            return {}
    return obj(data)


def public_block(block):
    return (block.get('role') not in ('system', 'developer') and not block.get('hidden')
            and block.get('type') not in ('thinking', 'reasoning', 'redacted_thinking', 'analysis', 'developer',
                                          'system', 'system_prompt', 'signature')
            and block.get('channel') in (None, 'final', 'commentary')
            and block.get('visibility') in (None, 'public', 'visible'))


def text_result(data, stats):
    if isinstance(data, str):
        return clean(data, stats)
    texts = []
    for part in array(data):
        if obj(part).get('type') == 'text' and public_block(part) and isinstance(part.get('text'), str):
            texts.append(part['text'])
        else:
            stats['skipped_blocks'] += 1
    return clean('\n'.join(texts), stats) if texts else None


def duration(event):
    n = number(event.get('duration_ms', event.get('durationMs')))
    if n is not None:
        return n / 1000
    return number(event.get('duration_seconds'))


def cli_usage(data):
    keys = dict(input_tokens='input', output_tokens='output', cache_read_input_tokens='cache_read',
                cache_creation_input_tokens='cache_write', cached_input_tokens='cache_read',
                reasoning_output_tokens='reasoning', reasoning_tokens='reasoning')
    values = compact({v: count(data[k]) for k, v in keys.items() if k in data})
    for detail, field, target in (('input_tokens_details', 'cached_tokens', 'cache_read'),
                                  ('output_tokens_details', 'reasoning_tokens', 'reasoning')):
        n = count(obj(data.get(detail)).get(field))
        if n is not None:
            values[target] = n
    return values


RECONNECT = re.compile(r'^Reconnecting\.{0,3}\s*(\d{1,5})/(\d{1,5})')
SUBMIT = re.compile(r'\bsubmit\s+--(test|final|status)\b')
SHELL_EDIT = re.compile(r'<<[-\w\s\'"]{1,40}>|>\s*[\w./-]+\s*<<|\b(?:apply_patch|tee|write_text|write_bytes)\b'
                        r'|\bsed\s+-i|\bopen\([^)\n]{0,160},\s*[\'"][wa]')
SHELL_TEST = re.compile(r'\b(?:pytest|unittest|verify|check\w*\.py|test\w*\.py|run\.sh|validate|ctest)\b')
SHELL_BUILD = re.compile(r'\b(?:gcc|g\+\+|clang|make|cmake|cargo|rustc|gfortran|nvcc|ninja|build\.sh)')
CALL_STATES = ('completed', 'failed', 'error', 'declined', 'in_progress', 'success', 'succeeded', 'cancelled',
               'interrupted', 'aborted', 'timed_out')


def action_kind(tool, args):
    if tool in EDITS:
        return 'edit'
    if tool not in SHELL:
        return 'tool'
    cmd = args.get('command') or args.get('cmd') or ''
    if m := SUBMIT.search(cmd):
        return 'submit_'+m[1]
    if SHELL_EDIT.search(cmd):
        return 'shell_edit'
    if SHELL_TEST.search(cmd):
        return 'local_test'
    if SHELL_BUILD.search(cmd):
        return 'build'
    return 'shell'


def cli_timestamp(event):
    x = event.get('timestamp', event.get('ts'))
    if number(x) is not None:
        return x / 1000 if x >= 10**12 else x
    if isinstance(x, str) and len(x) <= 40:
        try:
            parsed = datetime.fromisoformat(x.replace('Z', '+00:00'))
            if parsed.tzinfo:
                return parsed.timestamp()
        except (ValueError, OverflowError, OSError):
            pass


class Cli:
    """Translate the public event stream, not the conversation or controller log."""

    def __init__(self, stats):
        self.stats = stats
        self.pending = {}
        self.serial = 0
        self.last = None
        self.first_t = None
        self.t = None
        self.private_end = None
        self.needs_args = set()

    def parse(self, path):
        for n, event in lines(path, self.stats, 'cli'):
            x = cli_timestamp(event)
            if self.first_t is None:
                self.first_t = x
            self.t = relative(x, self.first_t)
            for row in self.select(event):
                row.update(line=n, clock='first_cli_time', t_s=self.t,
                           timing='recorded' if self.t is not None else 'missing')
                yield row
        self.stats['open_tools'] += len(self.pending)

    def answer(self, value, phase):
        if isinstance(value, str):
            if self.private_end:
                if self.private_end in value.lower():
                    self.private_end = None
                self.stats['omitted_answers'] += 1
                return
            if match := PRIVATE_SPAN.search(value):
                close = '</'+match[1].lower()+'>'
                if close not in value[match.end():].lower():
                    self.private_end = close
                self.stats['omitted_answers'] += 1
                return
        text = clean(value, self.stats)
        if not text:
            self.stats['omitted_answers'] += 1
            return
        if phase == 'result' and text == self.last:
            self.stats['duplicate_finals'] += 1
            return
        self.last = text
        yield dict(type='answer', phase=phase, text=text)

    def call(self, key, name, data):
        tool = enum(name, TOOLS) or 'other'
        if tool == 'other':
            self.stats['unknown_tools'] += 1
        prev = self.stats['redacted_fields'] + self.stats['path_masks']
        args = arguments(data, self.stats, tool)
        blocked = (tool in NAME_ONLY or self.stats['redacted_fields'] + self.stats['path_masks'] > prev or
                   (tool in SHELL and not (args.get('command') or args.get('cmd'))))
        if (tool in SHELL and not (obj(data).get('command') or obj(data).get('cmd'))
                or tool == 'file_change' and not obj(data).get('changes')):
            self.needs_args.add(key)
        self.serial += 1
        if key in self.pending:
            self.stats['open_tools'] += 1
        self.pending[key] = (self.serial, tool, blocked, self.t)
        row = dict(type='tool', call=self.serial, tool=tool, args=args, action=action_kind(tool, args))
        if tool == 'file_change':
            changes = array(args.get('changes'))
            row['change_content'] = ('diff' if any('diff' in c or 'patch' in c for c in changes)
                                     else 'paths_only' if changes else 'missing')
        if blocked:
            row['limited'] = True
        return row

    def finish(self, key, data, text):
        self.needs_args.discard(key)
        n, tool, blocked, t = self.pending.pop(key, (None, None, True, None))
        if n is None:
            self.stats['orphan_results'] += 1
        status = enum(data.get('status'), CALL_STATES)
        code = count(data.get('exit_code'), -65536)
        failed = flag(data.get('is_error'))
        if failed is None and code is not None:
            failed = code != 0
        if failed is None and status in ('error', 'failed', 'declined', 'timed_out'):
            failed = True
        elapsed = duration(data)
        basis = 'recorded' if elapsed is not None else 'missing'
        if elapsed is None and t is not None and self.t is not None and self.t > t:
            elapsed, basis = relative(self.t, t), 'cli_span_estimate'
        output = text_result(text, self.stats) if not blocked else None
        if output is None and text is not None:
            self.stats['omitted_outputs'] += 1
        row = dict(type='tool_result', call=n, tool=tool, status=status, exit_code=code, failed=failed,
                   duration_s=elapsed, duration_timing=basis)
        if output is not None:
            row['output'] = output
        for k in ('timed_out', 'output_truncated'):
            if flag(data.get(k)) is not None:
                row[k] = data[k]
        return row

    def codex(self, event):
        kind = event.get('type')
        item = obj(event.get('item'))
        name = item.get('type')
        if not public_block(item):
            self.stats['skipped_blocks'] += 1
            return
        if name == 'agent_message' and kind == 'item.completed' and item.get('role') in (None, 'assistant'):
            phase = item.get('phase')
            if phase in (None, 'commentary', 'final_answer'):
                yield from self.answer(item.get('text'), phase or 'message')
            else:
                self.stats['skipped_blocks'] += 1
            return
        if name not in ('command_execution', 'file_change', 'mcp_tool_call', 'web_search', 'todo_list',
                        'dynamic_tool_call', 'function_call', 'custom_tool_call'):
            self.stats['skipped_blocks'] += 1
            return
        key = ('codex', item.get('id') if isinstance(item.get('id'), str) else None)
        if name == 'command_execution':
            data = {'command': item.get('command')}
        elif name == 'file_change':
            data = {'changes': item.get('changes')}
        elif name == 'todo_list':
            data = {'items': item.get('items')}
        elif name == 'web_search':
            data = {'query': item.get('query')}
        else:
            name = item.get('tool') or item.get('name')
            data = json_obj(item.get('arguments'))
            if name == 'apply_patch' and isinstance(item.get('input'), str):
                data = {'patch': item['input']}
        if kind == 'item.started' or key not in self.pending:
            yield self.call(key, name, data)
        elif key in self.needs_args and name == self.pending[key][1]:
            n, tool, _, t = self.pending[key]
            masks = self.stats['redacted_fields'] + self.stats['path_masks']
            args = arguments(data, self.stats, tool)
            if args and any(args.values()):
                blocked = self.stats['redacted_fields'] + self.stats['path_masks'] > masks
                self.pending[key] = (n, tool, blocked, t)
                self.needs_args.discard(key)
                yield dict(type='tool_update', call=n, tool=tool, args=args)
        elif name == 'todo_list':
            yield dict(type='tool_update', call=self.pending[key][0], tool=name, args=arguments(data, self.stats, name))
        if kind != 'item.completed':
            return
        details = item
        text = item.get('aggregated_output')
        if item.get('type') == 'mcp_tool_call':
            # Legacy workspace.exec returns a JSON envelope *inside* a text
            # block. Never copy the envelope (it also has host metadata).
            details = {'status': item.get('status')}
            for part in array(obj(item.get('result')).get('content')):
                if obj(part).get('type') == 'text' and public_block(part):
                    mcp = json_obj(part.get('text'))
                    if 'output' in mcp:
                        details.update({k: mcp.get(k) for k in ('timed_out', 'exit_code', 'output_truncated')})
                        text = mcp.get('output')
                        break
        yield self.finish(key, details, text)

    def select(self, event):
        kind = event.get('type')
        if kind == 'system' and event.get('subtype') == 'api_retry':
            # A count-only retry notice. No system text or diagnostic.
            delay = number(event.get('retry_delay_ms'))
            yield dict(type='retry', layer='cli', attempt=count(event.get('attempt')),
                       limit=count(event.get('max_retries')), status=count(event.get('error_status')),
                       wait_s=delay/1000 if delay is not None else None)
        elif not public_block(event) or event.get('role') not in (None, 'assistant', 'user'):
            self.stats['skipped_events'] += 1
        elif kind in ('item.started', 'item.updated', 'item.completed'):
            yield from self.codex(event)
        elif kind in ('turn.completed', 'turn.failed'):
            yield dict(type='turn', status='completed' if kind == 'turn.completed' else 'failed',
                       usage=cli_usage(obj(event.get('usage'))))
        elif kind == 'error':
            msg = event.get('message')
            if isinstance(msg, str) and (match := RECONNECT.match(msg)):
                yield dict(type='retry', layer='cli', attempt=int(match[1]), limit=int(match[2]))
            else:
                self.stats['cli_errors'] += 1
        elif kind in ('assistant', 'user'):
            msg = obj(event.get('message'))
            if (not public_block(msg) or msg.get('role') not in (None, kind) or event.get('role') not in (None, kind)
                    or event.get('isMeta') or event.get('isSynthetic')):
                self.stats['skipped_events'] += 1
                return
            if kind == 'assistant' and isinstance(msg.get('content'), str):
                yield from self.answer(msg['content'], 'message')
            for part in array(msg.get('content')):
                block = obj(part)
                if not public_block(block):
                    self.stats['skipped_blocks'] += 1
                    continue
                k = block.get('type')
                if kind == 'assistant' and k == 'text':
                    yield from self.answer(block.get('text'), 'message')
                elif kind == 'assistant' and k == 'tool_use':
                    uid = block.get('id')
                    key = ('claude', uid if isinstance(uid, str) else None)
                    yield self.call(key, block.get('name'), block.get('input'))
                elif kind == 'user' and k == 'tool_result':
                    uid = block.get('tool_use_id')
                    key = ('claude', uid if isinstance(uid, str) else None)
                    elapsed = duration(obj(event.get('tool_use_result')))
                    meta = block
                    if elapsed is not None and duration(block) is None and len(msg['content']) == 1:
                        meta = dict(block, duration_seconds=elapsed)
                    yield self.finish(key, meta, block.get('content'))
                else:
                    self.stats['skipped_blocks'] += 1
        elif kind == 'result':
            ok = event.get('subtype') == 'success' and event.get('is_error') is not True
            if ok and isinstance(event.get('result'), str):
                yield from self.answer(event['result'], 'result')
            yield dict(type='turn', status='completed' if ok else 'failed',
                       usage=cli_usage(obj(event.get('usage'))), duration_s=duration(event),
                       turns=count(event.get('num_turns')))
        else:
            self.stats['skipped_events'] += 1


OUTCOMES = ('ok', 'error', 'failed', 'timeout', 'truncated', 'incomplete', 'interrupted', 'cancelled',
            'refused', 'http_error', 'transport_error', 'api_error', 'network_error', 'rate_limit', 'empty',
            'end_turn', 'length', 'success', 'rejected', 'unknown', 'unusable', 'aborted')


def usage(call):
    u = obj(call.get('usage'))
    values = compact({k: count(u.get(k)) for k in TOKENS})
    present = array(u.get('present'))
    if present:
        values['present'] = [k for k in TOKENS if k in present]
    for k in ('reported', 'input_excludes_cache'):
        if flag(u.get(k)) is not None:
            values[k] = u[k]
    if count(call.get('long_write')) is not None:
        values['long_write'] = call['long_write']
    return values or None


def response(row):
    return compact(dict(
        status=count(row.get('status')), outcome=enum(row.get('outcome'), OUTCOMES),
        elapsed_ms=number(row.get('duration_ms')), usage=usage(row),
        final_frame=flag(row.get('final_frame')), provisional_only=flag(row.get('provisional_only'))))


def ledger_calls(data):
    calls = []
    for row in array(data.get('calls')):
        if isinstance(row, dict):
            calls.append(dict(start=number(row.get('start')), end=number(row.get('end')), **response(row)))
    calls.extend(dict(start=t, end=None) for t in array(data.get('unmatched')) if number(t) is not None)
    return calls


# Old ATR records have very large trailing context metadata. The first few
# fixed scalar fields suffice for a request; never materialise that tail.
KIND = re.compile(rb'"kind"\s*:\s*"(request|response|progress)"')
TRACE = re.compile(rb'"trace_id"\s*:\s*"([0-9a-fA-F-]{6,80})"')
TS = re.compile(rb'"ts"\s*:\s*(\d+(?:\.\d+)?)(?=[,} ])')


def atr_rows(path, stats):
    with path.open('rb', buffering=MIB) as stream:
        while prefix := stream.readline(1024):
            match = KIND.search(prefix, 0, 128)
            kind = match[1] if match else b''
            tid, ts = TRACE.search(prefix), TS.search(prefix)
            if kind == b'progress' or (kind == b'request' and tid and ts):
                if kind == b'request':
                    yield 'request', tid[1], number(float(ts[1])), {}
                while not prefix.endswith(b'\n') and (prefix := stream.readline(MIB)):
                    pass
                continue
            if not prefix.endswith(b'\n'):
                tail = stream.readline(32*MIB)
                if len(tail) == 32*MIB and not tail.endswith(b'\n'):
                    stats['atr_oversize'] += 1
                    while (tail := stream.readline(MIB)) and not tail.endswith(b'\n'):
                        pass
                    continue
                prefix += tail
            try:
                row = obj(json.loads(prefix))
            except (RecursionError, ValueError):
                stats['atr_malformed'] += 1
                continue
            kind = row.get('kind')
            if kind not in ('request', 'response'):
                continue
            trace = row.get('trace_id')
            # Join locally, never persist the transport ID.
            key = trace.encode(errors='replace') if isinstance(trace, str) and len(trace) <= 120 else None
            yield kind, key, number(row.get('ts')), response(row) if kind == 'response' else {}


def atr_calls(path, stats):
    pending, calls = {}, []
    for kind, key, t, fields in atr_rows(path, stats):
        if kind == 'request':
            call = dict(start=t, end=None)
            calls.append(call)
            if key:
                if key in pending:
                    stats['atr_duplicate_id'] += 1
                pending[key] = call
        else:
            call = pending.pop(key, None)
            if call is None:
                call = dict(start=None)
                calls.append(call)
            call.update(end=t, **fields)
    return calls


def audit_calls(path, stats):
    calls, attempts, retries = [], {}, []
    retry = False
    for _, row in lines(path, stats, 'audit'):
        t, k, n = number(row.get('at_monotonic')), row.get('kind'), count(row.get('attempt'))
        if k == 'http_attempt':
            call = dict(start=t, end=None)
            if retry and calls:
                call.update(retry_of=len(calls), retry_basis='audit')
            retry = False
            calls.append(call)
            attempts[n] = call
        elif k == 'http_response' and n in attempts:
            attempts[n].update(end=t, status=count(row.get('status')))
        elif k == 'retry':
            retry = True
            retries.append(dict(at=t, type='retry', layer='audit', attempt=count(row.get('retry')),
                                wait_s=number(row.get('delay')), status=count(row.get('status')), after=len(calls)))
        elif k in ('incomplete_response', 'failed_response', 'rejected_tool') and calls:
            calls[-1]['outcome'] = k.split('_')[0]
            if k == 'incomplete_response':
                calls[-1]['usage'] = cli_usage(obj(row.get('usage'))) or None
        elif k in ('error', 'transport_error') and calls:
            calls[-1].setdefault('outcome', 'error')
    return calls, retries


def relay_retries(path, stats):
    for _, row in lines(path, stats, 'relay'):
        k = row.get('event')
        if k in ('rate_limit_retry', 'rate_limit_gave_up', 'relay_error'):
            yield dict(at=number(row.get('time')), type='retry' if k == 'rate_limit_retry' else 'retry_end',
                       layer='relay', attempt=count(row.get('attempt', row.get('attempts'))),
                       wait_s=number(row.get('wait_s')), waited_s=number(row.get('waited_s')),
                       status=count(row.get('status')), gave_up=k == 'rate_limit_gave_up')


def relative(t, start):
    return round(t - start, 6) if t is not None and start is not None else None


def request_events(files, ledger, stats):
    calls, retries = [], []
    atr = [v for k, v in files.items() if k.startswith('atr')]
    source = None
    if len(atr) == 1 and ledger:
        meta = read(ledger)
        signature = array(meta.get('fingerprint'))
        st = atr[0].stat()
        if signature[-2:] == [st.st_size, st.st_mtime_ns]:
            calls = ledger_calls(meta)
            if calls:
                source = 'ledger'
    if not calls and atr:
        for path in atr:
            calls.extend(atr_calls(path, stats))
        source = 'atr'
    if not calls and 'task/agent/http_audit.jsonl' in files:
        calls, retries = audit_calls(files['task/agent/http_audit.jsonl'], stats)
        source = 'audit'
    if 'relay.jsonl' in files:
        retries.extend(relay_retries(files['relay.jsonl'], stats))
    if not source and not retries:
        return
    if source != 'audit':
        calls.sort(key=lambda c: c['start'] if c['start'] is not None else c['end'] or math.inf)
    starts = [(c['start'], i) for i, c in enumerate(calls, 1) if c['start'] is not None]
    starts.sort()
    base = starts[0][0] if starts else None
    for r in retries:
        if (r['type'] == 'retry' and r['layer'] == 'relay' and r['at'] is not None
                and r['wait_s'] is not None and starts):
            # Relay and ATR have no shared ID. Only propose a link if both
            # timestamps agree and no second candidate is in the window.
            expected = r['at'] + r['wait_s']
            ix = bisect_left(starts, (expected - .1, 0))
            if (ix < len(starts) and starts[ix][0] <= expected + 1 and
                    (ix+1 == len(starts) or starts[ix+1][0] > expected+1)):
                j = starts[ix][1]
                before = calls[j-2] if j > 1 else {}
                if (before.get('end') is not None and abs(before['end']-r['at']) <= 1
                        and (r['status'] is None or before.get('status') == r['status'])):
                    calls[j-1].update(retry_of=j-1, retry_basis='relay_time_estimate')
                    r.update(after=j-1, link='estimated')
    for n, c in enumerate(calls, 1):
        start, end = c.pop('start'), c.pop('end')
        elapsed = c.pop('elapsed_ms', None)
        basis = 'recorded' if start is not None and base is not None else 'missing'
        dt = elapsed/1000 if elapsed is not None else relative(end, start)
        if dt is not None and dt < 0:
            dt = None
        if n > 1 and 'retry_basis' not in c and source != 'audit':
            prev = calls[n-2]
            if ((prev.get('status') or 0) >= 400 or
                    prev.get('outcome') in ('error', 'failed', 'truncated', 'http_error', 'timeout')):
                c.update(retry_of=n-1, retry_basis='after_failure_estimate')
        yield dict(type='request', source=source, n=n, start_s=relative(start, base), end_s=relative(end, base),
                   clock='first_request', timing=basis, duration_s=dt, retry_basis=c.get('retry_basis', 'unknown'),
                   retry_of=c.get('retry_of'), status=c.get('status'), outcome=c.get('outcome'), usage=c.get('usage'),
                   response_seen=end is not None or c.get('status') is not None,
                   **{k: c[k] for k in ('final_frame', 'provisional_only') if k in c})
    for r in retries:
        t = relative(r.pop('at'), base)
        yield dict(clock='first_request', t_s=t, timing='recorded' if t is not None else 'missing', **compact(r))


def encode(row):
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode()


def write_gz(dest, events):
    """Write a complete new inode (the archive may hard-link an older one)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name('.'+dest.name+'.tmp')
    try:
        with tmp.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0,
                                                     compresslevel=4) as gz:
            for row in events:
                gz.write(encode(row))
                if stream.tell() >= MAX_FILE:
                    raise ValueError('trace file budget')
        if tmp.stat().st_size >= MAX_FILE:
            raise ValueError('trace file budget')
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def stamp(files):
    # Metadata only. No hashes of messages, identities, or private content.
    data = []
    for k, path in sorted(files.items()):
        st = path.stat()
        data.append((k, st.st_size, st.st_mtime_ns))
    return hashlib.sha256(encode([VERSION, data])).hexdigest()[:24]


def local_runs():
    for store in dirs(STORES):
        if not STORE.fullmatch(store.name):
            continue
        for run in dirs(store / 'dev-runs'):
            if RUN.fullmatch(run.name):
                yield store, run


def numeric_paths(store, run, files):
    sources = {k: v for k, v in files.items()
               if k.startswith('atr') or k in ('relay.jsonl', 'task/agent/http_audit.jsonl')}
    ledger = LEDGERS / (run.name + '.json')
    if not ledger.is_symlink() and ledger.is_file():
        sources['ledger'] = ledger
    dest = OUT / '.numeric' / store.name / (run.name + '.jsonl.gz')
    key = stamp(sources)
    if 'task/agent/http_audit.jsonl' in files:
        key = 'audit2-'+key
    return dest, sources.get('ledger'), key


def numeric():
    """Optional first pass: only compact, already projected request metrics."""
    totals = Counter()
    used = disk_used()
    for store, run in local_runs():
        files = files_in(run)
        dest, ledger, key = numeric_paths(store, run, files)
        stats = Counter()
        if dest.exists():
            with gzip.open(dest, 'rb') as f:
                if obj(json.loads(f.readline())).get('key') == key:
                    totals['reused'] += 1
                    continue
        if used + MAX_FILE >= MAX_TOTAL:
            raise ValueError('total trace budget')
        rows = list(request_events(files, ledger, stats))
        write_gz(dest, [dict(key=key, counts=stats), *rows])
        used += dest.stat().st_size
        totals.update(stats)
        totals['runs'] += 1
        totals['bytes'] += dest.stat().st_size
        totals.update(row.get('source', row['type']) for row in rows)
        totals['missing_time'] += sum(r['timing'] == 'missing' for r in rows)
        totals['missing_usage'] += sum(r['type'] == 'request' and not r.get('usage') for r in rows)
        if totals['runs'] % 50 == 0:
            print(json.dumps(totals), flush=True)
    print(json.dumps(totals), flush=True)


MODELS = ('claude-opus-5-5', 'deepseek-v4-pro', 'deepseek-flash', 'hy4-preview', 'minimax-m3.1-flash', 'minimax-m4',
          'kimi-k3.1-pro', 'step-5-preview', 'gpt-6.1-sol', 'gpt-6.2-sol', 'gpt-6-astra', 'gemini-4-argon',
          'hy4', 'qwen3.8-max', 'qwen3.8-max-0902', 'qwen4-max', 'intern-s2', 'glm-5.4', 'glm-5.3')
HARNESS = ('claude', 'codex', 'dsh', 'antigravity', 'step')
STATUSES = ('invalid_submission', 'frozen', 'graded', 'unmeasured', 'ok', 'verification_completed', 'running',
            'evaluation_error', 'deadline_during_evaluation', 'refused_no_time', 'refused_attempt_ended',
            'snapshot_failed', 'failed', 'error', 'cancelled', 'timeout', 'scored', 'partial', 'completed',
            'not_evaluated', 'unavailable', 'aborted', 'invalid', 'infrastructure_error', 'valid', 'success',
            'not_scored', 'under_review', 'ineligible', 'unscored', 'disqualified', 'needs_baseline')
STOPS = ('turn_completed', 'formal_submission', 'development_deadline', 'harness_exited', 'controller_error',
         'codex_process_exited', 'runner_cancelled', 'infrastructure_error', 'deadline', 'job_failed')
SCHEMA = {
    'version': VERSION,
    'run_key': ['store', 'run'],
    'order': ['run', 'request records, transport retries', 'CLI in file order', 'tests/final', 'end'],
    'join': {'tool': 'call (local to run)', 'request': 'n (local to run)', 'test': 'n (local to run)',
             'external': ['store', 'submission']},
    'time_unit': 'seconds',
    'clocks': {'development': 'harness elapsed time', 'first_request': 'first recorded request start',
               'first_cli_time': 'first timestamped CLI record, if any'},
    'records': {
        'run': 'identity, protocol, setting, state, provenance',
        'request': 'n, source, start_s, end_s, duration_s, status, outcome, retry_basis, retry_of, usage',
        'retry': 'layer, attempt, optional wait_s/status; after is the preceding request (if linked)',
        'retry_end': 'relay termination, gave_up',
        'answer': 'phase and visible text',
        'tool': 'call, tool, args, action',
        'tool_update': 'call, tool, args',
        'tool_result': 'call, tool, optional output, status, exit_code, failed, duration_s, duration_timing',
        'turn': 'CLI terminal summary; do not add its usage to per-request counts',
        'test': 'n, requested_s, finished_s, duration_s, timing, status, public_score, ready_by_end',
        'final': 't_s, timing',
        'end': 'development and submission outcomes; no recalculation of grades',
    },
    'token_counts': [*TOKENS, 'long_write'],
    'tool_names': [*TOOLS, 'other'],
    'argument_fields': [*TEXT_ARGS, *NUMBER_ARGS, *BOOL_ARGS, 'changes', 'edits', 'todos', 'items', 'plan'],
    'arguments_by_tool': {k: sorted(v) for k, v in PARAMS.items()},
    'missing': 'null/absent means not observed, not zero',
}


def submissions(store):
    """Link only via the store's explicit dev_run foreign key."""
    links = defaultdict(list)
    for sub in dirs(store / 'submissions'):
        if not SUB.fullmatch(sub.name):
            continue
        path = sub / 'meta.json'
        row = read(path)
        run = row.get('dev_run')
        if (row.get('origin') in ('agent', None) and row.get('id') == sub.name and isinstance(run, str) and RUN.fullmatch(run)
                and row.get('task') == RUN.fullmatch(run)[1]):
            links[run].append(path)
    return links


def describe(store, run, files, links):
    result = read(files.get('develop_result.json'))
    spec = read(files.get('spec.json'))
    conditions = read(files.get('v6_conditions.json'))
    metas = [read(path) for path in links]
    sub = metas[0] if metas else {}
    if not result:
        result = obj(sub.get('development'))
    if 'CANCELLED.json' in files:
        state = 'cancelled'
    elif result or sub.get('status') in STATUSES:
        state = 'finished'
    elif files:
        state = 'unfinished'
    else:
        state = 'no_start_record'
    task = RUN.fullmatch(run.name)[1]
    model = enum(sub.get('model'), MODELS) or enum(spec.get('model'), MODELS)
    cli = ('native' if 'cli.log' in files else 'legacy' if 'task/agent/codex_events.jsonl' in files else None)
    protocol = sub.get('protocol') or result.get('protocol') or conditions.get('protocol') or spec.get('protocol')
    protocol = protocol if isinstance(protocol, str) and re.fullmatch(r'v\d{1,2}(?:\.\d{1,2})?', protocol) else None
    # arena.cli uses v4 for the pre-versioned workspace controller. All
    # protocols using that controller predate iterative public feedback.
    default_protocol = cli == 'legacy' and protocol is None
    if default_protocol:
        protocol = 'v4'
    setting = sub.get('setting') or result.get('setting') or conditions.get('setting') or spec.get('setting')
    setting = enum(setting, ('single', 'iterative'))
    implicit = setting is None and protocol in ('v4', 'v5', 'v5.1', 'v6', 'v6.1')
    harness = enum(result.get('harness') or conditions.get('harness'), HARNESS)
    if cli == 'legacy':
        harness = 'codex'
    fixture = ((cli == 'legacy' and spec.get('smoke') is True)
               or obj(conditions.get('route')).get('script') is True)
    header = dict(version=VERSION, store=store.name, run=run.name, task=task, model=model,
                  protocol=protocol, default_protocol=default_protocol,
                  setting='single' if implicit else setting, legacy_default=implicit,
                  submission=links[0].parent.name if links else None, harness=harness, state=state,
                  smoke=flag(sub.get('smoke', spec.get('smoke'))), fixture=fixture, cli=cli,
                  budget_s=number(conditions.get('development_seconds') or spec.get('development_seconds')),
                  has_result='develop_result.json' in files, has_spec='spec.json' in files)
    if len(links) > 1:
        header['other_submissions'] = [p.parent.name for p in links[1:]]
    stop = enum(result.get('agent_stop_reason'), STOPS)
    if not stop and result.get('reason') == 'job_failed':
        stop = 'job_failed'
    end = dict(development_s=number(result.get('development_seconds')), task_status=enum(result.get('task_status'), STATUSES),
               stop=stop, exit_code=count(result.get('exit_code'), -65536), eligible=flag(result.get('agent_eligible')),
               frozen=flag(result.get('source_frozen')), http_attempts=count(result.get('http_attempts')),
               submission_status=enum(sub.get('status'), STATUSES), grade_status=enum(sub.get('score_status'), STATUSES))
    return header, end, result


def test_dirs(run):
    return {int(folder.name[5:]): folder for folder in dirs(run / 'evaluations')
            if re.fullmatch(r'test-\d{1,6}', folder.name)}


def test_events(result, folders):
    end = number(result.get('development_seconds'))
    seen = set()
    for row in array(result.get('evaluations')):
        kind = obj(row).get('kind')
        if kind == 'final':
            t = number(row.get('at_seconds'))
            yield dict(type='final', clock='development', t_s=t, timing='recorded' if t is not None else 'missing')
        elif kind == 'test':
            n = count(row.get('n'))
            seen.add(n)
            start = number(row.get('requested_at_seconds'))
            finish = number(row.get('finished_at_seconds'))
            span = relative(finish, start)
            timing = ('recorded' if span is not None and span >= 0 else
                      'missing' if start is None and finish is None else 'partial')
            ready = finish <= end if finish is not None and end is not None else None
            yield dict(type='test', n=n, test=folders[n].name if n in folders else None,
                       clock='development', timing=timing, requested_s=start, finished_s=finish,
                       duration_s=number(span), ready_by_end=ready, status=enum(row.get('status'), STATUSES),
                       public_score=number(row.get('score')), cases=count(row.get('cases')), files=count(row.get('files')),
                       snapshot_dir=n in folders, exit_code=count(row.get('exit_code'), -65536))
    for n in sorted(folders.keys() - seen):
        # Interrupted runs can leave test reports without any elapsed times.
        base = folders[n] / 'report'
        report = read(base/'report.json') if not base.is_symlink() else {}
        yield dict(type='test', n=n, test=folders[n].name, clock='development', timing='missing',
                   requested_s=None, finished_s=None,
                   duration_s=None, ready_by_end=None, status=enum(report.get('status'), STATUSES),
                   public_score=number(report.get('score')), snapshot_dir=True, directory_only=True)


def requests_for(cache, ledger, key, files, stats):
    if not cache.is_symlink() and cache.is_file():
        with gzip.open(cache, 'rb') as stream:
            header = json.loads(stream.readline())
            if header.get('key') == key:
                for name, n in obj(header.get('counts')).items():
                    if name in ('atr_duplicate_id', 'atr_malformed', 'atr_oversize', 'audit_nonjson',
                                'audit_malformed', 'audit_oversize', 'relay_nonjson', 'relay_malformed',
                                'relay_oversize') and count(n) is not None:
                        stats[name] += n
                for line in stream:
                    yield json.loads(line)
                return
    yield from request_events(files, ledger, stats)


def project_usage(event):
    # Some generations materialised unreported cache/reasoning fields as
    # zeroes. Prefer the recorder's explicit list when it exists.
    u = obj(event.get('usage'))
    present = array(u.get('present'))
    keep = compact({k: count(u.get(k)) for k in (*TOKENS, 'long_write')
                    if not present or k in present or k in ('prompt', 'long_write')})
    keep.update(compact({k: flag(u.get(k)) for k in ('reported', 'input_excludes_cache')}))
    return keep or None


def count_event(row, stats):
    k = row['type']
    stats['events'] += 1
    stats[k] += 1
    if k == 'request':
        stats[row['source']+'_requests'] += 1
        stats['requests_timed'] += row.get('start_s') is not None
        stats['responses'] += row['response_seen']
        stats['requests_with_status'] += row.get('status') is not None
        stats['retry_links_estimated'] += row['retry_basis'].endswith('estimate')
        u = obj(row.get('usage'))
        if u.get('reported') is not False and 'input' in u and 'output' in u:
            stats['requests_with_usage'] += 1
            for field in TOKENS:
                if field in u:
                    stats[field+'_tokens'] += u[field]
                    stats[field+'_reported'] += 1
    elif k == 'tool':
        stats['tool_'+row['tool']] += 1
        stats['commands'] += row['tool'] in SHELL
        stats['commands_visible'] += bool(row['args'].get('command') or row['args'].get('cmd'))
        stats['commands_timed'] += row['tool'] in SHELL and row.get('t_s') is not None
        stats['edits'] += row['tool'] in EDITS
        stats['shell_edits_estimated'] += row['action'] == 'shell_edit'
        stats['local_tests_estimated'] += row['action'] == 'local_test'
        stats['submit_tests'] += row['action'] == 'submit_test'
        stats['path_only_edits'] += row.get('change_content') == 'paths_only'
    elif k == 'tool_update':
        stats['commands_visible'] += bool(row['args'].get('command') or row['args'].get('cmd'))
    elif k == 'tool_result':
        stats['outputs'] += bool(row.get('output'))
        stats['failed_tools'] += row.get('failed') is True
        stats['command_durations'] += row['tool'] in SHELL and row['duration_s'] is not None
        if row['tool'] in SHELL:
            stats['command_durations_estimated'] += row['duration_timing'] == 'cli_span_estimate'
            stats['command_durations_recorded'] += row['duration_timing'] == 'recorded'
    elif k == 'test':
        stats['tests_with_start'] += row['requested_s'] is not None
        stats['tests_with_finish'] += row['finished_s'] is not None
        stats['tests_with_score'] += row['public_score'] is not None
    elif k == 'retry':
        stats[row['layer']+'_retries'] += 1


def export_one(store, run, links, previous, force):
    files = files_in(run)
    folders = test_dirs(run)
    cache, ledger, key = numeric_paths(store, run, files)
    sources = dict(files)
    if ledger:
        sources['ledger'] = ledger
    for p in links:
        sources[p.parent.name] = p
    for n, folder in folders.items():
        sources[f'test-{n}'] = folder
        report = folder / 'report'
        if not report.is_symlink() and not (report/'report.json').is_symlink() and (report/'report.json').is_file():
            sources[f'report-{n}'] = report/'report.json'
    signature = stamp(sources)
    dest = OUT / 'runs' / store.name / (run.name + '.jsonl.gz')
    if (not force and previous.get('snapshot') == signature and dest.is_file() and not dest.is_symlink()
            and previous.get('bytes') == dest.stat().st_size):
        return previous, True
    header, end, result = describe(store, run, files, links)
    stats = Counter()

    def rows():
        yield dict(type='run', **header)
        cli = files.get('cli.log') or files.get('task/agent/codex_events.jsonl')
        if not header['fixture']:
            for event in requests_for(cache, ledger, key, files, stats):
                if event['type'] == 'request':
                    event['usage'] = project_usage(event)
                check_transport(event)
                yield event
            if cli:
                yield from Cli(stats).parse(cli)
        yield from test_events(result, folders)
        yield dict(type='end', **end)

    def numbered():
        for seq, row in enumerate(rows(), 1):
            count_event(row, stats)
            yield dict(seq=seq, **row)

    write_gz(dest, numbered())
    recovery = ('fixture' if header['fixture'] else 'visible_cli' if stats['answer'] or stats['tool']
                else 'requests_only' if stats['request']
                else 'tests_only' if stats['test'] else 'unrecoverable')
    entry = dict(**header, **end, recovery=recovery, counts=dict(stats), snapshot=signature,
                 path=str(dest.relative_to(OUT)), bytes=dest.stat().st_size, sha256=digest(dest))
    return entry, False


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(MIB):
            h.update(block)
    return h.hexdigest()


def summarize(entries):
    counts, states, recovery, statuses = Counter(), Counter(), Counter(), Counter()
    have = Counter()
    for row in entries:
        counts.update(row['counts'])
        states[row['state']] += 1
        recovery[row['recovery']] += 1
        statuses[row['task_status'] or 'unknown'] += 1
        for key in ('answer', 'tool', 'outputs', 'commands_visible', 'test', 'request', 'requests_with_usage',
                    'ledger_requests', 'atr_requests', 'audit_requests', 'cli_malformed', 'redacted_fields'):
            have[key] += bool(row['counts'].get(key))
        for key in ('model', 'setting', 'submission', 'cli', 'has_result', 'fixture', 'smoke', 'default_protocol'):
            have[key] += bool(row.get(key))
        have['attempts_disagree'] += (row['http_attempts'] is not None and
                                      row['http_attempts'] != row['counts'].get('request', 0))
    return dict(runs=len(entries), bytes=sum(r['bytes'] for r in entries),
                max_file_bytes=max((r['bytes'] for r in entries), default=0),
                states=states, recovery=recovery, task_status=statuses, runs_with=have, totals=counts)


def atomic(name, content):
    if len(content) >= MAX_FILE:
        raise ValueError('index size budget')
    p = OUT / name
    if p.is_file() and p.read_bytes() == content:
        return
    tmp = p.with_name('.'+name+'.tmp')
    tmp.write_bytes(content)
    tmp.replace(p)


def save(entries):
    def groups(field):
        grouped = defaultdict(list)
        for row in entries:
            grouped[row.get(field) or 'unknown'].append(row)
        return {key: summarize(rows) for key, rows in sorted(grouped.items())}

    report = dict(version=VERSION, all=summarize(entries), by_store=groups('store'),
                  by_state=groups('state'), by_harness=groups('harness'),
                  closed_non_fixture=summarize([r for r in entries if not r['fixture'] and
                                                r['state'] in ('finished', 'cancelled')]))
    atomic('index.json', encode(entries))
    data = io.StringIO()
    cols = list(dict.fromkeys(k for row in entries for k in row if k != 'counts'))
    metrics = sorted({k for row in entries for k in row['counts']})
    writer = csv.DictWriter(data, fieldnames=[*cols, *('n_'+k for k in metrics)], lineterminator='\n')
    writer.writeheader()
    for row in entries:
        fields = {k: row.get(k) for k in cols}
        if fields.get('other_submissions'):
            fields['other_submissions'] = ';'.join(fields['other_submissions'])
        writer.writerow(dict(**fields, **{'n_'+k: row['counts'].get(k, 0) for k in metrics}))
    atomic('index.csv', data.getvalue().encode())
    for name, doc in (('coverage.json', report), ('schema.json', SCHEMA)):
        atomic(name, (json.dumps(doc, indent=2, ensure_ascii=False)+'\n').encode())
    atomic('README.md', Path(__file__).with_name('TRACES.md').read_bytes())
    return report['all']


def disk_used():
    return sum(p.stat().st_size for p in OUT.rglob('*') if not p.is_symlink() and p.is_file())


def export(force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    index = OUT / 'index.json'
    previous = {}
    if index.is_file():
        previous = {(r['store'], r['run']): r for r in json.loads(index.read_bytes())}
    total = disk_used()
    entries, reused = [], 0
    active, links = None, {}
    for store, run in local_runs():
        if active != store:
            active, links = store, submissions(store)
        prior = previous.get((store.name, run.name), {})
        if total + MAX_FILE >= MAX_TOTAL:
            raise ValueError('total trace budget')
        entry, cached = export_one(store, run, links[run.name], prior, force)
        total += entry['bytes'] - prior.get('bytes', 0)
        entries.append(entry)
        reused += cached
        if len(entries) % 50 == 0:
            print(json.dumps(dict(runs=len(entries), reused=reused, bytes=total)), flush=True)
    if not entries:
        raise ValueError('no development stores')
    result = save(entries)
    print(json.dumps(dict(reused=reused, **result)), flush=True)


def check(condition, label):
    if not condition:
        raise ValueError(label)


def verify_text(value):
    """A second pass on *exported* text, never print matches."""
    if isinstance(value, str):
        lower = value.lower()
        check(not any(k in lower for k in FORBIDDEN), 'protected content')
        check(not (('/' in value or '\\' in value) and PERSONAL.search(value)), 'unmasked path')
    elif isinstance(value, list):
        for item in value:
            verify_text(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            check(k in SCHEMA['argument_fields'], 'argument field')
            verify_text(v)
    else:
        check(value is None or type(value) in (int, float, bool), 'bad argument')


def check_transport(row):
    common = {'type', 'seq', 'clock', 'timing', 'status'}
    fields = {'source', 'n', 'start_s', 'end_s', 'duration_s', 'outcome', 'usage', 'retry_basis', 'retry_of',
              'response_seen', 'final_frame', 'provisional_only'} if row['type'] == 'request' else {
                  'layer', 't_s', 'attempt', 'wait_s', 'waited_s', 'after', 'link', 'gave_up'}
    enums = dict(type=('request', 'retry', 'retry_end'), source=('ledger', 'atr', 'audit'),
                 timing=('missing', 'recorded'), clock=('first_request',), layer=('relay', 'audit'),
                 link=('estimated',), outcome=OUTCOMES,
                 retry_basis=('unknown', 'relay_time_estimate', 'after_failure_estimate', 'audit'))
    for k, v in row.items():
        check(k in common or k in fields, 'bad transport field')
        if k == 'usage':
            check(v is None or v == project_usage(row), 'usage projection')
        elif k in enums:
            check(v is None or enum(v, enums[k]), 'bad transport symbol')
        else:
            check(v is None or type(v) in (int, float, bool), 'non-numeric transport data')


def verify(clear_numeric=False):
    """Validate the offline bundle without consulting development stores."""
    entries = json.loads((OUT/'index.json').read_bytes())
    reported = json.loads((OUT/'coverage.json').read_bytes())
    check(reported['all'] == summarize(entries), 'coverage')
    check(json.loads((OUT/'schema.json').read_bytes()) == SCHEMA, 'schema')
    with (OUT/'index.csv').open(newline='') as stream:
        keys = [(r['store'], r['run'], r['path']) for r in csv.DictReader(stream)]
    check(len(keys) == len(set(keys)) == len(entries) and keys, 'row count')
    check(keys == [(r['store'], r['run'], r['path']) for r in entries], 'index mismatch')
    check({str(p.relative_to(OUT)) for p in (OUT/'runs').glob('*/*.jsonl.gz')} == {x[2] for x in keys},
          'bundle inventory')
    check(disk_used() < MAX_TOTAL, 'disk budget')
    stats = Counter()
    for row in entries:
        store, run = row['store'], row['run']
        check(STORE.fullmatch(store) and RUN.fullmatch(run), 'bad run')
        check(row['path'] == f'runs/{store}/{run}.jsonl.gz', 'bad path')
        path = OUT/row['path']
        check(not path.is_symlink() and not path.parent.is_symlink(), 'bad link')
        check(path.stat().st_size == row['bytes'] < MAX_FILE and digest(path) == row['sha256'], 'bad archive')
        counters = Counter()
        with gzip.open(path, 'rb') as stream:
            for seq, line in enumerate(stream, 1):
                event = json.loads(line)
                kind = event['type']
                check(seq == event['seq'] and kind in SCHEMA['records'], 'sequence')
                if seq == 1:
                    check(kind == 'run' and (event['run'], event['store']) == (run, store), 'identity')
                if kind in ('request', 'retry', 'retry_end') and event.get('layer') != 'cli':
                    check_transport(event)
                elif kind in ('tool', 'tool_result', 'tool_update'):
                    check(event.get('tool') in SCHEMA['tool_names'] or event.get('tool') is None, 'tool')
                    verify_text(event.get('args'))
                    verify_text(event.get('output'))
                elif kind == 'answer':
                    verify_text(event.get('text'))
                count_event(event, counters)
        check(counters['run'] == counters['end'] == 1 and kind == 'end', 'boundary')
        check(all(row['counts'].get(k) == n for k, n in counters.items()), 'counters')
        stats['verified_runs'] += 1
        stats['verified_events'] += counters['events']
    if clear_numeric:
        for store, run, _ in keys:
            folder = OUT/'.numeric'/store
            if folder.is_dir() and not folder.is_symlink():
                (folder/(run+'.jsonl.gz')).unlink(missing_ok=True)
        for folder in [*dirs(OUT/'.numeric'), OUT/'.numeric']:
            if not folder.is_symlink() and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    stats['bundle_bytes'] = disk_used()
    print(json.dumps(stats), flush=True)


def census():
    for store in dirs(STORES):
        runs = dirs(store / 'dev-runs')
        if not runs:
            continue
        stats = Counter(runs=len(runs))
        for run in runs:
            stats['standard_run_id'] += bool(RUN.fullmatch(run.name))
            files = files_in(run)
            stats['ledger'] += (LEDGERS / (run.name + '.json')).is_file()
            for key, path in files.items():
                key = 'atr' if key.startswith('atr') else key
                size = path.stat().st_size
                stats[key] += 1
                stats[key + '_bytes'] += size
                stats[key + '_max'] = max(stats[key + '_max'], size)
        print(json.dumps(dict(store=store.name if STORE.fullmatch(store.name) else 'other', **stats)), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--numeric', action='store_true', help='stage only projected request counts and timing')
    mode.add_argument('--census', action='store_true', help='count input records and sizes, no content')
    mode.add_argument('--force', action='store_true', help='regenerate all run files, even for unchanged inputs')
    mode.add_argument('--verify', action='store_true', help='read back gzip files and verify the offline bundle')
    parser.add_argument('--clear-numeric', action='store_true', help='remove numeric staging files after verification')
    args = parser.parse_args()
    if args.clear_numeric and not args.verify:
        parser.error('--clear-numeric requires --verify')
    try:
        if args.numeric:
            numeric()
        elif args.census:
            census()
        elif args.verify:
            verify(args.clear_numeric)
        else:
            export(args.force)
    except Exception as exc:
        # An error string could include arbitrary input. Only expose its class
        # and a source-code location, not the message or traceback.
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        print(json.dumps(dict(errors=1, category=type(exc).__name__, at=tb.tb_lineno)), file=sys.stderr)
        sys.exit(1)
