"""Fingerprint of the relay's vip/claude-opus-5-5 against AI Hub's Anthropic-served claude-opus-5-5 (Messages API).

    python3 claude_fingerprint.py OUT.json

Besides tokenizer counts, parameter errors, caching and timing, it replays thinking signatures: a thinking block's
signature is Anthropic's and is checked when the block comes back inside a tool-use turn, so the relay's block is
sent to Anthropic's own endpoint (and a tampered copy as the negative control, AI Hub's own block as the positive one).
"""

import copy
import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


GALAXY_KEY = Path('/root/.frontieram/ai-galaxy.key').read_text().strip()
AIHUB_KEY = Path('/root/.frontieram/aihub.key').read_text().strip()
TARGETS = {
    'galaxy-opus': ('https://token.ai-galaxy.com/v1/messages', f'Bearer {GALAXY_KEY}', 'vip/claude-opus-5-5'),
    'anthropic-opus': ('https://api.aihub.woa.com/standard/v1/messages', f'Bearer {AIHUB_KEY}?provider=anthropic',
                       'claude-opus-5-5'),
}
SONNET = ('https://api.aihub.woa.com/standard/v1/messages', f'Bearer {AIHUB_KEY}?provider=anthropic', 'claude-sonnet-5-5')
RUN_TAG = time.strftime('%Y%m%d%H%M%S')

TOKENIZER_TEXTS = {
    'ascii': 'The quick brown fox jumps over the lazy dog. 1234567890 !@#$%^&*()',
    'cjk': '智星云算力平台提供大模型推理服务，验证其背后的模型是否为官方版本。東京タワーと서울타워',
    'code': 'def f(x):\n\treturn {k: v**2 for k, v in x.items() if v % 3 == 0}  # τ≈6.283185307',
    'emoji_rare': '🧬🦾🫠 naïve façade Ångström ẞ ǅ ﬁ ℵ₀ ∮ ⟨ψ|φ⟩ 𝔊𝔞𝔩𝔞𝔵𝔶',
    'digits': '31415926535897932384626433832795028841971693993751058209749445923078164062862089986280',
}
PUZZLE = ('Count the integers n with 1 <= n <= 2000 such that n mod 7 == 3 and the decimal digit sum of n is prime. '
          'Reply with the number only.')
CACHE_PREFIX = f'Reference table {RUN_TAG} (ignore):\n' + '\n'.join(
    f'row {i}: id={i * 7919 % 100003:05d} code={hex(i * 2654435761 % 2**32)} label=item-{i * 31 % 997}' for i in range(300))
TOOL = {'name': 'lookup', 'description': 'Look up the secret integer stored under a key.',
        'input_schema': {'type': 'object', 'properties': {'key': {'type': 'string'}}, 'required': ['key']}}
TOOL_PROMPT = ('First decide which of the keys "alpha", "beta" or "gamma" comes last alphabetically, reasoning briefly, '
               'then call the lookup tool with that key. After you get the value, reply with the value multiplied by 3.')


def post(endpoint: tuple, body: dict, stream: bool = False) -> dict:
    url, auth, model = endpoint
    body = {'model': model, **body}
    start = time.monotonic()
    try:
        r = requests.post(url, json=body, timeout=900, stream=stream,
                          headers={'Authorization': auth, 'anthropic-version': '2023-06-01',
                                   'Content-Type': 'application/json'})
    except requests.RequestException as e:
        return {'error': repr(e), 'seconds': round(time.monotonic() - start, 2)}
    out = {'http': r.status_code, 'headers': {k: v for k, v in r.headers.items()
                                              if k.lower() in ('server', 'via', 'x-new-api-version', 'request-id',
                                                               'anthropic-organization-id')}}
    if stream and r.status_code == 200:
        return out | read_stream(r, start)
    try:
        data = r.json()
    except ValueError:
        data = {'raw': r.text[:500]}
    out['seconds'] = round(time.monotonic() - start, 2)
    if r.status_code != 200:
        out['error'] = data.get('error', data)
        return out
    blocks = data.get('content') or []
    out |= {'returned_model': data.get('model'), 'id': data.get('id'), 'usage': data.get('usage'),
            'stop_reason': data.get('stop_reason'), 'top_keys': sorted(data), 'content': blocks,
            'block_types': [b.get('type') for b in blocks],
            'text': ''.join(b.get('text', '') for b in blocks if b.get('type') == 'text')[:400]}
    return out


def read_stream(r, start: float) -> dict:
    first, events, usage, text = None, {}, {}, []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        ev = json.loads(line[5:].strip())
        kind = ev.get('type')
        events[kind] = events.get(kind, 0) + 1
        if kind == 'message_start':
            usage |= ev.get('message', {}).get('usage') or {}
        elif kind == 'message_delta':
            usage |= ev.get('usage') or {}
        elif kind == 'content_block_delta' and ev.get('delta', {}).get('type') == 'text_delta':
            first = first or time.monotonic() - start
            text.append(ev['delta']['text'])
    return {'seconds': round(time.monotonic() - start, 2), 'ttft': round(first, 2) if first else None,
            'events': events, 'usage': usage, 'text': ''.join(text)[:200]}


def both(body: dict, stream: bool = False) -> dict:
    with ThreadPoolExecutor(len(TARGETS)) as pool:
        return dict(zip(TARGETS, pool.map(lambda t: post(TARGETS[t], body, stream), TARGETS)))


def tampered(blocks: list) -> list:
    blocks = copy.deepcopy(blocks)
    for b in blocks:
        if b.get('type') == 'thinking' and b.get('signature'):
            s = b['signature']
            b['signature'] = s[:20] + ('A' if s[20] != 'A' else 'B') + s[21:]
    return blocks


def replay(assistant_blocks: list, endpoint: tuple) -> dict:
    """Send a tool-use turn produced elsewhere back to `endpoint`; its thinking signature is checked there."""
    use = next(b for b in assistant_blocks if b.get('type') == 'tool_use')
    body = {'max_tokens': 2000, 'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}, 'tools': [TOOL],
            'messages': [{'role': 'user', 'content': TOOL_PROMPT},
                         {'role': 'assistant', 'content': assistant_blocks},
                         {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': use['id'], 'content': '14'}]}]}
    return post(endpoint, body)


def summary(v: dict) -> dict:
    u = v.get('usage') or {}
    s = {'http': v.get('http'), 's': v.get('seconds'), 'in': u.get('input_tokens'), 'out': u.get('output_tokens'),
         'cache_r': u.get('cache_read_input_tokens'), 'cache_w': u.get('cache_creation_input_tokens')}
    if v.get('error'):
        e = v['error']
        s['err'] = (e.get('message') if isinstance(e, dict) else str(e))[:240]
    if v.get('block_types'):
        s['blocks'] = v['block_types']
    if v.get('text'):
        s['text'] = v['text'][:120]
    if v.get('ttft') is not None:
        s['ttft'] = v['ttft']
    return s


def main() -> None:
    results = {'targets': {t: TARGETS[t][2] for t in TARGETS}, 'probes': {}}

    def record(name: str, row: dict) -> None:
        results['probes'][name] = row
        print(name, json.dumps({t: summary(v) for t, v in row.items()}, ensure_ascii=False), flush=True)
        Path(sys.argv[1]).write_text(json.dumps(results, ensure_ascii=False, indent=1))

    for k, text in TOKENIZER_TEXTS.items():
        record(f'tok:{k}', both({'max_tokens': 16, 'messages': [{'role': 'user', 'content': text}]}))
    ping = [{'role': 'user', 'content': 'Reply with the single word: pong'}]
    record('err:max_tokens_over', both({'max_tokens': 200_000, 'messages': ping}))
    record('err:temperature', both({'max_tokens': 16, 'temperature': 0.3, 'messages': ping}))
    record('err:effort_bogus', both({'max_tokens': 16, 'output_config': {'effort': 'bogus'}, 'messages': ping}))
    record('err:thinking_budget', both({'max_tokens': 4000, 'thinking': {'type': 'enabled', 'budget_tokens': 2000},
                                        'messages': ping}))
    record('identity', both({'max_tokens': 200, 'messages': [{'role': 'user', 'content':
                             'In one line: which model are you, who made you, and what is your knowledge cutoff (month/year)?'}]}))
    cached = {'max_tokens': 16, 'system': [{'type': 'text', 'text': CACHE_PREFIX, 'cache_control': {'type': 'ephemeral'}}],
              'messages': ping}
    for i in (1, 2):
        record(f'cache:{i}', both(cached))
    for i in (1, 2, 3):
        record(f'puzzle:medium#{i}', both({'max_tokens': 16000, 'thinking': {'type': 'adaptive'},
                                           'output_config': {'effort': 'medium'},
                                           'messages': [{'role': 'user', 'content': PUZZLE}]}))
    record('stream', both({'max_tokens': 400, 'stream': True, 'messages': [
        {'role': 'user', 'content': 'Count from 1 to 20 separated by spaces.'}]}, stream=True))

    tool_body = {'max_tokens': 4000, 'thinking': {'type': 'adaptive', 'display': 'summarized'},
                 'output_config': {'effort': 'high'}, 'tools': [TOOL],
                 'messages': [{'role': 'user', 'content': TOOL_PROMPT}]}
    turns = both(tool_body)
    record('sig:source_turn', turns)
    official = TARGETS['anthropic-opus']
    checks = {}
    for source, turn in turns.items():
        blocks = turn.get('content') or []
        if not any(b.get('type') == 'thinking' and b.get('signature') for b in blocks) or \
                not any(b.get('type') == 'tool_use' for b in blocks):
            checks[f'{source}->official'] = {'skipped': f'no signed thinking + tool_use; blocks={turn.get("block_types")}'}
            continue
        checks[f'{source}->official'] = replay(blocks, official)
        checks[f'{source}(tampered)->official'] = replay(tampered(blocks), official)
        checks[f'{source}->sonnet'] = replay(blocks, SONNET)
    results['probes']['sig:replay'] = checks
    for name, v in checks.items():
        print('sig:replay', name, json.dumps(v if 'skipped' in v else summary(v), ensure_ascii=False), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
