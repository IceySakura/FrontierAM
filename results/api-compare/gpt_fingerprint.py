"""Stage-A fingerprint of the relay's vip/gpt-6.2-* against AI Hub's OpenAI-served gpt-6.2-* (identical requests).

    python3 gpt_fingerprint.py OUT.json [--only target,...] [--probes name-prefix,...]

Each probe sends the same body to every target and records status, upstream error text, usage and timing, so the
report can compare them side by side: tokenizer counts, parameter-limit errors, reasoning-effort scaling, automatic
prompt caching and the streaming chunk shape.
"""

import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


GALAXY_KEY = Path('/root/.frontieram/ai-galaxy.key').read_text().strip()
AIHUB_KEY = Path('/root/.frontieram/aihub.key').read_text().strip()
GALAXY_URL = 'https://token.ai-galaxy.com/v1/chat/completions'
AIHUB_URL = 'https://api.aihub.woa.com/standard/v1/chat/completions'
TARGETS = {
    'galaxy-sol': (GALAXY_URL, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-sol'),
    'galaxy-astra': (GALAXY_URL, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-astra'),
    'aihub-sol': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=openai', 'gpt-6.2-sol'),
    'aihub-astra': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=openai', 'gpt-6.2-astra'),
    'azure-sol': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=azure', 'gpt-6.2-sol'),
    'azure-astra': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=azure', 'gpt-6.2-astra'),
    'galaxy-61sol': (GALAXY_URL, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.1-sol'),
    'galaxy-6astra': (GALAXY_URL, f'Bearer {GALAXY_KEY}', 'vip/gpt-6-astra'),
    'azure-61sol': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=azure', 'gpt-6.1-sol'),
    'azure-6astra': (AIHUB_URL, f'Bearer {AIHUB_KEY}?provider=azure', 'gpt-6-astra'),
}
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
PUZZLE_ANSWER = sum(1 for n in range(1, 2001) if n % 7 == 3 and
                    (s := sum(map(int, str(n)))) > 1 and all(s % p for p in range(2, int(s**0.5) + 1)))
# About 1.6k tokens of fixed, non-repeating text so the second identical request can hit the automatic prompt cache.
CACHE_PREFIX = f'Reference table {RUN_TAG} (ignore):\n' + '\n'.join(
    f'row {i}: id={i * 7919 % 100003:05d} code={hex(i * 2654435761 % 2**32)} label=item-{i * 31 % 997}' for i in range(110))


def post(target: str, body: dict, stream: bool = False) -> dict:
    url, auth, model = TARGETS[target]
    body = {'model': model, **body}
    start = time.monotonic()
    try:
        r = requests.post(url, json=body, timeout=900, stream=stream,
                          headers={'Authorization': auth, 'Content-Type': 'application/json'})
    except requests.RequestException as e:
        return {'error': repr(e), 'seconds': round(time.monotonic() - start, 2)}
    out = {'http': r.status_code, 'headers': {k: v for k, v in r.headers.items()
                                              if k.lower() in ('server', 'via', 'x-new-api-version', 'openai-processing-ms',
                                                               'openai-version', 'x-ratelimit-limit-requests')}}
    if stream and r.status_code == 200:
        out |= read_stream(r, start)
    else:
        try:
            data = r.json()
        except ValueError:
            data = {'raw': r.text[:500]}
        out['seconds'] = round(time.monotonic() - start, 2)
        if r.status_code != 200:
            out['error'] = data.get('error', data)
        else:
            msg = (data.get('choices') or [{}])[0].get('message') or {}
            out |= {'returned_model': data.get('model'), 'id': data.get('id'), 'usage': data.get('usage'),
                    'finish_reason': (data.get('choices') or [{}])[0].get('finish_reason'),
                    'content': (msg.get('content') or '')[:400], 'message_keys': sorted(msg),
                    'top_keys': sorted(data)}
    return out


def read_stream(r, start: float) -> dict:
    first = None
    chunks, keys, delta_keys, usage, text = 0, set(), set(), None, []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if payload == '[DONE]':
            break
        chunk = json.loads(payload)
        chunks += 1
        keys |= set(chunk)
        for c in chunk.get('choices') or []:
            delta = c.get('delta') or {}
            delta_keys |= set(delta)
            if delta.get('content'):
                first = first or time.monotonic() - start
                text.append(delta['content'])
        usage = chunk.get('usage') or usage
    return {'seconds': round(time.monotonic() - start, 2), 'ttft': round(first, 2) if first else None,
            'chunks': chunks, 'chunk_keys': sorted(keys), 'delta_keys': sorted(delta_keys), 'usage': usage,
            'content': ''.join(text)[:200]}


def probes() -> list[tuple[str, dict, bool]]:
    tiny = {'max_completion_tokens': 16, 'reasoning_effort': 'low'}
    out = [(f'tok:{k}', {**tiny, 'messages': [{'role': 'user', 'content': v}]}, False) for k, v in TOKENIZER_TEXTS.items()]
    ping = [{'role': 'user', 'content': 'Reply with the single word: pong'}]
    out += [
        ('err:max_tokens_over', {'messages': ping, 'max_completion_tokens': 200_000}, False),
        ('err:temperature', {'messages': ping, 'temperature': 0.3, 'max_completion_tokens': 16}, False),
        ('err:effort_bogus', {'messages': ping, 'reasoning_effort': 'bogus', 'max_completion_tokens': 16}, False),
        ('err:logprobs', {'messages': ping, 'logprobs': True, 'top_logprobs': 2, 'max_completion_tokens': 16}, False),
        ('effort:none', {'messages': ping, 'reasoning_effort': 'none', 'max_completion_tokens': 16}, False),
        ('identity', {'messages': [{'role': 'user', 'content': 'In one line: which model are you, who made you, and '
                                    'what is your knowledge cutoff (month/year)?'}],
                      'reasoning_effort': 'low', 'max_completion_tokens': 200}, False),
    ]
    for effort in ('low', 'high'):
        out.append((f'puzzle:{effort}', {'messages': [{'role': 'user', 'content': PUZZLE}], 'reasoning_effort': effort,
                                          'max_completion_tokens': 12_000}, False))
    cached = {'messages': [{'role': 'system', 'content': CACHE_PREFIX},
                           {'role': 'user', 'content': 'Reply with the single word: pong'}],
              'reasoning_effort': 'low', 'max_completion_tokens': 16, 'prompt_cache_key': f'frontieram-fp-{RUN_TAG}'}
    out += [('cache:1', cached, False), ('cache:2', cached, False), ('cache:3', cached, False)]
    out += [(f'puzzle:medium#{i}', {'messages': [{'role': 'user', 'content': PUZZLE}], 'reasoning_effort': 'medium',
                                     'max_completion_tokens': 12_000}, False) for i in range(1, 4)]
    out.append(('stream', {'messages': [{'role': 'user', 'content': 'Count from 1 to 20 separated by spaces.'}],
                           'reasoning_effort': 'low', 'max_completion_tokens': 400, 'stream': True,
                           'stream_options': {'include_usage': True}}, True))
    return out


def main() -> None:
    args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    targets = args['--only'].split(',') if '--only' in args else list(TARGETS)
    prefixes = tuple(args['--probes'].split(',')) if '--probes' in args else ('',)
    results = {'puzzle_answer': PUZZLE_ANSWER, 'targets': {t: TARGETS[t][2] for t in targets}, 'probes': {}}
    for name, body, stream in probes():
        if not name.startswith(prefixes):
            continue
        # Cache probes must run in order per target; everything else runs the targets concurrently.
        with ThreadPoolExecutor(len(targets)) as pool:
            row = dict(zip(targets, pool.map(lambda t: post(t, body, stream), targets)))
        results['probes'][name] = row
        print(name, json.dumps({t: summary(v) for t, v in row.items()}, ensure_ascii=False), flush=True)
        Path(sys.argv[1]).write_text(json.dumps(results, ensure_ascii=False, indent=1))


def summary(v: dict) -> dict:
    u = v.get('usage') or {}
    s = {'http': v.get('http'), 's': v.get('seconds'), 'in': u.get('prompt_tokens'), 'out': u.get('completion_tokens'),
         'reason': (u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
         'cached': (u.get('prompt_tokens_details') or {}).get('cached_tokens')}
    if v.get('error'):
        e = v['error']
        s['err'] = (e.get('message') if isinstance(e, dict) else str(e))[:220]
    if v.get('content'):
        s['content'] = v['content'][:120]
    if v.get('ttft') is not None:
        s['ttft'] = v['ttft']
    return s


if __name__ == '__main__':
    main()
