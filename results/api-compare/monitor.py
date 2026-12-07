"""Stability and speed monitor: the relay's vip models and their AI Hub counterparts, side by side, every few minutes.

    python3 monitor.py OUT.jsonl --rounds 24 --interval 600

Each round sends every target, concurrently, one non-streamed ping (success and end-to-end latency) and one streamed
count (time to first token and output rate). One JSON line per request.
"""

import argparse
import json
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


GALAXY_KEY = Path('/root/.frontieram/ai-galaxy.key').read_text().strip()
AIHUB_KEY = Path('/root/.frontieram/aihub.key').read_text().strip()
GALAXY_CHAT = 'https://token.ai-galaxy.com/v1/chat/completions'
GALAXY_MESSAGES = 'https://token.ai-galaxy.com/v1/messages'
AIHUB_CHAT = 'https://api.aihub.woa.com/standard/v1/chat/completions'
AIHUB_MESSAGES = 'https://api.aihub.woa.com/standard/v1/messages'
AZURE = f'Bearer {AIHUB_KEY}?provider=azure'
# name: (dialect, url, authorization, model, pair)
TARGETS = {
    'galaxy/gpt-6.2-sol': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-sol', 'gpt-6.2-sol'),
    'galaxy/gpt-6.2-astra': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-astra', 'gpt-6.2-astra'),
    'galaxy/gpt-6.1-sol': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.1-sol', 'gpt-6.1-sol'),
    'galaxy/gpt-6-astra': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6-astra', 'gpt-6-astra'),
    'galaxy/claude-opus-5-5': ('messages', GALAXY_MESSAGES, f'Bearer {GALAXY_KEY}', 'vip/claude-opus-5-5',
                               'claude-opus-5-5'),
    'aihub/gpt-6.2-sol': ('chat', AIHUB_CHAT, AZURE, 'gpt-6.2-sol', 'gpt-6.2-sol'),
    'aihub/gpt-6.2-astra': ('chat', AIHUB_CHAT, AZURE, 'gpt-6.2-astra', 'gpt-6.2-astra'),
    'aihub/gpt-6.1-sol': ('chat', AIHUB_CHAT, AZURE, 'gpt-6.1-sol', 'gpt-6.1-sol'),
    'aihub/gpt-6-astra': ('chat', AIHUB_CHAT, AZURE, 'gpt-6-astra', 'gpt-6-astra'),
    'aihub/claude-opus-5-5': ('messages', AIHUB_MESSAGES, f'Bearer {AIHUB_KEY}?provider=anthropic', 'claude-opus-5-5',
                              'claude-opus-5-5'),
}
PING = 'Reply with the single word: pong'
COUNT = 'Write the integers from 1 to 60 separated by single spaces, nothing else.'


def body(dialect: str, model: str, prompt: str, stream: bool) -> dict:
    if dialect == 'chat':
        b = {'model': model, 'reasoning_effort': 'low', 'messages': [{'role': 'user', 'content': prompt}]}
        return b | ({'stream': True, 'stream_options': {'include_usage': True}} if stream else {})
    return {'model': model, 'max_tokens': 1000, 'output_config': {'effort': 'low'}, 'stream': stream,
            'messages': [{'role': 'user', 'content': prompt}]}


def call(name: str, kind: str) -> dict:
    dialect, url, auth, model, pair = TARGETS[name]
    stream = kind == 'stream'
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S'), 'target': name, 'pair': pair, 'kind': kind}
    start = time.monotonic()
    try:
        r = requests.post(url, json=body(dialect, model, COUNT if stream else PING, stream), timeout=600, stream=stream,
                          headers={'Authorization': auth, 'anthropic-version': '2023-06-01'})
        rec['http'] = r.status_code
        if r.status_code != 200:
            rec['error'] = r.text[:300]
        elif stream:
            rec |= read_stream(r, dialect, start)
        else:
            data = r.json()
            u = data.get('usage') or {}
            rec['out'] = u.get('completion_tokens', u.get('output_tokens'))
            text = (data['choices'][0]['message'].get('content') if dialect == 'chat'
                    else ''.join(b.get('text', '') for b in data.get('content', [])))
            rec['ok'] = 'pong' in (text or '').lower()
    except (requests.RequestException, ValueError, KeyError, IndexError) as e:
        rec['error'] = repr(e)[:300]
    rec['seconds'] = round(time.monotonic() - start, 2)
    return rec


def read_stream(r, dialect: str, start: float) -> dict:
    first, last, text, out = None, None, [], None
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if payload == '[DONE]':
            break
        ev = json.loads(payload)
        piece = ''
        if dialect == 'chat':
            for c in ev.get('choices') or []:
                piece += (c.get('delta') or {}).get('content') or ''
            out = (ev.get('usage') or {}).get('completion_tokens', out)
        else:
            if ev.get('type') == 'content_block_delta':
                piece = ev.get('delta', {}).get('text', '')
            elif ev.get('type') == 'message_delta':
                out = (ev.get('usage') or {}).get('output_tokens', out)
        if piece:
            now = time.monotonic() - start
            first = first if first is not None else now
            last = now
            text.append(piece)
    got = ''.join(text).split()
    rec = {'ttft': round(first, 2) if first is not None else None, 'out': out,
           'ok': got[:60] == [str(i) for i in range(1, 61)]}
    if first is not None and last and last > first and out:
        rec['tok_per_s'] = round(out / (last - first), 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--rounds', type=int, default=24)
    ap.add_argument('--interval', type=float, default=600)
    args = ap.parse_args()
    jobs = [(t, k) for t in TARGETS for k in ('ping', 'stream')]
    for i in range(args.rounds):
        began = time.monotonic()
        with ThreadPoolExecutor(len(jobs)) as pool:
            recs = list(pool.map(lambda j: call(*j), jobs))
        with args.out.open('a') as f:
            for rec in recs:
                f.write(json.dumps(rec | {'round': i + 1}, ensure_ascii=False) + '\n')
        bad = [f"{r['target']}:{r['kind']}" for r in recs if r.get('error') or not r.get('ok')]
        print(f"round {i + 1} done in {time.monotonic() - began:.0f}s, failures: {bad}", flush=True)
        if i + 1 < args.rounds:
            time.sleep(max(0.0, args.interval - (time.monotonic() - began)))


if __name__ == '__main__':
    main()
