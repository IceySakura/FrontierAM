"""One minimal chat request per listed model: is it callable, what model name and usage come back."""

import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


BASE = 'https://token.ai-galaxy.com/v1'
KEY = Path('/root/.frontieram/ai-galaxy.key').read_text().strip()
SKIP = {'wan3.0-video', 'wan3.0-video-prime'}
HEADERS_OF_INTEREST = ('server', 'via', 'x-new-api-version', 'x-version', 'x-envoy-upstream-service-time',
                       'x-oneapi-request-id', 'x-request-id', 'x-client-request-id', 'x-cache')


def probe(model: str) -> dict:
    body = {'model': model, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'Reply with the single word: pong'}]}
    start = time.monotonic()
    try:
        r = requests.post(f'{BASE}/chat/completions', json=body, timeout=120,
                          headers={'Authorization': f'Bearer {KEY}'})
    except requests.RequestException as e:
        return {'model': model, 'error': repr(e), 'seconds': round(time.monotonic() - start, 2)}
    out = {'model': model, 'http': r.status_code, 'seconds': round(time.monotonic() - start, 2),
           'headers': {k: r.headers[k] for k in HEADERS_OF_INTEREST if k in r.headers}}
    try:
        data = r.json()
    except ValueError:
        out['text'] = r.text[:300]
        return out
    if r.status_code != 200:
        out['error'] = data.get('error', data)
        return out
    choice = (data.get('choices') or [{}])[0]
    message = choice.get('message') or {}
    out |= {'returned_model': data.get('model'), 'id': data.get('id'), 'system_fingerprint': data.get('system_fingerprint'),
            'extra_fields': sorted(set(data) - {'choices', 'created', 'id', 'model', 'object', 'usage', 'system_fingerprint'}),
            'finish_reason': choice.get('finish_reason'), 'usage': data.get('usage'),
            'content': (message.get('content') or '')[:80],
            'has_reasoning': bool(message.get('reasoning_content') or message.get('reasoning'))}
    return out


def main() -> None:
    models = [m['id'] for m in json.loads(Path(sys.argv[1]).read_text())['data'] if m['id'] not in SKIP]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(probe, models))
    Path(sys.argv[2]).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for r in results:
        u = r.get('usage') or {}
        print(f"{r['model']:<26} http={r.get('http')} {r['seconds']:>6}s returned={r.get('returned_model')} "
              f"finish={r.get('finish_reason')} in={u.get('prompt_tokens')} out={u.get('completion_tokens')} "
              f"content={r.get('content')!r} id={str(r.get('id'))[:20]} "
              f"envoy={r.get('headers', {}).get('x-envoy-upstream-service-time')} err={str(r.get('error'))[:160] if r.get('error') else ''}")


if __name__ == '__main__':
    main()
