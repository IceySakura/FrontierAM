"""Rebuild a streamed tool-use turn (thinking + signature + tool_use) and replay it to Anthropic's own endpoint.

    python3 claude_sig_stream.py OUT.json [tries]

Anthropic drops a thinking block whose signature it can't verify instead of refusing the request, so the replay's
input_tokens tell the verdict: a genuine block is counted, a tampered copy (the control) is not.
"""

import json
import sys

from pathlib import Path

import requests

from claude_fingerprint import TARGETS, TOOL, TOOL_PROMPT, replay, tampered


def streamed_turn(endpoint: tuple) -> dict:
    url, auth, model = endpoint
    body = {'model': model, 'max_tokens': 4000, 'stream': True, 'tools': [TOOL],
            'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'high'},
            'messages': [{'role': 'user', 'content': TOOL_PROMPT}]}
    r = requests.post(url, json=body, timeout=900, stream=True,
                      headers={'Authorization': auth, 'anthropic-version': '2023-06-01'})
    if r.status_code != 200:
        return {'http': r.status_code, 'error': r.text[:400]}
    blocks, events = {}, {}
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        ev = json.loads(line[5:].strip())
        kind = ev.get('type')
        events[kind] = events.get(kind, 0) + 1
        if kind == 'content_block_start':
            blocks[ev['index']] = dict(ev['content_block'])
            if blocks[ev['index']].get('type') == 'tool_use':
                blocks[ev['index']]['_json'] = ''
        elif kind == 'content_block_delta':
            b, d = blocks[ev['index']], ev['delta']
            match d.get('type'):
                case 'thinking_delta':
                    b['thinking'] = b.get('thinking', '') + d['thinking']
                case 'signature_delta':
                    b['signature'] = b.get('signature', '') + d['signature']
                case 'text_delta':
                    b['text'] = b.get('text', '') + d['text']
                case 'input_json_delta':
                    b['_json'] += d['partial_json']
            events[d.get('type')] = events.get(d.get('type'), 0) + 1
    content = []
    for i in sorted(blocks):
        b = blocks[i]
        if b.get('type') == 'tool_use':
            b['input'] = json.loads(b.pop('_json') or '{}')
        content.append(b)
    return {'http': 200, 'events': events, 'content': content}


def main() -> None:
    tries = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    official = TARGETS['anthropic-opus']
    out = []
    for i in range(tries):
        turn = streamed_turn(TARGETS['galaxy-opus'])
        shape = [(b.get('type'), len(b.get('thinking', '')), len(b.get('signature', ''))) for b in turn.get('content', [])]
        row = {'try': i + 1, 'events': turn.get('events'), 'shape': shape, 'turn': turn}
        signed = any(b.get('type') == 'thinking' and b.get('signature') for b in turn.get('content', []))
        has_tool = any(b.get('type') == 'tool_use' for b in turn.get('content', []))
        if signed and has_tool:
            genuine, forged = replay(turn['content'], official), replay(tampered(turn['content']), official)
            row['replay'] = {'genuine': {k: genuine.get(k) for k in ('http', 'usage', 'error')},
                             'tampered': {k: forged.get(k) for k in ('http', 'usage', 'error')}}
        print(json.dumps({k: v for k, v in row.items() if k != 'turn'}, ensure_ascii=False), flush=True)
        out.append(row)
        Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        if 'replay' in row:
            break


if __name__ == '__main__':
    main()
