"""Exact-answer reasoning tasks with a difficulty knob, and a runner that asks several endpoints the same items.

    python3 bench_tasks.py OUT.jsonl --targets aihub/gpt-6-luna,aihub/gpt-6.2-sol --levels 1,2,3 --per-level 6
    python3 bench_tasks.py --report OUT.jsonl

Items are generated from a fixed seed so every endpoint gets identical prompts; the answer is computed here, so a
substituted or degraded model shows up as lower accuracy against the same model's official endpoint.
"""

import argparse
import json
import random
import re
import time

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


GALAXY_KEY = Path('/root/.frontieram/ai-galaxy.key').read_text().strip()
AIHUB_KEY = Path('/root/.frontieram/aihub.key').read_text().strip()
GALAXY_CHAT = 'https://token.ai-galaxy.com/v1/chat/completions'
GALAXY_MESSAGES = 'https://token.ai-galaxy.com/v1/messages'
AIHUB_CHAT = 'https://api.aihub.woa.com/standard/v1/chat/completions'
AIHUB_MESSAGES = 'https://api.aihub.woa.com/standard/v1/messages'


def aihub(provider: str) -> str:
    return f'Bearer {AIHUB_KEY}?provider={provider}'


TARGETS = {
    'aihub/gpt-6-luna': ('chat', AIHUB_CHAT, aihub('azure'), 'gpt-6-luna'),
    'aihub/gpt-6.1-sol': ('chat', AIHUB_CHAT, aihub('azure'), 'gpt-6.1-sol'),
    'aihub/gpt-6.2-sol': ('chat', AIHUB_CHAT, aihub('azure'), 'gpt-6.2-sol'),
    'aihub/gpt-6.2-astra': ('chat', AIHUB_CHAT, aihub('azure'), 'gpt-6.2-astra'),
    'aihub/gpt-6-astra': ('chat', AIHUB_CHAT, aihub('azure'), 'gpt-6-astra'),
    'aihub/claude-haiku-5-5': ('messages', AIHUB_MESSAGES, aihub('anthropic'), 'claude-haiku-5-5'),
    'aihub/claude-sonnet-5-5': ('messages', AIHUB_MESSAGES, aihub('aws_third'), 'claude-sonnet-5-5'),
    'aihub/claude-opus-5-5': ('messages', AIHUB_MESSAGES, aihub('anthropic'), 'claude-opus-5-5'),
    'galaxy/gpt-6.1-sol': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.1-sol'),
    'galaxy/gpt-6.2-sol': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-sol'),
    'galaxy/gpt-6.2-astra': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6.2-astra'),
    'galaxy/gpt-6-astra': ('chat', GALAXY_CHAT, f'Bearer {GALAXY_KEY}', 'vip/gpt-6-astra'),
    'galaxy/claude-opus-5-5': ('messages', GALAXY_MESSAGES, f'Bearer {GALAXY_KEY}', 'vip/claude-opus-5-5'),
}
SUFFIX = '\n\nWork it out without running code. End your reply with a final line of the form "ANSWER: <integer>".'


def trace_task(rng: random.Random, level: int) -> tuple[str, int]:
    """A short program over three integers; more statements and iterations per level."""
    names = ['a', 'b', 'c']
    state = {n: rng.randint(2, 30) for n in names}
    lines = [f'{n} = {v}' for n, v in state.items()]
    body = []
    for _ in range(2 + 2 * level):
        x, y = rng.sample(names, 2)
        op = rng.choice(['add', 'mul', 'xor', 'mod', 'cond'])
        m = rng.choice([97, 101, 103, 107, 109])
        match op:
            case 'add':
                body.append(f'{x} = ({x} + {y} * {rng.randint(2, 9)}) % {m}')
            case 'mul':
                body.append(f'{x} = ({x} * {y} + {rng.randint(1, 9)}) % {m}')
            case 'xor':
                body.append(f'{x} = ({x} ^ {y}) + {rng.randint(1, 5)}')
            case 'mod':
                body.append(f'{x} = {x} % ({y} % 7 + 2) + {y}')
            case 'cond':
                body.append(f'if {x} % 2 == 0: {x} = {x} // 2 + {y}\n    else: {y} = ({y} + {x}) % {m}')
    loops = 3 + 3 * level
    program = '\n'.join(lines) + f'\nfor i in range({loops}):\n' + '\n'.join('    ' + s for s in body) + \
        '\nprint(a * 10000 + b * 100 + c)'
    env: dict = {}
    code = '\n'.join(lines) + f'\nfor i in range({loops}):\n' + '\n'.join('    ' + s for s in body) + \
        '\nresult = a * 10000 + b * 100 + c'
    exec(code, {}, env)
    return f'What does this Python program print?\n\n```python\n{program}\n```', int(env['result'])


def mult_task(rng: random.Random, level: int) -> tuple[str, int]:
    digits = {1: 12, 2: 20, 3: 30, 4: 45, 5: 70}[level]
    x, y = rng.randrange(10 ** (digits - 1), 10 ** digits), rng.randrange(10 ** (digits - 1), 10 ** digits)
    return f'Compute {x} × {y} exactly.', x * y


def count_upto(top: int, m: int, r: int, s: int, d: int) -> int:
    """Integers 1..top with n % m == r, digit sum divisible by s and no digit d (digit DP over n's digits)."""
    digits = list(map(int, str(top)))
    # state: (remainder mod m, digit sum mod s) -> count, for prefixes already below top's prefix
    below: dict = {}
    tight_rem, tight_sum = 0, 0
    tight_ok = True
    for pos, top_digit in enumerate(digits):
        nxt: dict = {}
        for (rem, ds), n in below.items():
            for x in range(10):
                if x != d:
                    key = ((rem * 10 + x) % m, (ds + x) % s)
                    nxt[key] = nxt.get(key, 0) + n
        if tight_ok:
            for x in range(top_digit):
                if x != d:
                    key = ((tight_rem * 10 + x) % m, (tight_sum + x) % s)
                    nxt[key] = nxt.get(key, 0) + 1
            tight_ok = top_digit != d
            tight_rem, tight_sum = (tight_rem * 10 + top_digit) % m, (tight_sum + top_digit) % s
        below = nxt
    total = below.get((r % m, 0), 0) + (1 if tight_ok and tight_rem == r and tight_sum == 0 else 0)
    return total - (1 if r == 0 else 0)  # the all-zero prefix is n = 0, which is out of range


def count_task(rng: random.Random, level: int) -> tuple[str, int]:
    top = {1: 2_000, 2: 30_000, 3: 400_000, 4: 7_000_000, 5: 100_000_000}[level]
    m, r = rng.choice([7, 11, 13]), None
    r = rng.randrange(m)
    s = rng.choice([3, 4, 5])
    d = rng.randint(1, 9)
    answer = count_upto(top, m, r, s, d)
    prompt = (f'How many integers n with 1 <= n <= {top} satisfy all of: n mod {m} = {r}; the decimal digit sum of n '
              f'is divisible by {s}; and the digit {d} does not appear in n?')
    return prompt, answer


FAMILIES = {'trace': trace_task, 'mult': mult_task, 'count': count_task}


def items(levels: list[int], per_level: int, seed: int = 20261126) -> list[dict]:
    out = []
    for family, make in FAMILIES.items():
        for level in levels:
            rng = random.Random(f'{seed}-{family}-{level}')
            for k in range(per_level):
                prompt, answer = make(rng, level)
                out.append({'item': f'{family}-L{level}-{k}', 'family': family, 'level': level,
                            'prompt': prompt + SUFFIX, 'answer': answer})
    return out


def ask(target: str, prompt: str, effort: str) -> dict:
    dialect, url, auth, model = TARGETS[target]
    if dialect == 'chat':
        body = {'model': model, 'reasoning_effort': effort, 'max_completion_tokens': 64000,
                'messages': [{'role': 'user', 'content': prompt}]}
    else:
        body = {'model': model, 'max_tokens': 64000, 'thinking': {'type': 'adaptive'},
                'output_config': {'effort': effort}, 'messages': [{'role': 'user', 'content': prompt}]}
    start = time.monotonic()
    rec = {}
    for attempt in range(3):
        try:
            # Streamed so a long reasoning turn is not cut by an idle connection.
            r = requests.post(url, json=body | {'stream': True} | ({'stream_options': {'include_usage': True}}
                                                                    if dialect == 'chat' else {}),
                              timeout=1800, stream=True,
                              headers={'Authorization': auth, 'anthropic-version': '2023-06-01'})
            if r.status_code != 200:
                rec = {'http': r.status_code, 'error': r.text[:300]}
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            rec = {'http': 200} | collect(r, dialect)
            break
        except (requests.RequestException, ValueError) as e:
            rec = {'error': repr(e)[:300]}
            time.sleep(10 * (attempt + 1))
    rec['seconds'] = round(time.monotonic() - start, 1)
    rec['attempts'] = attempt + 1
    return rec


def collect(r, dialect: str) -> dict:
    text, usage = [], {}
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if payload == '[DONE]':
            break
        ev = json.loads(payload)
        if dialect == 'chat':
            for c in ev.get('choices') or []:
                text.append((c.get('delta') or {}).get('content') or '')
            if ev.get('usage'):
                u = ev['usage']
                usage = {'in': u.get('prompt_tokens'), 'out': u.get('completion_tokens'),
                         'reasoning': (u.get('completion_tokens_details') or {}).get('reasoning_tokens')}
        elif ev.get('type') == 'content_block_delta' and ev['delta'].get('type') == 'text_delta':
            text.append(ev['delta']['text'])
        elif ev.get('type') == 'message_start':
            usage['in'] = (ev['message'].get('usage') or {}).get('input_tokens')
        elif ev.get('type') == 'message_delta':
            usage['out'] = (ev.get('usage') or {}).get('output_tokens')
    reply = ''.join(text)
    found = re.findall(r'ANSWER:\s*\**\s*(-?[\d,]+)', reply)
    return {'reply_tail': reply[-300:], 'parsed': int(found[-1].replace(',', '')) if found else None} | usage


def run(args) -> None:
    todo = [(t, it) for it in items(args.levels, args.per_level) for t in args.targets]
    done = set()
    if args.out.exists():
        for line in args.out.open():
            r = json.loads(line)
            if not r.get('error'):
                done.add((r['target'], r['item']))
    todo = [(t, it) for t, it in todo if (t, it['item']) not in done]
    print(f'{len(todo)} requests to go', flush=True)

    def one(job):
        target, it = job
        rec = {'target': target, 'item': it['item'], 'family': it['family'], 'level': it['level'],
               'answer': it['answer'], 'effort': args.effort, 'ts': time.strftime('%Y-%m-%dT%H:%M:%S')}
        rec |= ask(target, it['prompt'], args.effort)
        rec['correct'] = rec.get('parsed') == it['answer']
        with args.out.open('a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f"{target:<26} {it['item']:<12} correct={rec['correct']} out={rec.get('out')} s={rec['seconds']}"
              f"{' err=' + rec['error'][:80] if rec.get('error') else ''}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))


def report(path: Path) -> None:
    rows = [json.loads(line) for line in path.open()]
    latest = {}
    for r in rows:
        if not r.get('error') or (r['target'], r['item']) not in latest:
            latest[(r['target'], r['item'])] = r
    errors = defaultdict(int)
    for r in latest.values():
        errors[r['target']] += bool(r.get('error'))
    cell = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in latest.values():
        if r.get('error'):
            continue
        for key in ((r['target'], f"{r['family']}-L{r['level']}"), (r['target'], 'ALL')):
            c = cell[key]
            c[0] += r['correct']
            c[1] += 1
            c[2] += r.get('out') or 0
            c[3] += r['seconds']
    cols = sorted({k[1] for k in cell}, key=lambda s: (s == 'ALL', s))
    print('target'.ljust(26) + ''.join(c.rjust(10) for c in cols) + '   mean_out  mean_s  errors')
    for t in sorted({k[0] for k in cell} | set(errors)):
        line = t.ljust(26)
        for c in cols:
            v = cell.get((t, c))
            line += (f'{v[0]}/{v[1]}' if v else '-').rjust(10)
        a = cell.get((t, 'ALL'), [0, 1, 0, 0.0])
        print(line + f'   {a[2] / a[1]:8.0f}  {a[3] / a[1]:6.1f}  {errors[t]}')


def check_count() -> None:
    rng = random.Random(7)
    for _ in range(300):
        top, m, s, d = rng.randint(1, 30_000), rng.choice([7, 11, 13]), rng.choice([3, 4, 5]), rng.randint(1, 9)
        r = rng.randrange(m)
        brute = sum(1 for n in range(1, top + 1) if n % m == r and sum(map(int, str(n))) % s == 0 and str(d) not in str(n))
        assert count_upto(top, m, r, s, d) == brute, (top, m, r, s, d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path, nargs='?')
    ap.add_argument('--targets', type=lambda s: s.split(','))
    ap.add_argument('--levels', type=lambda s: [int(x) for x in s.split(',')], default=[1, 2, 3])
    ap.add_argument('--per-level', type=int, default=6)
    ap.add_argument('--effort', default='medium')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--report', type=Path)
    args = ap.parse_args()
    if args.report:
        report(args.report)
    else:
        run(args)


if __name__ == '__main__':
    main()
