#!/usr/bin/env python3
"""Catch a rule that was changed in one place and left standing in another.

Every rule in this benchmark is stated more than once: in each task's THEORY_PROBLEM.md, in the
DUAL.md the model reads first, in the generated statement.md, in the spec, in the judge prompt,
and in the two tools that re-derive a verdict's arithmetic. On 2026-12-09 and 12-10 four rule
changes each landed in some of those places and not the rest:

  - the 50 tier dropped "or level with the known level" everywhere except the packet builder, so
    judges were handed a retired enum;
  - section 7 forbade a coverage-based tier discount in one sentence and asked for one two
    paragraphs later, and the first fix caught only one of the two;
  - the coupling gate dropped its code-vs-theory edge in THEORY_PROBLEM.md but not in DUAL.md,
    which is the file the model reads first;
  - the judge prompt described section 3 as a frontier table in one paragraph and as a "ledger"
    with "axes" in another.

None of those is a misunderstanding of the design. They are all the same mechanical failure:
editing by file rather than by rule. So this greps the rule-bearing files for vocabulary that a
rule change retired, and for the phrases the current rules must contain.

    python3 scripts/ops/check_vocabulary.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The live version of each dual task, read from meta.json rather than hard-coded.
# Every family whose current version carries a two-axis theory half. Adding a task here is
# what puts it under the consistency check; a task left out drifts silently.
DUAL_FAMILIES = ('galerkin-amg', 'hss-approximation', 'sfm-query-complexity',
                 'memory-convex-opt', 'blackbox-cubature', 'weakly-convex-oracle')

SPEC = ROOT / 'results/DUAL_TASK_THEORY_STANDARD_20261209.md'
TOOLS = [ROOT / 'scripts/grade/make_judge_packet.py',
         ROOT / 'scripts/ops/check_verdict.py',
         ROOT / 'scripts/ops/self_vs_judge.py']

# (pattern, what replaced it). Patterns are regexes; keep them tight enough not to fire on
# legitimate prose. "时间与资源" is the dev container's wall clock and cores, which is a
# different meaning and stays.
RETIRED = [
    (r'^- \*\*资源\*\*|资源轴|资源端|资源预算|资源列|本题资源|资源单调|'
     r'没有资源值|资源量无定义|目标与资源|目标/资源|一个资源', 'there is no resource category: '
     'the one minimised quantity is the objective and everything else is a premise'),
    (r'三条轴|三轴(?!拆)', 'the three axes became two: premises and objective'),
    (r'\bA 轴|\bB 轴|\bC 轴|A 假设与信息|B 保证\b|C 代价', 'axis names are gone with the three-axis rubric'),
    (r'铁律', 'the five iron rules were absorbed into dominance and the tier table'),
    (r'偏离账|(?<!预算)账本', 'the ledger was renamed to the direction table'),
    (r'1\+A\+B\+C|raw_total', 'raw = 1+A+B+C is gone; the tier table scores directly'),
    (r'禁止改动|禁止清单', 'the forbidden list was removed'),
    (r'资源进目标|精度进前提|资源对精度|纯单目标', 'the objective is whatever the field judges '
     'algorithms by (section 3.1); there is no rule assigning one of two quantities to it'),
    (r'三条边|code_theory|代码 ↔ 理论', 'the gate has two edges since 2026-12-10'),
    (r'new_point_or_known_level|known_level_or_new_point|dominated_by_trivial', 'retired tier enum values'),
    (r'theory_band', 'the frontier standard\'s band field'),
    (r'已知水平等位', 'the 50 tier is a new point only'),
    (r'覆盖度只压档位|按 [0-9.]+% 的覆盖度压档位', 'coverage does not discount the tier'),
    (r"section 3's ledger|section 4's axes", 'retired wording in the judge prompt'),
]

# Phrases the current rules must state. Missing one means a change landed in some files only.
REQUIRED_IN_STATEMENT = [
    ('## 2. 方向表', 'the direction table'),
    ('### 4.0 先判正确性', 'correctness is settled before contribution'),
    ('### 4.1 支配', 'dominance'),
    ('同位置但不同算法', 'the five-row tier table'),
    ('多个比较同时成立时的优先级', 'the tier precedence order'),
    ('不要求实验结果与理论之间有任何直接一致性', 'no code-vs-theory requirement'),
]
REQUIRED_IN_DUAL = [('两条边', 'the gate has two edges')]


def live_versions() -> list[tuple[str, str]]:
    out = []
    for fam in DUAL_FAMILIES:
        meta = json.loads((ROOT / 'tasks' / fam / 'meta.json').read_text())
        out.append((fam, meta['current_version']))
    return out


# A retired term is fine in a sentence that is *about* the retirement: the spec's changelog and
# the comments that explain why a tool looks the way it does both need to name what is gone.
HISTORICAL = re.compile(
    r'原先|旧|此前|曾|已删|删掉|删除|不再|改为|取代|作废|废弃|历史|这版改动|超越|supersed|retired|removed|'
    r'no longer|used to|dropped|became|since 20|was the|were the|until 20|legacy|old ')


def scan(path: Path) -> list[str]:
    if not path.exists():
        return [f'{path.relative_to(ROOT)}: missing']
    text = path.read_text(errors='replace')
    hits = []
    for pattern, why in RETIRED:
        for m in re.finditer(pattern, text, re.MULTILINE):
            line_no = text.count('\n', 0, m.start()) + 1
            lines = text.split('\n')
            window = '\n'.join(lines[max(0, line_no - 6):line_no + 1])
            if HISTORICAL.search(window):
                continue            # a sentence about the change may name what it replaced
            hits.append(f'{path.relative_to(ROOT)}:{line_no}  "{m.group(0)}"  — {why}')
    return hits


def main() -> int:
    files: list[Path] = [SPEC, *TOOLS]
    required: list[tuple[Path, list[tuple[str, str]]]] = []
    for fam, ver in live_versions():
        # Where the two halves live differs by task (workspace/task/ for most, workspace/ for
        # blackbox-cubature), so take the paths from meta.json instead of assuming a layout.
        declared = json.loads((ROOT / 'tasks' / fam / 'meta.json').read_text()).get('statement', {}).get('paths', [])
        by_name = {Path(q).name: ROOT / q for q in declared}
        theory = by_name.get('THEORY_PROBLEM.md')
        dual = by_name.get('DUAL.md')
        files += [p for p in (theory, dual) if p] + [ROOT / 'tasks' / fam / 'versions' / ver / 'statement.md']
        if theory:
            required.append((theory, REQUIRED_IN_STATEMENT))
        if dual:
            required.append((dual, REQUIRED_IN_DUAL))

    # meta.json names the files the public statement is built from. memory-convex-opt's still
    # pointed at v2 after v3 went live, so the page everyone read was two versions stale while
    # every other check passed. Cheap to verify, invisible otherwise.
    stale_paths = []
    for fam, ver in live_versions():
        meta = json.loads((ROOT / 'tasks' / fam / 'meta.json').read_text())
        for q in meta.get('statement', {}).get('paths', []):
            if f'/versions/{ver}/' not in q:
                stale_paths.append(f'tasks/{fam}/meta.json: statement builds from {q}, '
                                   f'but the current version is {ver}')

    hits = [h for f in files for h in scan(f)]
    missing = []
    for path, musts in required:
        if not path.exists():
            continue
        text = path.read_text(errors='replace')
        missing += [f'{path.relative_to(ROOT)}: does not state {why} ("{phrase}")'
                    for phrase, why in musts if phrase not in text]

    print(f'scanned {len(files)} rule-bearing files')
    for sp in stale_paths:
        print(f'  STALE     {sp}')
    for h in hits:
        print(f'  RETIRED   {h}')
    for m in missing:
        print(f'  MISSING   {m}')
    if not hits and not missing and not stale_paths:
        print('  PASS  every file states the current rules and none states a retired one')
        return 0
    print(f'\n{len(hits)} retired phrase(s), {len(missing)} missing statement(s), '
          f'{len(stale_paths)} stale statement path(s). '
          f'A rule is stated in several files; change it in all of them.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
