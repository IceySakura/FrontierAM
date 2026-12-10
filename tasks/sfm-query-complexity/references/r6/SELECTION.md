# SFM v6 stopping target — 2026-12-10

The strong reference is the unchanged search/rounding schedule of `r5/strong`,
with one dimension-independent multiplier for its internal query allowance.
For each trial we gave the existing `r5/calibrate_queries.py` protocol probe
that allowance as `budget` and checked the subset it actually returned. That
is the same schedule v6 runs inside its `t_max = 64*n` wire limit;
the submitted executable does not query \(f^\star\) or test a certificate.

We swept the 48 public cases only. The coarse sweep was \(4,6,8,10,12,16,20,24,
32,40,48,56,64\) times \(n\). The quarter-\(n\) grid from 4 through 24 screened
against four public cases missed by coarse trials; a single miss disqualified
that target, and survivors ran on all 48. We refined from 20.76 through 20.99
in increments of \(0.01n\) using the two remaining screening cases.

| Target | Public exact | Public raw \(E\) (probe) |
|---|---:|---:|
| \(4n\) | 1/48 | 0.980469 |
| \(6n\) | 24/48 | 0.543893 |
| \(8n\) | 26/48 | 0.520564 |
| \(10n\) | 33/48 | 0.412566 |
| \(12n\) | 38/48 | 0.345612 |
| \(16n\) | 40/48 | 0.360679 |
| \(20n\) | 47/48 | 0.306685 |
| \(20.91n\) | screened out | — |
| **\(20.92n\)** | **48/48** | **0.306941** |
| \(20.93n\) | 48/48 | 0.307100 |
| \(21n\) | 48/48 | 0.308188 |
| \(24n\) | 48/48 | 0.353755 |
| \(32n\) | 48/48 | 0.474113 |
| \(40n\) | 48/48 | 0.597390 |
| \(48n\) | 48/48 | 0.719838 |
| \(56n\) | 48/48 | 0.835770 |
| \(64n\) | 48/48 | 0.951366 |

Freeze **\(\lfloor 523n/25\rfloor\)**. This was the smallest successful tested
target and the lowest measured \(E\) among fully exact public runs. The coarse
\(20n\) result has a marginally smaller \(E\) but is ineligible under the
all-public-exact selection rule. At \(20.91n\) the public CGJS case
`pub-cgjs-n320-t00` still missed by a relative gap of \(1.60\times10^{-5}\).
Targets are rounded down to integer query counts. Actual use can be smaller
than the allowance because the search stops when its schedule is exhausted.

At \(12n\) the original eight-sample exactness (8/8) reproduced, but the
other four brought it to 11/12 and the public replay was 38/48. On the v6
sandbox sample replay, the 20.92n strong port reached 12/12 exact
(\(E=0.30922860\)); the weak port reached 3/12 exact, not zero, but still
scored \(E=1\): it spent all \(64n\) queries even for its exact answers.

The official sandbox public replay (`grade-14`, job
`job-20261210T082501Z-26ae94`) accepted 48/48 strong answers and measured
\(W=0.306953341992013\), with a longest case of 1.148 s. The exactness
count matches the probe; use the driver's measured query counts for the
anchor (the probe evaluates batches as sequences of scalar calls).
The weak reference hit the exact value on 16/48 public cases but always
spent the cap, so \(U=1.0\).

The official sandbox private replay (`grade-12`, job
`job-20261210T082501Z-233362`) measured \(U=1.0\) and
\(W=0.32610998225849336\). The frozen stopping target was exact on 70/72
private cases; the other two contribute the full cap. The weak reference
was exact on 21/72 but used all \(64n\) queries on every case.
No target was changed after this replay.

To reproduce the public probe (run from the repository root):

```bash
.venv-ops/bin/python -B tasks/sfm-query-complexity/references/r6/sweep_targets.py \
  --targets 4,6,8,10,12,16,20,24,32,40,48,56,64
.venv-ops/bin/python -B tasks/sfm-query-complexity/references/r6/sweep_targets.py \
  --targets "$(seq -s, 4 .25 24)" \
  --screen pub-rmfw-n363-m06 pub-rmfl-n240-t02 pub-cgjs-n320-t00 pub-cgjs-n384-m04
.venv-ops/bin/python -B tasks/sfm-query-complexity/references/r6/sweep_targets.py \
  --targets "$(seq -s, 20.76 .01 20.99)" \
  --screen pub-rmfw-n363-m06 pub-cgjs-n320-t00
```

The raw \(E\) is the family/stratum-balanced mean of \(Q/(64n)\) on exact
returns and 1 on failed cases. The program mapping is 0 for \(E\ge U\),
\(50(U-E)/(U-W)\) for \(W\le E<U\), and \(100-50E/W\) below \(W\);
the local weak and strong anchors therefore score 0 and 50 / 100.

---

## 修订（同日，私有集回放之后）：目标取整为 $21n$

冻结 $\lfloor523n/25\rfloor=20.92n$ 是「在允许看的那些例子上拟合最好」，不是
「本机最强的前沿实现」。两个数并排就看得很清楚：

| | 公开 48 例 | 私有 72 例 |
| --- | ---: | ---: |
| $20.92n$ 相对 $21n$ 的收益 | $-0.0013$ | — |
| 公开 → 私有的退化 | — | $0.3070\to0.3261$，即 $+0.0191$ |

**细调换来的 $0.0013$，是公开—私有分布差的十五分之一。**
在 48 例上追到小数点后两位，追的是噪声。$21n$ 同样 48/48 全中，
位于一段平坦区的中间，这才是一个调出来的常数该有的样子。

改动：`strong/anchor.py` 的 `STOP_NUM, STOP_DEN = 523, 25` → `21, 1`。
锚点按改后的参照重测，记在 `task.json`。
