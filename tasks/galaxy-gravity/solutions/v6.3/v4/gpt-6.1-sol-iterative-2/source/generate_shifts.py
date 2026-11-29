#!/usr/bin/env python3
from pathlib import Path


def indices(p):
    return [(a, b, n-a-b) for n in range(p+1)
            for a in range(n, -1, -1) for b in range(n-a, -1, -1)]


lines = []
for p in (4, 6, 8, 10, 12, 14):
    ix = indices(p)
    lookup = {a: i for i, a in enumerate(ix)}
    n = len(ix)
    for local in (False, True):
        suffix = "ll" if local else "mm"
        lines += [f"static void fixed_{suffix}{p}(double *out,const double *in,double x,double y,double z) {{",
                  f"double xp[{p+1}],yp[{p+1}],zp[{p+1}],tx[{n}],ty[{n}];",
                  f"scalar_powers({p},x,y,z,xp,yp,zp);"]
        for axis, (source, target, power) in enumerate((("in", "tx", "xp"), ("tx", "ty", "yp"), ("ty", "out", "zp"))):
            for i, a in enumerate(ix):
                if (local and i == 0) or (not local and axis == 2 and sum(a) < 2):
                    continue
                values = range(a[axis], p-sum(a)+a[axis]+1) if local else range(a[axis]+1)
                terms = []
                for k in values:
                    beta = list(a)
                    beta[axis] = k
                    shift = abs(k-a[axis])
                    term = f"{source}[{lookup[tuple(beta)]}]"
                    if shift:
                        term += f"*{power}[{shift}]"
                    terms.append(term)
                op = "+=" if axis == 2 else "="
                lines.append(f"{target}[{i}] {op} {' + '.join(terms)};")
        lines += ["}"]
Path(__file__).with_name("fixed_shifts.h").write_text("\n".join(lines)+"\n")
