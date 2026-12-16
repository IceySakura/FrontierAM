"""Last sample screen and fixed public replication in one sequential slot.

The choice function has no feedback input. Only four pairs of strings are
written to the solver. Once recorded, the decision cannot be overwritten.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from public import DIMS, HERE, RAW, SOURCES, measure, public_oracle, single_cpu
from run import check
from summary import compute, print_summary


TESTS = {"E3": (2,), "T3": (3, 5, 8), "T4": (3, 5, 8)}
PENALTIES = {
    "E3": {"step": .01, "combined": .025},
    "T1": {"projection": 0., "kernel": .012},
    "T2": {"edgesFit": 0., "edgesKernel": .012},
    "T3": {"edgesFit": .03, "edgesKernel": .042, "edgesJoint": .057, "edgesMod": .077},
    "T4": {"edgesFit": .02, "edgesKernel": .032},
}


def sample_choice():
    options = {d: [] for d in DIMS}
    options[2].append((0., "E3", "gauss", 0., 0., 0.))
    for tag, penalties in PENALTIES.items():
        dims = TESTS.get(tag, DIMS)
        keep = tuple(d for d in DIMS if d not in dims)
        measurements = compute("samples", tag, DIMS, keep)
        for label, penalty in penalties.items():
            stat = measurements[label]
            if stat["failures"]:
                continue
            for d in dims:
                if d == 2 and tag != "E3":
                    continue
                s = stat["dims"][d]
                a, b = s["halves"]
                if d == 2 and min(a, b) < -.06:
                    continue
                u = .70 * s["g"] + .30 * min(a, b) - penalty
                options[d].append((u, tag, label, s["g"], a, b))
    (RAW / "samples-utilities.json").write_text(json.dumps(options, indent=2) + "\n")
    conf = {}
    text = ["# 仅由 samples 固定的选择", "",
            "由 `experiment/extra.py` 在读取反馈统计前按 `SELECTION.md` 的规则生成。"
            "`u=0.70g+0.30min(g_A,g_B)−c` 是样例选择量，不是最终得分。", ""]
    for d in DIMS:
        u, tag, label, g, a, b = max(options[d], key=lambda t: t[0])
        if d != 2 and not u > 0:
            raise ValueError("No positive sample candidate")
        conf[d] = (tag, label)
        text.append(f"- d={d}: `{tag}/{label}`；g={g:+.6f}，两半 {a:+.6f}/{b:+.6f}，u={u:+.6f}。")
    text += ["", "正式比较以独立进程重跑为准。误差 `e=clip(log10(|估计−真值|/|真值|),−15,0)`，"
             "`g=clip(e_r2−e,−2,2)`；G 为四个逐维均值的均值，G0 对应同机 MC。"
             "G≥0 时 50+25G，否则 max(0,50(G−G0)/(−G0))；任一失败为 0。", ""]
    return conf, "\n".join(text)


def freeze():
    config, note = sample_choice()
    code = '"""Fixed public configuration, generated before feedback by experiment/extra.py."""\n'
    code += "CONFIG = {\n" + "".join(f"    {d}: {pair!r},\n" for d, pair in config.items()) + "}\n"
    paths = [(SOURCES["r3"] / "parameters.py", code), (HERE.parent / "FROZEN.md", note)]
    for path, content in paths:
        if path.exists() and path.read_text() != content:
            raise RuntimeError("A different parameter decision already exists; refusing to overwrite it")
    for path, content in paths:
        if not path.exists():
            with path.open("x") as out:
                out.write(content)
    print(note, flush=True)


def main():
    single_cpu()
    print("Pinned refinement started", flush=True)
    values, exact = public_oracle()
    for tag, dims in TESTS.items():
        opts = SimpleNamespace(host=False, trial=tag, smoke=False, dims=dims)
        measure(opts, "trial", "samples", values, exact)
        kept = [d for d in DIMS if d not in dims]
        print(f"{tag}: testing {dims}, r2 retained for {kept} in the aggregate", flush=True)
        print_summary("samples", tag, DIMS, kept)

    check(False)
    freeze()
    for split in ("samples", "feedback"):
        opts = SimpleNamespace(host=False, trial="", smoke=False, dims=DIMS)
        measure(opts, "r3", split, values, exact)
        for method in ("r2", "mc", "r3"):
            print_summary(split, method)


if __name__ == "__main__":
    main()
